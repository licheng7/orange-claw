from copy import deepcopy
from typing import Any

import pytest
from orange_gateway.session_store import (
    ACTIVE_SESSION_STATUS,
    INPUT_STATUS_CANCELED,
    INPUT_STATUS_FAILED,
    INPUT_STATUS_QUEUED,
    INPUT_STATUS_SUCCEEDED,
    INPUT_STATUS_WAITING_FOR_USER,
    INVALID_SESSION_STATUS,
    MongoSessionStore,
    SessionOwnershipError,
)


class FakeInsertResult:
    def __init__(self, inserted_id: str) -> None:
        self.inserted_id = inserted_id


class FakeUpdateResult:
    def __init__(self, modified_count: int) -> None:
        self.modified_count = modified_count


class FakeCursor:
    """Minimal pymongo-cursor stand-in supporting sort/limit chaining and iteration."""

    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents

    def sort(self, field_name: str, direction: int) -> "FakeCursor":
        reverse = direction < 0
        self._documents.sort(
            key=lambda document: (
                document.get(field_name) is not None,
                document.get(field_name),
            ),
            reverse=reverse,
        )
        return self

    def limit(self, count: int) -> "FakeCursor":
        if count > 0:
            self._documents = self._documents[:count]
        return self

    def __iter__(self):  # noqa: ANN204
        return iter(self._documents)


class FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        self.indexes.append({"keys": keys, **kwargs})
        return str(kwargs.get("name", len(self.indexes)))

    def update_one(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> FakeUpdateResult:
        document = self.find_one(filter_query)
        if document is not None:
            stored_document = self._stored_document(document)
            _apply_update(stored_document, update, inserting=False)
            return FakeUpdateResult(1)
        if not upsert:
            return FakeUpdateResult(0)
        new_document = dict(filter_query)
        _apply_update(new_document, update, inserting=True)
        self.documents.append(new_document)
        return FakeUpdateResult(1)

    def update_many(self, filter_query: dict[str, Any], update: dict[str, Any]) -> None:
        for document in self.documents:
            if _matches(document, filter_query):
                _apply_update(document, update, inserting=False)

    def find_one(
        self,
        filter_query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        for document in self.documents:
            if _matches(document, filter_query):
                if projection:
                    return {
                        key: deepcopy(value)
                        for key, value in document.items()
                        if projection.get(key)
                    }
                return deepcopy(document)
        return None

    def find(
        self,
        filter_query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> "FakeCursor":
        """Return a cursor over copied matching documents with optional inclusion projection."""

        results = []
        for document in self.documents:
            if not _matches(document, filter_query):
                continue
            if projection:
                results.append(
                    {
                        key: deepcopy(value)
                        for key, value in document.items()
                        if projection.get(key)
                    }
                )
            else:
                results.append(deepcopy(document))
        return FakeCursor(results)

    def insert_one(self, document: dict[str, Any]) -> FakeInsertResult:
        self.documents.append(deepcopy(document))
        return FakeInsertResult(str(len(self.documents)))

    def _stored_document(self, copied_document: dict[str, Any]) -> dict[str, Any]:
        for document in self.documents:
            if all(document.get(key) == value for key, value in copied_document.items()):
                return document
        raise AssertionError("Stored fake document was not found.")


def test_mongo_session_store_creates_required_indexes() -> None:
    users = FakeCollection()
    sessions = FakeCollection()
    inputs = FakeCollection()

    MongoSessionStore(users, sessions, inputs)

    assert users.indexes == [
        {"keys": [("user_id", 1)], "unique": True, "name": "user_id_unique"},
        {"keys": [("onboarding_data.user_name", 1)], "name": "user_onboarding_user_name"},
    ]
    assert sessions.indexes == [
        {"keys": [("session_id", 1)], "unique": True, "name": "session_id_unique"},
        {
            "keys": [("user_id", 1), ("status", 1)],
            "unique": True,
            "name": "user_active_session_unique",
            "partialFilterExpression": {"status": ACTIVE_SESSION_STATUS},
        },
    ]
    assert inputs.indexes == [
        {"keys": [("input_id", 1)], "unique": True, "name": "input_id_unique"},
        {
            "keys": [("user_id", 1), ("session_id", 1), ("received_at", -1)],
            "name": "user_session_received_at",
        },
        {"keys": [("status", 1), ("updated_at", 1)], "name": "status_updated_at"},
    ]


def test_list_active_sessions_returns_projected_active_sessions() -> None:
    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())
    sessions.documents.extend(
        [
            {
                "user_id": "user-1",
                "session_id": "session-1",
                "updated_at": "time-1",
                "status": ACTIVE_SESSION_STATUS,
                "terminal_info": {"source": "tui"},
            },
            {
                "user_id": "user-2",
                "session_id": "session-2",
                "updated_at": "time-2",
                "status": INVALID_SESSION_STATUS,
            },
        ]
    )

    active_sessions = store.list_active_sessions()

    assert active_sessions == [
        {
            "user_id": "user-1",
            "session_id": "session-1",
            "updated_at": "time-1",
        }
    ]


def test_list_active_sessions_for_user_filters_by_user_id() -> None:
    """Verify user-scoped active session lookup only returns live sessions."""

    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())
    sessions.documents.extend(
        [
            {
                "user_id": "user-1",
                "session_id": "session-1",
                "status": ACTIVE_SESSION_STATUS,
                "updated_at": "time-1",
            },
            {
                "user_id": "user-1",
                "session_id": "session-2",
                "status": INVALID_SESSION_STATUS,
                "updated_at": "time-2",
            },
            {
                "user_id": "user-2",
                "session_id": "session-3",
                "status": ACTIVE_SESSION_STATUS,
                "updated_at": "time-3",
            },
        ]
    )

    active_sessions = store.list_active_sessions_for_user(user_id=" user-1 ")

    assert [session["session_id"] for session in active_sessions] == ["session-1"]


def test_list_users_by_name_matches_normalized_onboarding_name() -> None:
    """Verify user-name lookup matches exact whitespace-normalized onboarding names."""

    users = FakeCollection()
    store = MongoSessionStore(users, FakeCollection(), FakeCollection())
    users.documents.extend(
        [
            {
                "user_id": "user-1",
                "onboarding_data": {"user_name": "张 三"},
            },
            {
                "user_id": "user-2",
                "onboarding_data": {"user_name": "张三"},
            },
            {
                "user_id": "user-3",
                "onboarding_data": {"user_name": "李四"},
            },
        ]
    )

    matched = store.list_users_by_name(" 张 三 ")

    assert [user["user_id"] for user in matched] == ["user-1", "user-2"]


def test_upsert_user_keeps_first_login_timestamp() -> None:
    users = FakeCollection()
    store = MongoSessionStore(users, FakeCollection(), FakeCollection())

    store.upsert_user("user-1")
    first_login_at = users.documents[0]["first_login_at"]
    store.upsert_user("user-1")

    assert len(users.documents) == 1
    assert users.documents[0] == {"user_id": "user-1", "first_login_at": first_login_at}


def test_ensure_user_for_hello_resets_deferred_onboarding_to_greeting() -> None:
    """Verify deferred onboarding restarts from the greeting step on a later hello."""

    users = FakeCollection()
    sessions = FakeCollection()
    store = MongoSessionStore(users, sessions, FakeCollection())
    users.documents.append(
        {
            "user_id": "user-1",
            "onboarding_status": "deferred",
            "onboarding_step": "final_confirmation",
            "onboarding_data": {"assistant_name": "旧值"},
        }
    )

    result = store.ensure_user_for_hello(
        user_id="user-1",
        requested_session_id="default",
        terminal_info={"source": "tui"},
    )

    assert result["should_onboard"] is True
    assert result["onboarding_status"] == "in_progress"
    assert result["onboarding_step"] == "greeting"
    assert result["onboarding_data"] == {}
    assert users.documents[0]["onboarding_status"] == "in_progress"
    assert users.documents[0]["onboarding_step"] == "greeting"
    assert users.documents[0]["onboarding_data"] == {}


def test_ensure_user_for_hello_does_not_restart_pending_normalization() -> None:
    """Verify pending-normalization onboarding users are allowed through hello."""

    users = FakeCollection()
    sessions = FakeCollection()
    store = MongoSessionStore(users, sessions, FakeCollection())
    users.documents.append(
        {
            "user_id": "user-1",
            "onboarding_status": "pending_normalization",
            "onboarding_step": "pending_normalization",
            "onboarding_data": {"assistant_name": "你叫橘橘橘"},
        }
    )

    result = store.ensure_user_for_hello(
        user_id="user-1",
        requested_session_id="default",
        terminal_info={"source": "tui"},
    )

    assert result["should_onboard"] is False
    assert result["onboarding_status"] == "pending_normalization"
    assert users.documents[0]["onboarding_status"] == "pending_normalization"
    assert users.documents[0]["onboarding_data"] == {"assistant_name": "你叫橘橘橘"}


def test_mark_onboarding_pending_normalization_preserves_raw_data() -> None:
    """Verify failed cleanup stores pending status and original collected answers."""

    users = FakeCollection()
    store = MongoSessionStore(users, FakeCollection(), FakeCollection())
    users.documents.append({"user_id": "user-1", "onboarding_status": "in_progress"})

    store.mark_onboarding_pending_normalization(
        user_id="user-1",
        onboarding_data={"assistant_name": "你叫橘橘橘"},
    )

    assert users.documents[0]["onboarding_status"] == "pending_normalization"
    assert users.documents[0]["onboarding_step"] == "pending_normalization"
    assert users.documents[0]["onboarding_data"] == {"assistant_name": "你叫橘橘橘"}
    assert users.documents[0]["onboarding_session_id"] == "default"
    assert "onboarding_updated_at" in users.documents[0]


def test_list_pending_onboarding_normalization_users_only_returns_pending() -> None:
    """Verify background onboarding scans only include pending-normalization users."""

    users = FakeCollection()
    store = MongoSessionStore(users, FakeCollection(), FakeCollection())
    users.documents.extend(
        [
            {
                "user_id": "completed",
                "onboarding_status": "completed",
                "onboarding_data": {"user_name": "done"},
            },
            {
                "user_id": "pending-2",
                "onboarding_status": "pending_normalization",
                "onboarding_data": {"user_name": "two"},
                "onboarding_updated_at": 2,
            },
            {
                "user_id": "in-progress",
                "onboarding_status": "in_progress",
                "onboarding_data": {"user_name": "active"},
            },
            {
                "user_id": "pending-1",
                "onboarding_status": "pending_normalization",
                "onboarding_data": {"user_name": "one"},
                "onboarding_session_id": "session-1",
                "onboarding_updated_at": 1,
            },
            {
                "user_id": "deferred",
                "onboarding_status": "deferred",
                "onboarding_data": {"user_name": "later"},
            },
        ]
    )

    pending = store.list_pending_onboarding_normalization_users(limit=10)

    assert [user["user_id"] for user in pending] == ["pending-1", "pending-2"]
    assert pending[0]["onboarding_session_id"] == "session-1"


def test_complete_pending_onboarding_normalization_only_mutates_pending_user() -> None:
    """Verify background completion has a pending-status guard."""

    users = FakeCollection()
    store = MongoSessionStore(users, FakeCollection(), FakeCollection())
    users.documents.extend(
        [
            {"user_id": "user-1", "onboarding_status": "pending_normalization"},
            {"user_id": "user-2", "onboarding_status": "completed"},
        ]
    )

    updated = store.complete_pending_onboarding_normalization(
        user_id="user-1",
        onboarding_data={"user_name": "李雷", "user_address": "主人"},
    )
    skipped = store.complete_pending_onboarding_normalization(
        user_id="user-2",
        onboarding_data={"user_name": "韩梅梅"},
    )

    assert updated is True
    assert skipped is False
    assert users.documents[0]["onboarding_status"] == "completed"
    assert users.documents[0]["onboarding_step"] == "completed"
    assert users.documents[0]["onboarding_data"] == {
        "user_name": "李雷",
        "user_address": "主人",
    }
    assert "onboarding_completed_at" in users.documents[0]
    assert users.documents[1]["onboarding_status"] == "completed"
    assert "onboarding_data" not in users.documents[1]


def test_ensure_active_session_creates_and_updates_same_active_session() -> None:
    users = FakeCollection()
    sessions = FakeCollection()
    store = MongoSessionStore(users, sessions, FakeCollection())

    created_session_id = store.ensure_active_session(
        user_id="user-1",
        requested_session_id="abc",
        terminal_info={"source": "tui"},
    )
    reused_session_id = store.ensure_active_session(
        user_id="user-1",
        requested_session_id="abc",
        terminal_info={"source": "api"},
    )

    assert created_session_id == "abc"
    assert reused_session_id == "abc"
    assert len(users.documents) == 1
    assert len(sessions.documents) == 1
    assert sessions.documents[0]["terminal_info"] == {"source": "api"}
    assert sessions.documents[0]["status"] == ACTIVE_SESSION_STATUS


def test_ensure_active_session_reuses_active_session_for_default_request() -> None:
    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())

    created_session_id = store.ensure_active_session(
        user_id="user-1",
        requested_session_id="abc",
        terminal_info={"source": "tui"},
    )
    reused_session_id = store.ensure_active_session(
        user_id="user-1",
        requested_session_id="default",
        terminal_info={"source": "api"},
    )

    assert created_session_id == "abc"
    assert reused_session_id == "abc"
    assert len(sessions.documents) == 1
    assert sessions.documents[0]["terminal_info"] == {"source": "api"}
    assert sessions.documents[0]["status"] == ACTIVE_SESSION_STATUS


def test_ensure_active_session_switches_to_explicit_different_session() -> None:
    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())
    store.ensure_active_session(
        user_id="user-1",
        requested_session_id="abc",
        terminal_info={"source": "tui"},
    )

    switched_session_id = store.ensure_active_session(
        user_id="user-1",
        requested_session_id="fresh-session",
        terminal_info={"source": "api"},
    )

    assert switched_session_id == "fresh-session"
    assert [document["session_id"] for document in sessions.documents] == [
        "abc",
        "fresh-session",
    ]
    assert [document["status"] for document in sessions.documents] == [
        INVALID_SESSION_STATUS,
        ACTIVE_SESSION_STATUS,
    ]
    assert sessions.documents[1]["terminal_info"] == {"source": "api"}


def test_ensure_active_session_reactivates_existing_explicit_session() -> None:
    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())
    store.ensure_active_session(
        user_id="user-1",
        requested_session_id="active-session",
        terminal_info={"source": "tui"},
    )
    sessions.insert_one(
        {
            "session_id": "old-session",
            "user_id": "user-1",
            "terminal_info": {"source": "old"},
            "created_at": sessions.documents[0]["created_at"],
            "updated_at": sessions.documents[0]["updated_at"],
            "status": INVALID_SESSION_STATUS,
        }
    )

    reactivated_session_id = store.ensure_active_session(
        user_id="user-1",
        requested_session_id="old-session",
        terminal_info={"source": "api"},
    )

    assert reactivated_session_id == "old-session"
    assert len(sessions.documents) == 2
    assert sessions.documents[0]["status"] == INVALID_SESSION_STATUS
    assert sessions.documents[1]["user_id"] == "user-1"
    assert sessions.documents[1]["terminal_info"] == {"source": "api"}
    assert sessions.documents[1]["status"] == ACTIVE_SESSION_STATUS


def test_ensure_active_session_rejects_session_owned_by_other_user() -> None:
    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())
    store.ensure_active_session(
        user_id="user-2",
        requested_session_id="owned-session",
        terminal_info={"source": "owner"},
    )
    store.ensure_active_session(
        user_id="user-1",
        requested_session_id="user-one-active",
        terminal_info={"source": "active"},
    )
    before_documents = deepcopy(sessions.documents)

    with pytest.raises(SessionOwnershipError, match="another user"):
        store.ensure_active_session(
            user_id="user-1",
            requested_session_id="owned-session",
            terminal_info={"source": "takeover"},
        )

    assert sessions.documents == before_documents


def test_create_new_session_invalidates_previous_active_session() -> None:
    sessions = FakeCollection()
    store = MongoSessionStore(FakeCollection(), sessions, FakeCollection())
    store.ensure_active_session(
        user_id="user-1",
        requested_session_id="abc",
        terminal_info={"source": "tui"},
    )

    result = store.create_new_session(
        user_id="user-1",
        session_id="new-abc",
        terminal_info={"source": "tui"},
    )

    assert result.session_id == "new-abc"
    assert result.invalidated_session_ids == ("abc",)
    assert [document["status"] for document in sessions.documents] == [
        INVALID_SESSION_STATUS,
        ACTIVE_SESSION_STATUS,
    ]
    assert sessions.documents[1]["session_id"] == "new-abc"


def test_create_input_record_inserts_queued_document_and_truncates_input() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)
    long_input = "a" * 151 + "b" * 151

    input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text=long_input,
    )

    assert inputs.documents[0] == {
        "input_id": input_id,
        "user_id": "user-1",
        "session_id": "session-1",
        "terminal_info": {"source": "tui"},
        "received_at": inputs.documents[0]["received_at"],
        "updated_at": inputs.documents[0]["updated_at"],
        "completed_at": None,
        "input": "a" * 150 + "\n\t ... \n\t" + "b" * 150,
        "status": INPUT_STATUS_QUEUED,
        "result": "",
        "response_time_ms": None,
    }


def test_mark_input_waiting_for_user_persists_interrupt_metadata() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)
    input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="hello",
    )

    store.mark_input_waiting_for_user(
        input_id=input_id,
        result="partial",
        interrupt_id="interrupt-1",
        interrupt_kind="choice",
        interrupt_message="Pick one",
        interrupt_options=["A", "B"],
        response_time_ms=45,
    )

    document = inputs.documents[0]
    assert document["status"] == INPUT_STATUS_WAITING_FOR_USER
    assert document["result"] == "partial"
    assert document["interrupt_id"] == "interrupt-1"
    assert document["interrupt_kind"] == "choice"
    assert document["interrupt_message"] == "Pick one"
    assert document["interrupt_options"] == ["A", "B"]
    assert document["completed_at"] is not None
    assert document["updated_at"] == document["completed_at"]
    assert document["response_time_ms"] == 45


def test_create_input_record_links_interrupt_reply_to_waiting_parent() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)
    parent_input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="hello",
    )
    store.mark_input_waiting_for_user(
        input_id=parent_input_id,
        result="partial",
        interrupt_id="interrupt-1",
        interrupt_kind="choice",
        interrupt_message="Pick one",
        interrupt_options=["A", "B"],
        response_time_ms=45,
    )

    reply_input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="A",
        reply_to_interrupt_id="interrupt-1",
    )

    reply_document = inputs.documents[1]
    assert reply_document["input_id"] == reply_input_id
    assert reply_document["reply_to_interrupt_id"] == "interrupt-1"
    assert reply_document["parent_input_id"] == parent_input_id
    assert reply_document["status"] == INPUT_STATUS_QUEUED


def test_create_input_record_keeps_unmatched_interrupt_reply_without_parent() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)

    input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="A",
        reply_to_interrupt_id="interrupt-1",
    )

    document = inputs.documents[0]
    assert document["input_id"] == input_id
    assert document["reply_to_interrupt_id"] == "interrupt-1"
    assert "parent_input_id" not in document


def test_complete_input_record_marks_succeeded_with_result_and_response_time() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)
    input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="hello",
    )

    store.complete_input_record(input_id=input_id, result="ok", response_time_ms=42)

    document = inputs.documents[0]
    assert document["status"] == INPUT_STATUS_SUCCEEDED
    assert document["result"] == "ok"
    assert document["completed_at"] is not None
    assert document["updated_at"] == document["completed_at"]
    assert document["response_time_ms"] == 42


def test_fail_input_record_marks_failed_and_truncates_error_message() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)
    input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="hello",
    )
    long_error = "x" * 151 + "y" * 151

    store.fail_input_record(
        input_id=input_id,
        result="partial",
        error_message=long_error,
        response_time_ms=43,
    )

    document = inputs.documents[0]
    assert document["status"] == INPUT_STATUS_FAILED
    assert document["result"] == "partial"
    assert document["error_message"] == "x" * 150 + "\n\t ... \n\t" + "y" * 150
    assert document["completed_at"] is not None
    assert document["response_time_ms"] == 43


def test_cancel_input_record_marks_canceled() -> None:
    inputs = FakeCollection()
    store = MongoSessionStore(FakeCollection(), FakeCollection(), inputs)
    input_id = store.create_input_record(
        user_id="user-1",
        session_id="session-1",
        terminal_info={"source": "tui"},
        input_text="hello",
    )

    store.cancel_input_record(input_id=input_id, result="partial", response_time_ms=44)

    document = inputs.documents[0]
    assert document["status"] == INPUT_STATUS_CANCELED
    assert document["result"] == "partial"
    assert document["completed_at"] is not None
    assert document["response_time_ms"] == 44


def _matches(document: dict[str, Any], filter_query: dict[str, Any]) -> bool:
    return all(document.get(key) == value for key, value in filter_query.items())


def _apply_update(document: dict[str, Any], update: dict[str, Any], *, inserting: bool) -> None:
    if inserting:
        document.update(deepcopy(update.get("$setOnInsert", {})))
    document.update(deepcopy(update.get("$set", {})))
