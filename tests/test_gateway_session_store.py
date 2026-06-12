from copy import deepcopy
from typing import Any

import pytest
from orange_gateway.session_store import (
    ACTIVE_SESSION_STATUS,
    INPUT_STATUS_CANCELED,
    INPUT_STATUS_FAILED,
    INPUT_STATUS_QUEUED,
    INPUT_STATUS_SUCCEEDED,
    INVALID_SESSION_STATUS,
    MongoSessionStore,
    SessionOwnershipError,
)


class FakeInsertResult:
    def __init__(self, inserted_id: str) -> None:
        self.inserted_id = inserted_id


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
    ) -> None:
        document = self.find_one(filter_query)
        if document is not None:
            stored_document = self._stored_document(document)
            _apply_update(stored_document, update, inserting=False)
            return
        if not upsert:
            return
        new_document = dict(filter_query)
        _apply_update(new_document, update, inserting=True)
        self.documents.append(new_document)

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
        {"keys": [("user_id", 1)], "unique": True, "name": "user_id_unique"}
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


def test_upsert_user_keeps_first_login_timestamp() -> None:
    users = FakeCollection()
    store = MongoSessionStore(users, FakeCollection(), FakeCollection())

    store.upsert_user("user-1")
    first_login_at = users.documents[0]["first_login_at"]
    store.upsert_user("user-1")

    assert len(users.documents) == 1
    assert users.documents[0] == {"user_id": "user-1", "first_login_at": first_login_at}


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

    new_session_id = store.create_new_session(
        user_id="user-1",
        session_id="new-abc",
        terminal_info={"source": "tui"},
    )

    assert new_session_id == "new-abc"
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
