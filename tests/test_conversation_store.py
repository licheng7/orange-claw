from copy import deepcopy
from typing import Any

from orange_gateway.conversation import (
    ChannelDelivery,
    ConversationKey,
    ConversationMessage,
    ConversationSnapshot,
    InMemoryConversationStore,
    InterruptSession,
    MongoConversationStore,
)


class FakeInsertResult:
    def __init__(self, inserted_id: str) -> None:
        self.inserted_id = inserted_id


class FakeUpdateResult:
    def __init__(self, modified_count: int) -> None:
        self.modified_count = modified_count


def _matches(document: dict[str, Any], filter_query: dict[str, Any]) -> bool:
    """Return whether the fake document matches all equality filters."""

    return all(document.get(key) == value for key, value in filter_query.items())


def _apply_update(document: dict[str, Any], update: dict[str, Any], *, inserting: bool) -> None:
    """Apply a limited fake Mongo update document to one stored document."""

    for key, values in update.items():
        if key == "$set":
            document.update(deepcopy(values))
        elif key == "$setOnInsert" and inserting:
            document.update(deepcopy(values))
        elif key == "$inc":
            for field_name, increment in values.items():
                document[field_name] = int(document.get(field_name) or 0) + int(increment)


class FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        self.indexes.append({"keys": keys, **kwargs})
        return str(kwargs.get("name", len(self.indexes)))

    def find_one(
        self,
        filter_query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        for document in self.documents:
            if _matches(document, filter_query):
                if projection is None:
                    return deepcopy(document)
                return {
                    key: deepcopy(value)
                    for key, value in document.items()
                    if projection.get(key)
                }
        return None

    def insert_one(self, document: dict[str, Any]) -> FakeInsertResult:
        self.documents.append(deepcopy(document))
        return FakeInsertResult(str(len(self.documents)))

    def update_one(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> FakeUpdateResult:
        for document in self.documents:
            if _matches(document, filter_query):
                _apply_update(document, update, inserting=False)
                return FakeUpdateResult(1)
        if not upsert:
            return FakeUpdateResult(0)
        new_document = dict(filter_query)
        _apply_update(new_document, update, inserting=True)
        self.documents.append(new_document)
        return FakeUpdateResult(1)

    def delete_one(self, filter_query: dict[str, Any]) -> None:
        for index, document in enumerate(self.documents):
            if _matches(document, filter_query):
                self.documents.pop(index)
                return


def test_mongo_conversation_store_creates_required_indexes() -> None:
    """Verify orchestration collections create the dedupe and recovery indexes."""

    messages = FakeCollection()
    states = FakeCollection()
    deliveries = FakeCollection()
    interrupts = FakeCollection()

    MongoConversationStore(messages, states, deliveries, interrupts)

    assert messages.indexes == [
        {
            "keys": [("channel", 1), ("tenant_id", 1), ("upstream_message_id", 1)],
            "unique": True,
            "name": "channel_tenant_upstream_unique",
        },
        {
            "keys": [("conversation_key", 1), ("received_at", 1)],
            "name": "conversation_received_at",
        },
        {
            "keys": [("state", 1), ("message_id", 1)],
            "name": "message_state_lookup",
        },
    ]
    assert states.indexes == [
        {
            "keys": [("conversation_key", 1)],
            "unique": True,
            "name": "conversation_key_unique",
        },
        {
            "keys": [("status", 1), ("locked_until", 1)],
            "name": "conversation_running_lease_lookup",
        },
    ]
    assert deliveries.indexes == [
        {"keys": [("delivery_id", 1)], "unique": True, "name": "delivery_id_unique"},
        {
            "keys": [("conversation_key", 1), ("created_at", 1)],
            "name": "delivery_conversation_created_at",
        },
    ]
    assert interrupts.indexes == [
        {"keys": [("interrupt_id", 1)], "unique": True, "name": "interrupt_id_unique"},
        {
            "keys": [("conversation_key", 1), ("status", 1), ("updated_at", 1)],
            "name": "interrupt_conversation_status_updated_at",
        },
    ]


def test_mongo_conversation_store_deduplicates_ingress_message() -> None:
    """Verify the upstream idempotency key only inserts the first ingress message."""

    store = MongoConversationStore(
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
    )
    message = ConversationMessage(
        channel="feishu",
        tenant_id="tenant-1",
        conversation_id="conv-1",
        upstream_message_id="up-1",
        body="hello",
        user_id="user-1",
    )

    inserted, message_id = store.register_ingress_message(message)
    duplicated, duplicate_message_id = store.register_ingress_message(message)

    assert inserted is True
    assert duplicated is False
    assert message_id == duplicate_message_id


def test_mongo_conversation_store_summarizes_duplicate_attachment_metadata() -> None:
    """Verify Mongo never stores raw attachment content in audit or recovery metadata."""

    messages = FakeCollection()
    store = MongoConversationStore(
        messages,
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
    )
    attachment = {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "content_base64": "aGVsbG8=",
    }
    message = ConversationMessage(
        channel="tui",
        tenant_id="user-1",
        conversation_id="session-1",
        upstream_message_id="trace-1",
        body="parse this",
        user_id="user-1",
        metadata={
            "attachments": [attachment],
            "agent_payload": {"attachments": [attachment]},
        },
    )

    inserted, message_id = store.register_ingress_message(message)

    stored_metadata = messages.documents[0]["metadata"]
    assert inserted is True
    assert message_id == message.message_id
    assert stored_metadata["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
        }
    ]
    assert "content_base64" not in stored_metadata["attachments"][0]
    assert stored_metadata["agent_payload"]["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
        }
    ]
    assert store.get_message(message.message_id).metadata["agent_payload"]["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
        }
    ]


def test_mongo_conversation_store_persists_snapshot_interrupt_and_delivery() -> None:
    """Verify snapshot, interrupt, and delivery persistence keep recovery fields intact."""

    messages = FakeCollection()
    states = FakeCollection()
    deliveries = FakeCollection()
    interrupts = FakeCollection()
    store = MongoConversationStore(messages, states, deliveries, interrupts)
    conversation_key = ConversationKey(
        channel="dingtalk",
        tenant_id="tenant-1",
        conversation_id="conv-1",
    )
    snapshot = ConversationSnapshot(
        conversation_key=conversation_key,
        status="waiting_for_user",
        active_message_id="message-1",
        active_interrupt_id="interrupt-1",
        pending_message_ids=["message-2"],
    )
    interrupt = InterruptSession(
        conversation_key=conversation_key,
        interrupt_id="interrupt-1",
        origin_message_id="message-1",
        interrupt_kind="choice",
        interrupt_message="Pick one",
        interrupt_options=["A", "B"],
        resume_token="resume-1",
    )
    delivery = ChannelDelivery(
        delivery_id="delivery-1",
        channel="dingtalk",
        tenant_id="tenant-1",
        conversation_key=conversation_key.value,
        event_type="chat.ask",
        payload={"interrupt_id": "interrupt-1"},
        target_message_id="message-1",
    )

    store.save_snapshot(snapshot)
    store.save_interrupt(interrupt)
    inserted, delivery_id = store.save_delivery(delivery)

    loaded_snapshot = store.get_snapshot(conversation_key)
    loaded_interrupt = store.get_interrupt(conversation_key, "interrupt-1")

    assert loaded_snapshot.status == "waiting_for_user"
    assert loaded_snapshot.pending_message_ids == ["message-2"]
    assert loaded_interrupt is not None
    assert loaded_interrupt.resume_token == "resume-1"
    assert inserted is True
    assert delivery_id == "delivery-1"


def test_mongo_conversation_store_republishes_pending_delivery_until_published() -> None:
    """Verify delivery records only suppress publish after the published transition."""

    deliveries = FakeCollection()
    store = MongoConversationStore(
        FakeCollection(),
        FakeCollection(),
        deliveries,
        FakeCollection(),
    )
    delivery = ChannelDelivery(
        delivery_id="delivery-1",
        channel="tui",
        tenant_id="user-1",
        conversation_key="tui:user-1:session-1",
        event_type="chat.done",
        payload={"type": "chat.done"},
        target_message_id="message-1",
    )

    first_should_publish, first_id = store.save_delivery(delivery)
    retry_should_publish, retry_id = store.save_delivery(delivery)
    marked = store.mark_delivery_published("delivery-1")
    published_should_publish, published_id = store.save_delivery(delivery)

    assert (first_should_publish, first_id) == (True, "delivery-1")
    assert (retry_should_publish, retry_id) == (True, "delivery-1")
    assert marked is True
    assert (published_should_publish, published_id) == (False, "delivery-1")
    assert deliveries.documents[0]["status"] == "published"
    assert deliveries.documents[0]["attempt_count"] == 1
    assert deliveries.documents[0]["published_at"] is not None


def test_in_memory_conversation_store_republishes_pending_delivery_until_published() -> None:
    """Verify in-memory delivery state matches Mongo pending and published behavior."""

    store = InMemoryConversationStore()
    delivery = ChannelDelivery(
        delivery_id="delivery-1",
        channel="tui",
        tenant_id="user-1",
        conversation_key="tui:user-1:session-1",
        event_type="chat.done",
        payload={"type": "chat.done"},
        target_message_id="message-1",
    )

    first_should_publish, first_id = store.save_delivery(delivery)
    retry_should_publish, retry_id = store.save_delivery(delivery)
    marked = store.mark_delivery_published("delivery-1")
    published_should_publish, published_id = store.save_delivery(delivery)

    assert (first_should_publish, first_id) == (True, "delivery-1")
    assert (retry_should_publish, retry_id) == (True, "delivery-1")
    assert marked is True
    assert (published_should_publish, published_id) == (False, "delivery-1")
    assert store.deliveries["delivery-1"].status == "published"
    assert store.deliveries["delivery-1"].attempt_count == 1
    assert store.deliveries["delivery-1"].published_at is not None
