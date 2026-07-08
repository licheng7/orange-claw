"""Mongo-backed persistence for channel-adapter conversation orchestration."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from orange_gateway.attachments import attachment_persistence_summary
from orange_gateway.conversation.constants import (
    CONVERSATION_STATUS_RUNNING,
    DELIVERY_STATUS_PENDING,
    DELIVERY_STATUS_PUBLISHED,
    DELIVERY_STATUS_SENT,
    MESSAGE_STATE_CANCELED,
    MESSAGE_STATE_COMPLETED,
    MESSAGE_STATE_FAILED,
)
from orange_gateway.conversation.models import (
    ChannelDelivery,
    ConversationKey,
    ConversationMessage,
    ConversationSnapshot,
    InterruptSession,
    utc_now,
)


class MongoConversationStore:
    """Persist channel messages, conversation snapshots, interrupts, and deliveries in MongoDB."""

    def __init__(
        self,
        channel_messages_collection: Any,
        conversation_state_collection: Any,
        channel_deliveries_collection: Any,
        interrupt_sessions_collection: Any,
    ) -> None:
        """Store Mongo collections and create required indexes for orchestration recovery."""

        self._messages = channel_messages_collection
        self._state = conversation_state_collection
        self._deliveries = channel_deliveries_collection
        self._interrupts = interrupt_sessions_collection
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: Any) -> MongoConversationStore:
        """Build the orchestration store from the shared gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for Mongo conversation orchestration.") from exc

        kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "authSource": config.auth_source,
            **config.client_timeout_kwargs(),
        }
        if getattr(config, "username", None) is not None:
            kwargs["username"] = config.username
        password = getattr(config, "password", None)
        if password is not None:
            kwargs["password"] = password.get_secret_value()

        client = MongoClient(**kwargs)
        database = client[config.database]
        return cls(
            database[getattr(config, "channel_messages_collection", "channel_messages")],
            database[getattr(config, "conversation_state_collection", "conversation_state")],
            database[getattr(config, "channel_deliveries_collection", "channel_deliveries")],
            database[getattr(config, "interrupt_sessions_collection", "interrupt_sessions")],
        )

    def _ensure_indexes(self) -> None:
        """Create the unique and recovery indexes required by orchestration workers."""

        self._messages.create_index(
            [("channel", 1), ("tenant_id", 1), ("upstream_message_id", 1)],
            unique=True,
            name="channel_tenant_upstream_unique",
        )
        self._messages.create_index(
            [("conversation_key", 1), ("received_at", 1)],
            name="conversation_received_at",
        )
        self._messages.create_index(
            [("state", 1), ("message_id", 1)],
            name="message_state_lookup",
        )
        self._state.create_index(
            [("conversation_key", 1)],
            unique=True,
            name="conversation_key_unique",
        )
        self._state.create_index(
            [("status", 1), ("locked_until", 1)],
            name="conversation_running_lease_lookup",
        )
        self._deliveries.create_index(
            [("delivery_id", 1)],
            unique=True,
            name="delivery_id_unique",
        )
        self._deliveries.create_index(
            [("conversation_key", 1), ("created_at", 1)],
            name="delivery_conversation_created_at",
        )
        self._interrupts.create_index(
            [("interrupt_id", 1)],
            unique=True,
            name="interrupt_id_unique",
        )
        self._interrupts.create_index(
            [("conversation_key", 1), ("status", 1), ("updated_at", 1)],
            name="interrupt_conversation_status_updated_at",
        )

    def register_ingress_message(self, message: ConversationMessage) -> tuple[bool, str]:
        """Insert one inbound message unless the upstream idempotency key already exists."""

        existing = self._messages.find_one(
            {
                "channel": message.channel,
                "tenant_id": message.tenant_id,
                "upstream_message_id": message.upstream_message_id,
            },
            {"message_id": 1},
        )
        if existing is not None:
            return False, str(existing["message_id"])
        self._messages.insert_one(self._serialize_message(message))
        return True, message.message_id

    def get_message(self, message_id: str) -> ConversationMessage | None:
        """Load one inbound message by internal message ID."""

        document = self._messages.find_one({"message_id": message_id})
        if document is None:
            return None
        return self._deserialize_message(document)

    def update_message_state(self, message_id: str, state: str, **fields: object) -> None:
        """Persist the current orchestrator state and related metadata for one message."""

        update_fields = dict(fields)
        update_fields["state"] = state
        update_fields["updated_at"] = fields.get("updated_at") or utc_now()
        self._messages.update_one({"message_id": message_id}, {"$set": update_fields}, upsert=False)

    def get_message_state(self, message_id: str) -> dict[str, object]:
        """Load one message's orchestration state metadata for terminal reconciliation."""

        document = self._messages.find_one({"message_id": message_id})
        if document is None:
            return {}
        return dict(document)

    def is_message_terminal(self, message_id: str) -> bool:
        """Return whether one message already reached a terminal execution state."""

        document = self._messages.find_one({"message_id": message_id}, {"state": 1})
        if document is None:
            return False
        return document.get("state") in {
            MESSAGE_STATE_COMPLETED,
            MESSAGE_STATE_FAILED,
            MESSAGE_STATE_CANCELED,
        }

    def get_snapshot(self, conversation_key: ConversationKey) -> ConversationSnapshot:
        """Load the conversation gate snapshot or construct a default idle snapshot."""

        document = self._state.find_one({"conversation_key": conversation_key.value})
        if document is None:
            return ConversationSnapshot(conversation_key=conversation_key)
        return self._deserialize_snapshot(document)

    def save_snapshot(self, snapshot: ConversationSnapshot) -> None:
        """Upsert the current conversation gate snapshot for recovery after restarts."""

        self._state.update_one(
            {"conversation_key": snapshot.conversation_key.value},
            {"$set": self._serialize_snapshot(snapshot)},
            upsert=True,
        )

    def enqueue_message(self, conversation_key: ConversationKey, message_id: str) -> None:
        """Append one non-active, non-duplicate message ID to the stored FIFO queue."""

        snapshot = self.get_snapshot(conversation_key)
        if message_id == snapshot.active_message_id or message_id in snapshot.pending_message_ids:
            self.save_snapshot(snapshot)
            return
        snapshot.pending_message_ids.append(message_id)
        self._state.update_one(
            {"conversation_key": conversation_key.value},
            {
                "$set": {
                    "conversation_key": conversation_key.value,
                    "status": snapshot.status,
                    "active_message_id": snapshot.active_message_id,
                    "active_interrupt_id": snapshot.active_interrupt_id,
                    "waiting_until": snapshot.waiting_until,
                    "active_resume_token": snapshot.active_resume_token,
                    "active_lease_id": snapshot.active_lease_id,
                    "active_execution_id": snapshot.active_execution_id,
                    "active_started_at": snapshot.active_started_at,
                    "lease_expires_at": snapshot.lease_expires_at,
                    "version": snapshot.version,
                    "locked_by": snapshot.locked_by,
                    "locked_until": snapshot.locked_until,
                    "last_event_type": snapshot.last_event_type,
                    "last_offset": snapshot.last_offset,
                    "updated_at": snapshot.updated_at,
                    "pending_message_ids": snapshot.pending_message_ids,
                }
            },
            upsert=True,
        )

    def pop_next_message(self, conversation_key: ConversationKey) -> ConversationMessage | None:
        """Remove and return the next non-terminal stored pending message."""

        snapshot = self.get_snapshot(conversation_key)
        while snapshot.pending_message_ids:
            next_message_id = snapshot.pending_message_ids.pop(0)
            self._state.update_one(
                {"conversation_key": conversation_key.value},
                {"$set": {"pending_message_ids": snapshot.pending_message_ids}},
                upsert=True,
            )
            next_message = self.get_message(next_message_id)
            if next_message is None or self.is_message_terminal(next_message_id):
                continue
            return next_message
        self._state.update_one(
            {"conversation_key": conversation_key.value},
            {"$set": {"pending_message_ids": []}},
            upsert=True,
        )
        return None

    def remove_pending_message(self, conversation_key: ConversationKey, message_id: str) -> None:
        """Remove all stale copies of one message ID from the stored FIFO queue."""

        self._state.update_one(
            {"conversation_key": conversation_key.value},
            {"$pull": {"pending_message_ids": message_id}},
            upsert=False,
        )

    def pending_count(self, conversation_key: ConversationKey) -> int:
        """Return the number of queued messages stored for one conversation."""

        snapshot = self.get_snapshot(conversation_key)
        return len(snapshot.pending_message_ids)

    def save_interrupt(self, interrupt: InterruptSession) -> None:
        """Upsert one interrupt lifecycle record for waiting-for-user recovery."""

        self._interrupts.update_one(
            {"interrupt_id": interrupt.interrupt_id},
            {"$set": self._serialize_interrupt(interrupt)},
            upsert=True,
        )

    def get_interrupt(
        self,
        conversation_key: ConversationKey,
        interrupt_id: str,
    ) -> InterruptSession | None:
        """Return one interrupt record when it belongs to the requested conversation."""

        document = self._interrupts.find_one(
            {"conversation_key": conversation_key.value, "interrupt_id": interrupt_id}
        )
        if document is None:
            return None
        return self._deserialize_interrupt(document)

    def clear_interrupt(self, interrupt_id: str) -> None:
        """Delete one interrupt record after the waiting gate has been released."""

        delete_one = getattr(self._interrupts, "delete_one", None)
        if delete_one is None:
            self._interrupts.update_one(
                {"interrupt_id": interrupt_id},
                {"$set": {"cleared": True}},
                upsert=False,
            )
            return
        delete_one({"interrupt_id": interrupt_id})

    def save_delivery(self, delivery: ChannelDelivery) -> tuple[bool, str]:
        """Upsert one outbound delivery and return whether it should be published."""

        existing = self._deliveries.find_one(
            {"delivery_id": delivery.delivery_id},
            {"delivery_id": 1, "status": 1},
        )
        if existing is not None:
            status = str(existing.get("status") or DELIVERY_STATUS_PENDING)
            return status not in {DELIVERY_STATUS_PUBLISHED, DELIVERY_STATUS_SENT}, str(
                existing["delivery_id"]
            )
        self._deliveries.insert_one(self._serialize_delivery(delivery))
        return True, delivery.delivery_id

    def mark_delivery_published(self, delivery_id: str) -> bool:
        """Mark one delivery published after Kafka accepts the egress event."""

        now = utc_now()
        result = self._deliveries.update_one(
            {"delivery_id": delivery_id},
            {
                "$set": {
                    "status": DELIVERY_STATUS_PUBLISHED,
                    "published_at": now,
                    "updated_at": now,
                },
                "$inc": {"attempt_count": 1},
            },
            upsert=False,
        )
        return bool(result.modified_count)

    def claim_active_lease(
        self,
        conversation_key: ConversationKey,
        message_id: str,
        *,
        worker_id: str,
        lease_id: str,
        lease_seconds: int,
    ) -> bool:
        """Claim or take over an expired running lease for one active message."""

        now = utc_now()
        result = self._state.update_one(
            {
                "conversation_key": conversation_key.value,
                "status": CONVERSATION_STATUS_RUNNING,
                "active_message_id": message_id,
                "$or": [
                    {"active_lease_id": None},
                    {"active_lease_id": {"$exists": False}},
                    {"locked_until": None},
                    {"locked_until": {"$lte": now}},
                    {"locked_by": worker_id},
                ],
            },
            {
                "$set": {
                    "active_lease_id": lease_id,
                    "active_execution_id": message_id,
                    "active_started_at": now,
                    "lease_expires_at": now + timedelta(seconds=lease_seconds),
                    "locked_by": worker_id,
                    "locked_until": now + timedelta(seconds=lease_seconds),
                    "updated_at": now,
                },
                "$inc": {"version": 1},
            },
            upsert=False,
        )
        return bool(result.modified_count)

    def renew_active_lease(
        self,
        conversation_key: ConversationKey,
        message_id: str,
        *,
        worker_id: str,
        lease_id: str,
        lease_seconds: int,
    ) -> bool:
        """Extend the lease for the worker currently executing the active message."""

        now = utc_now()
        result = self._state.update_one(
            {
                "conversation_key": conversation_key.value,
                "status": CONVERSATION_STATUS_RUNNING,
                "active_message_id": message_id,
                "active_lease_id": lease_id,
                "locked_by": worker_id,
            },
            {
                "$set": {
                    "lease_expires_at": now + timedelta(seconds=lease_seconds),
                    "locked_until": now + timedelta(seconds=lease_seconds),
                    "updated_at": now,
                },
                "$inc": {"version": 1},
            },
            upsert=False,
        )
        return bool(result.modified_count)

    def stale_running_snapshots(self, *, limit: int) -> list[ConversationSnapshot]:
        """Return running snapshots whose active execution lease has expired."""

        now = utc_now()
        cursor = (
            self._state.find(
                {
                    "status": CONVERSATION_STATUS_RUNNING,
                    "active_message_id": {"$ne": None},
                    "$or": [
                        {"locked_until": None},
                        {"locked_until": {"$exists": False}},
                        {"locked_until": {"$lte": now}},
                    ],
                }
            )
            .sort([("locked_until", 1), ("updated_at", 1)])
            .limit(limit)
        )
        return [self._deserialize_snapshot(document) for document in cursor]

    def _serialize_message(self, message: ConversationMessage) -> dict[str, Any]:
        """Convert a conversation message into the Mongo audit document schema.

        Both top-level metadata.attachments and Agent recovery attachments are stored as
        lightweight summaries so Mongo never persists attachment content_base64.
        """

        metadata = self._metadata_for_storage(message.metadata)
        return {
            "message_id": message.message_id,
            "channel": message.channel,
            "tenant_id": message.tenant_id,
            "conversation_id": message.conversation_id,
            "conversation_key": message.conversation_key.value,
            "upstream_message_id": message.upstream_message_id,
            "user_id": message.user_id,
            "body": message.body,
            "message_kind": message.message_kind,
            "reply_to_interrupt_id": message.reply_to_interrupt_id,
            "metadata": metadata,
            "received_at": message.received_at,
            "state": "received",
        }

    def _metadata_for_storage(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Return Mongo-safe message metadata while preserving Agent recovery payloads."""

        stored_metadata = dict(metadata)
        attachments = stored_metadata.get("attachments")
        if isinstance(attachments, list):
            stored_metadata["attachments"] = attachment_persistence_summary(
                [attachment for attachment in attachments if isinstance(attachment, dict)]
            )
        agent_payload = stored_metadata.get("agent_payload")
        if isinstance(agent_payload, dict):
            stored_agent_payload = dict(agent_payload)
            agent_attachments = stored_agent_payload.get("attachments")
            if isinstance(agent_attachments, list):
                stored_agent_payload["attachments"] = attachment_persistence_summary(
                    [
                        attachment
                        for attachment in agent_attachments
                        if isinstance(attachment, dict)
                    ]
                )
            stored_metadata["agent_payload"] = stored_agent_payload
        return stored_metadata

    def _deserialize_message(self, document: dict[str, Any]) -> ConversationMessage:
        """Convert a Mongo audit document back into a conversation message model."""

        return ConversationMessage(
            channel=str(document["channel"]),
            tenant_id=str(document["tenant_id"]),
            conversation_id=str(document["conversation_id"]),
            upstream_message_id=str(document["upstream_message_id"]),
            body=str(document["body"]),
            user_id=str(document.get("user_id", "unknown")),
            message_kind=str(document.get("message_kind", "user_message")),
            reply_to_interrupt_id=document.get("reply_to_interrupt_id"),
            metadata=dict(document.get("metadata") or {}),
            received_at=document.get("received_at"),
            message_id=str(document["message_id"]),
        )

    def _serialize_snapshot(self, snapshot: ConversationSnapshot) -> dict[str, Any]:
        """Convert a conversation snapshot into the Mongo recovery document schema."""

        return {
            "conversation_key": snapshot.conversation_key.value,
            "channel": snapshot.conversation_key.channel,
            "tenant_id": snapshot.conversation_key.tenant_id,
            "conversation_id": snapshot.conversation_key.conversation_id,
            "status": snapshot.status,
            "active_message_id": snapshot.active_message_id,
            "active_interrupt_id": snapshot.active_interrupt_id,
            "waiting_until": snapshot.waiting_until,
            "active_resume_token": snapshot.active_resume_token,
            "active_lease_id": snapshot.active_lease_id,
            "active_execution_id": snapshot.active_execution_id,
            "active_started_at": snapshot.active_started_at,
            "lease_expires_at": snapshot.lease_expires_at,
            "version": snapshot.version,
            "locked_by": snapshot.locked_by,
            "locked_until": snapshot.locked_until,
            "last_event_type": snapshot.last_event_type,
            "updated_at": snapshot.updated_at,
            "last_offset": snapshot.last_offset,
            "pending_message_ids": snapshot.pending_message_ids,
        }

    def _deserialize_snapshot(self, document: dict[str, Any]) -> ConversationSnapshot:
        """Convert a Mongo recovery document back into a conversation snapshot."""

        snapshot = ConversationSnapshot(
            conversation_key=ConversationKey(
                channel=str(document["channel"]),
                tenant_id=str(document["tenant_id"]),
                conversation_id=str(document["conversation_id"]),
            ),
            status=str(document.get("status", "idle")),
            active_message_id=document.get("active_message_id"),
            active_interrupt_id=document.get("active_interrupt_id"),
            waiting_until=document.get("waiting_until"),
            active_resume_token=document.get("active_resume_token"),
            active_lease_id=document.get("active_lease_id"),
            active_execution_id=document.get("active_execution_id"),
            active_started_at=document.get("active_started_at"),
            lease_expires_at=document.get("lease_expires_at"),
            version=int(document.get("version") or 0),
            locked_by=document.get("locked_by"),
            locked_until=document.get("locked_until"),
            last_event_type=document.get("last_event_type"),
            updated_at=document.get("updated_at"),
            last_offset=document.get("last_offset"),
            pending_message_ids=list(document.get("pending_message_ids") or []),
        )
        return snapshot

    def _serialize_interrupt(self, interrupt: InterruptSession) -> dict[str, Any]:
        """Convert one interrupt session into the Mongo lifecycle document schema."""

        return {
            "conversation_key": interrupt.conversation_key.value,
            "channel": interrupt.conversation_key.channel,
            "tenant_id": interrupt.conversation_key.tenant_id,
            "conversation_id": interrupt.conversation_key.conversation_id,
            "interrupt_id": interrupt.interrupt_id,
            "origin_message_id": interrupt.origin_message_id,
            "interrupt_kind": interrupt.interrupt_kind,
            "interrupt_message": interrupt.interrupt_message,
            "interrupt_options": interrupt.interrupt_options,
            "resume_token": interrupt.resume_token,
            "deadline_at": interrupt.deadline_at,
            "status": interrupt.status,
            "reply_message_id": interrupt.reply_message_id,
            "created_at": interrupt.created_at,
            "updated_at": interrupt.updated_at,
        }

    def _deserialize_interrupt(self, document: dict[str, Any]) -> InterruptSession:
        """Convert a Mongo interrupt lifecycle document into an interrupt model."""

        return InterruptSession(
            conversation_key=ConversationKey(
                channel=str(document["channel"]),
                tenant_id=str(document["tenant_id"]),
                conversation_id=str(document["conversation_id"]),
            ),
            interrupt_id=str(document["interrupt_id"]),
            origin_message_id=str(document["origin_message_id"]),
            interrupt_kind=str(document["interrupt_kind"]),
            interrupt_message=str(document.get("interrupt_message", "")),
            interrupt_options=list(document.get("interrupt_options") or []),
            resume_token=document.get("resume_token"),
            deadline_at=document.get("deadline_at"),
            status=str(document.get("status", "active")),
            reply_message_id=document.get("reply_message_id"),
            created_at=document.get("created_at"),
            updated_at=document.get("updated_at"),
        )

    def _serialize_delivery(self, delivery: ChannelDelivery) -> dict[str, Any]:
        """Convert an outbound delivery record into the Mongo document schema."""

        return {
            "delivery_id": delivery.delivery_id,
            "channel": delivery.channel,
            "tenant_id": delivery.tenant_id,
            "conversation_key": delivery.conversation_key,
            "event_type": delivery.event_type,
            "payload": delivery.payload,
            "target_message_id": delivery.target_message_id,
            "status": delivery.status,
            "attempt_count": delivery.attempt_count,
            "created_at": delivery.created_at,
            "updated_at": delivery.updated_at,
            "published_at": delivery.published_at,
        }
