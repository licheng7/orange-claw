"""In-memory conversation orchestration store used by tests and local wiring."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import timedelta

from orange_gateway.conversation.constants import (
    CONVERSATION_STATUS_RUNNING,
    DELIVERY_STATUS_PUBLISHED,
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


class InMemoryConversationStore:
    """Store conversation orchestration state in local Python data structures."""

    def __init__(self) -> None:
        """Initialize empty audit, snapshot, queue, and delivery state."""

        self.messages: dict[str, ConversationMessage] = {}
        self.message_states: dict[str, dict[str, object]] = {}
        self.snapshots: dict[str, ConversationSnapshot] = {}
        self.pending_message_ids: dict[str, list[str]] = defaultdict(list)
        self.interrupts: dict[str, InterruptSession] = {}
        self.deliveries: dict[str, ChannelDelivery] = {}
        self._message_ids_by_dedupe_key: dict[str, str] = {}

    def register_ingress_message(self, message: ConversationMessage) -> tuple[bool, str]:
        """Insert one inbound message unless its upstream idempotency key already exists."""

        existing_message_id = self._message_ids_by_dedupe_key.get(message.idempotency_key)
        if existing_message_id is not None:
            return False, existing_message_id
        self._message_ids_by_dedupe_key[message.idempotency_key] = message.message_id
        self.messages[message.message_id] = message
        self.message_states[message.message_id] = {"state": "received"}
        return True, message.message_id

    def get_message(self, message_id: str) -> ConversationMessage | None:
        """Return one stored inbound message by internal message ID."""

        return self.messages.get(message_id)

    def update_message_state(self, message_id: str, state: str, **fields: object) -> None:
        """Persist the current orchestration state and metadata for one message."""

        current = dict(self.message_states.get(message_id, {}))
        current["state"] = state
        current.update(deepcopy(fields))
        self.message_states[message_id] = current

    def get_message_state(self, message_id: str) -> dict[str, object]:
        """Return a defensive copy of one message's orchestration state metadata."""

        return dict(self.message_states.get(message_id, {}))

    def is_message_terminal(self, message_id: str) -> bool:
        """Return whether one message already reached a terminal execution state."""

        state = self.message_states.get(message_id, {}).get("state")
        return state in {MESSAGE_STATE_COMPLETED, MESSAGE_STATE_FAILED, MESSAGE_STATE_CANCELED}

    def get_snapshot(self, conversation_key: ConversationKey) -> ConversationSnapshot:
        """Return the stored conversation gate or a new idle snapshot."""

        snapshot = self.snapshots.get(conversation_key.value)
        if snapshot is None:
            snapshot = ConversationSnapshot(conversation_key=conversation_key)
            self.snapshots[conversation_key.value] = snapshot
        return snapshot

    def save_snapshot(self, snapshot: ConversationSnapshot) -> None:
        """Persist the latest conversation snapshot for later resume and recovery."""

        self.snapshots[snapshot.conversation_key.value] = snapshot

    def enqueue_message(self, conversation_key: ConversationKey, message_id: str) -> None:
        """Append one non-active, non-duplicate message to the per-conversation FIFO queue."""

        snapshot = self.get_snapshot(conversation_key)
        queue = self.pending_message_ids[conversation_key.value]
        if message_id == snapshot.active_message_id or message_id in queue:
            snapshot.pending_message_ids = list(queue)
            self.save_snapshot(snapshot)
            return
        queue.append(message_id)
        snapshot.pending_message_ids = list(self.pending_message_ids[conversation_key.value])
        self.save_snapshot(snapshot)

    def pop_next_message(self, conversation_key: ConversationKey) -> ConversationMessage | None:
        """Pop and return the next non-terminal pending FIFO message for the conversation."""

        queue = self.pending_message_ids[conversation_key.value]
        while queue:
            next_message_id = queue.pop(0)
            next_message = self.messages.get(next_message_id)
            snapshot = self.get_snapshot(conversation_key)
            snapshot.pending_message_ids = list(queue)
            self.save_snapshot(snapshot)
            if next_message is None or self.is_message_terminal(next_message_id):
                continue
            return next_message
        snapshot = self.get_snapshot(conversation_key)
        snapshot.pending_message_ids = []
        self.save_snapshot(snapshot)
        return None

    def remove_pending_message(self, conversation_key: ConversationKey, message_id: str) -> None:
        """Remove all stale copies of one message from the per-conversation FIFO queue."""

        queue = self.pending_message_ids[conversation_key.value]
        self.pending_message_ids[conversation_key.value] = [
            pending_id for pending_id in queue if pending_id != message_id
        ]
        snapshot = self.get_snapshot(conversation_key)
        snapshot.pending_message_ids = list(self.pending_message_ids[conversation_key.value])
        self.save_snapshot(snapshot)

    def pending_count(self, conversation_key: ConversationKey) -> int:
        """Return the number of queued messages currently waiting behind the gate."""

        return len(self.pending_message_ids[conversation_key.value])

    def save_interrupt(self, interrupt: InterruptSession) -> None:
        """Persist one interrupt lifecycle record for a waiting conversation."""

        self.interrupts[interrupt.interrupt_id] = interrupt

    def get_interrupt(
        self,
        conversation_key: ConversationKey,
        interrupt_id: str,
    ) -> InterruptSession | None:
        """Return the matching interrupt only when it belongs to the same conversation."""

        interrupt = self.interrupts.get(interrupt_id)
        if interrupt is None:
            return None
        if interrupt.conversation_key.value != conversation_key.value:
            return None
        return interrupt

    def clear_interrupt(self, interrupt_id: str) -> None:
        """Delete one interrupt record after it has been resolved or expired."""

        self.interrupts.pop(interrupt_id, None)

    def save_delivery(self, delivery: ChannelDelivery) -> tuple[bool, str]:
        """Upsert one outbound delivery and return whether it should be published."""

        existing = self.deliveries.get(delivery.delivery_id)
        if existing is not None:
            return existing.can_publish(), existing.delivery_id
        self.deliveries[delivery.delivery_id] = delivery
        return True, delivery.delivery_id

    def mark_delivery_published(self, delivery_id: str) -> bool:
        """Mark one delivery as published after its Kafka egress send succeeds."""

        existing = self.deliveries.get(delivery_id)
        if existing is None:
            return False
        now = utc_now()
        self.deliveries[delivery_id] = ChannelDelivery(
            delivery_id=existing.delivery_id,
            channel=existing.channel,
            tenant_id=existing.tenant_id,
            conversation_key=existing.conversation_key,
            event_type=existing.event_type,
            payload=existing.payload,
            target_message_id=existing.target_message_id,
            status=DELIVERY_STATUS_PUBLISHED,
            attempt_count=existing.attempt_count + 1,
            created_at=existing.created_at,
            updated_at=now,
            published_at=now,
        )
        return True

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

        snapshot = self.get_snapshot(conversation_key)
        if (
            snapshot.status != CONVERSATION_STATUS_RUNNING
            or snapshot.active_message_id != message_id
        ):
            return False
        now = utc_now()
        if (
            snapshot.active_lease_id is not None
            and snapshot.locked_until is not None
            and snapshot.locked_until > now
            and snapshot.locked_by != worker_id
        ):
            return False
        snapshot.active_lease_id = lease_id
        snapshot.active_execution_id = message_id
        snapshot.active_started_at = now
        snapshot.lease_expires_at = now + timedelta(seconds=lease_seconds)
        snapshot.locked_by = worker_id
        snapshot.locked_until = snapshot.lease_expires_at
        snapshot.updated_at = now
        snapshot.version += 1
        self.save_snapshot(snapshot)
        return True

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

        snapshot = self.get_snapshot(conversation_key)
        if (
            snapshot.status != CONVERSATION_STATUS_RUNNING
            or snapshot.active_message_id != message_id
            or snapshot.active_lease_id != lease_id
            or snapshot.locked_by != worker_id
        ):
            return False
        now = utc_now()
        snapshot.lease_expires_at = now + timedelta(seconds=lease_seconds)
        snapshot.locked_until = snapshot.lease_expires_at
        snapshot.updated_at = now
        snapshot.version += 1
        self.save_snapshot(snapshot)
        return True

    def stale_running_snapshots(self, *, limit: int) -> list[ConversationSnapshot]:
        """Return running snapshots whose active execution lease has expired."""

        now = utc_now()
        stale = [
            snapshot
            for snapshot in self.snapshots.values()
            if snapshot.status == CONVERSATION_STATUS_RUNNING
            and snapshot.active_message_id is not None
            and (snapshot.locked_until is None or snapshot.locked_until <= now)
        ]
        stale.sort(key=lambda snapshot: snapshot.locked_until or snapshot.updated_at)
        return stale[:limit]
