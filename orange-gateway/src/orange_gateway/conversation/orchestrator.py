"""Conversation orchestration service for serialized channel-adapter execution."""

from __future__ import annotations

from collections.abc import Callable

from orange_gateway.conversation.constants import (
    ACTION_CANCELED,
    ACTION_DISPATCH,
    ACTION_DUPLICATE,
    ACTION_NONE,
    ACTION_QUEUED,
    ACTION_REJECTED,
    CONVERSATION_STATUS_IDLE,
    CONVERSATION_STATUS_RUNNING,
    CONVERSATION_STATUS_WAITING_FOR_USER,
    EVENT_AGENT_ASK,
    EVENT_AGENT_CANCELED,
    EVENT_AGENT_DELTA,
    EVENT_AGENT_DONE,
    EVENT_AGENT_ERROR,
    EVENT_AGENT_STARTED,
    INTERRUPT_STATUS_EXPIRED,
    INTERRUPT_STATUS_RESUMED,
    MESSAGE_KIND_CANCEL_REQUESTED,
    MESSAGE_KIND_INTERRUPT_REPLY,
    MESSAGE_STATE_CANCELED,
    MESSAGE_STATE_COMPLETED,
    MESSAGE_STATE_DISPATCHED,
    MESSAGE_STATE_FAILED,
    MESSAGE_STATE_QUEUED,
    MESSAGE_STATE_RECEIVED,
    MESSAGE_STATE_REJECTED,
    MESSAGE_STATE_WAITING_FOR_USER,
)
from orange_gateway.conversation.models import (
    ConversationEvent,
    ConversationMessage,
    ConversationSnapshot,
    DispatchCommand,
    InterruptSession,
    OrchestrationResult,
    utc_now,
)


class ConversationOrchestrator:
    """Coordinate one active execution slot and one optional waiting interrupt per conversation."""

    def __init__(
        self,
        store: object,
        *,
        clock: Callable[[], object] = utc_now,
    ) -> None:
        """Store the persistence backend and clock used for interrupt expiry decisions."""

        self._store = store
        self._clock = clock

    def accept_message(self, message: ConversationMessage) -> OrchestrationResult:
        """Accept one inbound message and decide whether to dispatch, queue, or reject it."""

        inserted, known_message_id = self._store.register_ingress_message(message)
        if not inserted:
            return OrchestrationResult(
                action=ACTION_DUPLICATE,
                conversation_key=message.conversation_key,
                message_id=known_message_id,
                duplicate_message_id=known_message_id,
                reason="duplicate_upstream_message",
            )
        self._store.update_message_state(message.message_id, MESSAGE_STATE_RECEIVED)
        snapshot = self._store.get_snapshot(message.conversation_key)
        if message.message_kind == MESSAGE_KIND_CANCEL_REQUESTED:
            return self._cancel_active(snapshot, message)
        if snapshot.status == CONVERSATION_STATUS_IDLE:
            return self._dispatch_message(snapshot, message)
        if snapshot.status == CONVERSATION_STATUS_RUNNING:
            return self._queue_message(snapshot, message)
        if snapshot.status == CONVERSATION_STATUS_WAITING_FOR_USER:
            return self._accept_waiting_message(snapshot, message)
        return OrchestrationResult(
            action=ACTION_REJECTED,
            conversation_key=message.conversation_key,
            message_id=message.message_id,
            reason=f"unsupported_status:{snapshot.status}",
        )

    def apply_event(self, event: ConversationEvent) -> OrchestrationResult:
        """Apply one executor event and optionally dispatch the next queued command."""

        snapshot = self._store.get_snapshot(event.conversation_key)
        if not self._event_matches_active_lease(snapshot, event):
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=event.conversation_key,
                message_id=event.message_id,
                reason="stale_lease",
            )
        snapshot.last_event_type = event.event_type
        snapshot.updated_at = self._clock()
        if event.event_type in {EVENT_AGENT_STARTED, EVENT_AGENT_DELTA}:
            self._store.save_snapshot(snapshot)
            return OrchestrationResult(
                action=ACTION_NONE,
                conversation_key=event.conversation_key,
                message_id=event.message_id,
            )
        if event.event_type == EVENT_AGENT_ASK:
            return self._mark_waiting(snapshot, event)
        if event.event_type == EVENT_AGENT_DONE:
            self._store.update_message_state(event.message_id, MESSAGE_STATE_COMPLETED)
            self._complete_origin_if_reply(event.message_id, MESSAGE_STATE_COMPLETED)
            return self._complete_active_message(snapshot, event.message_id)
        if event.event_type == EVENT_AGENT_ERROR:
            self._store.update_message_state(event.message_id, MESSAGE_STATE_FAILED)
            self._complete_origin_if_reply(event.message_id, MESSAGE_STATE_FAILED)
            return self._complete_active_message(snapshot, event.message_id)
        if event.event_type == EVENT_AGENT_CANCELED:
            self._store.update_message_state(event.message_id, MESSAGE_STATE_CANCELED)
            self._complete_origin_if_reply(event.message_id, MESSAGE_STATE_CANCELED)
            return self._complete_active_message(snapshot, event.message_id)
        return OrchestrationResult(
            action=ACTION_REJECTED,
            conversation_key=event.conversation_key,
            message_id=event.message_id,
            reason=f"unsupported_event:{event.event_type}",
        )

    def reconcile_terminal_active(
        self,
        snapshot: ConversationSnapshot,
        message_id: str,
    ) -> OrchestrationResult:
        """Clear a stale active slot whose message is already terminal.

        Recovery uses this when persisted state still says ``running`` even though
        the active message has already completed, failed, or been canceled. The
        method does not change the terminal message state; it only releases the
        active slot, removes stale pending copies, and dispatches the next queued
        message so later user input is not stranded.
        """

        if snapshot.active_message_id != message_id:
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=snapshot.conversation_key,
                message_id=message_id,
                reason="active_message_mismatch",
            )
        return self._complete_active_message(snapshot, message_id)

    def _event_matches_active_lease(
        self,
        snapshot: ConversationSnapshot,
        event: ConversationEvent,
    ) -> bool:
        """Return whether an Agent event still owns the active execution lease."""

        if snapshot.status == CONVERSATION_STATUS_WAITING_FOR_USER:
            return False
        if event.event_type in {EVENT_AGENT_STARTED, EVENT_AGENT_DELTA} and event.lease_id is None:
            return True
        if snapshot.active_message_id != event.message_id:
            return False
        if event.lease_id is None:
            return True
        return snapshot.active_lease_id == event.lease_id

    def _cancel_active(
        self,
        snapshot: ConversationSnapshot,
        message: ConversationMessage,
    ) -> OrchestrationResult:
        """Cancel only the current active slot while preserving the queued FIFO backlog."""

        active_message_id = snapshot.active_message_id
        if active_message_id is None or snapshot.status == CONVERSATION_STATUS_IDLE:
            self._store.update_message_state(
                message.message_id,
                MESSAGE_STATE_REJECTED,
                reason="no_active_execution",
            )
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=message.conversation_key,
                message_id=message.message_id,
                reason="no_active_execution",
            )
        if snapshot.active_interrupt_id is not None:
            self._store.clear_interrupt(snapshot.active_interrupt_id)
        self._store.update_message_state(message.message_id, MESSAGE_STATE_COMPLETED)
        self._store.update_message_state(active_message_id, MESSAGE_STATE_CANCELED)
        self._complete_origin_if_reply(active_message_id, MESSAGE_STATE_CANCELED)
        dispatch_result = self._complete_active_message(snapshot, active_message_id)
        return OrchestrationResult(
            action=ACTION_CANCELED,
            conversation_key=message.conversation_key,
            message_id=active_message_id,
            dispatch_command=dispatch_result.dispatch_command,
            reason="cancel_active",
        )

    def expire_waiting_interrupt(self, conversation_key) -> OrchestrationResult:  # noqa: ANN001
        """Release an expired waiting interrupt and continue with the next queued message."""

        snapshot = self._store.get_snapshot(conversation_key)
        if snapshot.status != CONVERSATION_STATUS_WAITING_FOR_USER:
            return OrchestrationResult(action=ACTION_NONE, conversation_key=conversation_key)
        interrupt_id = snapshot.active_interrupt_id
        if not interrupt_id:
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=conversation_key,
                reason="missing_active_interrupt",
            )
        interrupt = self._store.get_interrupt(conversation_key, interrupt_id)
        if interrupt is None:
            snapshot.status = CONVERSATION_STATUS_IDLE
            snapshot.active_interrupt_id = None
            snapshot.active_message_id = None
            snapshot.waiting_until = None
            snapshot.active_resume_token = None
            snapshot.updated_at = self._clock()
            self._store.save_snapshot(snapshot)
            return self._dispatch_next(snapshot)
        if interrupt.deadline_at is not None and interrupt.deadline_at > self._clock():
            return OrchestrationResult(action=ACTION_NONE, conversation_key=conversation_key)
        interrupt.status = INTERRUPT_STATUS_EXPIRED
        interrupt.updated_at = self._clock()
        self._store.save_interrupt(interrupt)
        self._store.clear_interrupt(interrupt_id)
        snapshot.status = CONVERSATION_STATUS_IDLE
        snapshot.active_interrupt_id = None
        snapshot.active_message_id = None
        snapshot.waiting_until = None
        snapshot.active_resume_token = None
        snapshot.updated_at = self._clock()
        self._store.save_snapshot(snapshot)
        return self._dispatch_next(snapshot)

    def _accept_waiting_message(
        self,
        snapshot: ConversationSnapshot,
        message: ConversationMessage,
    ) -> OrchestrationResult:
        """Route one message while the conversation is paused on a user interrupt.

        Plain user messages are treated as implicit replies to the active interrupt so
        browser refreshes, reconnects, or clients that lost ``reply_to_interrupt_id``
        cannot strand the conversation in ``waiting_for_user`` forever.
        """

        interrupt_id = snapshot.active_interrupt_id
        if interrupt_id is None:
            self._store.update_message_state(
                message.message_id,
                MESSAGE_STATE_REJECTED,
                reason="missing_active_interrupt",
            )
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=message.conversation_key,
                message_id=message.message_id,
                reason="missing_active_interrupt",
            )
        reply_to_interrupt_id = message.reply_to_interrupt_id
        if message.message_kind != MESSAGE_KIND_INTERRUPT_REPLY:
            reply_to_interrupt_id = interrupt_id
        elif reply_to_interrupt_id != interrupt_id:
            self._store.update_message_state(
                message.message_id,
                MESSAGE_STATE_REJECTED,
                reason="interrupt_mismatch",
            )
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=message.conversation_key,
                message_id=message.message_id,
                reason="interrupt_mismatch",
            )
        interrupt = self._store.get_interrupt(message.conversation_key, reply_to_interrupt_id)
        if interrupt is None:
            self._store.update_message_state(
                message.message_id,
                MESSAGE_STATE_REJECTED,
                reason="interrupt_missing",
            )
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=message.conversation_key,
                message_id=message.message_id,
                reason="interrupt_missing",
            )
        if interrupt.deadline_at is not None and interrupt.deadline_at <= self._clock():
            self._store.update_message_state(
                message.message_id,
                MESSAGE_STATE_REJECTED,
                reason="interrupt_expired",
            )
            return OrchestrationResult(
                action=ACTION_REJECTED,
                conversation_key=message.conversation_key,
                message_id=message.message_id,
                reason="interrupt_expired",
            )
        return self._resume_interrupt(snapshot, message, interrupt)

    def _dispatch_message(
        self,
        snapshot: ConversationSnapshot,
        message: ConversationMessage,
        *,
        resume_interrupt_id: str | None = None,
        resume_token: str | None = None,
        origin_message_id: str | None = None,
    ) -> OrchestrationResult:
        """Move one message into the active execution slot and emit an execution command."""

        snapshot.status = CONVERSATION_STATUS_RUNNING
        snapshot.active_message_id = message.message_id
        snapshot.active_interrupt_id = None
        snapshot.waiting_until = None
        snapshot.active_resume_token = resume_token
        snapshot.active_lease_id = None
        snapshot.active_execution_id = None
        snapshot.active_started_at = None
        snapshot.lease_expires_at = None
        snapshot.locked_by = None
        snapshot.locked_until = None
        snapshot.updated_at = self._clock()
        snapshot.version += 1
        self._store.save_snapshot(snapshot)
        self._store.update_message_state(
            message.message_id,
            MESSAGE_STATE_DISPATCHED,
            resume_interrupt_id=resume_interrupt_id,
            resume_token=resume_token,
            origin_message_id=origin_message_id,
        )
        return OrchestrationResult(
            action=ACTION_DISPATCH,
            conversation_key=message.conversation_key,
            message_id=message.message_id,
            dispatch_command=DispatchCommand(
                conversation_key=message.conversation_key,
                message_id=message.message_id,
                message_kind=message.message_kind,
                body=message.body,
                resume_interrupt_id=resume_interrupt_id,
                resume_token=resume_token,
            ),
        )

    def _queue_message(
        self,
        snapshot: ConversationSnapshot,
        message: ConversationMessage,
    ) -> OrchestrationResult:
        """Append one message to the conversation FIFO without changing the active slot."""

        self._store.enqueue_message(snapshot.conversation_key, message.message_id)
        self._store.update_message_state(message.message_id, MESSAGE_STATE_QUEUED)
        return OrchestrationResult(
            action=ACTION_QUEUED,
            conversation_key=message.conversation_key,
            message_id=message.message_id,
        )

    def _mark_waiting(
        self,
        snapshot: ConversationSnapshot,
        event: ConversationEvent,
    ) -> OrchestrationResult:
        """Pause the active message on a human-in-the-loop interrupt."""

        interrupt_id = event.interrupt_id or ""
        interrupt_kind = event.interrupt_kind or "question"
        interrupt = InterruptSession(
            conversation_key=event.conversation_key,
            interrupt_id=interrupt_id,
            origin_message_id=event.message_id,
            interrupt_kind=interrupt_kind,
            interrupt_message=event.interrupt_message,
            interrupt_options=list(event.interrupt_options),
            resume_token=event.resume_token,
            deadline_at=event.interrupt_deadline_at,
        )
        snapshot.status = CONVERSATION_STATUS_WAITING_FOR_USER
        snapshot.active_message_id = event.message_id
        snapshot.active_interrupt_id = interrupt.interrupt_id
        snapshot.waiting_until = event.interrupt_deadline_at
        snapshot.active_resume_token = event.resume_token
        snapshot.active_lease_id = event.lease_id
        snapshot.active_execution_id = event.execution_id
        snapshot.locked_by = None
        snapshot.locked_until = None
        snapshot.updated_at = self._clock()
        snapshot.version += 1
        self._store.save_interrupt(interrupt)
        self._store.save_snapshot(snapshot)
        self._store.update_message_state(
            event.message_id,
            MESSAGE_STATE_WAITING_FOR_USER,
            interrupt_id=interrupt.interrupt_id,
            interrupt_kind=interrupt.interrupt_kind,
            waiting_until=event.interrupt_deadline_at,
        )
        pending_reply = self._pop_pending_interrupt_reply(snapshot, interrupt)
        if pending_reply is not None:
            return self._resume_interrupt(
                snapshot,
                pending_reply,
                interrupt,
            )
        return OrchestrationResult(
            action=ACTION_NONE,
            conversation_key=event.conversation_key,
            message_id=event.message_id,
        )

    def _pop_pending_interrupt_reply(
        self,
        snapshot: ConversationSnapshot,
        interrupt: InterruptSession,
    ) -> ConversationMessage | None:
        """Return the first pending user message that can resume a fresh interrupt.

        Users can submit several messages before the UI receives ``chat.ask``. Treating
        the oldest already-pending user message as the reply prevents the conversation
        from waiting forever when no additional input arrives.
        """

        for pending_id in list(snapshot.pending_message_ids):
            pending_message = self._store.get_message(pending_id)
            if pending_message is None:
                self._remove_pending_message(snapshot.conversation_key, pending_id)
                continue
            if (
                pending_message.message_kind == MESSAGE_KIND_INTERRUPT_REPLY
                and pending_message.reply_to_interrupt_id != interrupt.interrupt_id
            ):
                continue
            if pending_message.message_kind == MESSAGE_KIND_CANCEL_REQUESTED:
                continue
            self._remove_pending_message(snapshot.conversation_key, pending_message.message_id)
            snapshot.pending_message_ids = [
                message_id
                for message_id in snapshot.pending_message_ids
                if message_id != pending_message.message_id
            ]
            return pending_message
        return None

    def _resume_interrupt(
        self,
        snapshot: ConversationSnapshot,
        message: ConversationMessage,
        interrupt: InterruptSession,
    ) -> OrchestrationResult:
        """Mark one interrupt answered and dispatch its reply message to Agent."""

        interrupt.status = INTERRUPT_STATUS_RESUMED
        interrupt.reply_message_id = message.message_id
        interrupt.updated_at = self._clock()
        origin_message_id = interrupt.origin_message_id
        self._store.save_interrupt(interrupt)
        self._store.clear_interrupt(interrupt.interrupt_id)
        return self._dispatch_message(
            snapshot,
            message,
            resume_interrupt_id=interrupt.interrupt_id,
            resume_token=interrupt.resume_token,
            origin_message_id=origin_message_id,
        )

    def _complete_active_message(
        self,
        snapshot: ConversationSnapshot,
        message_id: str,
    ) -> OrchestrationResult:
        """Release the active slot after a terminal executor event and dispatch the next message."""

        self._remove_pending_message(snapshot.conversation_key, message_id)
        snapshot.pending_message_ids = [
            pending_id for pending_id in snapshot.pending_message_ids if pending_id != message_id
        ]
        if snapshot.active_message_id == message_id:
            snapshot.active_message_id = None
        snapshot.status = CONVERSATION_STATUS_IDLE
        snapshot.active_interrupt_id = None
        snapshot.waiting_until = None
        snapshot.active_resume_token = None
        snapshot.active_lease_id = None
        snapshot.active_execution_id = None
        snapshot.active_started_at = None
        snapshot.lease_expires_at = None
        snapshot.locked_by = None
        snapshot.locked_until = None
        snapshot.updated_at = self._clock()
        snapshot.version += 1
        self._store.save_snapshot(snapshot)
        return self._dispatch_next(snapshot)

    def _remove_pending_message(self, conversation_key, message_id: str) -> None:  # noqa: ANN001
        """Remove stale copies of the terminal message from the pending FIFO when supported."""

        remove_pending_message = getattr(self._store, "remove_pending_message", None)
        if remove_pending_message is None:
            return
        remove_pending_message(conversation_key, message_id)

    def _complete_origin_if_reply(self, message_id: str, state: str) -> None:
        """Mirror a resumed interrupt reply terminal state onto the original message."""

        get_message_state = getattr(self._store, "get_message_state", None)
        if get_message_state is None:
            return
        message_state = get_message_state(message_id)
        origin_message_id = message_state.get("origin_message_id")
        if isinstance(origin_message_id, str) and origin_message_id:
            self._store.update_message_state(origin_message_id, state, reply_message_id=message_id)

    def _dispatch_next(self, snapshot: ConversationSnapshot) -> OrchestrationResult:
        """Dispatch the next queued FIFO message after the gate becomes available."""

        next_message = self._store.pop_next_message(snapshot.conversation_key)
        if next_message is None:
            self._store.save_snapshot(snapshot)
            return OrchestrationResult(
                action=ACTION_NONE,
                conversation_key=snapshot.conversation_key,
            )
        refreshed_snapshot = self._store.get_snapshot(snapshot.conversation_key)
        return self._dispatch_message(refreshed_snapshot, next_message)
