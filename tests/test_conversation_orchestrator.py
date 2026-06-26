from datetime import UTC, datetime, timedelta

from orange_gateway.conversation import (
    ACTION_DISPATCH,
    ACTION_DUPLICATE,
    ACTION_NONE,
    ACTION_QUEUED,
    ACTION_REJECTED,
    CONVERSATION_STATUS_WAITING_FOR_USER,
    EVENT_AGENT_ASK,
    EVENT_AGENT_DONE,
    EVENT_AGENT_ERROR,
    MESSAGE_KIND_CANCEL_REQUESTED,
    MESSAGE_KIND_INTERRUPT_REPLY,
    ConversationEvent,
    ConversationMessage,
    ConversationOrchestrator,
    InMemoryConversationStore,
)


def _message(
    upstream_message_id: str,
    body: str,
    *,
    message_kind: str = "user_message",
    reply_to_interrupt_id: str | None = None,
) -> ConversationMessage:
    """Build a normalized conversation message for orchestrator tests."""

    return ConversationMessage(
        channel="dingtalk",
        tenant_id="tenant-1",
        conversation_id="conv-1",
        upstream_message_id=upstream_message_id,
        body=body,
        user_id="user-1",
        message_kind=message_kind,
        reply_to_interrupt_id=reply_to_interrupt_id,
    )


def test_orchestrator_serializes_same_conversation_in_fifo_order() -> None:
    """Verify B waits in FIFO while A is running, then dispatches after A completes."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    second = _message("up-2", "B")

    first_result = orchestrator.accept_message(first)
    second_result = orchestrator.accept_message(second)

    assert first_result.action == ACTION_DISPATCH
    assert second_result.action == ACTION_QUEUED
    assert store.pending_count(first.conversation_key) == 1

    done_result = orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_DONE,
        )
    )

    assert done_result.action == ACTION_DISPATCH
    assert done_result.message_id == second.message_id
    assert done_result.dispatch_command is not None
    assert done_result.dispatch_command.body == "B"


def test_waiting_interrupt_keeps_normal_messages_queued() -> None:
    """Verify waiting conversations do not lose later normal messages."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    second = _message("up-2", "B")
    orchestrator.accept_message(first)

    waiting_until = datetime(2026, 6, 21, 1, 0, tzinfo=UTC) + timedelta(minutes=5)
    waiting_result = orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_ASK,
            interrupt_id="interrupt-1",
            interrupt_kind="choice",
            interrupt_message="Pick one",
            interrupt_options=["A", "B"],
            interrupt_deadline_at=waiting_until,
            resume_token="resume-1",
        )
    )

    queued_result = orchestrator.accept_message(second)
    snapshot = store.get_snapshot(first.conversation_key)

    assert waiting_result.action == ACTION_NONE
    assert queued_result.action == ACTION_QUEUED
    assert snapshot.status == CONVERSATION_STATUS_WAITING_FOR_USER
    assert snapshot.active_interrupt_id == "interrupt-1"
    assert store.pending_count(first.conversation_key) == 1


def test_matching_interrupt_reply_preempts_queued_messages() -> None:
    """Verify the correct interrupt reply resumes before later queued FIFO messages."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    queued = _message("up-2", "B")
    orchestrator.accept_message(first)
    orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_ASK,
            interrupt_id="interrupt-1",
            interrupt_kind="choice",
            interrupt_message="Pick one",
            interrupt_options=["A", "B"],
            resume_token="resume-1",
        )
    )
    orchestrator.accept_message(queued)

    reply = _message(
        "up-3",
        "answer",
        message_kind=MESSAGE_KIND_INTERRUPT_REPLY,
        reply_to_interrupt_id="interrupt-1",
    )
    reply_result = orchestrator.accept_message(reply)

    assert reply_result.action == ACTION_DISPATCH
    assert reply_result.dispatch_command is not None
    assert reply_result.dispatch_command.resume_interrupt_id == "interrupt-1"
    assert reply_result.dispatch_command.resume_token == "resume-1"
    assert store.pending_count(first.conversation_key) == 1

    done_result = orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=reply.message_id,
            event_type=EVENT_AGENT_DONE,
        )
    )

    assert done_result.action == ACTION_DISPATCH
    assert done_result.message_id == queued.message_id


def test_wrong_interrupt_reply_is_rejected_explicitly() -> None:
    """Verify a wrong interrupt ID cannot steal the active waiting conversation."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    orchestrator.accept_message(first)
    orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_ASK,
            interrupt_id="interrupt-1",
            interrupt_kind="choice",
            interrupt_message="Pick one",
            interrupt_options=["A", "B"],
        )
    )
    reply = _message(
        "up-2",
        "wrong answer",
        message_kind=MESSAGE_KIND_INTERRUPT_REPLY,
        reply_to_interrupt_id="interrupt-x",
    )

    result = orchestrator.accept_message(reply)

    assert result.action == ACTION_REJECTED
    assert result.reason == "interrupt_mismatch"
    assert store.message_states[reply.message_id]["state"] == "rejected"


def test_duplicate_upstream_message_is_not_reexecuted() -> None:
    """Verify duplicated webhook deliveries only acknowledge the first accepted message."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    duplicate = _message("up-1", "A duplicate")

    first_result = orchestrator.accept_message(first)
    duplicate_result = orchestrator.accept_message(duplicate)

    assert first_result.action == ACTION_DISPATCH
    assert duplicate_result.action == ACTION_DUPLICATE
    assert duplicate_result.duplicate_message_id == first.message_id


def test_expired_waiting_interrupt_releases_gate_and_continues_queue() -> None:
    """Verify expired waiting conversations release the gate and continue with queued work."""

    now = datetime(2026, 6, 21, 1, 0, tzinfo=UTC)
    current_time = {"value": now}

    def _clock() -> datetime:
        """Return the mutable test clock used to simulate interrupt expiry."""

        return current_time["value"]

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store, clock=_clock)
    first = _message("up-1", "A")
    queued = _message("up-2", "B")
    orchestrator.accept_message(first)
    orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_ASK,
            interrupt_id="interrupt-1",
            interrupt_kind="choice",
            interrupt_message="Pick one",
            interrupt_options=["A", "B"],
            interrupt_deadline_at=now + timedelta(minutes=1),
        )
    )
    orchestrator.accept_message(queued)

    current_time["value"] = now + timedelta(minutes=2)
    result = orchestrator.expire_waiting_interrupt(first.conversation_key)

    assert result.action == ACTION_DISPATCH
    assert result.message_id == queued.message_id
    snapshot = store.get_snapshot(first.conversation_key)
    assert snapshot.status != CONVERSATION_STATUS_WAITING_FOR_USER
    assert snapshot.active_interrupt_id is None
    assert snapshot.active_message_id == queued.message_id


def test_cancel_request_cancels_active_and_dispatches_queued() -> None:
    """Verify cancel releases only the active message while preserving queued work."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    queued = _message("up-2", "B")
    cancel = _message("cancel-1", "cancel", message_kind=MESSAGE_KIND_CANCEL_REQUESTED)
    orchestrator.accept_message(first)
    orchestrator.accept_message(queued)

    result = orchestrator.accept_message(cancel)

    assert result.action == "canceled"
    assert result.message_id == first.message_id
    assert result.dispatch_command is not None
    assert result.dispatch_command.message_id == queued.message_id
    assert store.message_states[first.message_id]["state"] == "canceled"


def test_stale_lease_terminal_event_does_not_override_active_state() -> None:
    """Verify terminal events from an old lease are fenced from the active slot."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    orchestrator.accept_message(first)
    assert store.claim_active_lease(
        first.conversation_key,
        first.message_id,
        worker_id="worker-1",
        lease_id="lease-current",
        lease_seconds=60,
    )

    result = orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_ERROR,
            lease_id="lease-stale",
        )
    )

    snapshot = store.get_snapshot(first.conversation_key)
    assert result.action == ACTION_REJECTED
    assert result.reason == "stale_lease"
    assert snapshot.active_message_id == first.message_id
    assert store.message_states[first.message_id]["state"] == "dispatched"


def test_terminal_event_after_ask_does_not_release_waiting_gate() -> None:
    """Verify an old terminal event after ask cannot dispatch queued messages."""

    store = InMemoryConversationStore()
    orchestrator = ConversationOrchestrator(store)
    first = _message("up-1", "A")
    queued = _message("up-2", "B")
    orchestrator.accept_message(first)
    assert store.claim_active_lease(
        first.conversation_key,
        first.message_id,
        worker_id="worker-1",
        lease_id="lease-1",
        lease_seconds=60,
    )
    orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_ASK,
            interrupt_id="interrupt-1",
            lease_id="lease-1",
        )
    )
    orchestrator.accept_message(queued)

    result = orchestrator.apply_event(
        ConversationEvent(
            conversation_key=first.conversation_key,
            message_id=first.message_id,
            event_type=EVENT_AGENT_DONE,
            lease_id="lease-1",
        )
    )

    snapshot = store.get_snapshot(first.conversation_key)
    assert result.action == ACTION_REJECTED
    assert result.reason == "stale_lease"
    assert snapshot.status == CONVERSATION_STATUS_WAITING_FOR_USER
    assert snapshot.active_message_id == first.message_id
    assert store.pending_count(first.conversation_key) == 1
