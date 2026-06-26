"""Domain models for channel-adapter conversation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from orange_gateway.conversation.constants import (
    ACTION_NONE,
    CONVERSATION_STATUS_IDLE,
    DELIVERY_STATUS_PENDING,
    DELIVERY_STATUS_PUBLISHED,
    DELIVERY_STATUS_SENT,
    EVENT_AGENT_ASK,
    EVENT_AGENT_CANCELED,
    EVENT_AGENT_DELTA,
    EVENT_AGENT_DONE,
    EVENT_AGENT_ERROR,
    EVENT_AGENT_STARTED,
    INTERRUPT_STATUS_ACTIVE,
    MESSAGE_KIND_CANCEL_REQUESTED,
    MESSAGE_KIND_INTERRUPT_REPLY,
    MESSAGE_KIND_USER,
)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC time for orchestration records."""

    return datetime.now(UTC)


def _require_text(value: str, field_name: str) -> str:
    """Return a trimmed non-empty string for a required model field."""

    resolved = value.strip()
    if not resolved:
        raise ValueError(f"{field_name} must not be empty.")
    return resolved


@dataclass(frozen=True, slots=True)
class ConversationKey:
    """Identify one serialized conversation across channel, tenant, and conversation IDs."""

    channel: str
    tenant_id: str
    conversation_id: str

    def __post_init__(self) -> None:
        """Normalize required identity fields to trimmed non-empty values."""

        object.__setattr__(self, "channel", _require_text(self.channel, "channel"))
        object.__setattr__(self, "tenant_id", _require_text(self.tenant_id, "tenant_id"))
        object.__setattr__(
            self,
            "conversation_id",
            _require_text(self.conversation_id, "conversation_id"),
        )

    @property
    def value(self) -> str:
        """Return the stable storage key used by Redis, Kafka, and Mongo snapshots."""

        return f"{self.channel}:{self.tenant_id}:{self.conversation_id}"


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    """Describe one normalized inbound channel message before execution."""

    channel: str
    tenant_id: str
    conversation_id: str
    upstream_message_id: str
    body: str
    user_id: str = "unknown"
    message_kind: str = MESSAGE_KIND_USER
    reply_to_interrupt_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    received_at: datetime = field(default_factory=utc_now)
    message_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        """Validate message identity and ensure interrupt replies carry an interrupt ID."""

        object.__setattr__(self, "channel", _require_text(self.channel, "channel"))
        object.__setattr__(self, "tenant_id", _require_text(self.tenant_id, "tenant_id"))
        object.__setattr__(
            self,
            "conversation_id",
            _require_text(self.conversation_id, "conversation_id"),
        )
        object.__setattr__(
            self,
            "upstream_message_id",
            _require_text(self.upstream_message_id, "upstream_message_id"),
        )
        object.__setattr__(self, "user_id", _require_text(self.user_id, "user_id"))
        if self.message_kind not in {
            MESSAGE_KIND_USER,
            MESSAGE_KIND_INTERRUPT_REPLY,
            MESSAGE_KIND_CANCEL_REQUESTED,
        }:
            raise ValueError(f"Unsupported message_kind: {self.message_kind}")
        if self.message_kind == MESSAGE_KIND_INTERRUPT_REPLY:
            interrupt_id = self.reply_to_interrupt_id or ""
            object.__setattr__(
                self,
                "reply_to_interrupt_id",
                _require_text(interrupt_id, "reply_to_interrupt_id"),
            )

    @property
    def conversation_key(self) -> ConversationKey:
        """Return the stable serialized conversation key for this message."""

        return ConversationKey(
            channel=self.channel,
            tenant_id=self.tenant_id,
            conversation_id=self.conversation_id,
        )

    @property
    def idempotency_key(self) -> str:
        """Return the unique inbound dedupe key defined by the channel contract."""

        return f"{self.channel}:{self.tenant_id}:{self.upstream_message_id}"


@dataclass(slots=True)
class ConversationSnapshot:
    """Persist the current hot-path gate for one conversation."""

    conversation_key: ConversationKey
    status: str = CONVERSATION_STATUS_IDLE
    active_message_id: str | None = None
    active_interrupt_id: str | None = None
    waiting_until: datetime | None = None
    active_resume_token: str | None = None
    active_lease_id: str | None = None
    active_execution_id: str | None = None
    active_started_at: datetime | None = None
    lease_expires_at: datetime | None = None
    version: int = 0
    locked_by: str | None = None
    locked_until: datetime | None = None
    last_event_type: str | None = None
    updated_at: datetime = field(default_factory=utc_now)
    last_offset: int | None = None
    pending_message_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class InterruptSession:
    """Persist one active or completed waiting-for-user interrupt lifecycle."""

    conversation_key: ConversationKey
    interrupt_id: str
    origin_message_id: str
    interrupt_kind: str
    interrupt_message: str
    interrupt_options: list[Any]
    resume_token: str | None = None
    deadline_at: datetime | None = None
    status: str = INTERRUPT_STATUS_ACTIVE
    reply_message_id: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        """Validate required interrupt identity fields."""

        self.interrupt_id = _require_text(self.interrupt_id, "interrupt_id")
        self.origin_message_id = _require_text(self.origin_message_id, "origin_message_id")
        self.interrupt_kind = _require_text(self.interrupt_kind, "interrupt_kind")


@dataclass(frozen=True, slots=True)
class ConversationEvent:
    """Describe one executor event that mutates the conversation gate."""

    conversation_key: ConversationKey
    message_id: str
    event_type: str
    interrupt_id: str | None = None
    interrupt_kind: str | None = None
    interrupt_message: str = ""
    interrupt_options: list[Any] = field(default_factory=list)
    interrupt_deadline_at: datetime | None = None
    resume_token: str | None = None
    lease_id: str | None = None
    execution_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        """Validate the event type and required message identity."""

        object.__setattr__(self, "message_id", _require_text(self.message_id, "message_id"))
        supported = {
            EVENT_AGENT_STARTED,
            EVENT_AGENT_DELTA,
            EVENT_AGENT_DONE,
            EVENT_AGENT_ERROR,
            EVENT_AGENT_CANCELED,
            EVENT_AGENT_ASK,
        }
        if self.event_type not in supported:
            raise ValueError(f"Unsupported event_type: {self.event_type}")


@dataclass(frozen=True, slots=True)
class DispatchCommand:
    """Describe the next execution command emitted by the orchestrator."""

    conversation_key: ConversationKey
    message_id: str
    message_kind: str
    body: str
    resume_interrupt_id: str | None = None
    resume_token: str | None = None


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    """Return the orchestrator decision for one inbound message or executor event."""

    action: str = ACTION_NONE
    conversation_key: ConversationKey | None = None
    message_id: str | None = None
    dispatch_command: DispatchCommand | None = None
    reason: str | None = None
    duplicate_message_id: str | None = None


@dataclass(frozen=True, slots=True)
class ChannelDelivery:
    """Persist one outbound push delivery record for idempotent channel retries."""

    delivery_id: str
    channel: str
    tenant_id: str
    conversation_key: str
    event_type: str
    payload: dict[str, Any]
    target_message_id: str | None = None
    status: str = DELIVERY_STATUS_PENDING
    attempt_count: int = 0
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    published_at: datetime | None = None

    def can_publish(self) -> bool:
        """Return whether this delivery still needs a Kafka egress publish."""

        return self.status not in {DELIVERY_STATUS_PUBLISHED, DELIVERY_STATUS_SENT}
