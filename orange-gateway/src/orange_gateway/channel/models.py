"""Canonical channel message models shared by adapters, Kafka, and workers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from orange_gateway.attachments import attachment_persistence_summary
from orange_gateway.conversation.models import ConversationKey, ConversationMessage

CHANNEL_SCHEMA_VERSION = "1.0"

CHANNEL_COMMAND_SEND_MESSAGE = "send_message"
CHANNEL_COMMAND_REPLY_INTERRUPT = "reply_interrupt"
CHANNEL_COMMAND_CANCEL = "cancel"
CHANNEL_COMMAND_HELLO = "hello"
CHANNEL_COMMAND_SESSION_START = "session_start"

CHANNEL_SIGNAL_QUEUED = "queued"
CHANNEL_SIGNAL_DEQUEUED = "dequeued"
CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED = "queue_position_changed"
CHANNEL_SIGNAL_STARTED = "started"
CHANNEL_SIGNAL_DELTA = "delta"
CHANNEL_SIGNAL_TRACE = "trace"
CHANNEL_SIGNAL_REASONING = "reasoning"
CHANNEL_SIGNAL_ASK = "ask"
CHANNEL_SIGNAL_DONE = "done"
CHANNEL_SIGNAL_ERROR = "error"
CHANNEL_SIGNAL_NOTICE = "notice"
CHANNEL_SIGNAL_CANCELED = "canceled"
CHANNEL_SIGNAL_DELIVERY_ACK = "delivery_ack"


def _utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp for channel protocol records."""

    return datetime.now(UTC)


def _required_text(value: str, field_name: str) -> str:
    """Return a stripped non-empty string for a required channel field."""

    resolved = value.strip()
    if not resolved:
        raise ValueError(f"{field_name} must not be empty.")
    return resolved


def _optional_text(value: str | None, field_name: str) -> str | None:
    """Return a stripped optional string and reject blank supplied values."""

    if value is None:
        return None
    resolved = value.strip()
    if not resolved:
        raise ValueError(f"{field_name} must not be empty when supplied.")
    return resolved


@dataclass(frozen=True, slots=True)
class ChannelEnvelope:
    """Carry channel-agnostic identity and tracing headers for one message."""

    channel: str
    tenant_id: str
    user_id: str
    conversation_id: str
    session_id: str
    trace_id: str
    message_id: str
    upstream_message_id: str
    timestamp: datetime = field(default_factory=_utc_now)
    schema_version: str = CHANNEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate required identity headers and normalize optional protocol fields."""

        for field_name in (
            "channel",
            "tenant_id",
            "user_id",
            "conversation_id",
            "session_id",
            "trace_id",
            "message_id",
            "upstream_message_id",
            "schema_version",
        ):
            object.__setattr__(
                self,
                field_name,
                _required_text(str(getattr(self, field_name)), field_name),
            )
        if self.schema_version != CHANNEL_SCHEMA_VERSION:
            raise ValueError(f"Unsupported channel schema_version: {self.schema_version}")

    @property
    def idempotency_key(self) -> str:
        """Return the dedupe key shared by all channel adapters."""

        return f"{self.channel}:{self.tenant_id}:{self.upstream_message_id}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the envelope to a JSON-compatible dictionary."""

        return {
            "channel": self.channel,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "conversation_id": self.conversation_id,
            "session_id": self.session_id,
            "trace_id": self.trace_id,
            "message_id": self.message_id,
            "upstream_message_id": self.upstream_message_id,
            "timestamp": self.timestamp.isoformat(),
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class ChannelBody:
    """Represent normalized channel content before it becomes conversation input."""

    text: str = ""
    attachments: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    locale: str | None = None
    timezone: str | None = None

    def __post_init__(self) -> None:
        """Validate body collection types and normalize optional locale fields."""

        if not isinstance(self.attachments, list):
            raise ValueError("attachments must be a list.")
        if any(not isinstance(item, dict) for item in self.attachments):
            raise ValueError("attachments must contain objects.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object.")
        object.__setattr__(self, "locale", _optional_text(self.locale, "locale"))
        object.__setattr__(self, "timezone", _optional_text(self.timezone, "timezone"))

    def require_text(self) -> str:
        """Return non-empty message text for commands that require user content."""

        return _required_text(self.text, "body.text")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the normalized body to a JSON-compatible dictionary."""

        return {
            "text": self.text,
            "attachments": list(self.attachments),
            "metadata": dict(self.metadata),
            "locale": self.locale,
            "timezone": self.timezone,
        }


@dataclass(frozen=True, slots=True)
class ChannelCommand:
    """Describe one normalized inbound command from any external channel."""

    command_type: str
    envelope: ChannelEnvelope
    body: ChannelBody = field(default_factory=ChannelBody)
    reply_to_interrupt_id: str | None = None
    raw_payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate command kind and interrupt-reply requirements."""

        supported = {
            CHANNEL_COMMAND_SEND_MESSAGE,
            CHANNEL_COMMAND_REPLY_INTERRUPT,
            CHANNEL_COMMAND_CANCEL,
            CHANNEL_COMMAND_HELLO,
            CHANNEL_COMMAND_SESSION_START,
        }
        command_type = _required_text(self.command_type, "command_type")
        if command_type not in supported:
            raise ValueError(f"Unsupported channel command_type: {command_type}")
        object.__setattr__(self, "command_type", command_type)
        reply_id = _optional_text(self.reply_to_interrupt_id, "reply_to_interrupt_id")
        if command_type == CHANNEL_COMMAND_REPLY_INTERRUPT and reply_id is None:
            raise ValueError("reply_interrupt commands require reply_to_interrupt_id.")
        object.__setattr__(self, "reply_to_interrupt_id", reply_id)
        if not isinstance(self.raw_payload, dict):
            raise ValueError("raw_payload must be an object.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the command for route responses and diagnostics."""

        return {
            "command_type": self.command_type,
            "envelope": self.envelope.to_dict(),
            "body": self.body.to_dict(),
            "reply_to_interrupt_id": self.reply_to_interrupt_id,
            "raw_payload": dict(self.raw_payload),
        }


@dataclass(frozen=True, slots=True)
class ChannelSignal:
    """Describe one normalized outbound event before channel-specific rendering."""

    signal_type: str
    envelope: ChannelEnvelope
    payload: dict[str, Any] = field(default_factory=dict)
    delivery_id: str | None = None

    def __post_init__(self) -> None:
        """Validate outbound signal type and delivery identity."""

        supported = {
            CHANNEL_SIGNAL_QUEUED,
            CHANNEL_SIGNAL_DEQUEUED,
            CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED,
            CHANNEL_SIGNAL_STARTED,
            CHANNEL_SIGNAL_DELTA,
            CHANNEL_SIGNAL_TRACE,
            CHANNEL_SIGNAL_REASONING,
            CHANNEL_SIGNAL_ASK,
            CHANNEL_SIGNAL_DONE,
            CHANNEL_SIGNAL_ERROR,
            CHANNEL_SIGNAL_NOTICE,
            CHANNEL_SIGNAL_CANCELED,
            CHANNEL_SIGNAL_DELIVERY_ACK,
        }
        signal_type = _required_text(self.signal_type, "signal_type")
        if signal_type not in supported:
            raise ValueError(f"Unsupported channel signal_type: {signal_type}")
        object.__setattr__(self, "signal_type", signal_type)
        object.__setattr__(self, "delivery_id", _optional_text(self.delivery_id, "delivery_id"))
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be an object.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the outbound signal to a JSON-compatible dictionary."""

        return {
            "signal_type": self.signal_type,
            "envelope": self.envelope.to_dict(),
            "payload": dict(self.payload),
            "delivery_id": self.delivery_id,
        }


@dataclass(frozen=True, slots=True)
class ChannelCapability:
    """Declare optional transport features supported by one channel adapter."""

    streaming: bool = False
    attachments: bool = False
    buttons: bool = False
    markdown: bool = False
    interrupt_reply: bool = False
    delivery_ack: bool = False


class ChannelIdentityResolver(Protocol):
    """Resolve tenant, user, conversation, and session identity from raw payloads."""

    def resolve(self, payload: dict[str, Any]) -> ChannelEnvelope:
        """Return a normalized envelope for one raw channel payload."""


class InboundChannelAdapter(Protocol):
    """Convert a channel-specific inbound payload into the standard command model."""

    def from_request_payload(self, payload: dict[str, Any]) -> ChannelCommand:
        """Return a normalized command from one raw channel request."""


class OutboundChannelAdapter(Protocol):
    """Convert a normalized outbound signal into channel-specific payloads."""

    def to_channel_payload(self, signal: ChannelSignal) -> dict[str, Any]:
        """Return a raw channel payload for one normalized signal."""


@dataclass(frozen=True, slots=True)
class CanonicalInboundMessage:
    """Represent one normalized inbound channel message before orchestration."""

    message_id: str
    idempotency_key: str
    conversation_key: str
    channel: str
    tenant_id: str
    conversation_id: str
    user_id: str
    session_id: str
    message_kind: str
    body: str
    reply_to_interrupt_id: str | None = None
    attachments: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    received_at: datetime | None = None

    def to_conversation_message(self) -> ConversationMessage:
        """Convert the canonical adapter contract into the orchestrator message model.

        Attachment bytes are stored in workspace upload storage before this point; Mongo and
        recovery payloads keep only lightweight metadata and the temporary workspace path.
        """

        metadata = dict(self.metadata)
        if self.attachments:
            metadata["attachments"] = attachment_persistence_summary(self.attachments)
        fields = {
            "channel": self.channel,
            "tenant_id": self.tenant_id,
            "conversation_id": self.conversation_id,
            "upstream_message_id": self.idempotency_key,
            "body": self.body,
            "user_id": self.user_id,
            "message_kind": self.message_kind,
            "reply_to_interrupt_id": self.reply_to_interrupt_id,
            "metadata": metadata,
            "message_id": self.message_id,
        }
        if self.received_at is not None:
            fields["received_at"] = self.received_at
        return ConversationMessage(
            **fields,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inbound message while keeping queued attachments path-only."""

        metadata = dict(self.metadata)
        metadata_attachments = metadata.get("attachments")
        if isinstance(metadata_attachments, list):
            metadata["attachments"] = attachment_persistence_summary(
                [
                    attachment
                    for attachment in metadata_attachments
                    if isinstance(attachment, dict)
                ]
            )
        agent_payload = metadata.get("agent_payload")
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
            metadata["agent_payload"] = stored_agent_payload
        payload = {
            "message_id": self.message_id,
            "idempotency_key": self.idempotency_key,
            "conversation_key": self.conversation_key,
            "channel": self.channel,
            "tenant_id": self.tenant_id,
            "conversation_id": self.conversation_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "message_kind": self.message_kind,
            "body": self.body,
            "reply_to_interrupt_id": self.reply_to_interrupt_id,
            "attachments": attachment_persistence_summary(
                [attachment for attachment in self.attachments if isinstance(attachment, dict)]
            ),
            "metadata": metadata,
        }
        if self.received_at is not None:
            payload["received_at"] = self.received_at.isoformat()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CanonicalInboundMessage:
        """Deserialize a JSON-compatible inbound message dictionary."""

        received_at = payload.get("received_at")
        parsed_received_at = (
            datetime.fromisoformat(received_at)
            if isinstance(received_at, str) and received_at.strip()
            else None
        )
        return cls(
            message_id=str(payload["message_id"]),
            idempotency_key=str(payload["idempotency_key"]),
            conversation_key=str(payload["conversation_key"]),
            channel=str(payload["channel"]),
            tenant_id=str(payload["tenant_id"]),
            conversation_id=str(payload["conversation_id"]),
            user_id=str(payload["user_id"]),
            session_id=str(payload["session_id"]),
            message_kind=str(payload["message_kind"]),
            body=str(payload["body"]),
            reply_to_interrupt_id=payload.get("reply_to_interrupt_id"),
            attachments=list(payload.get("attachments") or []),
            metadata=dict(payload.get("metadata") or {}),
            received_at=parsed_received_at,
        )


@dataclass(frozen=True, slots=True)
class QueuePositionItem:
    """Describe one queued message's current visible queue position."""

    message_id: str
    trace_id: str
    queue_position: int

    def to_dict(self) -> dict[str, Any]:
        """Return the WebSocket payload shape for one queue position item."""

        return {
            "message_id": self.message_id,
            "trace_id": self.trace_id,
            "queue_position": self.queue_position,
        }


@dataclass(frozen=True, slots=True)
class CanonicalOutboundMessage:
    """Represent one normalized outbound channel event ready for push delivery."""

    event_type: str
    channel: str
    tenant_id: str
    conversation_id: str
    user_id: str
    session_id: str
    conversation_key: str
    payload: dict[str, Any]
    message_id: str | None = None
    trace_id: str | None = None
    delivery_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the outbound event for Kafka egress transport."""

        return {
            "event_type": self.event_type,
            "channel": self.channel,
            "tenant_id": self.tenant_id,
            "conversation_id": self.conversation_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "conversation_key": self.conversation_key,
            "payload": self.payload,
            "message_id": self.message_id,
            "trace_id": self.trace_id,
            "delivery_id": self.delivery_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CanonicalOutboundMessage:
        """Deserialize a Kafka egress dictionary into an outbound event."""

        return cls(
            event_type=str(payload["event_type"]),
            channel=str(payload["channel"]),
            tenant_id=str(payload["tenant_id"]),
            conversation_id=str(payload["conversation_id"]),
            user_id=str(payload["user_id"]),
            session_id=str(payload["session_id"]),
            conversation_key=str(payload["conversation_key"]),
            payload=dict(payload.get("payload") or {}),
            message_id=payload.get("message_id"),
            trace_id=payload.get("trace_id"),
            delivery_id=payload.get("delivery_id"),
        )


def conversation_key_value(channel: str, tenant_id: str, conversation_id: str) -> str:
    """Build the canonical serialized conversation key from adapter identity fields."""

    return ConversationKey(
        channel=channel,
        tenant_id=tenant_id,
        conversation_id=conversation_id,
    ).value
