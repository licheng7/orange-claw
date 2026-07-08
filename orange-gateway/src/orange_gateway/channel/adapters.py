"""Built-in Gateway channel adapters."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from orange_gateway.api.factory_support import _new_trace_id
from orange_gateway.attachments import attachment_persistence_summary, coerce_attachments
from orange_gateway.channel.models import (
    CHANNEL_COMMAND_CANCEL,
    CHANNEL_COMMAND_REPLY_INTERRUPT,
    CHANNEL_COMMAND_SEND_MESSAGE,
    CHANNEL_SIGNAL_ASK,
    CHANNEL_SIGNAL_CANCELED,
    CHANNEL_SIGNAL_DELIVERY_ACK,
    CHANNEL_SIGNAL_DELTA,
    CHANNEL_SIGNAL_DEQUEUED,
    CHANNEL_SIGNAL_DONE,
    CHANNEL_SIGNAL_ERROR,
    CHANNEL_SIGNAL_NOTICE,
    CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED,
    CHANNEL_SIGNAL_QUEUED,
    CHANNEL_SIGNAL_REASONING,
    CHANNEL_SIGNAL_STARTED,
    CHANNEL_SIGNAL_TRACE,
    CanonicalInboundMessage,
    CanonicalOutboundMessage,
    ChannelBody,
    ChannelCapability,
    ChannelCommand,
    ChannelEnvelope,
    ChannelSignal,
    conversation_key_value,
)
from orange_gateway.conversation import (
    MESSAGE_KIND_CANCEL_REQUESTED,
    MESSAGE_KIND_INTERRUPT_REPLY,
    MESSAGE_KIND_USER,
)

LANGCHAIN_WEB_CHANNEL = "langchain-web"

# Canonical outbound signal type -> WebSocket "chat.*" wire event type. Centralizes the mapping
# and envelope shape that was previously duplicated across the WebSocket handler's emit sites so
# both the synchronous streaming loop and the conversation worker render one consistent format.
WEBSOCKET_EVENT_TYPE_BY_SIGNAL = {
    CHANNEL_SIGNAL_STARTED: "chat.started",
    CHANNEL_SIGNAL_DELTA: "chat.delta",
    CHANNEL_SIGNAL_TRACE: "chat.trace",
    CHANNEL_SIGNAL_REASONING: "chat.reasoning",
    CHANNEL_SIGNAL_ASK: "chat.ask",
    CHANNEL_SIGNAL_DONE: "chat.done",
    CHANNEL_SIGNAL_ERROR: "chat.error",
    CHANNEL_SIGNAL_NOTICE: "chat.notice",
    CHANNEL_SIGNAL_CANCELED: "chat.canceled",
    CHANNEL_SIGNAL_QUEUED: "chat.queued",
    CHANNEL_SIGNAL_DEQUEUED: "chat.dequeued",
    CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED: "queue.position_changed",
}


class WebSocketChannelAdapter:
    """Normalize Gateway WebSocket chat payloads into canonical channel ingress."""

    def from_cancel_payload(self, payload: dict[str, Any]) -> CanonicalInboundMessage:
        """Convert a validated WebSocket chat.cancel payload into canonical ingress.

        The idempotency key is namespaced by the payload coercer so a cancel command
        cannot collide with the chat message trace it is trying to stop.
        """

        channel = str(payload["source"]).strip()
        tenant_id = str(payload["user_id"]).strip()
        conversation_id = str(payload["session_id"]).strip()
        trace_id = str(payload["trace_id"]).strip()
        idempotency_key = str(payload["idempotency_key"]).strip()
        agent_payload = {
            "session_id": conversation_id,
            "user_id": tenant_id,
            "trace_id": trace_id,
            "source": channel,
        }
        metadata = {
            "trace_id": trace_id,
            "idempotency_key": idempotency_key,
            "cancel_scope": "active_only",
            "source": channel,
            "agent_payload": agent_payload,
        }
        target_trace_id = payload.get("target_trace_id")
        if isinstance(target_trace_id, str) and target_trace_id.strip():
            metadata["target_trace_id"] = target_trace_id.strip()
            agent_payload["target_trace_id"] = target_trace_id.strip()
        return CanonicalInboundMessage(
            message_id=str(uuid4()),
            idempotency_key=idempotency_key,
            conversation_key=conversation_key_value(channel, tenant_id, conversation_id),
            channel=channel,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            user_id=tenant_id,
            session_id=conversation_id,
            message_kind=MESSAGE_KIND_CANCEL_REQUESTED,
            body="cancel",
            metadata=metadata,
        )

    def from_agent_payload(
        self,
        payload: dict[str, Any],
        *,
        session_id: str,
        input_id: str | None = None,
    ) -> CanonicalInboundMessage:
        """Convert a validated WebSocket chat payload into a canonical message."""

        channel = str(payload["source"]).strip()
        tenant_id = str(payload["user_id"]).strip()
        conversation_id = session_id.strip()
        trace_id = str(payload["trace_id"]).strip()
        idempotency_key = self._idempotency_key(payload, trace_id=trace_id)
        reply_to_interrupt_id = payload.get("reply_to_interrupt_id")
        message_kind = (
            MESSAGE_KIND_INTERRUPT_REPLY
            if reply_to_interrupt_id is not None
            else MESSAGE_KIND_USER
        )
        metadata: dict[str, Any] = {
            "trace_id": trace_id,
            "idempotency_key": idempotency_key,
            "source": channel,
            "input_id": input_id,
            "agent_payload": self._agent_payload(payload, session_id=session_id),
        }
        extra_metadata = payload.get("metadata")
        if isinstance(extra_metadata, dict):
            metadata.update(extra_metadata)
        timezone = payload.get("timezone")
        if isinstance(timezone, str) and timezone.strip():
            metadata["timezone"] = timezone.strip()
        return CanonicalInboundMessage(
            message_id=str(uuid4()),
            idempotency_key=idempotency_key,
            conversation_key=conversation_key_value(channel, tenant_id, conversation_id),
            channel=channel,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            user_id=tenant_id,
            session_id=conversation_id,
            message_kind=message_kind,
            body=str(payload["message"]),
            reply_to_interrupt_id=reply_to_interrupt_id,
            attachments=list(payload.get("attachments") or []),
            metadata=metadata,
        )

    def _idempotency_key(self, payload: dict[str, Any], *, trace_id: str) -> str:
        """Return the client-stable idempotency key used for duplicate suppression."""

        for field_name in ("idempotency_key", "client_message_id"):
            value = payload.get(field_name)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return trace_id

    def _agent_payload(self, payload: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        """Return the Agent stream payload preserved for asynchronous execution."""

        agent_payload = dict(payload)
        agent_payload["session_id"] = session_id
        attachments = agent_payload.get("attachments")
        if isinstance(attachments, list):
            agent_payload["attachments"] = attachment_persistence_summary(
                [attachment for attachment in attachments if isinstance(attachment, dict)]
            )
        agent_payload.pop("terminal_info", None)
        agent_payload.pop("idempotency_key", None)
        agent_payload.pop("client_message_id", None)
        return agent_payload

    def render_event(
        self,
        signal_type: str,
        *,
        trace_id: str,
        session_id: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Render one outbound agent signal as the WebSocket "chat.*" wire payload.

        Centralizes the canonical-signal-to-wire-type mapping and the
        {type, trace_id, session_id, **payload} envelope that the TUI client consumes, so emit
        sites no longer hand-build divergent dicts. Raises ValueError for unmapped signal types.
        """

        try:
            wire_type = WEBSOCKET_EVENT_TYPE_BY_SIGNAL[signal_type]
        except KeyError as exc:
            raise ValueError(f"Unsupported WebSocket signal type: {signal_type}") from exc
        event = {"type": wire_type, "trace_id": trace_id, "session_id": session_id}
        if payload:
            event.update(payload)
        return event



class LangChainWebChannelAdapter:
    """Convert LangChain Agent Chat UI requests into Gateway channel contracts."""

    channel_name = LANGCHAIN_WEB_CHANNEL
    capabilities = ChannelCapability(
        streaming=True,
        attachments=True,
        markdown=True,
        interrupt_reply=True,
        delivery_ack=True,
    )

    def __init__(
        self,
        *,
        channel_name: str = LANGCHAIN_WEB_CHANNEL,
        default_tenant_id: str = "default",
        default_session_id: str = "default",
    ) -> None:
        """Store fallback identity values used when the UI omits optional fields."""

        self.channel_name = channel_name.strip() or LANGCHAIN_WEB_CHANNEL
        self._default_tenant_id = default_tenant_id.strip() or "default"
        self._default_session_id = default_session_id.strip() or "default"

    def from_request_payload(self, payload: dict[str, Any]) -> ChannelCommand:
        """Normalize one LangChain Web UI request body into a channel command."""

        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        command_type = self._command_type(payload)
        text = self._message_text(payload)
        attachments = self._attachments(payload)
        if command_type in {CHANNEL_COMMAND_SEND_MESSAGE, CHANNEL_COMMAND_REPLY_INTERRUPT}:
            if not text.strip() and not attachments:
                raise ValueError("Message content must not be empty.")

        upstream_message_id = self._upstream_message_id(payload)
        trace_id = self._trace_id(payload, upstream_message_id=upstream_message_id)
        user_id = self._required_or_default(payload.get("user_id"), "user_id", "default")
        tenant_id = self._required_or_default(
            payload.get("tenant_id"),
            "tenant_id",
            user_id or self._default_tenant_id,
        )
        session_id = self._required_or_default(
            payload.get("session_id"),
            "session_id",
            self._default_session_id,
        )
        conversation_id = self._required_or_default(
            payload.get("conversation_id"),
            "conversation_id",
            session_id,
        )
        envelope = ChannelEnvelope(
            channel=self.channel_name,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            session_id=session_id,
            trace_id=trace_id,
            message_id=str(uuid4()),
            upstream_message_id=upstream_message_id,
            timestamp=self._timestamp(payload),
        )
        metadata = self._metadata(payload)
        locale = self._optional_text(payload.get("locale"), "locale")
        timezone = self._optional_text(payload.get("timezone"), "timezone")
        body = ChannelBody(
            text=text,
            attachments=attachments,
            metadata=metadata,
            locale=locale,
            timezone=timezone,
        )
        reply_to_interrupt_id = self._optional_text(
            payload.get("reply_to_interrupt_id") or payload.get("interrupt_id"),
            "reply_to_interrupt_id",
        )
        return ChannelCommand(
            command_type=command_type,
            envelope=envelope,
            body=body,
            reply_to_interrupt_id=reply_to_interrupt_id,
            raw_payload=dict(payload),
        )

    def to_canonical_inbound(self, command: ChannelCommand) -> CanonicalInboundMessage:
        """Convert a standard command into the existing conversation ingress model."""

        if command.command_type == CHANNEL_COMMAND_REPLY_INTERRUPT:
            message_kind = MESSAGE_KIND_INTERRUPT_REPLY
            body = command.body.require_text()
        elif command.command_type == CHANNEL_COMMAND_CANCEL:
            message_kind = MESSAGE_KIND_CANCEL_REQUESTED
            body = command.body.text or "cancel"
        elif command.command_type == CHANNEL_COMMAND_SEND_MESSAGE:
            message_kind = MESSAGE_KIND_USER
            body = command.body.require_text()
        else:
            raise ValueError(f"Command {command.command_type} cannot enter conversation ingress.")

        envelope = command.envelope
        metadata = dict(command.body.metadata)
        metadata["trace_id"] = envelope.trace_id
        metadata["source"] = envelope.channel
        if command.body.locale is not None:
            metadata["locale"] = command.body.locale
        if command.body.timezone is not None:
            metadata["timezone"] = command.body.timezone
        metadata["agent_payload"] = self.to_agent_payload(command)
        return CanonicalInboundMessage(
            message_id=envelope.message_id,
            idempotency_key=envelope.upstream_message_id,
            conversation_key=conversation_key_value(
                envelope.channel,
                envelope.tenant_id,
                envelope.conversation_id,
            ),
            channel=envelope.channel,
            tenant_id=envelope.tenant_id,
            conversation_id=envelope.conversation_id,
            user_id=envelope.user_id,
            session_id=envelope.session_id,
            message_kind=message_kind,
            body=body,
            reply_to_interrupt_id=command.reply_to_interrupt_id,
            attachments=list(command.body.attachments),
            metadata=metadata,
            received_at=envelope.timestamp,
        )

    def to_agent_payload(self, command: ChannelCommand) -> dict[str, Any]:
        """Return the existing Agent stream payload used by local Gateway execution."""

        payload: dict[str, Any] = {
            "session_id": command.envelope.session_id,
            "user_id": command.envelope.user_id,
            "trace_id": command.envelope.trace_id,
            "message": command.body.text,
            "source": command.envelope.channel,
        }
        if command.reply_to_interrupt_id is not None:
            payload["reply_to_interrupt_id"] = command.reply_to_interrupt_id
        if command.body.attachments:
            payload["attachments"] = attachment_persistence_summary(
                [
                    attachment
                    for attachment in command.body.attachments
                    if isinstance(attachment, dict)
                ]
            )
        if command.body.timezone is not None:
            payload["timezone"] = command.body.timezone
        if command.body.locale is not None:
            payload["locale"] = command.body.locale
        return payload

    def from_agent_event(
        self,
        event_name: str,
        event_data: dict[str, Any],
        *,
        command: ChannelCommand,
    ) -> ChannelSignal:
        """Map one Agent stream event into a standard outbound channel signal."""

        signal_type = self._signal_type_for_agent_event(event_name)
        payload = self._signal_payload(signal_type, event_data)
        return ChannelSignal(
            signal_type=signal_type,
            envelope=command.envelope,
            payload=payload,
            delivery_id=self._optional_text(event_data.get("delivery_id"), "delivery_id"),
        )

    def from_canonical_outbound(self, message: CanonicalOutboundMessage) -> ChannelSignal:
        """Map existing egress events into standard channel signals for Web clients."""

        signal_type = self._signal_type_for_outbound_event(message.event_type)
        envelope = ChannelEnvelope(
            channel=message.channel,
            tenant_id=message.tenant_id,
            user_id=message.user_id,
            conversation_id=message.conversation_id,
            session_id=message.session_id,
            trace_id=message.trace_id or str(message.payload.get("trace_id") or message.message_id),
            message_id=message.message_id or str(message.payload.get("message_id") or uuid4()),
            upstream_message_id=str(
                message.payload.get("upstream_message_id")
                or message.trace_id
                or message.message_id
                or message.delivery_id
                or uuid4()
            ),
        )
        return ChannelSignal(
            signal_type=signal_type,
            envelope=envelope,
            payload=self._signal_payload(signal_type, message.payload),
            delivery_id=message.delivery_id,
        )

    def to_channel_payload(self, signal: ChannelSignal) -> dict[str, Any]:
        """Render a standard signal as the event shape consumed by the Web UI."""

        payload = {
            "event": signal.signal_type,
            "type": signal.signal_type,
            "channel": signal.envelope.channel,
            "tenant_id": signal.envelope.tenant_id,
            "user_id": signal.envelope.user_id,
            "conversation_id": signal.envelope.conversation_id,
            "session_id": signal.envelope.session_id,
            "trace_id": signal.envelope.trace_id,
            "message_id": signal.envelope.message_id,
            "upstream_message_id": signal.envelope.upstream_message_id,
            "schema_version": signal.envelope.schema_version,
            "timestamp": signal.envelope.timestamp.isoformat(),
            "payload": dict(signal.payload),
        }
        if signal.delivery_id is not None:
            payload["delivery_id"] = signal.delivery_id
        return payload

    def queued_payload(self, command: ChannelCommand, *, queue_position: int = 0) -> dict[str, Any]:
        """Build a Web UI queued event for accepted asynchronous ingress."""

        signal = ChannelSignal(
            signal_type=CHANNEL_SIGNAL_QUEUED,
            envelope=command.envelope,
            payload={"queue_position": queue_position},
        )
        return self.to_channel_payload(signal)

    def delivery_ack_payload(self, command: ChannelCommand, *, status: str) -> dict[str, Any]:
        """Build a delivery acknowledgement event for HTTP command responses."""

        signal = ChannelSignal(
            signal_type=CHANNEL_SIGNAL_DELIVERY_ACK,
            envelope=command.envelope,
            payload={"status": status},
        )
        return self.to_channel_payload(signal)

    def _command_type(self, payload: dict[str, Any]) -> str:
        """Return the normalized command type, accepting UI-friendly aliases."""

        raw_type = payload.get("command") or payload.get("type") or CHANNEL_COMMAND_SEND_MESSAGE
        if not isinstance(raw_type, str) or not raw_type.strip():
            raise ValueError("Command type must not be empty.")
        normalized = raw_type.strip()
        aliases = {
            "message": CHANNEL_COMMAND_SEND_MESSAGE,
            "chat.message": CHANNEL_COMMAND_SEND_MESSAGE,
            "send": CHANNEL_COMMAND_SEND_MESSAGE,
            "interrupt.reply": CHANNEL_COMMAND_REPLY_INTERRUPT,
            "chat.cancel": CHANNEL_COMMAND_CANCEL,
        }
        return aliases.get(normalized, normalized)

    def _message_text(self, payload: dict[str, Any]) -> str:
        """Extract user text from common LangChain UI message payload shapes."""

        for field_name in ("text", "content", "message", "input"):
            value = payload.get(field_name)
            if isinstance(value, str):
                return value
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            last = messages[-1]
            if isinstance(last, dict):
                content = last.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts: list[str] = []
                    for item in content:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            parts.append(item["text"])
                    return "\n".join(parts)
        return ""

    def _attachments(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Validate and return the optional single upload attachment for this turn."""

        return coerce_attachments(payload.get("attachments"))

    def _metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return caller metadata and preserve selected LangChain fields for auditing."""

        raw_metadata = payload.get("metadata") or {}
        if not isinstance(raw_metadata, dict):
            raise ValueError("metadata must be an object.")
        metadata = dict(raw_metadata)
        for field_name in ("thread_id", "assistant_id", "run_id"):
            value = payload.get(field_name)
            if isinstance(value, str) and value.strip():
                metadata[field_name] = value.strip()
        return metadata

    def _upstream_message_id(self, payload: dict[str, Any]) -> str:
        """Return the UI-supplied upstream ID or generate a Gateway fallback."""

        for field_name in ("upstream_message_id", "message_id", "id", "run_id"):
            value = payload.get(field_name)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return str(uuid4())

    def _trace_id(self, payload: dict[str, Any], *, upstream_message_id: str) -> str:
        """Return the request trace ID, falling back to the upstream message ID."""

        value = payload.get("trace_id")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return upstream_message_id or _new_trace_id()

    def _timestamp(self, payload: dict[str, Any]) -> datetime:
        """Parse an optional request timestamp or return the current UTC time."""

        value = payload.get("timestamp")
        if isinstance(value, str) and value.strip():
            try:
                parsed = datetime.fromisoformat(value.strip())
            except ValueError as exc:
                raise ValueError("timestamp must be ISO-8601 when supplied.") from exc
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=UTC)
            return parsed
        return datetime.now(UTC)

    def _required_or_default(self, value: Any, field_name: str, default: str) -> str:
        """Return a trimmed string from payload identity or a configured fallback."""

        if value is None:
            return default
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must not be empty.")
        return value.strip()

    def _optional_text(self, value: Any, field_name: str) -> str | None:
        """Return trimmed optional text and reject non-string or blank supplied values."""

        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must not be empty.")
        return value.strip()

    def _signal_type_for_agent_event(self, event_name: str) -> str:
        """Translate Agent stream event names to standard channel signal names."""

        mapping = {
            "delta": CHANNEL_SIGNAL_DELTA,
            "trace": CHANNEL_SIGNAL_TRACE,
            "reasoning": CHANNEL_SIGNAL_REASONING,
            "ask": CHANNEL_SIGNAL_ASK,
            "done": CHANNEL_SIGNAL_DONE,
            "error": CHANNEL_SIGNAL_ERROR,
            "notice": CHANNEL_SIGNAL_NOTICE,
            "canceled": CHANNEL_SIGNAL_CANCELED,
            "started": CHANNEL_SIGNAL_STARTED,
        }
        if event_name not in mapping:
            raise ValueError(f"Unsupported agent event: {event_name}")
        return mapping[event_name]

    def _signal_type_for_outbound_event(self, event_type: str) -> str:
        """Translate canonical outbound event names to standard channel signal names."""

        normalized = event_type.removeprefix("chat.").removeprefix("agent_")
        mapping = {
            "queued": CHANNEL_SIGNAL_QUEUED,
            "dequeued": CHANNEL_SIGNAL_DEQUEUED,
            "queue.position_changed": CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED,
            "queue_position_changed": CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED,
            "started": CHANNEL_SIGNAL_STARTED,
            "delta": CHANNEL_SIGNAL_DELTA,
            "trace": CHANNEL_SIGNAL_TRACE,
            "reasoning": CHANNEL_SIGNAL_REASONING,
            "ask": CHANNEL_SIGNAL_ASK,
            "done": CHANNEL_SIGNAL_DONE,
            "error": CHANNEL_SIGNAL_ERROR,
            "notice": CHANNEL_SIGNAL_NOTICE,
            "canceled": CHANNEL_SIGNAL_CANCELED,
            "delivery_ack": CHANNEL_SIGNAL_DELIVERY_ACK,
        }
        if normalized not in mapping:
            raise ValueError(f"Unsupported outbound event_type: {event_type}")
        return mapping[normalized]

    def _signal_payload(self, signal_type: str, event_data: dict[str, Any]) -> dict[str, Any]:
        """Return the signal payload fields expected by LangChain Web UI clients."""

        if signal_type == CHANNEL_SIGNAL_DELTA:
            return {"content": str(event_data.get("content", ""))}
        if signal_type == CHANNEL_SIGNAL_REASONING:
            return {"content": str(event_data.get("content", ""))}
        if signal_type == CHANNEL_SIGNAL_TRACE:
            return {
                "kind": str(event_data.get("kind", "")),
                "message": str(event_data.get("message", "")),
                "group": str(event_data.get("group", "")),
            }
        if signal_type == CHANNEL_SIGNAL_ASK:
            options = event_data.get("options", [])
            return {
                "interrupt_id": str(event_data.get("interrupt_id", "")),
                "kind": str(event_data.get("kind", "question")),
                "message": str(event_data.get("message", "")),
                "options": options if isinstance(options, list) else [],
            }
        if signal_type == CHANNEL_SIGNAL_ERROR:
            return {"message": str(event_data.get("message") or "Agent error.")}
        if signal_type == CHANNEL_SIGNAL_NOTICE:
            return {"message": str(event_data.get("message", ""))}
        if signal_type == CHANNEL_SIGNAL_QUEUED:
            return {
                "queue_position": int(event_data.get("queue_position") or 0),
            }
        if signal_type == CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED:
            items = event_data.get("items", [])
            return {"items": items if isinstance(items, list) else []}
        return dict(event_data)
