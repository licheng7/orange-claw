"""WebSocket payload coercion helpers for Gateway chat."""

from __future__ import annotations

from typing import Any

from orange_gateway.api.factory_support import _new_trace_id
from orange_gateway.attachments import coerce_attachments


def _coerce_message_payload(payload: Any) -> dict[str, Any]:
    """Validate a WebSocket chat payload and return gateway-internal fields."""

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")

    if payload.get("type") != "chat.message":
        raise ValueError("Expected message type 'chat.message'.")

    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content must not be empty.")

    session_id = payload.get("session_id", "default")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Session ID must not be empty.")

    user_id = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("User ID must not be empty.")

    source = payload.get("source", "unknown")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source must not be empty.")

    trace_id = payload.get("trace_id")
    if trace_id is None:
        trace_id = _new_trace_id()
    elif not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("Trace ID must not be empty.")
    else:
        trace_id = trace_id.strip()

    terminal = payload.get("terminal")
    if terminal is not None and not isinstance(terminal, dict):
        raise ValueError("Terminal must be an object when provided.")

    terminal_info: dict[str, Any] = {"source": source}
    if terminal is not None:
        terminal_info["terminal"] = terminal

    reply_to_interrupt_id = payload.get("reply_to_interrupt_id")
    if reply_to_interrupt_id is not None:
        if not isinstance(reply_to_interrupt_id, str) or not reply_to_interrupt_id.strip():
            raise ValueError("Interrupt reply ID must not be empty.")
        reply_to_interrupt_id = reply_to_interrupt_id.strip()

    attachments = coerce_attachments(payload.get("attachments"))
    message_payload = {
        "session_id": session_id,
        "user_id": user_id,
        "trace_id": trace_id,
        "message": content,
        "source": source,
        "terminal_info": terminal_info,
    }
    if reply_to_interrupt_id is not None:
        message_payload["reply_to_interrupt_id"] = reply_to_interrupt_id
    if attachments:
        message_payload["attachments"] = attachments
    timezone = payload.get("timezone")
    if timezone is not None:
        if not isinstance(timezone, str) or not timezone.strip():
            raise ValueError("Timezone must not be empty.")
        message_payload["timezone"] = timezone.strip()
    return message_payload


def _coerce_client_hello_payload(payload: Any) -> dict[str, Any]:
    """Validate a client hello payload and return gateway-internal fields."""

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    if payload.get("type") != "client.hello":
        raise ValueError("Expected message type 'client.hello'.")

    user_id = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("User ID must not be empty.")

    session_id = payload.get("session_id", "default")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Session ID must not be empty.")

    source = payload.get("source", "unknown")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source must not be empty.")

    terminal = payload.get("terminal")
    if terminal is not None and not isinstance(terminal, dict):
        raise ValueError("Terminal must be an object when provided.")

    terminal_info: dict[str, Any] = {"source": source.strip()}
    if terminal is not None:
        terminal_info["terminal"] = terminal
    return {
        "user_id": user_id.strip(),
        "session_id": session_id.strip(),
        "terminal_info": terminal_info,
    }


def _coerce_onboarding_reply_payload(payload: Any) -> dict[str, str]:
    """Validate an onboarding reply payload and return normalized fields."""

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    if payload.get("type") != "onboarding.reply":
        raise ValueError("Expected message type 'onboarding.reply'.")

    result: dict[str, str] = {}
    for field_name in ("user_id", "session_id", "onboarding_id", "step", "content"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must not be empty.")
        result[field_name] = value.strip()
    return result


def _coerce_error_message(value: Any, fallback: str) -> str:
    """Return a non-empty error message, falling back for blank values."""

    message = str(value).strip() if value is not None else ""
    return message or fallback


