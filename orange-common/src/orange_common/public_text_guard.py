"""Public text guard for protocol-level tool-call isolation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

PUBLIC_TEXT_GUARD_ERROR_MESSAGE = (
    "模型返回了内部工具调用格式，已被系统拦截。请重试。"
)
PSEUDO_TOOL_FALLBACK_MESSAGE = (
    "抱歉，刚才模型返回了无法执行的工具调用格式，我已经拦截了这段内部内容。请再试一次。"
)
_PSEUDO_TOOL_XML_BLOCK_RE = re.compile(
    (
        r"<(?P<pseudo_tool_tag>tool_calls?|tool_use|tool_code|tool|function|invoke|eval)"
        r"\b[^>]*>.*?</(?P=pseudo_tool_tag)>"
    ),
    re.IGNORECASE | re.DOTALL,
)
_PSEUDO_TOOL_LINE_MARKERS = (
    "<tool_call",
    "<tool_calls",
    "<tool_use",
    "<tool_code",
    "<tool>",
    "<function",
    "<invoke",
    "<eval",
    "</tool_call",
    "</tool_calls",
    "</tool_use",
    "</tool_code",
    "</tool>",
    "</function>",
    "</invoke>",
    "</eval>",
    '"tool_call"',
    '"tool_calls"',
    '"tool_use"',
    '"tool_code"',
    '"function_call"',
    "'tool_call'",
    "'tool_calls'",
    "'tool_use'",
    "'tool_code'",
    "'function_call'",
)
_PSEUDO_TOOL_XML_LINE_MARKERS = tuple(
    marker for marker in _PSEUDO_TOOL_LINE_MARKERS if marker.startswith("<")
)
_PSEUDO_TOOL_JSON_KEYS = frozenset(
    {"tool", "tool_calls", "tool_use", "function", "arguments", "args", "input", "name"}
)
_PUBLIC_PAYLOAD_TOOL_KEYS = frozenset(
    {"tool_call", "tool_call_id", "tool_calls", "tool_use", "function_call"}
)


@dataclass(frozen=True, slots=True)
class PublicTextGuardResult:
    """Describe how one public text candidate was handled."""

    text: str
    blocked: bool = False
    sanitized: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class PublicEventGuardResult:
    """Describe how one public protocol payload was handled."""

    payload: dict[str, object]
    blocked: bool = False
    sanitized: bool = False
    reason: str = ""


PUBLIC_EVENT_TEXT_FIELDS = {
    "chat.delta": "content",
    "chat.reasoning": "content",
    "scheduled_task.completed": "content",
    "chat.trace": "message",
    "chat.ask": "message",
    "chat.notice": "message",
    "chat.error": "message",
}


def guard_public_text(
    text: str,
    *,
    block_on_detection: bool = False,
    fallback_on_empty: bool = False,
) -> PublicTextGuardResult:
    """Validate or sanitize text before it crosses a public protocol boundary."""

    if not text:
        return PublicTextGuardResult(text="")
    had_pseudo_tool_text = contains_pseudo_tool_call_text(text)
    if block_on_detection and had_pseudo_tool_text:
        return PublicTextGuardResult(
            text="",
            blocked=True,
            sanitized=True,
            reason="pseudo_tool_text",
        )
    sanitized = strip_pseudo_tool_calls_from_text(text)
    if had_pseudo_tool_text and not sanitized.strip() and fallback_on_empty:
        return PublicTextGuardResult(
            text=PSEUDO_TOOL_FALLBACK_MESSAGE,
            sanitized=True,
            reason="pseudo_tool_text",
        )
    return PublicTextGuardResult(
        text=sanitized,
        sanitized=had_pseudo_tool_text,
        reason="pseudo_tool_text" if had_pseudo_tool_text else "",
    )


def guard_public_event_payload(
    payload: dict[str, object],
    *,
    error_message: str = PUBLIC_TEXT_GUARD_ERROR_MESSAGE,
) -> PublicEventGuardResult:
    """Block public protocol payloads that try to carry tool calls as public data."""

    event_type = str(payload.get("type") or "")
    field_name = PUBLIC_EVENT_TEXT_FIELDS.get(event_type)
    if field_name is not None:
        raw_text = payload.get(field_name)
        if raw_text is not None and not isinstance(raw_text, str):
            return PublicEventGuardResult(
                payload=_blocked_event_payload(payload, error_message=error_message),
                blocked=True,
                reason="non_string_public_text",
            )
    reason = _public_payload_guard_reason(payload)
    if not reason:
        return PublicEventGuardResult(payload=dict(payload))
    return PublicEventGuardResult(
        payload=_blocked_event_payload(payload, error_message=error_message),
        blocked=True,
        sanitized=True,
        reason=reason,
    )


def _blocked_event_payload(
    payload: dict[str, object],
    *,
    error_message: str,
) -> dict[str, object]:
    """Return a safe chat.error payload preserving only routing identifiers."""

    blocked = {
        "type": "chat.error",
        "message": error_message,
    }
    for field_name in ("trace_id", "session_id", "message_id"):
        value = payload.get(field_name)
        if value is not None:
            blocked[field_name] = value
    return blocked


def strip_pseudo_tool_calls_from_text(text: str) -> str:
    """Return assistant text with literal pseudo tool-call blocks removed."""

    if not text:
        return ""
    without_xml = _PSEUDO_TOOL_XML_BLOCK_RE.sub("", text)
    without_json = _strip_balanced_json_tool_objects(without_xml)
    return "".join(
        line
        for line in without_json.splitlines(keepends=True)
        if not _is_tool_json_line(line) and not _is_pseudo_tool_markup_line(line)
    )


def contains_pseudo_tool_call_text(text: str) -> bool:
    """Return whether text contains literal pseudo tool-call syntax."""

    if not text:
        return False
    lowered = text.lower()
    if any(marker in lowered for marker in _PSEUDO_TOOL_LINE_MARKERS):
        return True
    return _strip_balanced_json_tool_objects(text) != text


def _is_tool_json_line(line: str) -> bool:
    """Return whether one line is a literal JSON pseudo tool invocation."""

    candidate = line.strip()
    if not candidate:
        return False
    candidate = _strip_optional_tool_call_wrapper(candidate)
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return False
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    tool_name = payload.get("tool") or payload.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        return _is_tool_payload(payload)
    return isinstance(payload.get("arguments", payload.get("args")), dict)


def _is_pseudo_tool_markup_line(line: str) -> bool:
    """Return whether a line still contains unbalanced pseudo tool XML markup."""

    lowered = line.lower()
    return any(marker in lowered for marker in _PSEUDO_TOOL_XML_LINE_MARKERS)


def _strip_optional_tool_call_wrapper(candidate: str) -> str:
    """Remove one-line pseudo XML wrappers around a JSON tool payload."""

    lower = candidate.lower()
    if lower.startswith("<tool_call>") and lower.endswith("</tool_call>"):
        return candidate[len("<tool_call>") : -len("</tool_call>")].strip()
    return candidate


def _strip_balanced_json_tool_objects(text: str) -> str:
    """Remove balanced JSON objects that are shaped like tool invocations."""

    output: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "{":
            output.append(text[index])
            index += 1
            continue
        end = _balanced_json_object_end(text, index)
        if end is None:
            output.append(text[index])
            index += 1
            continue
        candidate = text[index:end]
        if _json_object_is_pseudo_tool(candidate):
            index = end
            continue
        output.append(candidate)
        index = end
    return "".join(output)


def _balanced_json_object_end(text: str, start: int) -> int | None:
    """Return the exclusive end offset for a balanced JSON object candidate."""

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if in_string:
            if char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _json_object_is_pseudo_tool(candidate: str) -> bool:
    """Return whether a JSON object string encodes a pseudo tool invocation."""

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and _is_tool_payload(payload)


def _public_payload_guard_reason(value: object) -> str:
    """Return the first public-payload isolation violation reason, if present."""

    if isinstance(value, str):
        return "pseudo_tool_text" if contains_pseudo_tool_call_text(value) else ""
    if isinstance(value, dict):
        return _dict_payload_guard_reason(value)
    if isinstance(value, list | tuple):
        for item in value:
            reason = _public_payload_guard_reason(item)
            if reason:
                return reason
    return ""


def _dict_payload_guard_reason(payload: dict[object, object]) -> str:
    """Return the first tool-call shaped violation inside one dictionary."""

    if any(str(key).lower() in _PUBLIC_PAYLOAD_TOOL_KEYS for key in payload):
        return "tool_call_payload"
    if all(isinstance(key, str) for key in payload) and _is_tool_payload(payload):  # type: ignore[arg-type]
        return "tool_call_payload"
    for key, item in payload.items():
        if str(key).lower() in _PUBLIC_PAYLOAD_TOOL_KEYS:
            return "tool_call_payload"
        reason = _public_payload_guard_reason(item)
        if reason:
            return reason
    return ""


def _is_tool_payload(payload: dict[str, object]) -> bool:
    """Return whether a decoded JSON object has provider/tool-call structure."""

    keys = set(payload)
    if "tool_calls" in payload:
        return True
    if isinstance(payload.get("function"), dict):
        function_payload = payload["function"]
        if isinstance(function_payload, dict) and (
            "arguments" in function_payload or "name" in function_payload
        ):
            return True
    if isinstance(payload.get("tool"), str) and (
        isinstance(payload.get("arguments"), dict) or isinstance(payload.get("args"), dict)
    ):
        return True
    if str(payload.get("type") or "").lower() in {"tool_call", "tool_use", "function_call"} and (
        isinstance(payload.get("name"), str)
        or isinstance(payload.get("arguments"), dict)
        or isinstance(payload.get("args"), dict)
        or isinstance(payload.get("input"), dict)
    ):
        return True
    if isinstance(payload.get("name"), str) and (
        isinstance(payload.get("arguments"), dict)
        or isinstance(payload.get("args"), dict)
        or isinstance(payload.get("input"), dict)
    ):
        return True
    return bool(keys & {"arguments", "args"} and keys <= _PSEUDO_TOOL_JSON_KEYS)
