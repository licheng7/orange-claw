from orange_common.public_text_guard import (
    PUBLIC_TEXT_GUARD_ERROR_MESSAGE,
    guard_public_event_payload,
    guard_public_text,
)


def test_guard_public_text_blocks_pseudo_tool_text_when_requested() -> None:
    """Verify direct public text validation blocks tool-call shaped model output."""

    result = guard_public_text(
        '<tool_call>{"tool": "memory_search", "arguments": {}}</tool_call>',
        block_on_detection=True,
    )

    assert result.blocked is True
    assert result.reason == "pseudo_tool_text"
    assert result.text == ""


def test_guard_public_event_payload_blocks_chat_delta_tool_xml() -> None:
    """Verify chat.delta content cannot carry XML-like pseudo tool calls."""

    result = guard_public_event_payload(
        {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "session-1",
            "content": '<tool_call>{"tool": "memory_search", "arguments": {}}</tool_call>',
        }
    )

    assert result.blocked is True
    assert result.reason == "pseudo_tool_text"
    assert result.payload == {
        "type": "chat.error",
        "message": PUBLIC_TEXT_GUARD_ERROR_MESSAGE,
        "trace_id": "trace-1",
        "session_id": "session-1",
    }


def test_guard_public_event_payload_blocks_nested_tool_json_string() -> None:
    """Verify nested public strings are scanned, not only the primary text field."""

    result = guard_public_event_payload(
        {
            "type": "chat.ask",
            "trace_id": "trace-1",
            "session_id": "session-1",
            "message": "请选择",
            "options": [
                {
                    "label": '{"tool_calls": [{"function": {"name": "lookup"}}]}',
                    "value": "dirty",
                }
            ],
        }
    )

    assert result.blocked is True
    assert result.payload["type"] == "chat.error"
    assert "tool_calls" not in str(result.payload)


def test_guard_public_event_payload_blocks_structured_tool_payload() -> None:
    """Verify structured tool-call dictionaries cannot cross the public boundary."""

    result = guard_public_event_payload(
        {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "session-1",
            "content": "ok",
            "tool_calls": [{"name": "lookup", "args": {"query": "x"}}],
        }
    )

    assert result.blocked is True
    assert result.reason == "tool_call_payload"
    assert result.payload["type"] == "chat.error"


def test_guard_public_event_payload_blocks_anthropic_tool_use_shape() -> None:
    """Verify Anthropic-style tool_use JSON is treated as internal protocol data."""

    result = guard_public_event_payload(
        {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "session-1",
            "content": '{"type": "tool_use", "name": "lookup", "input": {"q": "x"}}',
        }
    )

    assert result.blocked is True
    assert result.payload["type"] == "chat.error"


def test_guard_public_event_payload_blocks_incomplete_tool_json_marker() -> None:
    """Verify incomplete tool-call JSON markers are still blocked at public egress."""

    result = guard_public_event_payload(
        {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "session-1",
            "content": '{"function_call": {"name": "lookup"',
        }
    )

    assert result.blocked is True
    assert result.reason == "pseudo_tool_text"
    assert result.payload["type"] == "chat.error"


def test_guard_public_event_payload_keeps_safe_json_content() -> None:
    """Verify ordinary JSON answers remain visible when they are not tool-shaped."""

    payload = {
        "type": "chat.delta",
        "trace_id": "trace-1",
        "session_id": "session-1",
        "content": '{"status": "ok", "count": 2}',
    }

    result = guard_public_event_payload(payload)

    assert result.blocked is False
    assert result.payload == payload


def test_guard_public_event_payload_blocks_non_string_public_text_field() -> None:
    """Verify public text fields must be strings before WebSocket or SSE delivery."""

    result = guard_public_event_payload(
        {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "session-1",
            "content": {"tool": "lookup", "arguments": {}},
        }
    )

    assert result.blocked is True
    assert result.reason == "non_string_public_text"
    assert result.payload["type"] == "chat.error"
