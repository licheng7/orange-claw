"""Unit tests for agent-side reasoning_content extraction and SSE emission."""

import json
from types import SimpleNamespace

import orange_agent.service.app as agent_service_app


class _Chunk:
    """Minimal stand-in for a LangChain stream chunk with the fields we read."""

    def __init__(self, *, content=None, additional_kwargs=None) -> None:
        self.content = content
        self.additional_kwargs = additional_kwargs or {}


def test_extract_reasoning_delta_from_reasoning_content_key() -> None:
    chunk = _Chunk(additional_kwargs={"reasoning_content": "step one"})
    assert agent_service_app._extract_reasoning_delta(chunk) == "step one"


def test_extract_reasoning_delta_from_reasoning_string() -> None:
    chunk = _Chunk(additional_kwargs={"reasoning": "thinking text"})
    assert agent_service_app._extract_reasoning_delta(chunk) == "thinking text"


def test_extract_reasoning_delta_from_reasoning_dict_summary() -> None:
    chunk = _Chunk(additional_kwargs={"reasoning": {"summary": "summed up"}})
    assert agent_service_app._extract_reasoning_delta(chunk) == "summed up"


def test_extract_reasoning_delta_from_content_reasoning_block() -> None:
    chunk = _Chunk(
        content=[
            {"type": "text", "text": "answer"},
            {"type": "reasoning", "text": "deep thought"},
        ]
    )
    assert agent_service_app._extract_reasoning_delta(chunk) == "deep thought"


def test_extract_reasoning_delta_returns_empty_without_reasoning() -> None:
    chunk = _Chunk(content="just an answer", additional_kwargs={"other": "x"})
    assert agent_service_app._extract_reasoning_delta(chunk) == ""


def test_extract_reasoning_delta_prefers_reasoning_content_over_reasoning() -> None:
    chunk = _Chunk(additional_kwargs={"reasoning_content": "primary", "reasoning": "secondary"})
    assert agent_service_app._extract_reasoning_delta(chunk) == "primary"


def test_emit_agent_reasoning_formats_reasoning_sse_event() -> None:
    request = SimpleNamespace(session_id="s-1", trace_id="t-1")
    frame = agent_service_app._emit_agent_reasoning(request, "thinking…")

    assert frame.startswith("event: reasoning\n")
    data = json.loads(frame.split("data: ", 1)[1].strip())
    assert data["session_id"] == "s-1"
    assert data["content"] == "thinking…"
