"""Tests for the tool-failure experience injection middleware and its wiring."""

import pytest
from langchain_core.messages import ToolMessage
from orange_agent.config import AgentConfig
from orange_agent.middleware.experience_retry import (
    ToolFailureExperienceMiddleware,
    _render_guidance,
)


def _build_experience_retry_middleware(config):
    """Import the builder lazily so middleware behavior tests stay decoupled.

    The builder lives in orange_agent.agent, whose import chain pulls in the outer graph
    runtime. Importing it lazily keeps the behavior tests collectible even if an
    unrelated runtime module is mid-edit, isolating the wiring tests' dependency.
    """

    from orange_agent.agent import _build_experience_retry_middleware as builder

    return builder(config)


class FakeExperienceMemory:
    """Async experience memory stub recording retrieve_for_error calls."""

    def __init__(self, lessons=None, error=None) -> None:
        """Store the lessons to return or an exception to raise."""

        self.lessons = lessons or []
        self.error = error
        self.calls = []

    async def retrieve_for_error(self, **kwargs):
        """Record the call and return the scripted lessons or raise."""

        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.lessons


class FakeRequest:
    """Minimal ToolCallRequest stand-in carrying tool_call and runtime metadata."""

    def __init__(self, name="execute", user_id="user-1", session_id="abc") -> None:
        """Build a request with the identity context the middleware reads."""

        self.tool_call = {"name": name, "id": "call-1"}
        self.runtime = {"configurable": {"user_id": user_id, "session_id": session_id}}


def _error_message(content="boom") -> ToolMessage:
    """Return an error-status ToolMessage."""

    return ToolMessage(content=content, tool_call_id="call-1", name="execute", status="error")


def _success_message(content="ok") -> ToolMessage:
    """Return a success-status ToolMessage."""

    return ToolMessage(content=content, tool_call_id="call-1", name="execute", status="success")


def _handler(result):
    """Return an async handler that yields the provided result."""

    async def handler(_request):
        return result

    return handler


@pytest.mark.asyncio
async def test_error_result_augmented_with_lessons() -> None:
    memory = FakeExperienceMemory(
        lessons=[{"scenario": "写文件失败", "lesson": "路径越界", "guidance": "改用相对路径"}]
    )
    middleware = ToolFailureExperienceMiddleware(enabled=True, experience_memory=memory)

    result = await middleware.awrap_tool_call(FakeRequest(), _handler(_error_message("boom")))

    assert "boom" in result.content
    assert "历史经验提示" in result.content
    assert "改用相对路径" in result.content
    assert result.status == "error"
    assert len(memory.calls) == 1
    assert memory.calls[0]["user_id"] == "user-1"
    assert memory.calls[0]["session_id"] == "abc"


@pytest.mark.asyncio
async def test_success_result_passes_through_without_retrieval() -> None:
    memory = FakeExperienceMemory(lessons=[{"lesson": "x"}])
    middleware = ToolFailureExperienceMiddleware(enabled=True, experience_memory=memory)

    result = await middleware.awrap_tool_call(FakeRequest(), _handler(_success_message("ok")))

    assert result.content == "ok"
    assert memory.calls == []


@pytest.mark.asyncio
async def test_error_result_unchanged_when_no_lessons() -> None:
    memory = FakeExperienceMemory(lessons=[])
    middleware = ToolFailureExperienceMiddleware(enabled=True, experience_memory=memory)

    result = await middleware.awrap_tool_call(FakeRequest(), _handler(_error_message("boom")))

    assert result.content == "boom"
    assert len(memory.calls) == 1


@pytest.mark.asyncio
async def test_disabled_middleware_is_passthrough() -> None:
    memory = FakeExperienceMemory(lessons=[{"lesson": "x"}])
    middleware = ToolFailureExperienceMiddleware(enabled=False, experience_memory=memory)

    result = await middleware.awrap_tool_call(FakeRequest(), _handler(_error_message("boom")))

    assert result.content == "boom"
    assert memory.calls == []


@pytest.mark.asyncio
async def test_none_experience_memory_disables_middleware() -> None:
    middleware = ToolFailureExperienceMiddleware(enabled=True, experience_memory=None)

    result = await middleware.awrap_tool_call(FakeRequest(), _handler(_error_message("boom")))

    assert result.content == "boom"


@pytest.mark.asyncio
async def test_retrieval_failure_is_swallowed() -> None:
    memory = FakeExperienceMemory(error=RuntimeError("milvus down"))
    middleware = ToolFailureExperienceMiddleware(enabled=True, experience_memory=memory)

    result = await middleware.awrap_tool_call(FakeRequest(), _handler(_error_message("boom")))

    assert result.content == "boom"
    assert result.status == "error"


@pytest.mark.asyncio
async def test_missing_identity_skips_retrieval() -> None:
    memory = FakeExperienceMemory(lessons=[{"lesson": "x"}])
    middleware = ToolFailureExperienceMiddleware(enabled=True, experience_memory=memory)
    request = FakeRequest(user_id="", session_id="")

    result = await middleware.awrap_tool_call(request, _handler(_error_message("boom")))

    assert result.content == "boom"
    assert memory.calls == []


def test_render_guidance_skips_empty_entries() -> None:
    rendered = _render_guidance([{"lesson": "用更窄的重试范围"}, {}, "not-a-dict"])

    assert "用更窄的重试范围" in rendered
    assert rendered.count("1.") == 1


def _agent_config(**experience_overrides) -> AgentConfig:
    """Return an AgentConfig with Milvus enabled and experience overrides applied."""

    return AgentConfig(
        provider_name="p",
        api_key="k",
        base_url="https://example.test/v1",
        model="m",
        milvus={"enabled": True},
        embedding={"dimension": 3},
        memory={"experience": {"enabled": True, **experience_overrides}},
    )


def test_builder_returns_none_when_injection_disabled() -> None:
    config = _agent_config(tool_failure_injection_enabled=False)
    assert _build_experience_retry_middleware(config) is None


def test_builder_returns_none_when_milvus_disabled() -> None:
    config = AgentConfig(
        provider_name="p",
        api_key="k",
        base_url="https://example.test/v1",
        model="m",
        milvus={"enabled": False},
        memory={"experience": {"enabled": True, "tool_failure_injection_enabled": True}},
    )
    assert _build_experience_retry_middleware(config) is None


def test_builder_returns_middleware_when_enabled() -> None:
    config = _agent_config(tool_failure_injection_enabled=True)
    middleware = _build_experience_retry_middleware(config)
    assert isinstance(middleware, ToolFailureExperienceMiddleware)
