from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from orange_agent.middleware.tool_argument_validation import ToolArgumentValidationMiddleware
from orange_agent.scheduled_task_tools import CreateScheduledTaskArgs
from pydantic import BaseModel, Field


class DemoArgs(BaseModel):
    """Minimal tool args schema for middleware validation tests."""

    query: str = Field(min_length=1)


@dataclass
class FakeTool:
    """Minimal tool double exposing the args schema property."""

    args_schema: type[BaseModel] | None


@dataclass
class FakeToolCallRequest:
    """Minimal tool-call request double for middleware tests."""

    tool_call: dict[str, Any]
    tool: Any

    def override(self, **overrides: Any) -> FakeToolCallRequest:
        """Return a copy with updated tool-call payload."""

        return FakeToolCallRequest(
            tool_call=overrides.get("tool_call", self.tool_call),
            tool=overrides.get("tool", self.tool),
        )


@pytest.mark.asyncio
async def test_tool_argument_validation_middleware_blocks_invalid_args() -> None:
    middleware = ToolArgumentValidationMiddleware()
    request = FakeToolCallRequest(
        tool_call={"name": "demo", "id": "call-1", "args": {"query": ""}},
        tool=FakeTool(args_schema=DemoArgs),
    )

    async def handler(unused_request: Any) -> Any:
        return unused_request

    result = await middleware.awrap_tool_call(request, handler)

    assert getattr(result, "status", "") == "error"
    assert "args validation failed" in str(getattr(result, "content", ""))


@pytest.mark.asyncio
async def test_tool_argument_validation_middleware_allows_valid_args() -> None:
    middleware = ToolArgumentValidationMiddleware()
    request = FakeToolCallRequest(
        tool_call={"name": "demo", "id": "call-1", "args": {"query": "ok"}},
        tool=FakeTool(args_schema=DemoArgs),
    )

    async def handler(unused_request: Any) -> Any:
        return unused_request

    result = await middleware.awrap_tool_call(request, handler)

    assert isinstance(result, FakeToolCallRequest)
    assert result.tool_call["args"] == {"query": "ok"}


@pytest.mark.asyncio
async def test_tool_argument_validation_middleware_coerces_stringified_recurrence_rule() -> None:
    """Verify scheduled-task recurrence rules accept JSON object strings."""

    middleware = ToolArgumentValidationMiddleware()
    request = FakeToolCallRequest(
        tool_call={
            "name": "create_scheduled_task",
            "id": "call-2",
            "args": {
                "task_content": "工作日晚9点半提醒我打车",
                "schedule_type": "recurring",
                "first_fire_at": "2026-06-13T16:00:00+08:00",
                "recurrence_kind": "weekly",
                "recurrence_rule": '{"days_of_week": [1, 2, 3, 4, 5], "hour": 21, "minute": 30}',
            },
        },
        tool=FakeTool(args_schema=CreateScheduledTaskArgs),
    )

    async def handler(unused_request: Any) -> Any:
        return unused_request

    result = await middleware.awrap_tool_call(request, handler)

    assert isinstance(result, FakeToolCallRequest)
    assert result.tool_call["args"]["recurrence_rule"] == {
        "days_of_week": [1, 2, 3, 4, 5],
        "hour": 21,
        "minute": 30,
    }
