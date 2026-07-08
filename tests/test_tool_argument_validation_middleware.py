from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel, Field

from orange_agent.middleware.tool_argument_validation import ToolArgumentValidationMiddleware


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

    def override(self, **overrides: Any) -> "FakeToolCallRequest":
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
