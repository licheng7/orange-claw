"""Tool argument validation middleware."""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from orange_agent.tools.tool_validation import validate_tool_args


class ToolArgumentValidationMiddleware(AgentMiddleware):
    """Validate tool-call arguments before a tool is executed."""

    tools: list[Any] = []

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        """Store the logger used to record validation failures."""

        self._logger = logger or logging.getLogger("orange_agent")

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler,
    ) -> ToolMessage | Command[Any]:
        """Validate the tool-call payload before dispatching to the tool."""

        tool = getattr(request, "tool", None)
        tool_call = getattr(request, "tool_call", {}) or {}
        tool_name = _tool_name(tool_call)
        if tool is None:
            return await handler(request)
        args_schema = getattr(tool, "args_schema", None)
        raw_args = _tool_args(tool_call)
        validated, error = validate_tool_args(
            tool_name=tool_name,
            args_schema=args_schema if isinstance(args_schema, type) else None,
            raw_args=raw_args,
        )
        if error is not None:
            self._logger.info("agent.tool.validation_failed tool=%s error=%s", tool_name, error)
            return ToolMessage(
                content=error,
                tool_call_id=_tool_call_id(tool_call) or tool_name,
                name=tool_name,
                status="error",
            )
        if validated is not None and hasattr(validated, "model_dump"):
            tool_call = {**tool_call, "args": validated.model_dump()}
            request = request.override(tool_call=tool_call)
        return await handler(request)


def _tool_name(tool_call: Any) -> str:
    """Return the tool name from a tool-call payload."""

    if isinstance(tool_call, dict):
        return str(tool_call.get("name", "")).strip() or "unknown"
    return "unknown"


def _tool_call_id(tool_call: Any) -> str:
    """Return the tool call ID from a tool-call payload."""

    if isinstance(tool_call, dict):
        return str(tool_call.get("id", "")).strip()
    return ""


def _tool_args(tool_call: Any) -> dict[str, Any]:
    """Return the tool-call args mapping or an empty mapping."""

    if not isinstance(tool_call, dict):
        return {}
    args = tool_call.get("args", tool_call.get("arguments", tool_call.get("input", {})))
    return args if isinstance(args, dict) else {}
