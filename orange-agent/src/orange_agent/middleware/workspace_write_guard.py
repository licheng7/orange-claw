"""Middleware that blocks workspace writes outside explicit workspace turns."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from orange_agent.workspace import normalize_workspace_mode, workspace_mode_allows_writes

WORKSPACE_TOOL_GUARD_MESSAGE = (
    "当前轮不是附件、交付物或编码任务，已拒绝写入 orange_workspace。"
)
WRITE_TOOL_NAMES = frozenset(
    {
        "write_file",
        "edit_file",
        "write_document",
        "edit_document",
        "write_todos",
    }
)


class WorkspaceWriteGuardMiddleware(AgentMiddleware):
    """Reject write tools unless runtime workspace mode explicitly permits writes."""

    tools: list[Any] = []

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        """Store the logger used for guard diagnostics."""

        self._logger = logger or logging.getLogger("orange_agent")

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Block synchronous write calls when the turn is not a workspace task."""

        blocked = self._blocked_message(request)
        if blocked is not None:
            return blocked
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> ToolMessage | Command[Any]:
        """Block asynchronous write calls when the turn is not a workspace task."""

        blocked = self._blocked_message(request)
        if blocked is not None:
            return blocked
        return await handler(request)

    def _blocked_message(self, request: ToolCallRequest) -> ToolMessage | None:
        """Return an error ToolMessage when a write violates workspace policy."""

        tool_call = getattr(request, "tool_call", {}) or {}
        tool_name = _tool_name(tool_call)
        args = _tool_args(tool_call)
        if tool_name not in WRITE_TOOL_NAMES:
            return None
        workspace_mode = _request_workspace_mode(request)
        if _workspace_write_allowed(workspace_mode):
            return None
        self._logger.info(
            (
                "agent.middleware.workspace_write_guard.block trace_id=%s tool=%s "
                "path=%s workspace_mode=%s"
            ),
            _request_trace_id(request),
            tool_name,
            _path_arg(args),
            workspace_mode or "",
        )
        return ToolMessage(
            content=WORKSPACE_TOOL_GUARD_MESSAGE,
            tool_call_id=_tool_call_id(tool_call) or tool_name,
            name=tool_name,
            status="error",
        )


def _request_trace_id(request: Any) -> str:
    """Read trace_id from a tool request or its runtime config."""

    for attr_name in ("runtime", "config", "metadata"):
        value = getattr(request, attr_name, None)
        trace_id = _value_from_candidate(value, "trace_id", seen=set())
        if trace_id:
            return str(trace_id).strip()
    return ""


def _request_workspace_mode(request: Any) -> str | None:
    """Return an explicit workspace mode from runtime metadata when present."""

    for attr_name in ("runtime", "config", "metadata"):
        value = getattr(request, attr_name, None)
        marker = _value_from_candidate(value, "workspace_mode", seen=set())
        if marker is not None:
            return normalize_workspace_mode(marker)
    return None


def _workspace_write_allowed(workspace_mode: str | None) -> bool:
    """Return whether missing or explicit workspace mode permits file persistence."""

    if workspace_mode is None:
        return True
    return workspace_mode_allows_writes(workspace_mode)


def _value_from_candidate(value: Any, key: str, *, seen: set[int]) -> Any:
    """Read a runtime metadata value from mapping-like values or nested attributes."""

    if value is None:
        return None
    value_id = id(value)
    if value_id in seen:
        return None
    seen.add(value_id)
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for nested_key in ("configurable", "metadata", "context", "config"):
            nested = value.get(nested_key)
            found = _value_from_candidate(nested, key, seen=seen)
            if found is not None:
                return found
    for attr_name in ("context", "config", "metadata"):
        nested = getattr(value, attr_name, None)
        found = _value_from_candidate(nested, key, seen=seen)
        if found is not None:
            return found
    return None


def _tool_name(tool_call: Any) -> str:
    """Return the tool name from a tool-call payload."""

    if isinstance(tool_call, dict):
        return str(tool_call.get("name", "")).strip()
    return ""


def _tool_call_id(tool_call: Any) -> str:
    """Return the tool call ID from a tool-call payload."""

    if isinstance(tool_call, dict):
        return str(tool_call.get("id", "")).strip()
    return ""


def _tool_args(tool_call: Any) -> dict[str, Any]:
    """Return the tool-call args mapping, decoding JSON strings when needed."""

    if not isinstance(tool_call, dict):
        return {}
    raw_args = tool_call.get("args", tool_call.get("arguments", tool_call.get("input", {})))
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _path_arg(args: dict[str, Any]) -> str:
    """Return the most common path argument used by document and file tools."""

    for key in ("path", "file_path", "filename", "name"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""
