"""Route-aware model-call middleware for suppressing tools on non-action routes."""

from __future__ import annotations

import logging
from copy import copy
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from orange_agent.workspace import normalize_workspace_mode, workspace_mode_allows_writes

NO_TOOL_ROUTE_MODES = frozenset({"rewrite_only", "clarify"})
NO_TOOL_POLICY_MODES = frozenset(
    {"forbidden", "no_tools", "none", "direct_answer", "disabled"}
)
ROUTE_TOOL_POLICY_INSTRUCTION = (
    "This turn has been classified as a rewrite-only or clarification response path. "
    "Do not call tools. Answer directly from the current user message and any "
    "context already present in the messages."
)
CURRENT_TASK_NO_TOOL_POLICY_INSTRUCTION = (
    "The current task contract says tools are forbidden for this turn. Do not call "
    "tools or subagents; answer directly from the latest user input and provided context."
)


class RouteToolPolicyMiddleware(AgentMiddleware):
    """Remove model tools only for routes that explicitly cannot perform actions."""

    tools: list[Any] = []

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        """Store the logger used for route-tool policy diagnostics."""

        self._logger = logger or logging.getLogger("orange_agent")

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler,
    ) -> ModelResponse | AIMessage:
        """Apply route-aware tool suppression before a synchronous model call."""

        return handler(self._guarded_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler,
    ) -> ModelResponse | AIMessage:
        """Apply route-aware tool suppression before an asynchronous model call."""

        return await handler(self._guarded_request(request))

    def _guarded_request(self, request: ModelRequest) -> ModelRequest:
        """Return a no-tool request when route metadata forbids action/tool work."""

        route_mode = _request_context_value(request, "graph_route_mode") or (
            _request_context_value(request, "memory_route_mode")
        )
        policy_mode = _request_context_value(
            request,
            "current_task_tool_policy_mode",
        ).lower()
        route_forbids_tools = route_mode in NO_TOOL_ROUTE_MODES
        policy_forbids_tools = policy_mode in NO_TOOL_POLICY_MODES
        if not route_forbids_tools and not policy_forbids_tools:
            return request
        workspace_mode = normalize_workspace_mode(
            _request_context_value(request, "workspace_mode")
        )
        if route_forbids_tools and workspace_mode_allows_writes(workspace_mode):
            return request
        tools = list(getattr(request, "tools", []) or [])
        if not tools and getattr(request, "tool_choice", None) is None:
            return request
        metadata = _request_log_metadata(request)
        self._logger.info(
            (
                "agent.middleware.route_tool_policy.no_tools "
                "trace_id=%s session_id=%s route_mode=%s policy_mode=%s "
                "workspace_mode=%s removed_tools_count=%s removed_tools=%s"
            ),
            metadata["trace_id"],
            metadata["session_id"],
            route_mode,
            policy_mode,
            workspace_mode,
            len(tools),
            _tool_names(tools),
        )
        instruction = (
            CURRENT_TASK_NO_TOOL_POLICY_INSTRUCTION
            if policy_forbids_tools
            else ROUTE_TOOL_POLICY_INSTRUCTION
        )
        return _request_with_overrides(
            request,
            tools=[],
            tool_choice=None,
            system_message=_append_system_instruction(
                getattr(request, "system_message", None),
                instruction,
            ),
        )


def _request_context_value(request: Any, key: str) -> str:
    """Return a string value from model request runtime/config/metadata containers."""

    for attr_name in ("runtime", "config", "metadata"):
        value = _value_from_candidate(getattr(request, attr_name, None), key, seen=set())
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _value_from_candidate(value: Any, key: str, *, seen: set[int]) -> Any:
    """Recursively read a key from mapping-like or object-like runtime metadata."""

    if value is None:
        return None
    value_id = id(value)
    if value_id in seen:
        return None
    seen.add(value_id)
    if isinstance(value, dict):
        direct = value.get(key)
        if direct is not None:
            return direct
        for nested_key in ("context", "configurable", "metadata", "config"):
            nested = value.get(nested_key)
            found = _value_from_candidate(nested, key, seen=seen)
            if found is not None:
                return found
        return None
    direct = getattr(value, key, None)
    if direct is not None:
        return direct
    for attr_name in ("context", "config", "metadata"):
        found = _value_from_candidate(getattr(value, attr_name, None), key, seen=seen)
        if found is not None:
            return found
    return None


def _request_log_metadata(request: Any) -> dict[str, str]:
    """Return trace and session identifiers for route-tool policy logs."""

    return {
        "trace_id": _request_context_value(request, "trace_id") or "unknown",
        "session_id": _request_context_value(request, "session_id") or "unknown",
    }


def _tool_names(tools: list[Any]) -> list[str]:
    """Return stable tool names for diagnostics without inspecting schemas."""

    names: list[str] = []
    for tool in tools:
        if isinstance(tool, dict):
            name = tool.get("name") or tool.get("type")
        else:
            name = getattr(tool, "name", getattr(tool, "__name__", ""))
        text = str(name or "").strip()
        names.append(text or type(tool).__name__)
    return names


def _request_with_overrides(request: ModelRequest, **overrides: Any) -> ModelRequest:
    """Return a request with overrides, supporting tests that use simple objects."""

    override = getattr(request, "override", None)
    if callable(override):
        return override(**overrides)
    copied = copy(request)
    for key, value in overrides.items():
        setattr(copied, key, value)
    return copied


def _append_system_instruction(
    system_message: SystemMessage | None,
    instruction: str,
) -> SystemMessage:
    """Return a system message with an extra direct-answer instruction appended."""

    if system_message is None:
        return SystemMessage(content=instruction)
    existing_text = _stringify_content(system_message.content).strip()
    content = f"{existing_text}\n\n{instruction}" if existing_text else instruction
    return SystemMessage(content=content)


def _stringify_content(content: Any) -> str:
    """Render system-message content into plain text for instruction appending."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return "" if content is None else str(content)
