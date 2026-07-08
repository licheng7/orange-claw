"""Middleware for guarding DeepAgents task/subagent calls."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from copy import copy
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import Command

TASK_TOOL_NAME = "task"
TASK_FORBIDDEN_POLICY_MODES = frozenset(
    {"forbidden", "no_tools", "none", "direct_answer", "disabled"}
)
TASK_FORBIDDEN_ROUTE_MODES = frozenset({"rewrite_only", "clarify"})
TASK_GUARD_BLOCK_MESSAGE = (
    "当前任务契约不允许调用 SubAgent；请直接根据本轮输入回答。"
)
TASK_GUARD_MODEL_INSTRUCTION = (
    "Current task policy forbids SubAgent delegation. Do not call the task tool; "
    "answer directly from the current turn and already provided context."
)


class SubAgentTaskGuardMiddleware(AgentMiddleware):
    """Hide, block, and bound DeepAgents `task` tool invocations.

    The model-call hook removes the `task` tool when route or current-task metadata says
    tools are forbidden. The tool-call hook is a second line of defense: it blocks stale
    task calls under the same policy and applies timeout/retry protection when a task is
    allowed to run.
    """

    tools: list[Any] = []

    def __init__(
        self,
        *,
        timeout_seconds: float,
        retry_attempts: int,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store guard limits and diagnostics dependencies."""

        self._timeout_seconds = timeout_seconds
        self._retry_attempts = retry_attempts
        self._logger = logger or logging.getLogger("orange_agent")

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | AIMessage:
        """Remove the task tool from synchronous model calls when policy forbids it."""

        return handler(self._guarded_model_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        """Remove the task tool from asynchronous model calls when policy forbids it."""

        return await handler(self._guarded_model_request(request))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Block forbidden sync task calls and retry non-timeout sync failures."""

        blocked = self._blocked_task_message(request)
        if blocked is not None:
            return blocked
        if _tool_name_from_request(request) != TASK_TOOL_NAME:
            return handler(request)
        last_error: BaseException | None = None
        for attempt in range(1, self._retry_attempts + 2):
            try:
                return handler(request)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt > self._retry_attempts:
                    break
                self._log_retry(request, attempt=attempt, exc=exc)
        return self._error_message(request, last_error)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Block forbidden async task calls and apply timeout/retry protection."""

        blocked = self._blocked_task_message(request)
        if blocked is not None:
            return blocked
        if _tool_name_from_request(request) != TASK_TOOL_NAME:
            return await handler(request)
        last_error: BaseException | None = None
        for attempt in range(1, self._retry_attempts + 2):
            try:
                return await asyncio.wait_for(
                    handler(request),
                    timeout=self._timeout_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt > self._retry_attempts:
                    break
                self._log_retry(request, attempt=attempt, exc=exc)
        return self._error_message(request, last_error)

    def _guarded_model_request(self, request: ModelRequest) -> ModelRequest:
        """Return a request with `task` removed when delegation is not allowed."""

        if _task_allowed(request):
            return request
        tools = list(getattr(request, "tools", []) or [])
        filtered_tools = [tool for tool in tools if _tool_name(tool) != TASK_TOOL_NAME]
        if len(filtered_tools) == len(tools):
            return request
        self._logger.info(
            (
                "agent.middleware.subagent_task_guard.model_filter "
                "trace_id=%s session_id=%s policy_mode=%s route_mode=%s"
            ),
            _request_context_value(request, "trace_id") or "unknown",
            _request_context_value(request, "session_id") or "unknown",
            _current_task_tool_policy_mode(request),
            _route_mode(request),
        )
        tool_choice = getattr(request, "tool_choice", None)
        if _tool_choice_targets_task(tool_choice):
            tool_choice = None
        return _request_with_overrides(
            request,
            tools=filtered_tools,
            tool_choice=tool_choice,
            system_message=_append_system_instruction(
                getattr(request, "system_message", None),
                TASK_GUARD_MODEL_INSTRUCTION,
            ),
        )

    def _blocked_task_message(self, request: ToolCallRequest) -> ToolMessage | None:
        """Return an error ToolMessage when a task call violates current policy."""

        if _tool_name_from_request(request) != TASK_TOOL_NAME:
            return None
        if _task_allowed(request):
            return None
        self._logger.info(
            (
                "agent.middleware.subagent_task_guard.block "
                "trace_id=%s session_id=%s policy_mode=%s route_mode=%s"
            ),
            _request_context_value(request, "trace_id") or "unknown",
            _request_context_value(request, "session_id") or "unknown",
            _current_task_tool_policy_mode(request),
            _route_mode(request),
        )
        return ToolMessage(
            content=TASK_GUARD_BLOCK_MESSAGE,
            tool_call_id=_tool_call_id(request) or TASK_TOOL_NAME,
            name=TASK_TOOL_NAME,
            status="error",
        )

    def _error_message(
        self,
        request: ToolCallRequest,
        exc: BaseException | None,
    ) -> ToolMessage:
        """Return a stable tool error after all retry attempts are exhausted."""

        error_type = type(exc).__name__ if exc is not None else "UnknownError"
        self._logger.warning(
            (
                "agent.middleware.subagent_task_guard.failed "
                "trace_id=%s session_id=%s attempts=%s timeout_seconds=%s error_type=%s"
            ),
            _request_context_value(request, "trace_id") or "unknown",
            _request_context_value(request, "session_id") or "unknown",
            self._retry_attempts + 1,
            self._timeout_seconds,
            error_type,
        )
        return ToolMessage(
            content=(
                "SubAgent 调用失败或超时；请基于已有上下文直接回答，"
                f"或说明缺口。错误类型：{error_type}"
            ),
            tool_call_id=_tool_call_id(request) or TASK_TOOL_NAME,
            name=TASK_TOOL_NAME,
            status="error",
        )

    def _log_retry(
        self,
        request: ToolCallRequest,
        *,
        attempt: int,
        exc: BaseException,
    ) -> None:
        """Log one task retry decision with trace metadata."""

        self._logger.warning(
            (
                "agent.middleware.subagent_task_guard.retry "
                "trace_id=%s session_id=%s attempt=%s retry_attempts=%s "
                "timeout_seconds=%s error_type=%s"
            ),
            _request_context_value(request, "trace_id") or "unknown",
            _request_context_value(request, "session_id") or "unknown",
            attempt,
            self._retry_attempts,
            self._timeout_seconds,
            type(exc).__name__,
        )


def _task_allowed(request: Any) -> bool:
    """Return whether current runtime metadata allows task/SubAgent delegation."""

    policy_mode = _current_task_tool_policy_mode(request)
    if policy_mode in TASK_FORBIDDEN_POLICY_MODES:
        return False
    route_mode = _route_mode(request)
    return route_mode not in TASK_FORBIDDEN_ROUTE_MODES


def _current_task_tool_policy_mode(request: Any) -> str:
    """Return normalized current-task tool policy mode from request metadata."""

    return _request_context_value(request, "current_task_tool_policy_mode").lower()


def _route_mode(request: Any) -> str:
    """Return normalized graph or memory route mode from request metadata."""

    return (
        _request_context_value(request, "graph_route_mode")
        or _request_context_value(request, "memory_route_mode")
    ).lower()


def _request_context_value(request: Any, key: str) -> str:
    """Read one metadata value from model/tool request runtime containers."""

    for attr_name in ("runtime", "config", "metadata"):
        found = _value_from_candidate(getattr(request, attr_name, None), key, seen=set())
        if found is not None and str(found).strip():
            return str(found).strip()
    return ""


def _value_from_candidate(value: Any, key: str, *, seen: set[int]) -> Any:
    """Recursively read a key from mapping-like or object-like containers."""

    if value is None:
        return None
    value_id = id(value)
    if value_id in seen:
        return None
    seen.add(value_id)
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for nested_key in ("context", "configurable", "metadata", "config"):
            found = _value_from_candidate(value.get(nested_key), key, seen=seen)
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


def _tool_name_from_request(request: Any) -> str:
    """Return the tool-call name from a ToolCallRequest-like object."""

    tool_call = getattr(request, "tool_call", {}) or {}
    if isinstance(tool_call, dict):
        return str(tool_call.get("name", "")).strip()
    return ""


def _tool_call_id(request: Any) -> str:
    """Return the tool-call ID from a ToolCallRequest-like object."""

    tool_call = getattr(request, "tool_call", {}) or {}
    if isinstance(tool_call, dict):
        return str(tool_call.get("id", "")).strip()
    return ""


def _tool_name(tool: Any) -> str:
    """Return a stable model-visible tool name."""

    if isinstance(tool, dict):
        name = tool.get("name") or tool.get("type")
    else:
        name = getattr(tool, "name", getattr(tool, "__name__", ""))
    return str(name or "").strip()


def _tool_choice_targets_task(tool_choice: Any) -> bool:
    """Return whether tool_choice explicitly targets the task tool."""

    if isinstance(tool_choice, str):
        return tool_choice == TASK_TOOL_NAME
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        if isinstance(function, dict) and function.get("name") == TASK_TOOL_NAME:
            return True
        return tool_choice.get("name") == TASK_TOOL_NAME
    return False


def _request_with_overrides(request: ModelRequest, **overrides: Any) -> ModelRequest:
    """Return a request with overrides, supporting simple test doubles."""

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
    """Append a model-facing instruction to a system message."""

    if system_message is None:
        return SystemMessage(content=instruction)
    existing = _content_to_text(system_message.content).strip()
    content = f"{existing}\n\n{instruction}" if existing else instruction
    return SystemMessage(content=content)


def _content_to_text(content: Any) -> str:
    """Render system-message content into plain text."""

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
