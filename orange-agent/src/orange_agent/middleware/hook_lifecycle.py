"""DeepAgents middleware bridge for Orange lifecycle hooks."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from copy import copy
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from orange_agent.hooks import POST_TOOL_USE, PRE_TOOL_USE, HookContext, HookRunner


class HookLifecycleMiddleware(AgentMiddleware):
    """Run Orange lifecycle hooks around DeepAgents tool calls."""

    tools: list[Any] = []

    def __init__(
        self,
        hook_runner: HookRunner,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Store the hook runner used by pre/post tool hook stages."""

        self._hook_runner = hook_runner
        self._logger = logger or logging.getLogger("orange_agent")

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Run sync pre/post tool hooks around the downstream tool handler."""

        pre_result = self._run_pre_tool_hook(request)
        if not pre_result.allow:
            return self._pre_tool_error_message(request, pre_result)
        rewritten_request = self._request_from_pre_hook(request, pre_result)
        output = handler(rewritten_request)
        return self._run_post_tool_hook(rewritten_request, output)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run async pre/post tool hooks around the downstream tool handler."""

        pre_result = self._run_pre_tool_hook(request)
        if not pre_result.allow:
            return self._pre_tool_error_message(request, pre_result)
        rewritten_request = self._request_from_pre_hook(request, pre_result)
        output = await handler(rewritten_request)
        return self._run_post_tool_hook(rewritten_request, output)

    def _run_pre_tool_hook(self, request: ToolCallRequest) -> Any:
        """Run pre-tool hooks and return their normalized decision."""

        return self._hook_runner.run(
            HookContext(
                event=PRE_TOOL_USE,
                trace_id=_request_context_value(request, "trace_id"),
                session_id=_request_context_value(request, "session_id"),
                user_id=_request_context_value(request, "user_id"),
                payload={
                    "tool_name": _tool_name_from_request(request),
                    "args": _tool_args_from_request(request),
                    "tool_call": getattr(request, "tool_call", {}) or {},
                },
            )
        )

    def _pre_tool_error_message(
        self,
        request: ToolCallRequest,
        result: Any,
    ) -> ToolMessage:
        """Return a standardized ToolMessage for a denied pre-tool hook."""

        tool_name = _tool_name_from_request(request)
        self._logger.info(
            "agent.hook.pre_tool_use.denied trace_id=%s session_id=%s tool=%s reason=%s",
            _request_context_value(request, "trace_id") or "unknown",
            _request_context_value(request, "session_id") or "unknown",
            tool_name,
            result.reason,
        )
        return ToolMessage(
            content=result.message or "工具调用未通过 Hook 策略检查。",
            tool_call_id=_tool_call_id_from_request(request) or tool_name,
            name=tool_name,
            status="error",
        )

    def _request_from_pre_hook(
        self,
        request: ToolCallRequest,
        result: Any,
    ) -> ToolCallRequest:
        """Return a request with hook-rewritten args when a hook supplied them."""

        payload = getattr(result, "payload", None)
        if not isinstance(payload, dict) or "args" not in payload:
            return request
        args = payload.get("args")
        if not isinstance(args, dict):
            return request
        tool_call = getattr(request, "tool_call", {}) or {}
        if not isinstance(tool_call, dict):
            return request
        updated_tool_call = {**tool_call, "args": args}
        override = getattr(request, "override", None)
        if callable(override):
            return override(tool_call=updated_tool_call)
        copied = copy(request)
        copied.tool_call = updated_tool_call
        return copied

    def _run_post_tool_hook(
        self,
        request: ToolCallRequest,
        output: ToolMessage | Command[Any],
    ) -> ToolMessage | Command[Any]:
        """Return hook-replaced tool output when post-tool hooks supply one."""

        result = self._hook_runner.run(
            HookContext(
                event=POST_TOOL_USE,
                trace_id=_request_context_value(request, "trace_id"),
                session_id=_request_context_value(request, "session_id"),
                user_id=_request_context_value(request, "user_id"),
                payload={
                    "tool_name": _tool_name_from_request(request),
                    "args": _tool_args_from_request(request),
                    "tool_call": getattr(request, "tool_call", {}) or {},
                    "output": output,
                },
            )
        )
        if not result.allow:
            tool_name = _tool_name_from_request(request)
            return ToolMessage(
                content=result.message or "工具结果未通过 Hook 策略检查。",
                tool_call_id=_tool_call_id_from_request(request) or tool_name,
                name=tool_name,
                status="error",
            )
        if result.output is not None:
            self._logger.info(
                "agent.hook.post_tool_use.replaced trace_id=%s session_id=%s tool=%s reason=%s",
                _request_context_value(request, "trace_id") or "unknown",
                _request_context_value(request, "session_id") or "unknown",
                _tool_name_from_request(request),
                result.reason,
            )
            return result.output
        return output


def _tool_name_from_request(request: Any) -> str:
    """Return the tool name from a ToolCallRequest-like object."""

    tool_call = getattr(request, "tool_call", {}) or {}
    if isinstance(tool_call, dict):
        return str(tool_call.get("name") or "").strip() or "unknown"
    return "unknown"


def _tool_call_id_from_request(request: Any) -> str:
    """Return the tool-call id from a ToolCallRequest-like object."""

    tool_call = getattr(request, "tool_call", {}) or {}
    if isinstance(tool_call, dict):
        return str(tool_call.get("id") or "").strip()
    return ""


def _tool_args_from_request(request: Any) -> dict[str, Any]:
    """Return the tool-call args mapping from a ToolCallRequest-like object."""

    tool_call = getattr(request, "tool_call", {}) or {}
    if not isinstance(tool_call, dict):
        return {}
    args = tool_call.get("args", tool_call.get("arguments", tool_call.get("input", {})))
    return args if isinstance(args, dict) else {}


def _request_context_value(request: Any, key: str) -> str:
    """Read a string metadata value from request runtime/config/metadata containers."""

    for attr_name in ("runtime", "config", "metadata"):
        found = _value_from_candidate(getattr(request, attr_name, None), key, seen=set())
        if found is not None and str(found).strip():
            return str(found).strip()
    return ""


def _value_from_candidate(value: Any, key: str, *, seen: set[int]) -> Any:
    """Recursively read one key from mapping-like or object-like containers."""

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
