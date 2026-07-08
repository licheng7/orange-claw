"""Middleware that augments failed tool results with relevant experience lessons.

This fills the in-run gap left by the service-layer error retry. When a tool call
returns an ``error`` ToolMessage — the common in-run failure that LangChain feeds back
to the model rather than raising — this middleware deterministically retrieves matching
experience lessons and appends them to the tool result as guidance, so the model can
self-correct on its next step without the failure having to escalate into a whole-run
crash (which is what the service-layer ``retrieve_for_error`` net already covers).

The two mechanisms are complementary and cover disjoint error classes:
- in-run tool failure (error ToolMessage) -> this middleware (model still running)
- whole-run crash (raised exception)       -> service-layer retry net (model stopped)
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.types import Command

logger = logging.getLogger("orange_agent")

_GUIDANCE_HEADER = (
    "【历史经验提示】检测到工具失败，以下是过往类似失败的可复用经验，请据此调整后再重试："
)


class ToolFailureExperienceMiddleware(AgentMiddleware):
    """Append relevant experience lessons to failed tool results for in-run recovery."""

    tools: list[Any] = []

    def __init__(
        self,
        *,
        enabled: bool,
        experience_memory: Any | None,
        max_lessons: int = 3,
        logger_override: logging.Logger | None = None,
    ) -> None:
        """Create the middleware, disabling itself when no experience memory is available.

        ``enabled`` reflects the config opt-in; the middleware additionally no-ops when
        ``experience_memory`` is ``None`` (experience memory or Milvus disabled), so the
        wrap hook stays a transparent pass-through in every degraded configuration.
        """

        if max_lessons < 1:
            raise ValueError("max_lessons must be >= 1.")
        self._enabled = bool(enabled) and experience_memory is not None
        self._experience_memory = experience_memory
        self._max_lessons = max_lessons
        self._logger = logger_override or logger

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run the tool, then enrich an error result with experience lessons.

        Only ``error``-status ToolMessages are touched; successful results, Command
        returns, and raised exceptions pass through unchanged (raised exceptions are
        owned by the service-layer retry net). Any failure inside lesson retrieval is
        swallowed so this middleware can never turn a tool result into a hard error.
        """

        result = await handler(request)
        if not self._enabled:
            return result
        if not isinstance(result, ToolMessage) or getattr(result, "status", None) != "error":
            return result
        try:
            return await self._augment_failed_result(request, result)
        except Exception:  # noqa: BLE001
            self._logger.warning(
                "agent.middleware.experience_retry.failed tool=%s",
                _tool_call_name(request),
                exc_info=True,
            )
            return result

    async def _augment_failed_result(
        self,
        request: Any,
        result: ToolMessage,
    ) -> ToolMessage:
        """Retrieve lessons for the failed tool and return an augmented ToolMessage."""

        user_id = _request_context_value(request, "user_id")
        session_id = _request_context_value(request, "session_id")
        if not user_id or not session_id:
            return result
        tool_name = _tool_call_name(request)
        error_message = _tool_message_text(result)
        lessons = await self._experience_memory.retrieve_for_error(
            user_id=user_id,
            session_id=session_id,
            user_message="",
            error_message=f"工具 {tool_name} 调用失败：{error_message}",
            runtime_events=[],
            top_k=self._max_lessons,
        )
        if not lessons:
            return result
        guidance = _render_guidance(lessons[: self._max_lessons])
        self._logger.info(
            "agent.middleware.experience_retry.injected tool=%s user=%s session=%s lessons=%s",
            tool_name,
            user_id,
            session_id,
            len(lessons),
        )
        augmented = f"{_tool_message_text(result)}\n\n{guidance}"
        return result.model_copy(update={"content": augmented})


def _render_guidance(lessons: list[dict[str, Any]]) -> str:
    """Render retrieved lessons into a compact guidance block for the model."""

    lines = [_GUIDANCE_HEADER]
    for index, lesson in enumerate(lessons, start=1):
        if not isinstance(lesson, dict):
            continue
        scenario = str(lesson.get("scenario", "")).strip()
        guidance = str(lesson.get("guidance", "")).strip()
        text = str(lesson.get("lesson", "")).strip()
        parts = [part for part in (scenario, text, guidance) if part]
        if not parts:
            continue
        lines.append(f"{index}. " + " | ".join(parts))
    return "\n".join(lines)


def _tool_message_text(result: ToolMessage) -> str:
    """Return the textual content of a ToolMessage, flattening list content."""

    content = getattr(result, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def _tool_call_name(request: Any) -> str:
    """Return the tool name from a ToolCallRequest, defaulting to ``unknown``."""

    tool_call = getattr(request, "tool_call", {}) or {}
    if isinstance(tool_call, dict):
        return str(tool_call.get("name", "unknown")) or "unknown"
    return "unknown"


def _request_context_value(request: Any, key: str) -> str:
    """Read one identity value (user_id/session_id) from request runtime metadata."""

    for attr_name in ("runtime", "config", "metadata"):
        candidate = getattr(request, attr_name, None)
        value = _mapping_lookup(candidate, key)
        if value:
            return value
        for nested_name in ("context", "config", "metadata"):
            nested = getattr(candidate, nested_name, None)
            value = _mapping_lookup(nested, key)
            if value:
                return value
    return ""


def _mapping_lookup(value: Any, key: str) -> str:
    """Read a direct or ``configurable``-nested key from mapping-like metadata."""

    if not isinstance(value, dict):
        return ""
    direct = value.get(key)
    if direct:
        return str(direct)
    configurable = value.get("configurable")
    if isinstance(configurable, dict) and configurable.get(key):
        return str(configurable[key])
    return ""
