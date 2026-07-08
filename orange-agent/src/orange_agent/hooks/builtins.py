"""Built-in lifecycle hooks used by Orange Agent production guardrails."""

from __future__ import annotations

import re
from copy import copy
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import ToolMessage

from orange_agent.hooks.contracts import (
    BEFORE_FINAL_ANSWER,
    POST_TOOL_USE,
    POST_TURN,
    PRE_TOOL_USE,
    USER_PROMPT_SUBMIT,
    HookContext,
    HookResult,
)

_DEFAULT_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\b(api[_-]?key|secret|password|token)\b\s*[:=]\s*['\"]?[A-Za-z0-9._\-]{16,}"
    ),
)
_URL_ARG_KEYS = frozenset({"url", "uri", "href", "link", "endpoint"})
_PATH_ARG_KEYS = frozenset({"path", "file", "filename", "filepath", "workspace_path"})
_DEFAULT_BLOCKED_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
_SCHEDULED_TASK_TOOL_NAMES = frozenset(
    {
        "create_scheduled_task",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "list_scheduled_tasks",
    }
)
_FUTURE_ACTION_MARKERS = (
    "提醒",
    "叫我",
    "通知我",
    "闹钟",
    "定时",
    "计时",
    "倒计时",
    "remind",
    "reminder",
    "alarm",
    "timer",
    "schedule",
)
_FUTURE_TIME_MARKERS = (
    "秒",
    "分钟",
    "小时",
    "天后",
    "后",
    "明天",
    "后天",
    "下周",
    "下个月",
    "今晚",
    "早上",
    "上午",
    "中午",
    "下午",
    "晚上",
    "点",
    ":",
    "am",
    "pm",
)
_SCHEDULED_TASK_MISSING_TOOL_MESSAGE = (
    "本轮没有成功调用定时任务工具，因此我不能确认提醒已经创建。"
    "请重新发送提醒请求，我会在工具返回成功后再确认。"
)


class UserPromptSubmitHook:
    """Validate and annotate the raw user prompt before graph execution starts."""

    event = USER_PROMPT_SUBMIT

    def __init__(
        self,
        *,
        enabled: bool,
        max_chars: int | None,
        sensitive_block_enabled: bool,
    ) -> None:
        """Store prompt limits and sensitive-pattern enforcement mode."""

        self._enabled = enabled
        self._max_chars = max_chars
        self._sensitive_block_enabled = sensitive_block_enabled

    def run(self, context: HookContext) -> HookResult:
        """Reject oversized prompts and optionally block obvious secret submissions."""

        if not self._enabled:
            return HookResult()
        message = str(context.payload.get("message") or "").strip()
        if not message:
            return HookResult.deny(
                reason="empty_prompt",
                message="请输入要处理的问题或任务。",
            )
        if self._max_chars is not None and len(message) > self._max_chars:
            return HookResult.deny(
                reason="prompt_too_long",
                message=f"本次输入过长，已超过 {self._max_chars} 字符限制，请拆分后重试。",
            )
        if any(pattern.search(message) for pattern in _DEFAULT_SECRET_PATTERNS):
            if self._sensitive_block_enabled:
                return HookResult.deny(
                    reason="sensitive_prompt_detected",
                    message="检测到疑似密钥或敏感凭据，请移除后再提交。",
                )
            return HookResult(
                metadata={"sensitive_prompt_detected": True},
                reason="sensitive_prompt_observed",
            )
        return HookResult()


class PreToolUseHook:
    """Apply generic tool-call guardrails before a tool is dispatched."""

    event = PRE_TOOL_USE

    def __init__(
        self,
        *,
        enabled: bool,
        blocked_tool_names: set[str],
        blocked_hosts: set[str],
    ) -> None:
        """Store deny-list settings used by generic tool preflight checks."""

        self._enabled = enabled
        self._blocked_tool_names = {name.strip() for name in blocked_tool_names if name.strip()}
        self._blocked_hosts = {host.lower() for host in blocked_hosts if host.strip()}

    def run(self, context: HookContext) -> HookResult:
        """Deny disabled tools, unsafe URLs, and malformed path-like arguments."""

        if not self._enabled:
            return HookResult()
        tool_name = str(context.payload.get("tool_name") or "").strip()
        if tool_name in self._blocked_tool_names:
            return HookResult.deny(
                reason="blocked_tool",
                message=f"工具 {tool_name} 已被当前 Hook 策略禁用。",
            )
        args = context.payload.get("args")
        if not isinstance(args, dict):
            return HookResult()
        unsafe = _unsafe_argument_reason(args, blocked_hosts=self._blocked_hosts)
        if unsafe:
            return HookResult.deny(reason=unsafe, message="工具参数未通过安全检查。")
        return HookResult()


class PostToolUseHook:
    """Normalize and bound tool results before they return to the model."""

    event = POST_TOOL_USE

    def __init__(self, *, enabled: bool, max_chars: int | None) -> None:
        """Store output normalization switches and length bounds."""

        self._enabled = enabled
        self._max_chars = max_chars

    def run(self, context: HookContext) -> HookResult:
        """Trim oversized ToolMessage content while preserving metadata fields."""

        if not self._enabled or self._max_chars is None:
            return HookResult()
        output = context.payload.get("output")
        if not isinstance(output, ToolMessage):
            return HookResult()
        content = output.content
        if not isinstance(content, str) or len(content) <= self._max_chars:
            return HookResult()
        trimmed = (
            content[: self._max_chars]
            + f"\n\n[工具输出已由 PostToolUseHook 截断，原始字符数={len(content)}]"
        )
        return HookResult.replace_output(
            _tool_message_with_content(output, trimmed),
            reason="tool_output_truncated",
        )


class BeforeFinalAnswerHook:
    """Run final answer checks before a completed turn is finalized."""

    event = BEFORE_FINAL_ANSWER

    def __init__(self, *, enabled: bool) -> None:
        """Store whether final-answer validation is active."""

        self._enabled = enabled

    def run(self, context: HookContext) -> HookResult:
        """Fail closed for empty answers and unexecuted scheduled-task claims."""

        if not self._enabled:
            return HookResult()
        answer = str(context.payload.get("answer") or "").strip()
        if not answer:
            return HookResult.deny(
                reason="empty_final_answer",
                message="当前回复为空，请重新生成或说明缺口。",
            )
        if _requires_scheduled_task_tool(context) and not _has_scheduled_task_tool_call(context):
            return HookResult.deny(
                reason="scheduled_task_tool_missing",
                message=_SCHEDULED_TASK_MISSING_TOOL_MESSAGE,
            )
        return HookResult()


class PostTurnHook:
    """Annotate completed turns before asynchronous memory/eval side effects run."""

    event = POST_TURN

    def __init__(self, *, enabled: bool) -> None:
        """Store whether post-turn hook annotations are active."""

        self._enabled = enabled

    def run(self, context: HookContext) -> HookResult:
        """Return metadata for downstream logs without blocking memory persistence."""

        if not self._enabled:
            return HookResult()
        return HookResult(
            metadata={
                "agent_output_chars": len(str(context.payload.get("agent_output") or "")),
                "tool_call_count": len(context.payload.get("tool_calls") or []),
                "runtime_event_count": len(context.payload.get("runtime_events") or []),
            }
        )


def _unsafe_argument_reason(args: dict[str, Any], *, blocked_hosts: set[str]) -> str:
    """Return the first generic safety issue found in nested tool arguments."""

    for key, value in _walk_arg_items(args):
        key_lower = key.lower()
        if isinstance(value, str) and "\x00" in value:
            return "nul_byte_argument"
        if key_lower in _URL_ARG_KEYS and isinstance(value, str):
            reason = _unsafe_url_reason(value, blocked_hosts=blocked_hosts)
            if reason:
                return reason
        if key_lower in _PATH_ARG_KEYS and isinstance(value, str):
            if value.strip().lower().startswith("file://"):
                return "file_url_path_argument"
    return ""


def _requires_scheduled_task_tool(context: HookContext) -> bool:
    """Return whether this final answer must be backed by a scheduled-task tool call."""

    message = str(context.payload.get("message") or "").strip().lower()
    if not any(marker in message for marker in _FUTURE_ACTION_MARKERS):
        return False
    return any(marker in message for marker in _FUTURE_TIME_MARKERS)


def _has_scheduled_task_tool_call(context: HookContext) -> bool:
    """Return whether runtime captured a scheduled-task tool invocation this turn."""

    tool_calls = context.payload.get("tool_calls")
    if not isinstance(tool_calls, list):
        return False
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or "").strip()
        if name in _SCHEDULED_TASK_TOOL_NAMES:
            return True
    return False


def _walk_arg_items(value: Any, *, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten mapping/list tool arguments into key-value pairs for inspection."""

    if isinstance(value, dict):
        items: list[tuple[str, Any]] = []
        for key, nested in value.items():
            text_key = str(key)
            full_key = f"{prefix}.{text_key}" if prefix else text_key
            items.extend(_walk_arg_items(nested, prefix=full_key))
        return items
    if isinstance(value, list):
        items = []
        for index, nested in enumerate(value):
            full_key = f"{prefix}.{index}" if prefix else str(index)
            items.extend(_walk_arg_items(nested, prefix=full_key))
        return items
    leaf_key = prefix.rsplit(".", 1)[-1] if prefix else ""
    return [(leaf_key, value)]


def _unsafe_url_reason(value: str, *, blocked_hosts: set[str]) -> str:
    """Return a deny reason for unsupported or locally-targeted URLs."""

    parsed = urlparse(value.strip())
    if parsed.scheme == "file":
        return "file_url_argument"
    if parsed.scheme not in {"", "http", "https"}:
        return "unsupported_url_scheme"
    host = (parsed.hostname or "").lower()
    if host and host in blocked_hosts:
        return "blocked_url_host"
    return ""


def _tool_message_with_content(message: ToolMessage, content: str) -> ToolMessage:
    """Return a ToolMessage copy with replaced content across LangChain versions."""

    model_copy = getattr(message, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"content": content})
    copied = copy(message)
    copied.content = content
    return copied


def default_blocked_hosts() -> set[str]:
    """Return the default host deny-list for generic URL tool arguments."""

    return set(_DEFAULT_BLOCKED_HOSTS)
