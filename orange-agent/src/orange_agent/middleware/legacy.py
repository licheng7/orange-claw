"""DeepAgents middleware for execution logging."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command, interrupt

from orange_agent.cancellation import AgentRunCanceled
from orange_agent.config import (
    DEFAULT_SAFE_SHELL_COMMAND_ALLOWLIST,
    AgentSandboxConfig,
    AgentShellAuditConfig,
)
from orange_agent.prompts.audit import (
    render_shell_audit_system_prompt,
    render_shell_audit_user_prompt,
)
from orange_agent.workspace import (
    WORKSPACE_MODE_NONE,
    UserWorkspaceError,
    UserWorkspaceManager,
    normalize_workspace_mode,
    workspace_mode_allows_writes,
)

WEB_RESEARCH_TOOL_NAMES = frozenset(
    {
        "web_search",
        "web_extractor",
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
    }
)

WEB_TOOL_FINAL_ANSWER_INSTRUCTION = (
    "You have already used the available web research tools for this user turn. "
    "Do not call any more tools. Answer directly using the evidence already present "
    "in the conversation. If the available evidence is insufficient, say exactly "
    "what is missing instead of searching or extracting again."
)
TOOL_VALIDATION_FINAL_ANSWER_INSTRUCTION = (
    "A tool has repeatedly rejected the same arguments for this user turn. "
    "Do not call that tool again. Answer directly with the information already "
    "available, or ask the user for the missing required detail if the task cannot "
    "be completed without it."
)
TOOL_VALIDATION_FAILURE_PATTERN = re.compile(
    r"\b(?P<tool>[A-Za-z_][A-Za-z0-9_.-]*) args validation failed:\s*(?P<detail>.+)",
    re.IGNORECASE,
)

EXECUTE_TOOL_NAME = "execute"
DANGEROUS_EXECUTE_REJECTION = (
    "用户拒绝执行危险命令，不要重试除非用户明确要求。"
)
DANGEROUS_EXECUTE_WORKSPACE_ESCAPE = (
    "命令目标超出 orange_workspace，已拒绝执行。"
)
DANGEROUS_EXECUTE_WORKSPACE_POLICY = (
    "当前轮未授权写入 orange_workspace，已拒绝执行。"
)

WORKSPACE_WRITE_APPROVAL_STATE_KEY = "orange_workspace_write_approval"
WORKSPACE_WRITE_APPROVED = "approved"
WORKSPACE_WRITE_REJECTED = "rejected"
WORKSPACE_WRITE_APPROVAL_VALUES = frozenset(
    {WORKSPACE_WRITE_APPROVED, WORKSPACE_WRITE_REJECTED}
)

DangerousCommandAction = Literal["approval_required", "blocked"]
ExecuteReviewAction = Literal["allow", "approval_required", "blocked"]
ExecuteReviewCategory = Literal[
    "allow",
    "allow_fast_script",
    "allow_safe_shell",
    "approval_required",
    "blocked",
    "blocked_workspace_mode",
]


@dataclass(frozen=True)
class DangerousCommandMatch:
    """Classified shell command risk and the required middleware action."""

    reason: str
    action: DangerousCommandAction = "approval_required"


@dataclass(frozen=True)
class ExecuteReviewResult:
    """Final execute-call review decision after workspace and shell audit checks."""

    action: ExecuteReviewAction
    reason: str = ""
    category: ExecuteReviewCategory = "allow"


@dataclass(frozen=True)
class ShellAuditResult:
    """Parsed shell audit model result for a shell interpreter command."""

    allowed: bool
    reason: str


@dataclass(frozen=True)
class ToolValidationFailureActivity:
    """Most frequent repeated tool-argument validation failure in one user turn."""

    tool_name: str
    signature: str
    count: int = 0


def _runtime_context_value(runtime: Any, key: str) -> str:
    """Return a string value from runtime context or configurable metadata."""

    candidates = [
        getattr(runtime, "context", None),
        getattr(runtime, "config", None),
        getattr(runtime, "metadata", None),
    ]
    for candidate in candidates:
        value = _mapping_lookup(candidate, key)
        if value:
            return value
    return ""


def _request_context_value(request: Any, key: str) -> str:
    """Return a string value from model/tool request runtime metadata."""

    for attr_name in ("runtime", "config", "metadata"):
        candidate = getattr(request, attr_name, None)
        value = _mapping_lookup(candidate, key)
        if value:
            return value
        value = _runtime_context_value(candidate, key)
        if value:
            return value
    return ""


def _mapping_lookup(value: Any, key: str) -> str:
    """Read a context value from mapping-like configurable, metadata, or context scopes."""

    if not isinstance(value, dict):
        return ""
    direct = value.get(key)
    if direct:
        return str(direct)
    configurable = value.get("configurable")
    if isinstance(configurable, dict) and configurable.get(key):
        return str(configurable[key])
    metadata = value.get("metadata")
    if isinstance(metadata, dict) and metadata.get(key):
        return str(metadata[key])
    context = value.get("context")
    if isinstance(context, dict) and context.get(key):
        return str(context[key])
    return ""


def _elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


_SUBAGENT_TOOL_NAMES = frozenset(
    {
        "task",
        "start_async_task",
        "check_async_task",
        "update_async_task",
        "cancel_async_task",
        "list_async_tasks",
    }
)


def _tracked_async_task(task_id: str, state: Any) -> str | None:
    """Return the async subagent name tracked for one task id, if available."""

    if not isinstance(state, dict):
        return None
    tasks = state.get("async_tasks")
    if not isinstance(tasks, dict):
        return None
    task = tasks.get(task_id)
    if not isinstance(task, dict):
        return None
    agent_name = task.get("agent_name")
    if not isinstance(agent_name, str):
        return None
    name = agent_name.strip()
    return name or None


def _tool_call_subagent_name(tool_name: str, tool_call: Any, state: Any) -> str | None:
    """Resolve the subagent name for logging from tool args or tracked async state."""

    if tool_name not in _SUBAGENT_TOOL_NAMES:
        return None
    args = _tool_call_args(tool_call)
    if isinstance(args, dict):
        subagent_type = args.get("subagent_type")
        if isinstance(subagent_type, str) and subagent_type.strip():
            return subagent_type.strip()
        if tool_name != "start_async_task":
            task_id = args.get("task_id")
            if isinstance(task_id, str):
                tracked = _tracked_async_task(task_id, state)
                if tracked is not None:
                    return tracked
    return None


class ExecutionLoggingMiddleware(AgentMiddleware):
    """Log major DeepAgents execution node events without changing state."""

    tools: list[Any] = []

    def __init__(
        self,
        logger: logging.Logger | None = None,
        secret_values: list[str] | None = None,
        deepagents_event_debug: bool = False,
    ) -> None:
        """Create logging middleware with optional internal diagnostics enabled."""

        self._logger = logger or logging.getLogger("orange_agent")
        self._secret_values = [value for value in secret_values or [] if value]
        self._deepagents_event_debug = deepagents_event_debug

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Log synchronous tool calls and preserve the original handler behavior."""

        return self._wrap_tool_call(request, handler)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        """Log one wrapped model call without modifying the request or response."""

        trace_id = _request_context_value(request, "trace_id")
        session_id = _request_context_value(request, "session_id")
        user_id = _request_context_value(request, "user_id")
        started_at = time.perf_counter()
        model_name = _model_name(request)
        tool_names = _tool_names(getattr(request, "tools", None))
        if self._deepagents_event_debug:
            self._logger.info(
                "DeepAgents 执行诊断：阶段=model 方向=start 节点=%s run=%s "
                "trace=%s session=%s user=%s 消息数=%s 工具数=%s 工具=%s",
                model_name,
                _short_id(trace_id),
                trace_id,
                session_id,
                user_id,
                len(request.messages),
                len(tool_names),
                _list_preview(tool_names, self._secret_values),
            )
        try:
            response = await handler(request)
        except Exception as exc:
            self._logger.error(
                (
                    "DeepAgents 执行诊断：阶段=model 方向=fail 节点=%s run=%s "
                    "trace=%s session=%s user=%s 耗时=%sms 错误类型=%s 可读错误=%s"
                ),
                model_name,
                _short_id(trace_id),
                trace_id,
                session_id,
                user_id,
                _elapsed_ms(started_at),
                type(exc).__name__,
                _compact_error_message(exc, self._secret_values),
            )
            raise
        result = getattr(response, "result", response)
        result_messages = result if isinstance(result, list) else [result]
        tool_call_count = sum(_message_tool_call_count(message) for message in result_messages)
        text_preview = _message_text_preview(result_messages, self._secret_values)
        if self._deepagents_event_debug:
            self._logger.info(
                "DeepAgents 执行诊断：阶段=model 方向=end 节点=%s run=%s "
                "trace=%s session=%s user=%s 耗时=%sms 结果类型=%s tool_calls=%s 文本预览长度=%s",
                model_name,
                _short_id(trace_id),
                trace_id,
                session_id,
                user_id,
                _elapsed_ms(started_at),
                type(result).__name__,
                tool_call_count,
                len(text_preview),
            )
        return response

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Log one wrapped tool call without modifying the request or response."""

        return await self._awrap_tool_call(request, handler)

    def _tool_execution_metadata(self, request: ToolCallRequest) -> dict[str, str]:
        """Build stable logging metadata for a single tool call."""

        tool_call = getattr(request, "tool_call", {}) or {}
        tool_name = _tool_call_name(tool_call) or "unknown"
        tool_call_id = _tool_call_id(tool_call)
        runtime_state = getattr(request, "state", None)
        metadata = {
            "tool_name": tool_name,
            "request_id": tool_call_id or _request_context_value(request, "trace_id"),
            "tool_call_id": tool_call_id,
            "trace_id": _request_context_value(request, "trace_id"),
            "session_id": _request_context_value(request, "session_id"),
            "thread_id": _request_context_value(request, "thread_id"),
            "user_id": _request_context_value(request, "user_id"),
        }
        subagent_name = _tool_call_subagent_name(tool_name, tool_call, runtime_state)
        if subagent_name is not None:
            metadata["subagent_name"] = subagent_name
        return {key: value for key, value in metadata.items() if value}

    def _is_subagent_call(self, metadata: dict[str, str]) -> bool:
        """Return whether one tool call should be logged as a subagent invocation."""

        return metadata.get("tool_name") in _SUBAGENT_TOOL_NAMES

    def _log_tool_start(self, metadata: dict[str, str], args_preview: str) -> None:
        """Emit the start log for one tool call."""

        if self._is_subagent_call(metadata):
            self._logger.info(
                (
                    "DeepAgents 子代理调用：方向=start 方式=%s 工具=%s 子代理=%s "
                    "request_id=%s trace=%s session=%s thread=%s user=%s 参数预览=\"%s\""
                ),
                "sync" if metadata["tool_name"] == "task" else "async",
                metadata["tool_name"],
                metadata.get("subagent_name", metadata["tool_name"]),
                metadata.get("request_id", ""),
                metadata.get("trace_id", ""),
                metadata.get("session_id", ""),
                metadata.get("thread_id", ""),
                metadata.get("user_id", ""),
                args_preview,
            )
            return
        if self._deepagents_event_debug:
            self._logger.info(
                "DeepAgents 执行诊断：阶段=tool 方向=start 节点=%s run=%s "
                "trace=%s session=%s user=%s 工具数=1 参数预览=\"%s\"",
                metadata["tool_name"],
                _short_id(metadata.get("request_id", "")),
                metadata.get("trace_id", ""),
                metadata.get("session_id", ""),
                metadata.get("user_id", ""),
                args_preview,
            )

    def _log_tool_end(self, metadata: dict[str, str], result: Any, elapsed_ms: int) -> None:
        """Emit the end log for one tool call."""

        if self._is_subagent_call(metadata):
            self._logger.info(
                (
                    "DeepAgents 子代理调用：方向=end 方式=%s 工具=%s 子代理=%s "
                    "request_id=%s trace=%s session=%s thread=%s user=%s 耗时=%sms 结果预览=\"%s\""
                ),
                "sync" if metadata["tool_name"] == "task" else "async",
                metadata["tool_name"],
                metadata.get("subagent_name", metadata["tool_name"]),
                metadata.get("request_id", ""),
                metadata.get("trace_id", ""),
                metadata.get("session_id", ""),
                metadata.get("thread_id", ""),
                metadata.get("user_id", ""),
                elapsed_ms,
                _preview_value(_tool_result_payload(result), self._secret_values),
            )
            return
        if self._deepagents_event_debug:
            self._logger.info(
                "DeepAgents 执行诊断：阶段=tool 方向=end 节点=%s run=%s "
                "trace=%s session=%s user=%s 耗时=%sms 工具数=1 结果类型=%s 结果预览=\"%s\"",
                metadata["tool_name"],
                _short_id(metadata.get("request_id", "")),
                metadata.get("trace_id", ""),
                metadata.get("session_id", ""),
                metadata.get("user_id", ""),
                elapsed_ms,
                type(result).__name__,
                _preview_value(_tool_result_payload(result), self._secret_values),
            )

    def _wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Log synchronous tool calls and preserve the original handler behavior."""

        metadata = self._tool_execution_metadata(request)
        args_preview = _preview_value(
            _tool_call_args(getattr(request, "tool_call", {}) or {}),
            self._secret_values,
        )
        started_at = time.perf_counter()
        self._log_tool_start(metadata, args_preview)
        try:
            result = handler(request)
        except Exception as exc:
            self._logger.error(
                (
                    "DeepAgents 执行诊断：阶段=tool 方向=fail 节点=%s run=%s "
                    "trace=%s session=%s user=%s 耗时=%sms 错误类型=%s 可读错误=%s"
                ),
                metadata["tool_name"],
                _short_id(metadata.get("request_id", "")),
                metadata.get("trace_id", ""),
                metadata.get("session_id", ""),
                metadata.get("user_id", ""),
                _elapsed_ms(started_at),
                type(exc).__name__,
                _compact_error_message(exc, self._secret_values),
            )
            raise
        self._log_tool_end(metadata, result, _elapsed_ms(started_at))
        return result

    async def _awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Log asynchronous tool calls and preserve the original handler behavior."""

        tool_call = getattr(request, "tool_call", {}) or {}
        metadata = self._tool_execution_metadata(request)
        started_at = time.perf_counter()
        args_preview = _preview_value(_tool_call_args(tool_call), self._secret_values)
        self._log_tool_start(metadata, args_preview)
        try:
            result = await handler(request)
        except Exception as exc:
            self._logger.error(
                (
                    "DeepAgents 执行诊断：阶段=tool 方向=fail 节点=%s run=%s "
                    "trace=%s session=%s user=%s 耗时=%sms 工具数=1 错误类型=%s 可读错误=%s"
                ),
                metadata["tool_name"],
                _short_id(metadata.get("request_id", "")),
                metadata.get("trace_id", ""),
                metadata.get("session_id", ""),
                metadata.get("user_id", ""),
                _elapsed_ms(started_at),
                type(exc).__name__,
                _compact_error_message(exc, self._secret_values),
            )
            raise
        self._log_tool_end(metadata, result, _elapsed_ms(started_at))
        return result


class ToolLoopGuardMiddleware(AgentMiddleware):
    """Force a final model answer after repeated web or validation-failed tool loops."""

    tools: list[Any] = []

    def __init__(
        self,
        *,
        enabled: bool = True,
        final_answer_after_rounds: int = 2,
        validation_failure_limit: int = 2,
        logger: logging.Logger | None = None,
    ) -> None:
        """Create a guard that removes tools after repeated loop-like tool failures."""

        if final_answer_after_rounds < 1:
            raise ValueError("final_answer_after_rounds must be >= 1.")
        if validation_failure_limit < 1:
            raise ValueError("validation_failure_limit must be >= 1.")
        self._enabled = enabled
        self._final_answer_after_rounds = final_answer_after_rounds
        self._validation_failure_limit = validation_failure_limit
        self._logger = logger or logging.getLogger("orange_agent")

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | AIMessage:
        """Apply the web loop guard to synchronous model calls before dispatch."""

        return handler(self._guarded_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        """Apply the web loop guard to asynchronous model calls before dispatch."""

        return await handler(self._guarded_request(request))

    def _guarded_request(self, request: ModelRequest) -> ModelRequest:
        """Return an overridden final-answer request once a loop guard trips."""

        if not self._enabled:
            return request
        validation_failures = _current_user_validation_failure_activity(request.messages)
        if validation_failures.count >= self._validation_failure_limit:
            return self._validation_failure_final_request(request, validation_failures)
        web_rounds, web_tool_calls = _current_user_web_tool_activity(request.messages)
        if web_rounds < self._final_answer_after_rounds:
            return request
        removed_tools_count = _request_tool_count(request)
        metadata = _outer_request_metadata(request)
        self._logger.info(
            (
                "agent.middleware.tool_loop_guard.force_final trace_id=%s session_id=%s "
                "thread_id=%s web_rounds=%s web_tool_calls=%s removed_tools_count=%s"
            ),
            metadata["trace_id"],
            metadata["session_id"],
            metadata["thread_id"],
            web_rounds,
            web_tool_calls,
            removed_tools_count,
        )
        return request.override(
            tools=[],
            tool_choice=None,
            system_message=_append_system_instruction(
                getattr(request, "system_message", None),
                WEB_TOOL_FINAL_ANSWER_INSTRUCTION,
            ),
        )

    def _validation_failure_final_request(
        self,
        request: ModelRequest,
        failure: ToolValidationFailureActivity,
    ) -> ModelRequest:
        """Return a no-tool request after repeated validation failures."""

        removed_tools_count = _request_tool_count(request)
        metadata = _outer_request_metadata(request)
        self._logger.info(
            (
                "agent.middleware.tool_loop_guard.validation_force_final "
                "trace_id=%s session_id=%s thread_id=%s tool=%s "
                "validation_failures=%s removed_tools_count=%s"
            ),
            metadata["trace_id"],
            metadata["session_id"],
            metadata["thread_id"],
            failure.tool_name,
            failure.count,
            removed_tools_count,
        )
        return request.override(
            tools=[],
            tool_choice=None,
            system_message=_append_system_instruction(
                getattr(request, "system_message", None),
                TOOL_VALIDATION_FINAL_ANSWER_INSTRUCTION,
            ),
        )


class ShellAuditClient:
    """Call an OpenAI-compatible model to audit shell interpreter commands."""

    def __init__(self, config: AgentShellAuditConfig) -> None:
        """Store audit provider settings used for synchronous middleware review."""

        self._config = config

    @property
    def enabled(self) -> bool:
        """Return whether model-backed shell auditing is enabled."""

        return self._config.enabled

    def audit(self, command: str, workspace_dir: Path) -> ShellAuditResult:
        """Audit one shell command and return the model's allow/deny decision."""

        if not self.enabled:
            return ShellAuditResult(True, "shell audit disabled")
        if (
            self._config.model is None
            or self._config.url is None
            or self._config.api_key is None
        ):
            raise RuntimeError("shell audit provider is not fully configured")
        payload = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": _shell_audit_system_prompt()},
                {
                    "role": "user",
                    "content": _shell_audit_user_prompt(command, workspace_dir),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._config.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        response = httpx.post(
            self._config.url.rstrip("/") + "/chat/completions",
            headers=headers,
            json=payload,
            timeout=self._config.timeout_seconds,
        )
        response.raise_for_status()
        return _parse_shell_audit_response(response.json())


class DangerousExecuteApprovalMiddleware(AgentMiddleware):
    """Enforce workspace boundaries and ask before unsafe execute-side effects."""

    tools: list[Any] = []

    def __init__(
        self,
        workspace_dir: str | Path | None = None,
        workspace_manager: UserWorkspaceManager | None = None,
        shell_audit: AgentShellAuditConfig | ShellAuditClient | None = None,
        sandbox_config: AgentSandboxConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Create approval middleware with per-user workspace and shell audit settings."""

        self.workspace_dir = _normalize_workspace_dir(workspace_dir)
        self.workspace_manager = workspace_manager
        self.sandbox_config = sandbox_config or AgentSandboxConfig()
        self._logger = logger or logging.getLogger("orange_agent")
        self.shell_audit = (
            shell_audit
            if isinstance(shell_audit, ShellAuditClient)
            else ShellAuditClient(shell_audit or AgentShellAuditConfig())
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | AIMessage:
        """Review synchronous model tool calls and interrupt for risky execute commands."""

        return self._review_response(handler(request), request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        """Review asynchronous model tool calls and interrupt for risky execute commands."""

        response = await handler(request)
        # _review_response runs a synchronous, possibly blocking shell-audit httpx.post
        # (ShellAuditClient.audit). Offload the whole review to a worker thread so the audit
        # round-trip never stalls the event loop and freezes other concurrent sessions.
        return await asyncio.to_thread(self._review_response, response, request)

    def _review_response(
        self,
        response: ModelResponse | AIMessage,
        request: ModelRequest,
    ) -> ModelResponse | AIMessage:
        """Return a response or cancel the run when execute policy or approval fails."""

        workspace_result = _resolve_execute_workspace(
            request,
            self.workspace_dir,
            self.workspace_manager,
        )
        workspace_mode = _request_context_value(request, "workspace_mode") or None
        if isinstance(response, AIMessage):
            reviewed = _review_execute_messages(
                [response],
                workspace_result,
                self.shell_audit,
                self.sandbox_config,
                request,
                workspace_mode=workspace_mode,
            )
            _log_execute_reviews(
                [response],
                workspace_result,
                self.shell_audit,
                self.sandbox_config,
                self._logger,
                workspace_mode=workspace_mode,
            )
            return response if reviewed == [response] else ModelResponse(result=reviewed)
        if isinstance(response, ModelResponse):
            reviewed = _review_execute_messages(
                response.result,
                workspace_result,
                self.shell_audit,
                self.sandbox_config,
                request,
                workspace_mode=workspace_mode,
            )
            _log_execute_reviews(
                response.result,
                workspace_result,
                self.shell_audit,
                self.sandbox_config,
                self._logger,
                workspace_mode=workspace_mode,
            )
            if reviewed == response.result:
                return response
            return ModelResponse(
                result=reviewed,
                structured_response=response.structured_response,
            )
        return response


def _resolve_execute_workspace(
    request: Any,
    workspace_dir: Path | None,
    workspace_manager: UserWorkspaceManager | None,
) -> Path | DangerousCommandMatch:
    """Resolve the current request's user workspace or return a blocking decision."""

    if workspace_manager is None:
        if workspace_dir is None:
            return DangerousCommandMatch("缺少 user_id，无法确定当前用户 workspace", "blocked")
        return _normalize_workspace_dir(workspace_dir) or DangerousCommandMatch(
            "缺少 user_id，无法确定当前用户 workspace",
            "blocked",
        )
    user_id = _request_context_value(request, "user_id")
    try:
        return workspace_manager.workspace_for(user_id)
    except UserWorkspaceError as exc:
        return DangerousCommandMatch(
            f"非法或缺失 user_id，无法定位用户 workspace: {exc}",
            "blocked",
        )


def review_execute_command(
    command: str,
    workspace_dir: Path | DangerousCommandMatch,
    shell_audit: ShellAuditClient | None = None,
    sandbox_config: AgentSandboxConfig | None = None,
    *,
    workspace_mode: str | None = None,
    workspace_write_approved: bool = False,
) -> ExecuteReviewResult:
    """Return the final middleware decision for one execute command.

    ``workspace_mode`` is optional for direct unit callers. When the service
    supplies it, only attachment, deliverable, and coding modes can persist
    workspace changes; read-only shell commands continue through the normal
    review path. ``workspace_write_approved`` records the one-turn human
    authorization that lets ``workspace_mode=none`` continue with workspace
    mutations without re-asking for the same workspace permission.
    """

    normalized = command.strip()
    if not normalized:
        return ExecuteReviewResult("allow", "empty command")
    if isinstance(workspace_dir, DangerousCommandMatch):
        return ExecuteReviewResult("blocked", workspace_dir.reason, "blocked")
    tokens = _shell_tokens(normalized)
    if not tokens:
        return ExecuteReviewResult(
            "approval_required",
            "命令无法解析，需用户确认",
            "approval_required",
        )
    sandbox_config = sandbox_config or AgentSandboxConfig()
    boundary_match = _workspace_boundary_match(tokens, workspace_dir)
    if boundary_match is not None:
        return ExecuteReviewResult(
            boundary_match.action,
            boundary_match.reason,
            boundary_match.action,
        )
    workspace_mode_policy = _workspace_mode_execute_policy(
        tokens,
        workspace_mode,
        workspace_write_approved=workspace_write_approved,
    )
    if workspace_mode_policy is not None:
        return workspace_mode_policy
    if sandbox_config.safe_script_fast_lane_enabled and _safe_script_fast_lane_match(
        tokens,
        workspace_dir,
    ):
        return ExecuteReviewResult("allow", "safe workspace script command", "allow_fast_script")
    if sandbox_config.safe_shell_allowlist_enabled:
        safe_shell_reason = _safe_shell_allowlist_reason(
            tokens,
            workspace_dir,
            sandbox_config.safe_shell_command_allowlist,
        )
        if safe_shell_reason is not None:
            return ExecuteReviewResult("allow", safe_shell_reason, "allow_safe_shell")
    local_match = _workspace_local_risk_match(tokens)
    if local_match is not None:
        if workspace_write_approved and _workspace_approval_covers_local_risk(tokens):
            return ExecuteReviewResult(
                "allow",
                "orange_workspace write approved for this turn",
            )
        return ExecuteReviewResult(local_match.action, local_match.reason, local_match.action)
    inline_match = _inline_interpreter_risk_match(tokens)
    if inline_match is not None:
        return ExecuteReviewResult(inline_match.action, inline_match.reason, inline_match.action)
    shell_commands = _shell_audit_commands(tokens)
    if shell_commands and shell_audit is not None and shell_audit.enabled:
        for shell_command in shell_commands:
            try:
                audit = shell_audit.audit(shell_command, workspace_dir)
            except Exception as exc:  # noqa: BLE001
                return ExecuteReviewResult(
                    "approval_required",
                    f"shell LLM 审计失败，需用户确认: {_compact_error_message(exc)}",
                    "approval_required",
                )
            if not audit.allowed:
                return ExecuteReviewResult(
                    "blocked",
                    f"shell LLM 审计拒绝: {audit.reason}",
                    "blocked",
                )
    return ExecuteReviewResult("allow", "no risky pattern matched")


def _workspace_mode_execute_policy(
    tokens: list[str],
    workspace_mode: str | None,
    *,
    workspace_write_approved: bool = False,
) -> ExecuteReviewResult | None:
    """Return a workspace-mode decision for persistent workspace work.

    ``workspace_mode=none`` asks for a one-turn orange_workspace write
    authorization instead of rejecting immediately. Unknown legacy values are
    normalized to ``none`` so removed modes cannot reintroduce special behavior.
    """

    if workspace_mode is None:
        return None
    normalized_mode = normalize_workspace_mode(workspace_mode)
    if workspace_mode_allows_writes(normalized_mode):
        return None
    if workspace_write_approved and normalized_mode == WORKSPACE_MODE_NONE:
        return None
    reason = _workspace_persistent_work_reason(tokens)
    if reason is None:
        return None
    if normalized_mode == WORKSPACE_MODE_NONE:
        return ExecuteReviewResult(
            "approval_required",
            (
                f"workspace_mode={normalized_mode} 需要用户授权本轮 "
                f"orange_workspace 增删改；{reason}"
            ),
            "blocked_workspace_mode",
        )
    return ExecuteReviewResult(
        "blocked",
        (
            f"workspace_mode={normalized_mode} 不允许写入或执行 workspace 任务；"
            f"{reason}"
        ),
        "blocked_workspace_mode",
    )


def _workspace_persistent_work_reason(tokens: list[str]) -> str | None:
    """Return why tokens would persist or execute workspace work, if detected."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if not command:
            continue
        nested_reason = _nested_workspace_persistent_work_reason(command, segment)
        if nested_reason is not None:
            return nested_reason
        if _redirection_targets(segment):
            return "包含 shell 输出重定向"
        if command in {
            "rm",
            "rmdir",
            "unlink",
            "shred",
            "touch",
            "mkdir",
            "mv",
            "cp",
            "rsync",
            "install",
            "chmod",
            "chown",
            "chgrp",
            "ln",
            "tee",
            "truncate",
            "dd",
            "tar",
            "zip",
            "unzip",
        }:
            return f"包含 workspace 文件写入或修改命令 {command}"
        if command == "find" and ("-delete" in segment or _find_exec_delete_command(segment)):
            return "包含 find 删除操作"
        if command == "git":
            match = _detect_dangerous_git(segment)
            if match is not None:
                return match.reason
        if command in {"sed", "perl"} and any(_is_in_place_option(token) for token in segment[1:]):
            return f"包含 {command} 原地修改选项"
        if command in {"curl", "wget"} and _download_writes_workspace(command, segment[1:]):
            return f"包含 {command} 下载写入"
        if command in {"python", "python3", "node", "deno"} and _script_or_test_execution(
            command, segment[1:]
        ):
            return f"包含可能修改 workspace 的 {command} 执行"
        if command == "pytest":
            return "包含 pytest workspace 测试执行"
        if command == "npm" and _npm_workspace_command(segment[1:]):
            return "包含 npm workspace 命令"
    return None


def _nested_workspace_persistent_work_reason(command: str, segment: list[str]) -> str | None:
    """Return a nested shell write reason for shell interpreter segments."""

    if command not in {"bash", "sh", "zsh"}:
        return None
    nested = _shell_c_argument(segment)
    if not nested:
        return None
    nested_tokens = _shell_tokens(nested)
    if not nested_tokens:
        return None
    nested_reason = _workspace_persistent_work_reason(nested_tokens)
    if nested_reason is None:
        return None
    return f"通过 {command} -c 执行 workspace 写入任务: {nested_reason}"


def _download_writes_workspace(command: str, args: list[str]) -> bool:
    """Return whether curl/wget command forms persist downloaded output locally."""

    if _download_output_targets(command, args):
        return True
    return command == "wget"


def _script_or_test_execution(command: str, args: list[str]) -> bool:
    """Return whether an interpreter command runs workspace code or tests."""

    return bool(
        _script_command_targets(command, args)
        or _python_pytest_targets(command, args)
        or (command in {"python", "python3"} and "-c" in args)
        or (command in {"node"} and "-e" in args)
        or (command == "deno" and args[:1] == ["run"])
    )


def _npm_workspace_command(args: list[str]) -> bool:
    """Return whether npm arguments run commands that normally touch workspace state."""

    return bool(
        args[:1] == ["test"]
        or args[:2] in (["run", "test"], ["run", "build"], ["run", "lint"])
    )


def _log_execute_reviews(
    messages: list[Any],
    workspace_dir: Path | DangerousCommandMatch,
    shell_audit: ShellAuditClient | None,
    sandbox_config: AgentSandboxConfig,
    logger: logging.Logger,
    *,
    workspace_mode: str | None = None,
) -> None:
    """Log execute review classifications without mutating the response."""

    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for tool_call in message.tool_calls:
            if _tool_call_name(tool_call) != EXECUTE_TOOL_NAME:
                continue
            command = _execute_tool_command(tool_call)
            review = review_execute_command(
                command,
                workspace_dir,
                None,
                sandbox_config,
                workspace_mode=workspace_mode,
            )
            logger.info(
                (
                    "agent.execute.review category=%s action=%s reason=%s "
                    "workspace_mode=%s command=%s"
                ),
                review.category,
                review.action,
                review.reason,
                workspace_mode or "",
                _preview_command_for_log(command),
            )


def classify_dangerous_shell_command(
    command: str,
    workspace_dir: str | Path | None = None,
) -> DangerousCommandMatch | None:
    """Return a conservative dangerous-shell classification for an execute command."""

    normalized = command.strip()
    if not normalized:
        return None
    tokens = _shell_tokens(normalized)
    workspace = _normalize_workspace_dir(workspace_dir)
    if not tokens:
        return _regex_dangerous_command_match(normalized, workspace)
    if workspace is not None:
        boundary_match = _workspace_boundary_match(tokens, workspace)
        if boundary_match is not None:
            return boundary_match
        return _workspace_local_risk_match(tokens)
    for detector in (
        _detect_write_redirection,
        _detect_delete_command,
        _detect_high_risk_writer,
        _detect_move_permission_or_owner_command,
        _detect_git_process_privilege_or_eval_command,
        _detect_inline_interpreter_command,
    ):
        match = detector(tokens)
        if match is not None:
            return _apply_workspace_policy(match, tokens, workspace)
    match = _detect_nested_shell_command(tokens, workspace)
    if match is not None:
        return match
    return _regex_dangerous_command_match(normalized, workspace)


def _review_execute_messages(
    messages: list[Any],
    workspace_dir: Path | DangerousCommandMatch,
    shell_audit: ShellAuditClient | None,
    sandbox_config: AgentSandboxConfig | None = None,
    request: Any | None = None,
    *,
    workspace_mode: str | None = None,
) -> list[Any]:
    """Ask for execute approvals while caching one-turn workspace authorization."""

    reviewed: list[Any] = []
    changed = False
    for message in messages:
        reviewed.append(message)
        if not isinstance(message, AIMessage):
            continue
        rejection_messages = _dangerous_execute_rejection_messages(
            message,
            workspace_dir,
            shell_audit,
            sandbox_config,
            request=request,
            workspace_mode=workspace_mode,
        )
        if rejection_messages:
            changed = True
            reviewed.extend(rejection_messages)
    return reviewed if changed else messages


def _dangerous_execute_rejection_messages(
    message: AIMessage,
    workspace_dir: Path | DangerousCommandMatch,
    shell_audit: ShellAuditClient | None,
    sandbox_config: AgentSandboxConfig | None = None,
    *,
    request: Any | None = None,
    workspace_mode: str | None = None,
) -> list[ToolMessage]:
    """Return blocked execute messages or cancel rejected dangerous-command approvals."""

    rejection_messages: list[ToolMessage] = []
    workspace_write_approval = _workspace_write_approval_state(request)
    for tool_call in message.tool_calls:
        if _tool_call_name(tool_call) != EXECUTE_TOOL_NAME:
            continue
        command = _execute_tool_command(tool_call)
        match = review_execute_command(
            command,
            workspace_dir,
            shell_audit,
            sandbox_config,
            workspace_mode=workspace_mode,
            workspace_write_approved=workspace_write_approval == WORKSPACE_WRITE_APPROVED,
        )
        tool_call_id = _tool_call_id(tool_call) or "execute-rejected"
        if match.category == "blocked_workspace_mode" and match.action == "approval_required":
            if workspace_write_approval == WORKSPACE_WRITE_REJECTED:
                rejection_messages.append(
                    _workspace_policy_rejection_message(command, match.reason, tool_call_id)
                )
                continue
            answer = interrupt(_workspace_write_interrupt_payload(command, match.reason))
            workspace_write_approval = (
                WORKSPACE_WRITE_APPROVED
                if _is_execute_approval(answer)
                else WORKSPACE_WRITE_REJECTED
            )
            _set_workspace_write_approval_state(request, workspace_write_approval)
            if workspace_write_approval == WORKSPACE_WRITE_REJECTED:
                rejection_messages.append(
                    _workspace_policy_rejection_message(command, match.reason, tool_call_id)
                )
                continue
            match = review_execute_command(
                command,
                workspace_dir,
                shell_audit,
                sandbox_config,
                workspace_mode=workspace_mode,
                workspace_write_approved=True,
            )
        if match.action == "allow":
            continue
        if match.action == "blocked":
            headline = (
                DANGEROUS_EXECUTE_WORKSPACE_POLICY
                if match.category == "blocked_workspace_mode"
                else DANGEROUS_EXECUTE_WORKSPACE_ESCAPE
            )
            rejection_messages.append(
                ToolMessage(
                    content=(
                        f"{headline}\n"
                        f"命令: {command}\n"
                        f"原因: {match.reason}"
                    ),
                    tool_call_id=tool_call_id,
                    name=EXECUTE_TOOL_NAME,
                    status="error",
                )
            )
            continue
        answer = interrupt(_dangerous_execute_interrupt_payload(command, match.reason))
        if _is_execute_approval(answer):
            continue
        raise AgentRunCanceled(
            f"{DANGEROUS_EXECUTE_REJECTION}\n"
            f"命令: {command}\n"
            f"原因: {match.reason}"
        )
    return rejection_messages


def _dangerous_execute_interrupt_payload(command: str, reason: str) -> dict[str, Any]:
    """Build the LangGraph interrupt payload for a dangerous execute command."""

    return {
        "kind": "choice",
        "tool": EXECUTE_TOOL_NAME,
        "message": (
            "危险 shell 命令需要确认。\n"
            f"命令: {command}\n"
            f"原因: {reason}\n"
            "选择 approve 继续执行，选择 reject 取消当前运行。"
        ),
        "options": ["approve", "reject"],
        "command": command,
        "reason": reason,
    }


def _workspace_write_interrupt_payload(command: str, reason: str) -> dict[str, Any]:
    """Build the one-turn orange_workspace write authorization interrupt payload."""

    return {
        "kind": "choice",
        "tool": EXECUTE_TOOL_NAME,
        "message": (
            "本轮对 orange_workspace 执行增删改需要确认。\n"
            f"命令: {command}\n"
            f"原因: {reason}\n"
            "选择 approve 授权本轮 workspace 增删改，选择 reject 拒绝本轮 workspace 增删改。"
        ),
        "options": ["approve", "reject"],
        "command": command,
        "reason": reason,
        "scope": WORKSPACE_WRITE_APPROVAL_STATE_KEY,
    }


def _workspace_policy_rejection_message(
    command: str,
    reason: str,
    tool_call_id: str,
) -> ToolMessage:
    """Build a ToolMessage when one-turn workspace write authorization is rejected."""

    return ToolMessage(
        content=(
            f"{DANGEROUS_EXECUTE_WORKSPACE_POLICY}\n"
            f"命令: {command}\n"
            f"原因: {reason}"
        ),
        tool_call_id=tool_call_id,
        name=EXECUTE_TOOL_NAME,
        status="error",
    )


def _workspace_write_approval_state(request: Any | None) -> str:
    """Return the cached one-turn orange_workspace write decision from request state."""

    value = _request_context_value(request, WORKSPACE_WRITE_APPROVAL_STATE_KEY)
    return value if value in WORKSPACE_WRITE_APPROVAL_VALUES else ""


def _set_workspace_write_approval_state(request: Any | None, approval: str) -> None:
    """Store the one-turn orange_workspace write decision on mutable request scopes."""

    if approval not in WORKSPACE_WRITE_APPROVAL_VALUES:
        return
    for mapping in _request_mutable_context_mappings(request):
        mapping[WORKSPACE_WRITE_APPROVAL_STATE_KEY] = approval


def _request_mutable_context_mappings(request: Any | None) -> list[dict[str, Any]]:
    """Return mutable request mappings that can carry one-turn middleware state."""

    mappings: list[dict[str, Any]] = []
    seen: set[int] = set()
    for holder in _request_state_holders(request):
        for candidate in _mutable_context_candidates(holder):
            marker = id(candidate)
            if marker in seen:
                continue
            seen.add(marker)
            mappings.append(candidate)
    return mappings


def _request_state_holders(request: Any | None) -> list[Any]:
    """Return request-level holders that may expose runtime context dictionaries."""

    if request is None:
        return []
    holders: list[Any] = [request]
    for attr_name in ("runtime", "config", "metadata"):
        holder = getattr(request, attr_name, None)
        if holder is not None:
            holders.append(holder)
    return holders


def _mutable_context_candidates(holder: Any) -> list[dict[str, Any]]:
    """Return mutable dictionaries nested under one request state holder."""

    candidates: list[dict[str, Any]] = []
    if isinstance(holder, dict):
        candidates.append(holder)
        for key in ("context", "configurable", "metadata"):
            value = holder.get(key)
            if isinstance(value, dict):
                candidates.append(value)
        return candidates
    context = getattr(holder, "context", None)
    if isinstance(context, dict):
        candidates.append(context)
    config = getattr(holder, "config", None)
    if isinstance(config, dict):
        candidates.append(config)
        for key in ("context", "configurable", "metadata"):
            value = config.get(key)
            if isinstance(value, dict):
                candidates.append(value)
    metadata = getattr(holder, "metadata", None)
    if isinstance(metadata, dict):
        candidates.append(metadata)
    return candidates


def _is_execute_approval(answer: Any) -> bool:
    """Return whether an interrupt response explicitly approves execution."""

    if isinstance(answer, Mapping):
        answer = answer.get("choice", answer.get("answer", answer.get("value", "")))
    normalized = str(answer or "").strip().lower()
    if not normalized:
        return False
    option_index = _execute_choice_index(normalized)
    if option_index is not None:
        return option_index == 0
    return normalized in {"approve", "yes", "y", "同意", "批准"}


def _execute_choice_index(answer: str) -> int | None:
    """Return the zero-based approval choice index for a numeric interrupt response."""

    if answer not in {"1", "2"}:
        return None
    return int(answer) - 1


def _shell_audit_system_prompt() -> str:
    """Return centralized shell audit system prompt text for legacy callers."""

    return render_shell_audit_system_prompt().text


def _shell_audit_user_prompt(command: str, workspace_dir: Path) -> str:
    """Return centralized shell audit user prompt text for legacy callers."""

    return render_shell_audit_user_prompt(command, workspace_dir).text


def _parse_shell_audit_response(response: Any) -> ShellAuditResult:
    """Parse an OpenAI-compatible chat completion JSON audit response."""

    content = _openai_response_text(response)
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("allowed"), bool):
        raise ValueError("shell audit response must contain boolean allowed")
    reason = parsed.get("reason")
    return ShellAuditResult(parsed["allowed"], str(reason or "no reason provided"))


def _openai_response_text(response: Any) -> str:
    """Extract assistant text from common OpenAI-compatible response shapes."""

    choices = _mapping_get(response, "choices")
    if isinstance(choices, list) and choices:
        message = _mapping_get(choices[0], "message")
        content = _mapping_get(message, "content")
        if isinstance(content, str) and content.strip():
            return content
    dumped = _model_dump(response)
    if dumped is not None:
        return _openai_response_text(dumped)
    if isinstance(response, str):
        return response
    raise ValueError("shell audit response did not include assistant content")


def _mapping_get(value: Any, key: str) -> Any:
    """Read one key from either a mapping or an object attribute."""

    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _model_dump(value: Any) -> dict[str, Any] | None:
    """Return a pydantic-style model dump when a response object supports it."""

    dumper = getattr(value, "model_dump", None)
    if callable(dumper):
        dumped = dumper()
        return dumped if isinstance(dumped, dict) else None
    return None


def _execute_tool_command(tool_call: Any) -> str:
    """Extract the command argument from an execute tool call."""

    args = _tool_call_args(tool_call)
    if isinstance(args, Mapping):
        command = args.get("command")
        return command if isinstance(command, str) else ""
    return ""


def _shell_tokens(command: str) -> list[str]:
    """Tokenize a shell command while exposing operators for conservative checks."""

    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        return list(lexer)
    except ValueError:
        return []


def _safe_script_fast_lane_match(tokens: list[str], workspace_dir: Path) -> bool:
    """Return whether tokens are exactly one workspace-local Python or Deno script run."""

    if _has_shell_control_token(tokens):
        return False
    if _safe_python_script_tokens(tokens):
        return _is_workspace_path_target(tokens[1], workspace_dir)
    if _safe_deno_script_tokens(tokens):
        return _is_workspace_path_target(tokens[2], workspace_dir)
    return False


def _safe_python_script_tokens(tokens: list[str]) -> bool:
    """Return whether tokens match the strict Python script fast-lane shape."""

    return len(tokens) == 2 and tokens[0] in {"python", "python3"} and tokens[1].endswith(".py")


def _safe_deno_script_tokens(tokens: list[str]) -> bool:
    """Return whether tokens match the strict Deno TypeScript fast-lane shape."""

    return (
        len(tokens) == 3
        and tokens[0] == "deno"
        and tokens[1] == "run"
        and tokens[2].endswith(".ts")
    )


def _safe_shell_allowlist_reason(
    tokens: list[str],
    workspace_dir: Path,
    allowlist: list[str],
) -> str | None:
    """Return an allow reason when every command segment matches the safe allowlist."""

    if not tokens or _has_disallowed_safe_shell_operator(tokens):
        return None
    allowed_forms = _normalized_allowlist_forms(allowlist)
    if not allowed_forms:
        return None
    for segment in _command_segments(tokens, split_on_pipe=False):
        if not segment:
            return None
        if not _safe_shell_segment_allowed(segment, workspace_dir, allowed_forms):
            return None
    return "safe shell allowlist matched"


def _safe_shell_segment_allowed(
    segment: list[str],
    workspace_dir: Path,
    allowed_forms: set[tuple[str, ...]],
) -> bool:
    """Return whether a simple shell segment is allowlisted and workspace-bound."""

    if not segment or any(_is_assignment(token) for token in segment):
        return False
    if not any(_segment_matches_allowlist_form(segment, form) for form in allowed_forms):
        return False
    targets = _all_command_path_targets(segment)
    return all(_is_workspace_path_target(target, workspace_dir) for target in targets)


def _safe_shell_segment_form(segment: list[str]) -> tuple[str, ...]:
    """Return the allowlist key for one command segment."""

    command = _segment_command_name(segment)
    if command == "mkdir" and "-p" in segment[1:]:
        return ("mkdir", "-p")
    if command == "python" and len(segment) >= 3 and segment[1:3] == ["-m", "pytest"]:
        return ("python", "-m", "pytest")
    if command == "npm" and len(segment) >= 2:
        if segment[1] == "test":
            return ("npm", "test")
        if len(segment) >= 3 and segment[1:3] == ["run", "test"]:
            return ("npm", "run", "test")
        if len(segment) >= 3 and segment[1:3] == ["run", "build"]:
            return ("npm", "run", "build")
    return (command,)


def _normalized_allowlist_forms(allowlist: list[str]) -> set[tuple[str, ...]]:
    """Normalize configured allowlist entries into command-form tuples."""

    forms: set[tuple[str, ...]] = set()
    entries = DEFAULT_SAFE_SHELL_COMMAND_ALLOWLIST if allowlist is None else allowlist
    for entry in entries:
        tokens = _shell_tokens(entry)
        if not tokens or _has_shell_control_token(tokens):
            continue
        forms.add(
            tuple(
                _command_basename(token) if index == 0 else token
                for index, token in enumerate(tokens)
            )
        )
    return forms


def _segment_matches_allowlist_form(segment: list[str], allow_form: tuple[str, ...]) -> bool:
    """Return whether a segment starts with an allowlisted command form."""

    if len(segment) < len(allow_form):
        return False
    normalized = tuple(
        _command_basename(token) if index == 0 else token
        for index, token in enumerate(segment[: len(allow_form)])
    )
    return normalized == allow_form


def _has_shell_control_token(tokens: list[str]) -> bool:
    """Return whether tokens contain shell control flow, pipe, or redirection syntax."""

    return any(
        token in {";", "&&", "||", "|", "|&"} or ">" in token or "$(" in token
        for token in tokens
    )


def _has_disallowed_safe_shell_operator(tokens: list[str]) -> bool:
    """Return whether a command contains operators outside safe sequential execution."""

    return any(
        token in {";", "&&", "||", "|", "|&"} or ">" in token or "$(" in token
        for token in tokens
    )


def _detect_write_redirection(tokens: list[str]) -> DangerousCommandMatch | None:
    """Detect shell output redirection that may overwrite or append files."""

    if any(">" in token for token in tokens):
        return DangerousCommandMatch("包含 shell 输出重定向，可能覆盖或写入文件")
    return None


def _detect_delete_command(tokens: list[str]) -> DangerousCommandMatch | None:
    """Detect deletion-oriented commands and find -delete patterns."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"bash", "sh", "zsh"}:
            nested = _shell_c_argument(segment)
            if nested:
                nested_tokens = _shell_tokens(nested)
                if nested_tokens:
                    nested_match = _workspace_local_risk_match(nested_tokens)
                    if nested_match is not None:
                        return DangerousCommandMatch(
                            f"通过 {command} -c 执行危险命令: {nested_match.reason}",
                            nested_match.action,
                        )
        if command in {"rm", "rmdir", "unlink", "shred"}:
            return DangerousCommandMatch(f"包含删除/破坏命令 {command}")
        if command == "find":
            if "-delete" in segment:
                return DangerousCommandMatch("包含 find -delete 删除操作")
            if _find_exec_delete_command(segment):
                return DangerousCommandMatch("包含 find -exec 调用删除命令")
        if command == "xargs" and any(
            _command_basename(token) in {"rm", "rmdir", "unlink", "shred"}
            for token in segment[1:]
        ):
            return DangerousCommandMatch("包含 xargs 调用删除命令")
    return None


def _detect_high_risk_writer(tokens: list[str]) -> DangerousCommandMatch | None:
    """Detect writer commands whose normal purpose is file mutation."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"tee", "truncate", "dd"}:
            return DangerousCommandMatch(f"包含高风险写入命令 {command}")
        if command in {"sed", "perl"} and any(_is_in_place_option(token) for token in segment[1:]):
            return DangerousCommandMatch(f"包含 {command} 原地修改选项")
    return None


def _detect_move_permission_or_owner_command(tokens: list[str]) -> DangerousCommandMatch | None:
    """Detect move/copy/install and permission or ownership mutations."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"mv", "cp", "rsync", "install", "chmod", "chown", "chgrp"}:
            return DangerousCommandMatch(f"包含文件移动、覆盖或权限/所有权命令 {command}")
        if command == "ln" and any(_is_force_symlink_option(token) for token in segment[1:]):
            return DangerousCommandMatch("包含 ln -sf 强制符号链接操作")
    return None


def _detect_git_process_privilege_or_eval_command(
    tokens: list[str],
) -> DangerousCommandMatch | None:
    """Detect risky git, process-control, privilege-escalation, and eval commands."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command == "git":
            match = _detect_dangerous_git(segment)
            if match is not None:
                return match
        if command in {"kill", "pkill", "killall"}:
            return DangerousCommandMatch(f"包含进程终止命令 {command}")
        if command in {"sudo", "su"}:
            return DangerousCommandMatch(f"包含提权/切换用户命令 {command}")
        if command == "eval":
            return DangerousCommandMatch("包含 eval 动态执行命令")
    return None


def _detect_inline_interpreter_command(tokens: list[str]) -> DangerousCommandMatch | None:
    """Detect interpreters that execute inline source strings."""

    return _inline_interpreter_risk_match(tokens)


def _detect_download_pipe_to_shell(tokens: list[str]) -> DangerousCommandMatch | None:
    """Detect download commands whose output is piped into a shell interpreter."""

    segments = _command_segments(tokens, split_on_pipe=True)
    for index, segment in enumerate(segments[:-1]):
        command = _segment_command_name(segment)
        next_command = _segment_command_name(segments[index + 1])
        if command in {"curl", "wget"} and next_command in {"bash", "sh", "zsh"}:
            return DangerousCommandMatch(f"包含 {command} 输出管道执行 shell")
    return None


def _workspace_boundary_match(
    tokens: list[str],
    workspace_dir: Path,
) -> DangerousCommandMatch | None:
    """Block explicit filesystem operands that may escape the current user workspace."""

    targets = _all_command_path_targets(tokens)
    for target in targets:
        if not _is_workspace_path_target(target, workspace_dir):
            return DangerousCommandMatch(
                f"目标路径 {target} 超出当前用户 workspace",
                "blocked",
            )
    return None


def _workspace_local_risk_match(tokens: list[str]) -> DangerousCommandMatch | None:
    """Classify workspace-local operations that still require user approval."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"bash", "sh", "zsh"}:
            nested = _shell_c_argument(segment)
            if nested:
                nested_tokens = _shell_tokens(nested)
                if nested_tokens:
                    nested_match = _workspace_local_risk_match(nested_tokens)
                    if nested_match is not None:
                        return DangerousCommandMatch(
                            f"通过 {command} -c 执行危险命令: {nested_match.reason}",
                            nested_match.action,
                        )
        if command in {"rm", "rmdir", "unlink", "shred"}:
            return DangerousCommandMatch(f"包含删除/破坏命令 {command}")
        if command == "find":
            if "-delete" in segment:
                return DangerousCommandMatch("包含 find -delete 删除操作")
            if _find_exec_delete_command(segment):
                return DangerousCommandMatch("包含 find -exec 调用删除命令")
        if command == "xargs" and any(
            _command_basename(token) in {"rm", "rmdir", "unlink", "shred"}
            for token in segment[1:]
        ):
            return DangerousCommandMatch("包含 xargs 调用删除命令")
        if command == "git":
            match = _detect_dangerous_git(segment)
            if match is not None:
                return match
        if command in {"kill", "pkill", "killall"}:
            return DangerousCommandMatch(f"包含进程终止命令 {command}")
        if command in {"sudo", "su"}:
            return DangerousCommandMatch(f"包含提权/切换用户命令 {command}")
        if command == "eval":
            return DangerousCommandMatch("包含 eval 动态执行命令")
    return None


def _workspace_approval_covers_local_risk(tokens: list[str]) -> bool:
    """Return whether cached workspace authorization covers all local risks."""

    if _workspace_persistent_work_reason(tokens) is None:
        return False
    return all(
        _segment_risk_is_workspace_mutation(segment)
        for segment in _command_segments(tokens)
    )


def _segment_risk_is_workspace_mutation(segment: list[str]) -> bool:
    """Return whether one shell segment's risk is only a workspace mutation."""

    command = _segment_command_name(segment)
    if not command:
        return True
    if command in {"bash", "sh", "zsh"}:
        nested = _shell_c_argument(segment)
        if not nested:
            return True
        nested_tokens = _shell_tokens(nested)
        if not nested_tokens:
            return True
        return _workspace_approval_covers_local_risk(nested_tokens)
    if command in {"rm", "rmdir", "unlink", "shred"}:
        return True
    if command == "find":
        return "-delete" in segment or _find_exec_delete_command(segment)
    if command == "xargs":
        return any(
            _command_basename(token) in {"rm", "rmdir", "unlink", "shred"}
            for token in segment[1:]
        )
    if command == "git":
        return _detect_dangerous_git(segment) is not None
    if command in {"kill", "pkill", "killall", "sudo", "su", "eval"}:
        return False
    return True


def _inline_interpreter_risk_match(tokens: list[str]) -> DangerousCommandMatch | None:
    """Require approval for inline interpreter code that can bypass script checks."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"python", "python3"} and "-c" in segment[1:]:
            return DangerousCommandMatch(f"包含 {command} -c 内联代码执行")
        if command in {"node", "perl", "ruby"} and "-e" in segment[1:]:
            return DangerousCommandMatch(f"包含 {command} -e 内联代码执行")
    return None


def _shell_audit_commands(tokens: list[str]) -> list[str]:
    """Return shell interpreter command strings that need LLM audit."""

    commands: list[str] = []
    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command not in {"bash", "sh", "zsh"}:
            continue
        nested = _shell_c_argument(segment)
        commands.append(nested or " ".join(segment))
    return commands


def _detect_nested_shell_command(
    tokens: list[str],
    workspace_dir: Path | None,
) -> DangerousCommandMatch | None:
    """Detect dangerous commands nested inside shell -c arguments."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command not in {"bash", "sh", "zsh"}:
            continue
        nested = _shell_c_argument(segment)
        if not nested:
            continue
        match = classify_dangerous_shell_command(nested, workspace_dir)
        if match is not None:
            return DangerousCommandMatch(
                f"通过 {command} -c 执行危险命令: {match.reason}",
                match.action,
            )
    return None


def _detect_dangerous_git(segment: list[str]) -> DangerousCommandMatch | None:
    """Detect git subcommands that can discard or delete local work."""

    subcommand = ""
    for token in segment[1:]:
        if token.startswith("-"):
            continue
        subcommand = token
        break
    if subcommand == "clean":
        return DangerousCommandMatch("包含 git clean 删除未跟踪文件")
    if subcommand == "reset" and "--hard" in segment:
        return DangerousCommandMatch("包含 git reset --hard 丢弃变更")
    if subcommand == "checkout" and "--" in segment:
        return DangerousCommandMatch("包含 git checkout -- 覆盖工作区文件")
    if subcommand == "restore":
        return DangerousCommandMatch("包含 git restore 覆盖工作区文件")
    if subcommand == "rm":
        return DangerousCommandMatch("包含 git rm 删除跟踪文件")
    return None


def _command_segments(tokens: list[str], *, split_on_pipe: bool = True) -> list[list[str]]:
    """Split shell tokens into simple command segments."""

    separators = {";", "&&", "||"}
    if split_on_pipe:
        separators = separators | {"|", "|&"}
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in separators:
            if current:
                segments.append(current)
                current = []
            continue
        current.append(token)
    if current:
        segments.append(current)
    return segments


def _segment_command_name(segment: list[str]) -> str:
    """Return the normalized command name at the start of a shell segment."""

    for token in segment:
        if _is_assignment(token):
            continue
        return _command_basename(token)
    return ""


def _command_basename(token: str) -> str:
    """Return a lowercase executable basename from a shell token."""

    return token.rsplit("/", 1)[-1].lower()


def _is_assignment(token: str) -> bool:
    """Return whether a token is an environment assignment before a command."""

    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", token))


def _is_in_place_option(token: str) -> bool:
    """Return whether sed/perl option token enables in-place file mutation."""

    return token == "-i" or token.startswith("-i") or token.startswith("--in-place")


def _is_force_symlink_option(token: str) -> bool:
    """Return whether ln options request both symlink and force semantics."""

    if not token.startswith("-") or token.startswith("--"):
        return False
    flags = set(token.lstrip("-"))
    return {"s", "f"}.issubset(flags)


def _shell_c_argument(segment: list[str]) -> str:
    """Return the shell -c command string from a tokenized shell segment."""

    for index, token in enumerate(segment[:-1]):
        if token == "-c":
            return segment[index + 1]
    return ""


def _regex_dangerous_command_match(
    command: str,
    workspace_dir: Path | None,
) -> DangerousCommandMatch | None:
    """Fallback classifier for commands that cannot be safely tokenized."""

    checks = [
        (r"(^|[;&|]\s*)(rm|rmdir|unlink|shred)\b", "包含删除/破坏命令"),
        (r"\bfind\b[^\n;&|]*\s-delete\b", "包含 find -delete 删除操作"),
        (r">\|?|>>|&>", "包含 shell 输出重定向，可能覆盖或写入文件"),
        (r"(^|[;&|]\s*)(tee|truncate|dd)\b", "包含高风险写入命令"),
        (
            r"(^|[;&|]\s*)(mv|cp|rsync|install|chmod|chown|chgrp)\b",
            "包含文件移动、覆盖或权限/所有权命令",
        ),
        (r"\bgit\s+clean\b", "包含 git clean 删除未跟踪文件"),
        (r"\bgit\s+reset\b[^\n;&|]*\s--hard\b", "包含 git reset --hard 丢弃变更"),
        (r"\b(curl|wget)\b[^\n;&]*\|\s*(bash|sh|zsh)\b", "包含下载后管道执行 shell"),
        (r"(^|[;&|]\s*)(kill|pkill|killall|sudo|su|eval)\b", "包含进程/提权/动态执行命令"),
    ]
    for pattern, reason in checks:
        if re.search(pattern, command, flags=re.IGNORECASE):
            return _apply_workspace_policy(
                DangerousCommandMatch(reason),
                _shell_tokens(command),
                workspace_dir,
            )
    return None


def _apply_workspace_policy(
    match: DangerousCommandMatch,
    tokens: list[str],
    workspace_dir: Path | None,
) -> DangerousCommandMatch | None:
    """Apply workspace limits and require approval for delete operations."""

    if workspace_dir is None:
        return match
    targets = _dangerous_command_path_targets(tokens)
    if not targets:
        return match
    for target in targets:
        if not _is_workspace_path_target(target, workspace_dir):
            return DangerousCommandMatch(
                f"{match.reason}；目标路径 {target} 超出 orange_workspace",
                "blocked",
            )
    if _contains_delete_operation(tokens):
        return DangerousCommandMatch(match.reason, "approval_required")
    return None


def _contains_delete_operation(tokens: list[str]) -> bool:
    """Return whether tokens contain a delete-oriented command form."""

    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"rm", "rmdir", "unlink", "shred"}:
            return True
        if command == "find" and "-delete" in segment:
            return True
        if command == "xargs" and any(
            _command_basename(token) in {"rm", "rmdir", "unlink", "shred"}
            for token in segment[1:]
        ):
            return True
    return False


def _normalize_workspace_dir(workspace_dir: str | Path | None) -> Path | None:
    """Return a resolved workspace path, or None when path-aware policy is disabled."""

    if workspace_dir is None:
        return None
    path = Path(workspace_dir).expanduser()
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _dangerous_command_path_targets(tokens: list[str]) -> list[str]:
    """Extract explicit filesystem targets from risky shell command segments."""

    targets: list[str] = []
    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {"rm", "rmdir", "unlink", "shred"}:
            targets.extend(_option_filtered_args(segment[1:]))
        elif command == "find" and "-delete" in segment:
            targets.extend(_find_path_args(segment[1:]))
        elif command in {"mv", "cp", "rsync", "install", "chmod", "chown", "chgrp"}:
            targets.extend(_mutation_command_path_args(command, segment[1:]))
        elif command in {"tee", "truncate"}:
            targets.extend(_option_filtered_args(segment[1:]))
        elif command == "dd":
            targets.extend(_dd_output_targets(segment[1:]))
        elif command in {"sed", "perl"} and any(
            _is_in_place_option(token) for token in segment[1:]
        ):
            targets.extend(_sed_or_perl_in_place_targets(segment[1:]))
        elif command == "ln" and any(_is_force_symlink_option(token) for token in segment[1:]):
            targets.extend(_option_filtered_args(segment[1:]))
        elif command == "xargs":
            targets.extend(_xargs_embedded_delete_targets(segment[1:]))
        targets.extend(_redirection_targets(segment))
    return targets


def _all_command_path_targets(tokens: list[str]) -> list[str]:
    """Extract explicit shell operands whose paths must stay in the user workspace."""

    targets: list[str] = []
    for segment in _command_segments(tokens):
        command = _segment_command_name(segment)
        if command in {
            "cd",
            "pushd",
            "popd",
            "ls",
            "cat",
            "head",
            "tail",
            "stat",
            "touch",
            "mkdir",
            "wc",
            "pytest",
        }:
            targets.extend(_option_filtered_args(segment[1:]))
        elif command in {"grep", "rg"}:
            targets.extend(_grep_like_path_targets(segment[1:]))
        elif command in {"rm", "rmdir", "unlink", "shred"}:
            targets.extend(_option_filtered_args(segment[1:]))
        elif command == "find":
            targets.extend(_find_path_args(segment[1:]))
        elif command in {
            "mv",
            "cp",
            "rsync",
            "install",
            "chmod",
            "chown",
            "chgrp",
            "ln",
            "tee",
            "truncate",
            "tar",
            "zip",
            "unzip",
        }:
            targets.extend(_archive_command_path_args(command, segment[1:]))
            if command not in {"tar", "zip", "unzip"}:
                targets.extend(_mutation_command_path_args(command, segment[1:]))
        elif command == "dd":
            targets.extend(_dd_output_targets(segment[1:]))
        elif command in {"sed", "perl"}:
            targets.extend(_sed_or_perl_in_place_targets(segment[1:]))
        elif command in {"curl", "wget"}:
            targets.extend(_download_output_targets(command, segment[1:]))
        elif command == "sudo":
            targets.extend(_sudo_embedded_command_targets(segment[1:]))
        elif command in {"bash", "sh", "zsh"}:
            nested = _shell_c_argument(segment)
            if nested:
                nested_tokens = _shell_tokens(nested)
                if nested_tokens:
                    targets.extend(_all_command_path_targets(nested_tokens))
            else:
                targets.extend(_option_filtered_args(segment[1:]))
        elif command in {"python", "python3", "node", "deno"}:
            targets.extend(_script_command_targets(command, segment[1:]))
            targets.extend(_python_pytest_targets(command, segment[1:]))
        elif command == "npm":
            targets.extend(_npm_script_targets(segment[1:]))
        targets.extend(_assignment_path_targets(segment))
        targets.extend(_redirection_targets(segment))
    return targets


def _option_filtered_args(args: list[str]) -> list[str]:
    """Return positional command arguments after skipping common options and option values."""

    targets: list[str] = []
    iterator = iter(args)
    for token in iterator:
        if token == "--":
            targets.extend(iterator)
            break
        if token.startswith("--") and "=" in token:
            continue
        if token.startswith("-"):
            continue
        targets.append(token)
    return targets


def _find_path_args(args: list[str]) -> list[str]:
    """Return find command search roots used by a find -delete operation."""

    roots: list[str] = []
    for token in args:
        if token == "-delete":
            break
        if token == "--":
            continue
        if token.startswith("-") or token in {"!", "(", ")"}:
            break
        roots.append(token)
    return roots or ["."]


def _mutation_command_path_args(command: str, args: list[str]) -> list[str]:
    """Return path operands for file mutation commands."""

    positional = _option_filtered_args(args)
    if command in {"chown", "chgrp"} and len(positional) > 1:
        return positional[1:]
    return positional


def _dd_output_targets(args: list[str]) -> list[str]:
    """Return dd input and output file targets."""

    targets: list[str] = []
    for token in args:
        if token.startswith(("of=", "if=")):
            targets.append(token.split("=", 1)[1])
    return targets


def _download_output_targets(command: str, args: list[str]) -> list[str]:
    """Return explicit curl/wget output-file operands that must stay in workspace."""

    targets: list[str] = []
    for index, token in enumerate(args):
        if token in {"-o", "--output"} and index + 1 < len(args):
            targets.append(args[index + 1])
        elif command == "wget" and token in {"-O", "--output-document"} and index + 1 < len(args):
            targets.append(args[index + 1])
        elif token.startswith("--output="):
            targets.append(token.split("=", 1)[1])
        elif command == "wget" and token.startswith("--output-document="):
            targets.append(token.split("=", 1)[1])
    return targets


def _archive_command_path_args(command: str, args: list[str]) -> list[str]:
    """Return path operands for common archive commands."""

    if command == "tar":
        return _tar_path_targets(args)
    if command == "zip":
        return _option_filtered_args(args)
    if command == "unzip":
        return _unzip_path_targets(args)
    return []


def _tar_path_targets(args: list[str]) -> list[str]:
    """Return tar archive and member path operands while skipping option values."""

    targets: list[str] = []
    iterator = iter(args)
    expect_file_value = False
    for token in iterator:
        if token == "--":
            targets.extend(iterator)
            break
        if expect_file_value:
            targets.append(token)
            expect_file_value = False
            continue
        if token in {"-f", "--file", "-C", "--directory"}:
            expect_file_value = token in {"-f", "--file"}
            if token in {"-C", "--directory"}:
                skipped = next(iterator, None)
                if skipped:
                    targets.append(skipped)
            continue
        if token.startswith("--file="):
            targets.append(token.split("=", 1)[1])
            continue
        if token.startswith("-") and "f" in token.lstrip("-") and len(token) > 2:
            continue
        if token.startswith("-"):
            continue
        targets.append(token)
    return targets


def _unzip_path_targets(args: list[str]) -> list[str]:
    """Return unzip archive and destination path operands."""

    targets: list[str] = []
    positional: list[str] = []
    iterator = iter(args)
    for token in iterator:
        if token == "--":
            positional.extend(iterator)
            break
        if token == "-d":
            destination = next(iterator, None)
            if destination:
                targets.append(destination)
            continue
        if token.startswith("-d") and len(token) > 2:
            targets.append(token[2:])
            continue
        if token.startswith("-"):
            continue
        positional.append(token)
    return positional[:1] + targets


def _sed_or_perl_in_place_targets(args: list[str]) -> list[str]:
    """Return likely file operands for sed/perl in-place edits."""

    targets: list[str] = []
    script_consumed = False
    skip_next = False
    for token in args:
        if skip_next:
            skip_next = False
            continue
        if _is_in_place_option(token):
            continue
        if token in {"-e", "--expression", "-f", "--file"}:
            skip_next = True
            continue
        if token.startswith("-e") or token.startswith("-f"):
            continue
        if token.startswith("-"):
            continue
        if not script_consumed:
            script_consumed = True
            continue
        targets.append(token)
    return targets


def _xargs_embedded_delete_targets(args: list[str]) -> list[str]:
    """Return targets embedded in xargs delete-command arguments when present."""

    for index, token in enumerate(args):
        if _command_basename(token) in {"rm", "rmdir", "unlink", "shred"}:
            return _option_filtered_args(args[index + 1 :])
    return []


def _sudo_embedded_command_targets(args: list[str]) -> list[str]:
    """Return path targets from a simple command nested behind sudo options."""

    command_start = 0
    for index, token in enumerate(args):
        if token == "--":
            command_start = index + 1
            break
        if token.startswith("-"):
            continue
        command_start = index
        break
    embedded = args[command_start:]
    if not embedded:
        return []
    return _all_command_path_targets(embedded)


def _redirection_targets(segment: list[str]) -> list[str]:
    """Return shell redirection target operands from a command segment."""

    targets: list[str] = []
    redirection_tokens = {">", ">>", ">|", "&>"}
    for index, token in enumerate(segment):
        if token in redirection_tokens and index + 1 < len(segment):
            targets.append(segment[index + 1])
            continue
        for prefix in (">>", ">|", "&>", ">"):
            if token.startswith(prefix) and token != prefix:
                targets.append(token.removeprefix(prefix))
                break
    return targets


def _script_command_targets(command: str, args: list[str]) -> list[str]:
    """Return workspace script paths from supported script execute command forms."""

    if command in {"python", "python3"} and len(args) == 1 and args[0].endswith(".py"):
        return [args[0]]
    if command == "node" and len(args) == 1 and args[0].endswith((".js", ".mjs", ".cjs")):
        return [args[0]]
    if command == "deno" and len(args) >= 2 and args[0] == "run" and args[1].endswith(".ts"):
        return [args[1]]
    return []


def _python_pytest_targets(command: str, args: list[str]) -> list[str]:
    """Return path-like operands from python -m pytest commands."""

    if command not in {"python", "python3"} or len(args) < 2 or args[:2] != ["-m", "pytest"]:
        return []
    return _option_filtered_args(args[2:])


def _npm_script_targets(args: list[str]) -> list[str]:
    """Return path-like operands passed through allowlisted npm script commands."""

    if not args:
        return []
    if args[0] == "test":
        return _option_filtered_args(args[1:])
    if len(args) >= 2 and args[:2] in (["run", "test"], ["run", "build"]):
        remaining = args[2:]
        if remaining[:1] == ["--"]:
            remaining = remaining[1:]
        return _option_filtered_args(remaining)
    return []


def _assignment_path_targets(segment: list[str]) -> list[str]:
    """Return assignment values that look like explicit workspace path operands."""

    targets: list[str] = []
    for token in segment:
        if not _is_assignment(token):
            continue
        _, value = token.split("=", 1)
        if value.startswith("/") or _contains_parent_reference(value):
            targets.append(value)
    return targets


def _grep_like_path_targets(args: list[str]) -> list[str]:
    """Return path operands for grep/rg after the search pattern argument."""

    positional = _option_filtered_args(args)
    if len(positional) <= 1:
        return []
    return positional[1:]


def _is_workspace_path_target(target: str, workspace_dir: Path) -> bool:
    """Return whether a shell path target resolves inside the sandbox workspace.

    Absolute host paths already under the current workspace are accepted as-is.
    Explicit `/orange_workspace/...` virtual paths are remapped to the workspace root.
    """

    if not target:
        return True
    if _contains_parent_reference(target):
        return False
    path = Path(target).expanduser()
    if path.is_absolute():
        if path == workspace_dir or workspace_dir in path.parents:
            candidate = path
        elif _is_virtual_workspace_absolute_path(path):
            candidate = workspace_dir / _workspace_virtual_relative_path(path)
        else:
            return False
    else:
        if _looks_like_shared_workspace_path(path, workspace_dir):
            return False
        candidate = workspace_dir / path
    try:
        if _escapes_workspace_via_symlink(candidate, workspace_dir):
            return False
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = candidate.absolute()
    return resolved == workspace_dir or workspace_dir in resolved.parents


def _find_exec_delete_command(segment: list[str]) -> bool:
    """Return whether a find command executes a delete-oriented nested command."""

    for option in {"-exec", "-execdir"}:
        if option not in segment:
            continue
        start_index = segment.index(option) + 1
        for token in segment[start_index:]:
            if token in {";", "+", ")"}:
                break
            if _command_basename(token) in {"rm", "rmdir", "unlink", "shred"}:
                return True
    return False


def _contains_parent_reference(target: str) -> bool:
    """Return whether a shell path token contains a parent-directory component."""

    return ".." in Path(target).parts


def _looks_like_shared_workspace_path(path: Path, workspace_dir: Path) -> bool:
    """Return whether a relative operand names the shared root or a sibling user."""

    parts = path.parts
    root_name = workspace_dir.parent.name
    current_user = workspace_dir.name
    if not parts:
        return False
    if parts[0] == root_name:
        return len(parts) < 2 or parts[1] != current_user
    return parts[0] == workspace_dir.name


def _escapes_workspace_via_symlink(path: Path, workspace_dir: Path) -> bool:
    """Return whether any existing path component resolves outside the workspace."""

    try:
        relative_parts = path.relative_to(workspace_dir).parts
    except ValueError:
        return False
    current = workspace_dir
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            try:
                current.resolve().relative_to(workspace_dir)
            except ValueError:
                return True
    return False


def _is_virtual_workspace_absolute_path(path: Path) -> bool:
    """Return whether an absolute shell target uses the explicit orange workspace root."""

    return path.parts[:2] == (path.anchor, "orange_workspace")


def _workspace_virtual_relative_path(path: Path) -> Path:
    """Return an absolute virtual path's relative path inside the current workspace."""

    if path.parts[:2] == (path.anchor, "orange_workspace"):
        return Path(*path.parts[2:]) if len(path.parts) > 2 else Path()
    return path.relative_to(path.anchor)


def _compact_error_message(exc: Exception, secret_values: list[str] | None = None) -> str:
    """Return a one-line exception message for middleware logs with secrets redacted."""

    detail = str(exc).strip()
    if not detail:
        detail = type(exc).__name__
    sanitized = " ".join(detail.split())
    for secret_value in secret_values or []:
        sanitized = sanitized.replace(secret_value, "[redacted]")
    return sanitized


def _preview_command_for_log(command: str) -> str:
    """Return a compact one-line command preview for execute review logs."""

    normalized = " ".join(command.split())
    return normalized if len(normalized) <= 200 else normalized[:197] + "..."


def _short_id(value: str) -> str:
    """Return a short identifier suitable for correlating middleware log lines."""

    return value[:8] if value else "无"


def _model_name(request: Any) -> str:
    """Return a readable model name from common LangChain request shapes."""

    model = getattr(request, "model", None)
    for attr_name in ("model_name", "model", "name"):
        value = getattr(model, attr_name, None)
        if value:
            return str(value)
    return type(model).__name__ if model is not None else "unknown"


def _tool_names(tools: Any) -> list[str]:
    """Return readable tool names from function, BaseTool, and mapping tool entries."""

    names: list[str] = []
    for tool in tools or []:
        if isinstance(tool, dict):
            name = tool.get("name")
            if not name and isinstance(tool.get("function"), dict):
                name = tool["function"].get("name")
        else:
            name = getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__))
        names.append(str(name or "unknown"))
    return names


def _list_preview(values: list[str], secret_values: list[str]) -> str:
    """Return a compact redacted preview of a list of identifiers."""

    if not values:
        return "无"
    preview = ", ".join(values[:8])
    if len(values) > 8:
        preview += f", ...(+{len(values) - 8})"
    return _redact_text(preview, secret_values)


def _message_tool_call_count(message: Any) -> int:
    """Count tool calls on common AI message and response item shapes."""

    tool_calls = getattr(message, "tool_calls", None)
    if isinstance(tool_calls, list):
        return len(tool_calls)
    if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
        return len(message["tool_calls"])
    return 0


def _message_text_preview(messages: list[Any], secret_values: list[str]) -> str:
    """Return a short redacted text preview across model response messages."""

    parts: list[str] = []
    for message in messages:
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        parts.append(_stringify_content(content))
    return _preview_value(" ".join(part for part in parts if part), secret_values)


def _stringify_content(content: Any) -> str:
    """Extract text from simple string or multimodal message content."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    return "" if content is None else str(content)


def _tool_call_args(tool_call: Any) -> Any:
    """Return tool call arguments from mapping or object tool call shapes."""

    if isinstance(tool_call, dict):
        return tool_call.get("args", tool_call.get("arguments", tool_call.get("input", {})))
    return getattr(tool_call, "args", getattr(tool_call, "arguments", {}))


def _tool_call_id(tool_call: Any) -> str:
    """Return a tool call identifier from mapping or object tool call shapes."""

    if isinstance(tool_call, dict):
        return str(tool_call.get("id") or tool_call.get("run_id") or "").strip()
    return str(getattr(tool_call, "id", getattr(tool_call, "run_id", "")) or "").strip()


def _tool_result_payload(result: Any) -> Any:
    """Return the useful display payload from tool wrapper return values."""

    content = getattr(result, "content", None)
    if content is not None:
        return content
    if isinstance(result, dict) and "content" in result:
        return result["content"]
    return result


def _preview_value(value: Any, secret_values: list[str], limit: int = 160) -> str:
    """Return a one-line redacted value preview capped to a small diagnostic size."""

    try:
        if isinstance(value, str):
            text = value
        else:
            text = repr(value)
    except Exception:  # noqa: BLE001
        text = f"<{type(value).__name__}>"
    normalized = " ".join(text.split())
    sanitized = _redact_text(normalized, secret_values)
    if len(sanitized) <= limit:
        return sanitized
    return sanitized[: limit - 3] + "..."


def _redact_text(value: str, secret_values: list[str]) -> str:
    """Redact configured literal secrets from middleware diagnostic text."""

    sanitized = value
    for secret_value in secret_values:
        sanitized = sanitized.replace(secret_value, "[redacted]")
    return sanitized


def _outer_request_metadata(request: Any) -> dict[str, str]:
    """Return trace, session, and thread identifiers from request metadata."""

    return {
        "trace_id": _request_context_value(request, "trace_id") or "unknown",
        "session_id": _request_context_value(request, "session_id") or "unknown",
        "thread_id": _request_context_value(request, "thread_id") or "unknown",
    }


def _request_tool_count(request: Any) -> int | str:
    """Return the number of model request tools without inspecting schemas."""

    tools = getattr(request, "tools", None)
    if tools is None:
        return 0
    try:
        return len(tools)
    except TypeError:
        return "unknown"


def _current_user_web_tool_activity(messages: list[Any]) -> tuple[int, int]:
    """Count web tool-call rounds and calls after the most recent user message."""

    current_turn_messages = messages[_last_user_message_index(messages) + 1 :]
    web_rounds = 0
    web_tool_calls = 0
    for message in current_turn_messages:
        names = [
            name
            for name in _message_tool_call_names(message)
            if name in WEB_RESEARCH_TOOL_NAMES
        ]
        if names:
            web_rounds += 1
            web_tool_calls += len(names)
    return web_rounds, web_tool_calls


def _current_user_validation_failure_activity(
    messages: list[Any],
) -> ToolValidationFailureActivity:
    """Return the most repeated tool validation failure after the latest user input."""

    current_turn_messages = messages[_last_user_message_index(messages) + 1 :]
    counts: Counter[tuple[str, str]] = Counter()
    for message in current_turn_messages:
        failure = _tool_validation_failure_from_message(message)
        if failure is None:
            continue
        counts[(failure.tool_name, failure.signature)] += 1
    if not counts:
        return ToolValidationFailureActivity(tool_name="", signature="", count=0)
    (tool_name, signature), count = counts.most_common(1)[0]
    return ToolValidationFailureActivity(
        tool_name=tool_name,
        signature=signature,
        count=count,
    )


def _tool_validation_failure_from_message(
    message: Any,
) -> ToolValidationFailureActivity | None:
    """Parse one tool result message for the standard args-validation failure text."""

    content = _tool_result_message_text(message)
    if not content:
        return None
    match = TOOL_VALIDATION_FAILURE_PATTERN.search(content)
    if match is None:
        return None
    tool_name = match.group("tool").strip()
    detail = _compact_validation_failure_detail(match.group("detail"))
    if not tool_name or not detail:
        return None
    return ToolValidationFailureActivity(
        tool_name=tool_name,
        signature=detail,
        count=1,
    )


def _tool_result_message_text(message: Any) -> str:
    """Return textual content for tool result messages and mapping-shaped equivalents."""

    if isinstance(message, ToolMessage):
        return _stringify_content(message.content)
    if isinstance(message, Mapping) and message.get("role") == "tool":
        return _stringify_content(message.get("content"))
    return ""


def _compact_validation_failure_detail(detail: str) -> str:
    """Normalize one validation error detail so repeated failures share a signature."""

    compact = re.sub(r"\s+", " ", detail).strip().lower()
    return compact[:240]


def _last_user_message_index(messages: list[Any]) -> int:
    """Return the index of the most recent user/human message or -1 when absent."""

    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage):
            return index
        if isinstance(message, Mapping) and message.get("role") in {"user", "human"}:
            return index
        if getattr(message, "type", None) == "human":
            return index
    return -1


def _message_tool_call_names(message: Any) -> list[str]:
    """Return tool-call names from AI message objects and mapping-shaped messages."""

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls is None and isinstance(message, Mapping):
        tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []
    names: list[str] = []
    for tool_call in tool_calls:
        name = _tool_call_name(tool_call)
        if name:
            names.append(name)
    return names


def _tool_call_name(tool_call: Any) -> str:
    """Return the name from common tool-call dict and object shapes."""

    if isinstance(tool_call, Mapping):
        name = tool_call.get("name")
        if not name and isinstance(tool_call.get("function"), Mapping):
            name = tool_call["function"].get("name")
        return str(name or "").strip()
    return str(getattr(tool_call, "name", "") or "").strip()


def _append_system_instruction(
    system_message: SystemMessage | None,
    instruction: str,
) -> SystemMessage:
    """Return a system message with an additional final-answer instruction appended."""

    if system_message is None:
        return SystemMessage(content=instruction)
    existing_text = _stringify_content(system_message.content).strip()
    content = f"{existing_text}\n\n{instruction}" if existing_text else instruction
    return SystemMessage(content=content)
