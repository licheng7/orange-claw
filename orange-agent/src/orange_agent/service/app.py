"""HTTP service for the Orange Agent."""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from orange_common import (
    BackgroundTaskManager,
    RuntimeHealth,
    close_background_task_manager,
    get_background_task_manager,
)

from orange_agent.agent import AgentHandle, build_agent
from orange_agent.attachments import (
    ATTACHMENT_CONTEXT_STATE_KEY,
    AttachmentProcessingError,
    prepare_attachment_context,
)
from orange_agent.cancellation import (
    AgentRunCanceled,
    reset_current_run_handle,
    set_current_run_handle,
)
from orange_agent.config import (
    AgentConfig,
    AgentConfigError,
    GraphConfig,
    load_agent_config,
    load_graph_config,
)
from orange_agent.experience.models import ExperienceLessonTurn
from orange_agent.graph.runtime import (
    GRAPH_NODE_START_EVENT_NAME,
    GRAPH_NODE_START_KIND,
)
from orange_agent.heartbeat import (
    HeartbeatPrepare,
    HeartbeatPrepareResult,
    HeartbeatPrepareService,
)
from orange_agent.long_term_memory import LongTermMemoryTurn
from orange_agent.memory_compression import estimate_tokens
from orange_agent.memory_inspect import LONG_TERM_MEMORY_MANAGER_TOOL_NAME
from orange_agent.memory_routing import MemoryWritePlan, build_memory_write_plan
from orange_agent.memory_search import MEMORY_SEARCH_TOOL_NAME
from orange_agent.observability import (
    RUN_STATUS_CANCELED,
    RUN_STATUS_FAILED,
    RUN_STATUS_INTERRUPTED,
    RUN_STATUS_SUCCEEDED,
    AgentObservationRun,
    AgentObservationStore,
    new_observation_run,
)
from orange_agent.onboarding_memory import (
    IdempotentWriteConflict,
    OnboardingMemoryWrite,
    UserIdentityInit,
    find_onboarding_identity_replay,
    initialize_user_identity,
    normalize_onboarding_data_strict,
    write_onboarding_identity,
    write_onboarding_identity_with_data,
)
from orange_agent.post_turn_jobs import (
    JOB_TYPE_MEMORY_COMPRESSION,
    JOB_TYPE_SHORT_TERM_MEMORY,
    MongoPostTurnJobStore,
    PostTurnRecord,
)
from orange_agent.recent_profile_memory import RecentProfileTurn
from orange_agent.service.cancel_bus import ActiveRunHandle, ActiveRunRegistry, RedisCancelBus
from orange_agent.service.schemas import (
    ChatCancelRequest,
    ChatCancelResponse,
    ChatStreamRequest,
    HealthResponse,
    HeartbeatPrepareRequest,
    HeartbeatPrepareResponse,
    OnboardingMemoryRequest,
    OnboardingMemoryResponse,
    OnboardingNormalizeResponse,
    OnboardingNormalizeWriteResponse,
    ReadinessResponse,
    UserIdentityInitRequest,
)
from orange_agent.short_term_memory import (
    ShortTermTurn,
    ToolCallSummary,
    serialize_tool_call_input,
    truncate_tool_output,
    truncate_tool_output_with_metadata,
)
from orange_agent.short_term_turn_compactor import ShortTermTurnCompactor
from orange_agent.tools.future_intent_registry import current_intent

logger = logging.getLogger("orange_agent")

EXPERIENCE_RETRY_NOTICE = "我正在从历史经验中寻找解决办法，找到后发起重试。"
REPORT_PROGRESS_TOOL = "report_progress"
PROGRESS_MESSAGE_MAX_CHARS = 500
RUNTIME_EVENT_PREVIEW_CHARS = 160
CHAT_LOG_PREVIEW_CHARS = 120
SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[^'\"\s]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
]
_NO_RUNTIME_EVENT = object()
# Sentinel runtime event the wait loop returns on each idle heartbeat tick so the
# outer stream can refresh the active progress line instead of staying silent.
_RUNTIME_HEARTBEAT_EVENT_NAME = "orange_runtime_heartbeat"
# Public trace kind/group keys for the merged thinking stream. ``GRAPH_NODE_GROUP``
# keeps all outer-graph node-start traces on one collapsing line; ``HEARTBEAT_KIND``
# marks idle keep-alive refreshes that update the current step's line in place.
GRAPH_NODE_TRACE_GROUP = "graph_node"
HEARTBEAT_TRACE_KIND = "heartbeat"
HEARTBEAT_TRACE_GROUP = "heartbeat"
SUCCESSFUL_TURN_BACKGROUND_CONCURRENCY = 2
SHORT_TERM_MEMORY_SKIP_SOURCES = {"heartbeat", "scheduler"}
SYSTEM_MEMORY_SKIP_SOURCES = {"heartbeat", "scheduler"}
SUCCESSFUL_TURN_BACKGROUND_MANAGER_NAME = "orange-agent.successful-turn-background"


@dataclass(frozen=True)
class RuntimeContextTokenEstimate:
    """Estimated token and size metrics for the runtime input context."""

    token_estimate: int
    message_count: int
    char_count: int
    token_source: str


class ObservationRecorder:
    """Serialize Agent observation writes off the event loop for one stream."""

    def __init__(
        self,
        *,
        store: AgentObservationStore | None,
        run: AgentObservationRun | None,
        config: AgentConfig,
    ) -> None:
        """Store observation dependencies and initialize the serial write chain."""

        self._store = store
        self._run = run
        self._config = config
        self._tail: asyncio.Task[None] | None = None

    @classmethod
    async def start(
        cls,
        app: FastAPI,
        request: ChatStreamRequest,
        config: AgentConfig,
    ) -> "ObservationRecorder":
        """Create the observation run using a worker thread for Mongo operations."""

        store, run = await asyncio.to_thread(_observation_start, app, request, config)
        return cls(store=store, run=run, config=config)

    def observe_sse_event(self, event_name: str, data: dict[str, Any]) -> None:
        """Queue a sanitized SSE observation write without delaying token streaming."""

        if self._store is None or self._run is None:
            return
        payload = dict(data)
        self._enqueue(
            lambda: _observe_sse_event(
                self._store,
                self._run,
                self._config,
                event_name,
                payload,
            )
        )

    async def finish(
        self,
        *,
        status: str,
        error_type: str | None,
        error_message: str | None,
    ) -> None:
        """Queue and await the terminal observation update after streaming finishes."""

        if self._store is None or self._run is None:
            return
        task = self._enqueue(
            lambda: _observation_finish(
                self._store,
                self._run,
                self._config,
                status=status,
                error_type=error_type,
                error_message=error_message,
            )
        )
        await task

    def _enqueue(self, operation: Callable[[], None]) -> asyncio.Task[None]:
        """Append one blocking observation operation to the per-run write chain."""

        previous = self._tail

        async def run_operation() -> None:
            """Wait for the prior write, then run the next write in a worker thread."""

            if previous is not None:
                with suppress(Exception):
                    await previous
            await asyncio.to_thread(operation)

        task = asyncio.create_task(run_operation())
        self._tail = task
        return task

def _request_trace_id(request: ChatStreamRequest) -> str:
    """Return the request trace ID, mutating compatible models when missing."""

    trace_id = (request.trace_id or "").strip()
    if not trace_id:
        trace_id = f"oc-{uuid.uuid4()}"
        request.trace_id = trace_id
    return trace_id


def _heartbeat_prepare_result_payload(result: Any) -> dict[str, Any]:
    """Convert heartbeat prepare service output into API response fields."""

    if isinstance(result, HeartbeatPrepareResult):
        return {
            "should_run": result.should_run,
            "agent_input": result.agent_input,
            "selected_entries": result.selected_entries,
            "organized": result.organized,
            "skipped_reason": result.skipped_reason,
        }
    if isinstance(result, dict):
        return dict(result)
    return {
        "should_run": bool(getattr(result, "should_run", False)),
        "agent_input": str(getattr(result, "agent_input", "")),
        "selected_entries": list(getattr(result, "selected_entries", [])),
        "organized": bool(getattr(result, "organized", False)),
        "skipped_reason": getattr(result, "skipped_reason", None),
    }


def _get_or_build_agent(app: FastAPI) -> AgentHandle:
    """Return the configured agent handle, building it lazily when needed."""

    if app.state.agent is None:
        app.state.agent = _build_agent_for_app(app)
    return app.state.agent


async def _get_or_build_agent_async(app: FastAPI) -> AgentHandle:
    """Return the configured agent handle with concurrent lazy builds serialized."""

    if app.state.agent is not None:
        return app.state.agent
    async with app.state.agent_build_lock:
        if app.state.agent is None:
            app.state.agent = await asyncio.to_thread(_build_agent_for_app, app)
        return app.state.agent


def _build_agent_for_app(app: FastAPI) -> AgentHandle:
    """Build and cache Agent config plus graph config for lazy app initialization."""

    resolved_config = _resolve_app_config(app)
    resolved_graph_config = app.state.graph_config or load_graph_config(
        path=app.state.graph_config_path,
    )
    app.state.config = resolved_config
    app.state.graph_config = resolved_graph_config
    return build_agent(resolved_config, graph_config=resolved_graph_config)


def _resolve_app_config(app: FastAPI) -> AgentConfig:
    """Resolve and cache AgentConfig without forcing full agent runtime construction."""

    if app.state.config is None:
        app.state.config = load_agent_config(
            path=app.state.config_path,
            provider_name=app.state.provider_name,
        )
    return app.state.config


def _agent_readiness(app: FastAPI) -> dict[str, Any]:
    """Return the current Agent readiness snapshot."""

    health = getattr(app.state, "runtime_health", None)
    if health is None:
        return {"status": "degraded", "service": "orange-agent", "components": {}}
    _refresh_post_turn_job_readiness(app, health)
    return health.snapshot()


def _refresh_post_turn_job_readiness(app: FastAPI, health: RuntimeHealth) -> None:
    """Update durable post-turn queue diagnostics when the Agent is already built."""

    agent = getattr(app.state, "agent", None)
    config = getattr(agent, "config", None) or getattr(app.state, "config", None)
    if config is None or not config.memory.post_turn_jobs.enabled:
        health.mark_disabled("post_turn_job_backlog")
        return
    if agent is None:
        health.mark_degraded(
            "post_turn_job_backlog",
            message="agent runtime not built",
            required=False,
        )
        return
    try:
        store = MongoPostTurnJobStore.from_config(config)
        stats = store.queue_stats()
    except Exception as exc:
        health.mark_degraded(
            "post_turn_job_backlog",
            message=f"stats unavailable: {type(exc).__name__}",
            required=False,
        )
        return
    health.mark_ok(
        "post_turn_job_backlog",
        message="stats available",
        required=False,
        details=stats,
    )


def _configure_agent_health(app: FastAPI, config: AgentConfig | None) -> None:
    """Initialize Agent component readiness before lifecycle startup runs."""

    health = RuntimeHealth(service="orange-agent")
    health.mark_ok("agent_runtime", message="configured" if config is not None else "lazy")
    if config is None:
        health.mark_degraded(
            "cancel_bus",
            message="configuration is resolved during startup",
            required=False,
        )
    elif config.cancel_bus.enabled:
        health.mark_degraded("cancel_bus", message="not started", required=False)
    else:
        health.mark_disabled("cancel_bus")
    health.mark_ok(
        "post_turn_background",
        message="process task manager configured",
        details={"manager": SUCCESSFUL_TURN_BACKGROUND_MANAGER_NAME},
    )
    app.state.runtime_health = health


@dataclass
class RuntimeAttemptCapture:
    """Mutable capture buffers and model output counters for runtime attempts."""

    agent_output: list[str]
    tool_calls: list[ToolCallSummary]
    runtime_events: list[dict[str, Any]]
    tool_call_by_run_id: dict[str, ToolCallSummary]
    model_output_chars: int = 0
    interrupted: bool = False
    first_delta_ms: int | None = None
    route_mode: str = ""
    skipped_nodes: list[str] = field(default_factory=list)


@dataclass
class RuntimeStreamDiagnostics:
    """Track sanitized stream state for first-token stall diagnostics."""

    trace_id: str
    session_id: str
    user_id: str
    next_index: int = 0
    last_event_summary: str = "none"
    seen_chat_model_start: bool = False
    seen_tool_start: bool = False
    runtime_activity_seen: bool = False
    # Pending "read next event" task carried across heartbeat returns. When an idle
    # tick elapses, the wait loop returns a heartbeat sentinel while the real anext()
    # is still in flight; the next call resumes this task instead of starting a new
    # one (which would drop a runtime event).
    pending_event_task: asyncio.Task[dict[str, Any]] | None = None


@dataclass
class DeepAgentsLifecycleRun:
    """Track one open DeepAgents/LangChain run for paired lifecycle logging."""

    category: str
    name: str
    run_id: str
    parent_run_id: str
    started_at: str
    perf_started_at: float


class DeepAgentsLifecycleTracker:
    """Record node/model/tool/retriever lifecycle logs from runtime stream events."""

    def __init__(
        self,
        *,
        trace_id: str,
        session_id: str,
        user_id: str,
        debug_enabled: bool,
    ) -> None:
        """Store request identity, debug behavior, and initialize the open-run map."""

        self._trace_id = trace_id
        self._session_id = session_id
        self._user_id = user_id
        self._debug_enabled = debug_enabled
        self._open_runs: dict[str, DeepAgentsLifecycleRun] = {}

    def record_event(self, event: dict[str, Any]) -> None:
        """Log lifecycle start/end records when the event type is supported."""

        event_name = str(event.get("event", "")).strip()
        category = _runtime_lifecycle_category(event_name)
        if category is None:
            return
        if event_name.endswith("_start"):
            self._record_start(event, category)
            return
        if event_name.endswith("_end"):
            self._record_end(event, category, status="success")
            return
        if event_name.endswith("_error"):
            self._record_end(event, category, status="error")

    def abort_open_runs(self) -> None:
        """Close all still-open runs with an aborted status after stream failure."""

        for run in list(self._open_runs.values()):
            self._log_end(run, status="aborted")
            self._open_runs.pop(run.run_id, None)

    def _record_start(self, event: dict[str, Any], category: str) -> None:
        """Capture and log a lifecycle start for one runtime run."""

        run_id = str(event.get("run_id", "")).strip()
        if not run_id:
            return
        run = DeepAgentsLifecycleRun(
            category=category,
            name=str(event.get("name", "")).strip() or "unknown",
            run_id=run_id,
            parent_run_id=_parent_run_id(event),
            started_at=_utc_now_iso(),
            perf_started_at=time.perf_counter(),
        )
        self._open_runs[run_id] = run
        if self._debug_enabled:
            logger.info(
                (
                    "agent.deepagents.node.start trace_id=%s session_id=%s user_id=%s "
                    "category=%s name=%s run_id=%s parent_run_id=%s started_at=%s"
                ),
                self._trace_id,
                self._session_id,
                self._user_id,
                run.category,
                run.name,
                run.run_id,
                run.parent_run_id,
                run.started_at,
            )

    def _record_end(self, event: dict[str, Any], category: str, *, status: str) -> None:
        """Log a lifecycle end by pairing it with a prior start when available."""

        run_id = str(event.get("run_id", "")).strip()
        if not run_id:
            return
        run = self._open_runs.pop(run_id, None)
        if run is None:
            run = DeepAgentsLifecycleRun(
                category=category,
                name=str(event.get("name", "")).strip() or "unknown",
                run_id=run_id,
                parent_run_id=_parent_run_id(event),
                started_at="",
                perf_started_at=time.perf_counter(),
            )
        self._log_end(run, status=status)

    def _log_end(self, run: DeepAgentsLifecycleRun, *, status: str) -> None:
        """Write a lifecycle end log for a completed, failed, or aborted run."""

        log = logger.error if status in {"error", "aborted"} else logger.info
        if not self._debug_enabled and status == "success":
            return
        log(
            (
                "agent.deepagents.node.end trace_id=%s session_id=%s user_id=%s "
                "category=%s name=%s run_id=%s parent_run_id=%s started_at=%s "
                "ended_at=%s elapsed_ms=%s status=%s"
            ),
            self._trace_id,
            self._session_id,
            self._user_id,
            run.category,
            run.name,
            run.run_id,
            run.parent_run_id,
            run.started_at,
            _utc_now_iso(),
            _elapsed_ms(run.perf_started_at),
            status,
        )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _format_request_sse(request: ChatStreamRequest, event: str, data: dict[str, Any]) -> str:
    """Format an SSE event while echoing the request trace ID."""

    data.setdefault("trace_id", _request_trace_id(request))
    return _format_sse(event, data)


def _safe_error_message(exc: Exception, config: AgentConfig | None = None) -> str:
    """Return a public error string with configured secrets redacted."""

    if isinstance(exc, AgentConfigError):
        message = str(exc)
    else:
        message = _exception_public_message(exc)
    if config is not None:
        for secret_value in _config_secret_values(config):
            message = message.replace(secret_value, "[redacted]")
    return message.strip() or "Agent error."


def _exception_public_message(exc: Exception) -> str:
    """Return a concise provider-facing exception message without traceback details."""

    error_type = type(exc).__name__
    status_code = _exception_status_code(exc)
    error_code = _exception_code(exc)
    detail = _exception_detail(exc)
    qualifiers: list[str] = []
    if status_code:
        qualifiers.append(f"status={status_code}")
    if error_code:
        qualifiers.append(f"code={error_code}")
    prefix = error_type
    if qualifiers:
        prefix += f" ({', '.join(qualifiers)})"
    return f"{prefix}: {detail}" if detail else prefix


def _exception_status_code(exc: Exception) -> str:
    """Extract an HTTP status code from OpenAI/httpx-style exceptions when available."""

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    return "" if status_code is None else str(status_code)


def _exception_code(exc: Exception) -> str:
    """Extract a provider error code from common exception body shapes."""

    code = getattr(exc, "code", None)
    if code:
        return str(code)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("code"):
            return str(error["code"])
        if body.get("code"):
            return str(body["code"])
    return ""


def _exception_detail(exc: Exception) -> str:
    """Prefer provider response messages over verbose exception repr text."""

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"].strip()
        if isinstance(body.get("message"), str):
            return body["message"].strip()
    detail = str(exc).strip()
    return " ".join(detail.split())


def _config_secret_values(config: AgentConfig) -> list[str]:
    """Return configured secret values that must not appear in public errors."""

    secrets = [
        config.api_key,
        config.embedding.api_key,
        config.milvus.token,
        config.web.tavily_api_key,
        config.heartbeat.api_key,
        config.memory.mongodb.password,
        config.checkpoint.redis.password,
    ]
    values: list[str] = []
    for secret in secrets:
        if secret is None:
            continue
        value = secret.get_secret_value()
        if value:
            values.append(value)
    return values


def _extract_text_delta(chunk: Any) -> str:
    """Extract text content from a LangChain chat model stream chunk."""

    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "".join(text_parts)
    text = getattr(chunk, "text", None)
    if isinstance(text, str):
        return text
    return ""


_REASONING_BLOCK_TYPES = {"reasoning", "reasoning_content", "thinking"}


def _extract_reasoning_delta(chunk: Any) -> str:
    """Extract the model's native reasoning delta from a stream chunk, if any.

    langchain_openai does not surface provider-private reasoning fields uniformly, so
    this tries the known Bailian/OpenAI shapes in order and returns the first non-empty
    text: additional_kwargs["reasoning_content"], additional_kwargs["reasoning"]
    (dict summary/text/content or str), then reasoning-typed content blocks. Returns ""
    when the chunk carries no reasoning.
    """

    extra = getattr(chunk, "additional_kwargs", None)
    if isinstance(extra, dict):
        direct = extra.get("reasoning_content")
        if isinstance(direct, str) and direct:
            return direct
        reasoning = extra.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            return reasoning
        if isinstance(reasoning, dict):
            for key in ("summary", "text", "content"):
                value = reasoning.get(key)
                if isinstance(value, str) and value:
                    return value
    content = getattr(chunk, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in _REASONING_BLOCK_TYPES:
                text = part.get("text") or part.get("reasoning") or part.get("content")
                if isinstance(text, str) and text:
                    parts.append(text)
        if parts:
            return "".join(parts)
    return ""


def _emit_agent_reasoning(request: ChatStreamRequest, content: str) -> str:
    """Format one model reasoning delta as a chat.reasoning SSE event.

    Reasoning is display-only: it is intentionally NOT recorded into the captured
    assistant output, so it never leaks into the final answer or memory writes.
    """

    return _format_request_sse(
        request,
        "reasoning",
        {
            "session_id": request.session_id,
            "content": content,
        },
    )


def _log_reasoning_chunk_shape(config: AgentConfig, chunk: Any) -> None:
    """Log the structure of the first reasoning-bearing chunk to verify its shape."""

    extra = getattr(chunk, "additional_kwargs", None)
    _log_runtime_debug(
        config,
        "首个 reasoning chunk 结构：additional_kwargs_keys=%s content_type=%s",
        sorted(extra.keys()) if isinstance(extra, dict) else type(extra).__name__,
        type(getattr(chunk, "content", None)).__name__,
    )


def _extract_final_response_text(value: Any) -> str:
    """Extract assistant text from a completed runtime output payload."""

    if _is_message_like(value):
        return _extract_assistant_message_text(value)
    text = _extract_text_delta(value)
    if text:
        return text
    if isinstance(value, dict):
        messages = value.get("messages")
        if isinstance(messages, list):
            text = _extract_final_response_text(messages)
            if text:
                return text
        for key in ("output", "response", "generations"):
            text = _extract_final_response_text(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, list):
        for item in reversed(value):
            text = _extract_final_response_text(item)
            if text:
                return text
    return ""


def _is_message_like(value: Any) -> bool:
    """Return whether a value looks like a LangChain chat message."""

    if isinstance(value, dict):
        return "role" in value or "type" in value
    class_name = type(value).__name__.lower()
    return class_name.endswith("message") or class_name.endswith("messagechunk")


def _message_role(value: Any) -> str:
    """Return a normalized chat-message role from dict or object shapes."""

    if isinstance(value, dict):
        return str(value.get("role") or value.get("type") or "").strip().lower()
    return str(
        getattr(value, "role", None) or getattr(value, "type", None) or type(value).__name__
    ).strip().lower()


def _extract_assistant_message_text(value: Any) -> str:
    """Extract text only from assistant/AI final messages, never user messages."""

    role = _message_role(value)
    if role not in {"assistant", "ai", "aimessage", "aimessagechunk"}:
        return ""
    return _extract_text_delta(value)


def _preview(value: str, limit: int = 120, config: AgentConfig | None = None) -> str:
    """Return a one-line, redacted preview for human-readable logs."""

    normalized = _sanitize_log_text(" ".join(str(value).split()), config)
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _sanitize_log_text(value: str, config: AgentConfig | None = None) -> str:
    """Redact common secret shapes and configured secrets from log text."""

    sanitized = value
    for pattern in SECRET_PATTERNS:
        sanitized = pattern.sub(_redact_progress_secret_match, sanitized)
    if config is not None:
        for secret_value in _config_secret_values(config):
            sanitized = sanitized.replace(secret_value, "[redacted]")
    return sanitized


def _utc_now_iso() -> str:
    """Return a UTC timestamp string for lifecycle log correlation."""

    return datetime.now(UTC).isoformat()


def _elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


def _log_runtime_debug(config: AgentConfig, message: str, *args: Any) -> None:
    """Write runtime diagnostic INFO logs only when DeepAgents event debug is enabled."""

    if config.runtime.deepagents_event_debug:
        logger.info(message, *args)


async def _runtime_stream(
    request: ChatStreamRequest,
    agent: AgentHandle,
    run_handle: ActiveRunHandle,
    attachment_parser: Any | None = None,
) -> AsyncIterator[str]:
    """Stream runtime output as SSE while collecting tool call summaries."""

    trace_id = _request_trace_id(request)
    started_at = time.perf_counter()
    logger.info(
        (
            "agent.chat.request trace=%s session=%s user=%s source=%s chars=%s "
            "preview_chars=%s preview=\"%s\""
        ),
        trace_id,
        request.session_id,
        request.user_id,
        request.source,
        len(request.message),
        min(len(request.message), CHAT_LOG_PREVIEW_CHARS),
        _preview(request.message, limit=CHAT_LOG_PREVIEW_CHARS, config=agent.config),
    )
    _log_runtime_debug(
        agent.config,
        "收到用户输入：trace=%s session=%s user=%s 来源=%s 字符数=%s 内容=\"%s\"",
        trace_id,
        request.session_id,
        request.user_id,
        request.source,
        len(request.message),
        _sanitize_log_text(request.message, config=agent.config),
    )
    stage_started_at = time.perf_counter()
    attachment_context = await _attachment_context_for_request(
        request,
        agent,
        attachment_parser,
    )
    _validate_interrupt_resume_ready(request, agent)
    runtime_input = await _runtime_input(
        request,
        agent,
        attachment_context=attachment_context,
    )
    last_runtime_input = runtime_input
    _log_runtime_debug(
        agent.config,
        "运行时输入准备完成：trace=%s session=%s user=%s 总耗时=%sms 阶段耗时=%sms 输入类型=%s",
        trace_id,
        request.session_id,
        request.user_id,
        _elapsed_ms(started_at),
        _elapsed_ms(stage_started_at),
        type(runtime_input).__name__,
    )
    stream_config = {
        "recursion_limit": agent.config.runtime.recursion_limit,
        "configurable": {
            "thread_id": request.session_id,
            "trace_id": trace_id,
            "session_id": request.session_id,
            "user_id": request.user_id,
            "execution_id": request.execution_id or trace_id,
            "timezone": request.timezone,
        },
        "metadata": {
            "trace_id": trace_id,
            "session_id": request.session_id,
            "user_id": request.user_id,
            "execution_id": request.execution_id or trace_id,
            "timezone": request.timezone,
        },
    }
    stream_context = {
        "user_id": request.user_id,
        "session_id": request.session_id,
        "trace_id": trace_id,
        "execution_id": request.execution_id or trace_id,
        "timezone": request.timezone,
    }
    capture = RuntimeAttemptCapture(
        agent_output=[],
        tool_calls=[],
        runtime_events=[],
        tool_call_by_run_id={},
    )
    token = set_current_run_handle(run_handle)
    try:
        try:
            async for item in _stream_runtime_attempt(
                request,
                agent,
                runtime_input,
                stream_config,
                stream_context,
                capture,
                run_handle,
            ):
                yield item
            if capture.interrupted:
                return
        except AgentRunCanceled:
            raise
        except Exception as exc:
            lessons = await _retrieve_experience_lessons_for_error(request, agent, exc, capture)
            if not lessons:
                raise
            if request.reply_to_interrupt_id is not None:
                raise
            logger.info(
                "经验记忆命中，准备重试：trace=%s session=%s user=%s 耗时=%sms 经验条数=%s",
                trace_id,
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
                len(lessons),
            )
            capture.agent_output.append(EXPERIENCE_RETRY_NOTICE)
            yield _format_request_sse(
                request,
                "delta",
                {
                    "session_id": request.session_id,
                    "content": EXPERIENCE_RETRY_NOTICE,
                },
            )
            last_runtime_input = await _runtime_input(
                request,
                agent,
                extra_context=_render_experience_retry_context(exc, lessons, agent.config),
                attachment_context=attachment_context,
            )
            capture.tool_call_by_run_id = {}
            async for item in _stream_runtime_attempt(
                request,
                agent,
                last_runtime_input,
                stream_config,
                stream_context,
                capture,
                run_handle,
            ):
                yield item
            if capture.interrupted:
                return
        if run_handle.is_canceled():
            raise AgentRunCanceled
    finally:
        reset_current_run_handle(token)
    if not capture.interrupted and capture.model_output_chars == 0:
        raise RuntimeError("Agent returned no response content.")
    agent_answer = "".join(capture.agent_output)
    total_output_chars = len(agent_answer)
    context_estimate = _estimate_runtime_context_tokens(last_runtime_input)
    logger.info(
        (
            "Agent 执行完成：trace=%s session=%s user=%s 总耗时=%sms 输出字符数=%s "
            "工具调用数=%s 上下文token预估=%s 上下文消息数=%s 上下文字符数=%s token_source=%s"
        ),
        trace_id,
        request.session_id,
        request.user_id,
        _elapsed_ms(started_at),
        total_output_chars,
        len(capture.tool_calls),
        context_estimate.token_estimate,
        context_estimate.message_count,
        context_estimate.char_count,
        context_estimate.token_source,
    )
    logger.info(
        (
            "agent.chat.response trace=%s session=%s user=%s elapsed_ms=%s "
            "answer_chars=%s preview_chars=%s preview=\"%s\""
        ),
        trace_id,
        request.session_id,
        request.user_id,
        _elapsed_ms(started_at),
        total_output_chars,
        min(total_output_chars, CHAT_LOG_PREVIEW_CHARS),
        _preview(agent_answer, limit=CHAT_LOG_PREVIEW_CHARS, config=agent.config),
    )
    logger.info(
        (
            "agent.chat.latency trace=%s session=%s user=%s first_delta_ms=%s "
            "total_ms=%s"
        ),
        trace_id,
        request.session_id,
        request.user_id,
        capture.first_delta_ms if capture.first_delta_ms is not None else "",
        _elapsed_ms(started_at),
    )
    yield _format_request_sse(request, "done", {"session_id": request.session_id})
    _schedule_successful_turn_recording(
        request,
        agent,
        agent_answer,
        capture.tool_calls,
        capture.runtime_events,
    )


def _background_memory_manager() -> BackgroundTaskManager:
    """Return the shared manager for post-turn agent memory tasks."""

    return get_background_task_manager(
        SUCCESSFUL_TURN_BACKGROUND_MANAGER_NAME,
        max_concurrency=SUCCESSFUL_TURN_BACKGROUND_CONCURRENCY,
        logger_name="orange_agent",
    )


def _schedule_background_memory_task(coro: Any, *, name: str) -> asyncio.Task[Any]:
    """Run a memory coroutine in the bounded shared background task pool."""

    return _background_memory_manager().spawn(lambda: coro, name=name)


def _schedule_successful_turn_recording(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    tool_calls: list[ToolCallSummary],
    runtime_events: list[dict[str, Any]],
) -> None:
    """Schedule completed-turn persistence without blocking the SSE done event."""

    _schedule_background_memory_task(
        _record_successful_turn(
            request,
            agent,
            agent_output,
            tool_calls,
            runtime_events,
        ),
        name="record-successful-turn",
    )


async def _stream_runtime_attempt(
    request: ChatStreamRequest,
    agent: AgentHandle,
    runtime_input: dict[str, Any] | Command,
    stream_config: dict[str, Any],
    stream_context: dict[str, str],
    capture: RuntimeAttemptCapture,
    run_handle: ActiveRunHandle,
) -> AsyncIterator[str]:
    """Stream one runtime attempt, including optional sanitized progress trace events."""

    trace_id = _request_trace_id(request)
    attempt_started_at = time.perf_counter()
    first_runtime_event_seen = False
    first_model_stream_seen = False
    first_delta_seen = False
    reasoning_logged = [False]  # one-element list: mutable first-reasoning-chunk flag
    tool_started_at_by_run_id: dict[str, float] = {}
    progress_report_run_ids: set[str] = set()
    # Latest user-facing step (message, group) used to render idle heartbeat traces
    # on the same collapsing line. Set on node/tool start, cleared once the answer
    # streams or the step ends; None falls back to a generic heartbeat line.
    active_step: tuple[str, str] | None = None
    _log_runtime_debug(
        agent.config,
        "DeepAgents 开始执行：trace=%s session=%s user=%s thread_id=%s",
        trace_id,
        request.session_id,
        request.user_id,
        request.session_id,
    )
    tool_output_line_limit = agent.config.memory.short_term.tool_output_line_limit
    tool_output_char_limit = agent.config.memory.short_term.tool_output_char_limit
    diagnostics = RuntimeStreamDiagnostics(
        trace_id=trace_id,
        session_id=request.session_id,
        user_id=request.user_id,
    )
    lifecycle_tracker = DeepAgentsLifecycleTracker(
        trace_id=trace_id,
        session_id=request.session_id,
        user_id=request.user_id,
        debug_enabled=agent.config.runtime.deepagents_event_debug,
    )
    stream_create_started_at = time.perf_counter()
    _log_runtime_debug(
        agent.config,
        (
            "agent.runtime.stream.create.start trace_id=%s session_id=%s thread_id=%s "
            "input_type=%s configurable_keys=%s context_keys=%s"
        ),
        trace_id,
        request.session_id,
        request.session_id,
        type(runtime_input).__name__,
        _safe_mapping_keys(stream_config.get("configurable")),
        _safe_mapping_keys(stream_context),
    )
    try:
        event_stream = agent.runtime.astream_events(
            runtime_input,
            config=stream_config,
            context=stream_context,
            version="v2",
        )
    except Exception:
        logger.error(
            (
                "agent.runtime.stream.create.error trace_id=%s session_id=%s thread_id=%s "
                "elapsed_ms=%s"
            ),
            trace_id,
            request.session_id,
            request.session_id,
            _elapsed_ms(stream_create_started_at),
        )
        raise
    _log_runtime_debug(
        agent.config,
        (
            "agent.runtime.stream.create.end trace_id=%s session_id=%s thread_id=%s "
            "elapsed_ms=%s stream_type=%s"
        ),
        trace_id,
        request.session_id,
        request.session_id,
        _elapsed_ms(stream_create_started_at),
        type(event_stream).__name__,
    )
    try:
        while True:
            event = await _next_runtime_event(
                event_stream,
                request,
                agent,
                attempt_started_at,
                diagnostics,
                run_handle,
                first_delta_seen=first_delta_seen,
            )
            if event is _NO_RUNTIME_EVENT:
                break
            if not isinstance(event, dict):
                continue
            event_name = str(event.get("event", "unknown"))
            if event_name == _RUNTIME_HEARTBEAT_EVENT_NAME:
                heartbeat_trace = _format_heartbeat_trace_sse(
                    request,
                    agent.config,
                    active_step=active_step,
                    elapsed_ms=event.get("elapsed_ms"),
                )
                if heartbeat_trace is not None:
                    yield heartbeat_trace
                continue
            lifecycle_tracker.record_event(event)
            _record_stream_diagnostic_event(diagnostics, event)
            if not first_runtime_event_seen:
                first_runtime_event_seen = True
                _log_runtime_debug(
                    agent.config,
                    (
                        "DeepAgents 首个运行事件到达：trace=%s session=%s user=%s "
                        "耗时=%sms 事件=%s 节点=%s run=%s"
                    ),
                    trace_id,
                    request.session_id,
                    request.user_id,
                    _elapsed_ms(attempt_started_at),
                    event_name,
                    str(event.get("name", "")).strip() or "unknown",
                    _short_run_id(str(event.get("run_id", "")).strip()),
                )
            if agent.config.runtime.deepagents_event_debug:
                logger.info(
                    "DeepAgents 事件：trace=%s session=%s user=%s %s",
                    trace_id,
                    request.session_id,
                    request.user_id,
                    _format_runtime_event_debug(event, attempt_started_at, agent.config),
                )
            graph_trace = _format_graph_node_trace_sse(request, agent.config, event)
            if graph_trace is not None:
                node_message = str(_event_data(event).get("message") or "").strip()
                if node_message:
                    active_step = (node_message, GRAPH_NODE_TRACE_GROUP)
                yield graph_trace
                continue
            if event_name == "on_chat_model_start":
                _log_runtime_debug(
                    agent.config,
                    "DeepAgents 模型开始生成：trace=%s session=%s user=%s 耗时=%sms",
                    trace_id,
                    request.session_id,
                    request.user_id,
                    _elapsed_ms(attempt_started_at),
                )
            if event_name == "on_tool_start":
                run_id = str(event.get("run_id", "")).strip()
                if run_id:
                    tool_started_at_by_run_id[run_id] = time.perf_counter()
                if _is_report_progress_event(event):
                    if run_id:
                        progress_report_run_ids.add(run_id)
                    trace = _format_progress_report_trace_sse(request, agent.config, event)
                    if trace is not None:
                        yield trace
                    continue
                logger.info(
                    "工具开始：trace=%s session=%s user=%s 耗时=%sms 工具=%s 输入预览=\"%s\"",
                    trace_id,
                    request.session_id,
                    request.user_id,
                    _elapsed_ms(attempt_started_at),
                    str(event.get("name", "")).strip() or "unknown",
                    _runtime_event_input_preview(event, agent.config),
                )
                _record_runtime_event(event, capture.runtime_events, agent.config)
                _record_tool_start(event, capture.tool_calls, capture.tool_call_by_run_id)
                tool_message = _tool_trace_message(event, kind="tool_start")
                tool_group = _tool_trace_group(event)
                if tool_group:
                    active_step = (tool_message, tool_group)
                trace = _format_tool_trace_sse(request, agent.config, event, kind="tool_start")
                if trace is not None:
                    yield trace
                continue
            if event_name == "on_tool_end":
                run_id = str(event.get("run_id", "")).strip()
                tool_started_at = tool_started_at_by_run_id.pop(run_id, None)
                if (
                    (run_id and run_id in progress_report_run_ids)
                    or _is_report_progress_event(event, capture.tool_call_by_run_id)
                ):
                    progress_report_run_ids.discard(run_id)
                    continue
                logger.info(
                    (
                        "工具完成：trace=%s session=%s user=%s 总耗时=%sms "
                        "工具耗时=%s 工具=%s 输出预览=\"%s\""
                    ),
                    trace_id,
                    request.session_id,
                    request.user_id,
                    _elapsed_ms(attempt_started_at),
                    (
                        f"{_elapsed_ms(tool_started_at)}ms"
                        if tool_started_at is not None
                        else "未知"
                    ),
                    _trace_tool_name(event, capture.tool_call_by_run_id),
                    _runtime_event_output_preview(event, agent.config),
                )
                _record_runtime_event(event, capture.runtime_events, agent.config)
                trace = _format_tool_trace_sse(
                    request,
                    agent.config,
                    event,
                    kind="tool_end",
                    tool_call_by_run_id=capture.tool_call_by_run_id,
                )
                _record_tool_end(
                    event,
                    capture.tool_call_by_run_id,
                    output_line_limit=tool_output_line_limit,
                    output_char_limit=tool_output_char_limit,
                    trace_id=trace_id,
                    session_id=request.session_id,
                    user_id=request.user_id,
                    config=agent.config,
                )
                if trace is not None:
                    tool_end_group = _tool_trace_group(event)
                    if tool_end_group:
                        active_step = (
                            _tool_trace_message(
                                event,
                                kind="tool_end",
                                tool_call_by_run_id=capture.tool_call_by_run_id,
                            ),
                            tool_end_group,
                        )
                    yield trace
                continue
            interrupt_payload = _extract_interrupt_payload(event)
            if interrupt_payload is not None:
                capture.interrupted = True
                trace = _format_waiting_trace_sse(request, agent.config)
                if trace is not None:
                    yield trace
                yield _format_request_sse(
                    request,
                    "ask",
                    _format_interrupt_sse_data(request, interrupt_payload),
                )
                return
            if _is_runtime_event_relevant(event):
                _record_runtime_event(event, capture.runtime_events, agent.config)
            if event_name != "on_chat_model_stream":
                final_content = _extract_final_event_response_text(event)
                if capture.model_output_chars == 0 and final_content:
                    async for item in _emit_agent_delta(
                        request,
                        agent,
                        capture,
                        final_content,
                        attempt_started_at,
                        first_delta_seen=first_delta_seen,
                    ):
                        yield item
                    first_delta_seen = True
                    active_step = None
                continue
            if not first_model_stream_seen:
                first_model_stream_seen = True
                logger.info(
                    "DeepAgents 首个模型输出到达：trace=%s session=%s user=%s 耗时=%sms",
                    trace_id,
                    request.session_id,
                    request.user_id,
                    _elapsed_ms(attempt_started_at),
                )
            chunk = event.get("data", {}).get("chunk")
            if agent.config.expose_reasoning:
                reasoning = _extract_reasoning_delta(chunk)
                if reasoning:
                    if not reasoning_logged[0]:
                        reasoning_logged[0] = True
                        _log_reasoning_chunk_shape(agent.config, chunk)
                    yield _emit_agent_reasoning(request, reasoning)
            content = _extract_text_delta(chunk)
            if not content:
                continue
            async for item in _emit_agent_delta(
                request,
                agent,
                capture,
                content,
                attempt_started_at,
                first_delta_seen=first_delta_seen,
            ):
                yield item
            first_delta_seen = True
            active_step = None
    except BaseException:
        lifecycle_tracker.abort_open_runs()
        raise
    finally:
        close = getattr(event_stream, "aclose", None)
        if close is not None:
            await close()


async def _emit_agent_delta(
    request: ChatStreamRequest,
    agent: AgentHandle,
    capture: RuntimeAttemptCapture,
    content: str,
    attempt_started_at: float,
    *,
    first_delta_seen: bool,
) -> AsyncIterator[str]:
    """Record and emit one assistant response delta for the current stream."""

    capture.agent_output.append(content)
    capture.model_output_chars += len(content)
    if not first_delta_seen:
        capture.first_delta_ms = _elapsed_ms(attempt_started_at)
        logger.info(
            (
                "首个响应片段已发送：trace=%s session=%s user=%s "
                "耗时=%sms 字符数=%s 内容预览=\"%s\""
            ),
            _request_trace_id(request),
            request.session_id,
            request.user_id,
            _elapsed_ms(attempt_started_at),
            len(content),
            _preview(content, config=agent.config),
        )
    yield _format_request_sse(
        request,
        "delta",
        {
            "session_id": request.session_id,
            "content": content,
        },
    )


def _extract_final_event_response_text(event: dict[str, Any]) -> str:
    """Return final assistant text from non-stream runtime completion events."""

    event_name = str(event.get("event", "")).strip()
    if event_name not in {"on_chat_model_end", "on_chain_end"}:
        return ""
    return _extract_final_response_text(_event_data(event).get("output"))


async def _next_runtime_event(
    event_stream: AsyncIterator[dict[str, Any]],
    request: ChatStreamRequest,
    agent: AgentHandle,
    attempt_started_at: float,
    diagnostics: RuntimeStreamDiagnostics,
    run_handle: ActiveRunHandle,
    *,
    first_delta_seen: bool,
) -> dict[str, Any] | object:
    """Read one runtime event with first-token and total response timeout protection."""

    total_timeout = agent.config.runtime.response_timeout_seconds - (
        time.perf_counter() - attempt_started_at
    )
    if total_timeout <= 0:
        raise TimeoutError(
            f"Agent response timed out after {agent.config.runtime.response_timeout_seconds:g}s."
        )
    if first_delta_seen or diagnostics.runtime_activity_seen:
        timeout = total_timeout
        timeout_kind = "response"
    else:
        timeout = min(total_timeout, agent.config.runtime.first_token_timeout_seconds)
        timeout_kind = "first_activity"
    _log_runtime_debug(
        agent.config,
        "DeepAgents 等待运行事件：trace=%s session=%s user=%s 阶段=%s 等待上限=%ss 已有响应片段=%s",
        _request_trace_id(request),
        request.session_id,
        request.user_id,
        timeout_kind,
        f"{timeout:g}",
        first_delta_seen,
    )
    wait_started_at = time.perf_counter()
    diagnostics.next_index += 1
    wait_index = diagnostics.next_index
    _log_runtime_debug(
        agent.config,
        (
            "agent.runtime.stream.next.start trace_id=%s session_id=%s thread_id=%s "
            "wait_index=%s stage=%s timeout_seconds=%s last_event=%s "
            "seen_chat_model_start=%s seen_tool_start=%s runtime_activity_seen=%s"
        ),
        diagnostics.trace_id,
        diagnostics.session_id,
        diagnostics.session_id,
        wait_index,
        timeout_kind,
        f"{timeout:g}",
        diagnostics.last_event_summary,
        diagnostics.seen_chat_model_start,
        diagnostics.seen_tool_start,
        diagnostics.runtime_activity_seen,
    )
    deadline = wait_started_at + timeout
    heartbeat_interval = agent.config.runtime.deepagents_wait_debug_interval_seconds
    next_event_task: asyncio.Task[dict[str, Any]] | None = None
    cancel_task: asyncio.Task[bool] | None = None
    try:
        # Resume the in-flight read carried over from a prior heartbeat tick, or
        # start a fresh one. Reusing the task avoids dropping a runtime event that
        # may have arrived while a heartbeat sentinel was being surfaced.
        next_event_task = diagnostics.pending_event_task or asyncio.create_task(
            anext(event_stream)
        )
        diagnostics.pending_event_task = None
        cancel_task = asyncio.create_task(run_handle.event.wait())
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError
            done, _ = await asyncio.wait(
                {next_event_task, cancel_task},
                timeout=min(remaining, heartbeat_interval),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done:
                if next_event_task is not None and not next_event_task.done():
                    next_event_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await next_event_task
                logger.info(
                    (
                        "agent.runtime.stream.next.canceled trace_id=%s session_id=%s "
                        "thread_id=%s wait_index=%s stage=%s elapsed_ms=%s"
                    ),
                    diagnostics.trace_id,
                    diagnostics.session_id,
                    diagnostics.session_id,
                    wait_index,
                    timeout_kind,
                    _elapsed_ms(wait_started_at),
                )
                raise AgentRunCanceled
            if next_event_task in done:
                event = next_event_task.result()
                _log_runtime_debug(
                    agent.config,
                    (
                        "agent.runtime.stream.next.end trace_id=%s session_id=%s "
                        "thread_id=%s wait_index=%s stage=%s elapsed_ms=%s event=%s"
                    ),
                    diagnostics.trace_id,
                    diagnostics.session_id,
                    diagnostics.session_id,
                    wait_index,
                    timeout_kind,
                    _elapsed_ms(wait_started_at),
                    _runtime_event_summary(event),
                )
                return event
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError
            logger.debug(
                (
                    "DeepAgents 仍在等待事件：trace=%s session=%s user=%s "
                    "阶段=%s 已等待=%ss 剩余=%ss 已有响应片段=%s"
                ),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                timeout_kind,
                f"{time.perf_counter() - wait_started_at:g}",
                f"{remaining:g}",
                first_delta_seen,
            )
            # Idle heartbeat tick: surface a keep-alive sentinel so the outer
            # stream can refresh the active progress line, while carrying the
            # still-pending read forward so no real event is dropped.
            diagnostics.pending_event_task = next_event_task
            return {
                "event": _RUNTIME_HEARTBEAT_EVENT_NAME,
                "elapsed_ms": _elapsed_ms(attempt_started_at),
            }
    except StopAsyncIteration:
        _log_runtime_debug(
            agent.config,
            (
                "agent.runtime.stream.next.end trace_id=%s session_id=%s thread_id=%s "
                "wait_index=%s stage=%s elapsed_ms=%s event=stop"
            ),
            diagnostics.trace_id,
            diagnostics.session_id,
            diagnostics.session_id,
            wait_index,
            timeout_kind,
            _elapsed_ms(wait_started_at),
        )
        return _NO_RUNTIME_EVENT
    except TimeoutError as exc:
        if next_event_task is not None and not next_event_task.done():
            next_event_task.cancel()
            with suppress(asyncio.CancelledError):
                await next_event_task
        limit = (
            agent.config.runtime.response_timeout_seconds
            if timeout_kind == "response"
            else agent.config.runtime.first_token_timeout_seconds
        )
        logger.error(
            (
                "agent.runtime.stream.next.timeout trace_id=%s session_id=%s thread_id=%s "
                "wait_index=%s stage=%s elapsed_ms=%s timeout_seconds=%s last_event=%s "
                "seen_chat_model_start=%s seen_tool_start=%s runtime_activity_seen=%s"
            ),
            diagnostics.trace_id,
            diagnostics.session_id,
            diagnostics.session_id,
            wait_index,
            timeout_kind,
            _elapsed_ms(wait_started_at),
            f"{limit:g}",
            diagnostics.last_event_summary,
            diagnostics.seen_chat_model_start,
            diagnostics.seen_tool_start,
            diagnostics.runtime_activity_seen,
        )
        logger.error(
            "Agent 执行超时：trace=%s session=%s user=%s 耗时=%sms 阶段=%s 超时秒数=%s",
            _request_trace_id(request),
            request.session_id,
            request.user_id,
            _elapsed_ms(attempt_started_at),
            timeout_kind,
            f"{limit:g}",
        )
        raise TimeoutError(f"Agent {timeout_kind} timed out after {limit:g}s.") from exc
    except AgentRunCanceled:
        raise
    except Exception:
        logger.error(
            (
                "agent.runtime.stream.next.error trace_id=%s session_id=%s thread_id=%s "
                "wait_index=%s stage=%s elapsed_ms=%s last_event=%s"
            ),
            diagnostics.trace_id,
            diagnostics.session_id,
            diagnostics.session_id,
            wait_index,
            timeout_kind,
            _elapsed_ms(wait_started_at),
            diagnostics.last_event_summary,
        )
        raise
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            with suppress(asyncio.CancelledError):
                await cancel_task


def _safe_mapping_keys(value: Any) -> str:
    """Return sorted mapping keys without exposing values."""

    if not isinstance(value, dict):
        return "none"
    return ",".join(sorted(str(key) for key in value)) or "none"


def _record_stream_diagnostic_event(
    diagnostics: RuntimeStreamDiagnostics,
    event: dict[str, Any],
) -> None:
    """Update sanitized stream diagnostic state from one runtime event."""

    event_name = str(event.get("event", "unknown")).strip() or "unknown"
    diagnostics.last_event_summary = _runtime_event_summary(event)
    if event_name == "on_chat_model_start":
        diagnostics.seen_chat_model_start = True
        diagnostics.runtime_activity_seen = True
    if event_name == "on_chat_model_stream":
        diagnostics.runtime_activity_seen = True
    if event_name == "on_tool_start":
        diagnostics.seen_tool_start = True
        diagnostics.runtime_activity_seen = True
    if event_name.startswith("on_custom_"):
        diagnostics.runtime_activity_seen = True


def _runtime_event_summary(event: Any) -> str:
    """Return a sanitized runtime event summary without event payload content."""

    if not isinstance(event, dict):
        return f"type={type(event).__name__}"
    event_name = str(event.get("event", "unknown")).strip() or "unknown"
    name = str(event.get("name", "")).strip() or "unknown"
    run_id = _short_run_id(str(event.get("run_id", "")).strip())
    return (
        f"event={event_name} category={_runtime_event_category(event_name)} "
        f"name={name} run={run_id}"
    )


def _format_runtime_event_debug(
    event: dict[str, Any],
    attempt_started_at: float,
    config: AgentConfig,
) -> str:
    """Return a compact readable summary for one DeepAgents stream event."""

    event_name = str(event.get("event", "unknown")).strip() or "unknown"
    name = str(event.get("name", "")).strip()
    run_id = str(event.get("run_id", "")).strip()
    parent_run_id = _parent_run_id(event)
    parts = [
        f"事件={event_name}",
        f"分类={_runtime_event_category(event_name)}",
        f"节点/工具={name or 'unknown'}",
        f"run={_short_run_id(run_id)}",
        f"parent={_short_run_id(parent_run_id)}",
        f"耗时={_elapsed_ms(attempt_started_at)}ms",
    ]
    input_preview = _runtime_event_input_preview(event, config)
    output_preview = _runtime_event_output_preview(event, config)
    if input_preview:
        parts.append(f"输入预览=\"{input_preview}\"")
    if output_preview:
        parts.append(f"输出预览=\"{output_preview}\"")
    return " ".join(parts)


def _runtime_event_category(event_name: str) -> str:
    """Classify LangChain stream event names into human-readable diagnostic groups."""

    if event_name.startswith("on_chat_model_") or event_name.startswith("on_llm_"):
        return "model"
    if event_name.startswith("on_tool_"):
        return "tool"
    if event_name.startswith("on_chain_") or event_name.startswith("on_graph_"):
        return "chain/graph"
    if event_name.startswith("on_retriever_"):
        return "retriever"
    if event_name.startswith("on_custom_"):
        return "custom"
    return "unknown"


def _runtime_lifecycle_category(event_name: str) -> str | None:
    """Return lifecycle-supported event categories and ignore noisy stream/custom events."""

    if not (
        event_name.endswith("_start")
        or event_name.endswith("_end")
        or event_name.endswith("_error")
    ):
        return None
    category = _runtime_event_category(event_name)
    if category in {"chain/graph", "model", "tool", "retriever"}:
        return category
    return None


def _parent_run_id(event: dict[str, Any]) -> str:
    """Return the nearest parent run ID from LangChain v2 event metadata."""

    parent_ids = event.get("parent_ids")
    if isinstance(parent_ids, list) and parent_ids:
        return str(parent_ids[-1] or "").strip()
    parent_run_id = event.get("parent_run_id")
    return str(parent_run_id or "").strip()


def _short_run_id(run_id: str) -> str:
    """Return a short event run identifier for log correlation."""

    if not run_id:
        return "无"
    return run_id[:8]


def _runtime_event_input_preview(
    event: dict[str, Any],
    config: AgentConfig,
    *,
    limit: int = 160,
) -> str:
    """Return a redacted one-line preview of a runtime event input payload."""

    data = _event_data(event)
    if "input" not in data:
        return ""
    return _preview(serialize_tool_call_input(data.get("input")), limit=limit, config=config)


def _runtime_event_output_preview(
    event: dict[str, Any],
    config: AgentConfig,
    *,
    limit: int = 160,
) -> str:
    """Return a redacted one-line preview of a runtime event output payload."""

    data = _event_data(event)
    if "output" in data:
        output = truncate_tool_output(data.get("output"), 20)
    elif "chunk" in data:
        output = _extract_text_delta(data.get("chunk")) or serialize_tool_call_input(
            data.get("chunk")
        )
    else:
        return ""
    return _preview(output, limit=limit, config=config)


def _is_report_progress_event(
    event: dict[str, Any],
    tool_call_by_run_id: dict[str, ToolCallSummary] | None = None,
) -> bool:
    """Return whether a runtime event belongs to the internal progress tool."""

    tool_name = str(event.get("name") or "").strip()
    if tool_name == REPORT_PROGRESS_TOOL:
        return True
    run_id = str(event.get("run_id", "")).strip()
    if tool_call_by_run_id is None or not run_id:
        return False
    call = tool_call_by_run_id.get(run_id)
    return call is not None and str(call.get("name") or "").strip() == REPORT_PROGRESS_TOOL


def _format_progress_report_trace_sse(
    request: ChatStreamRequest,
    config: AgentConfig,
    event: dict[str, Any],
) -> str | None:
    """Build a public planning/progress trace from a report_progress tool start."""

    report = _extract_progress_report(_event_data(event).get("input"))
    return _format_trace_sse(
        request,
        config,
        kind=report["kind"],
        message=report["message"],
    )


def _extract_progress_report(raw_input: Any) -> dict[str, str]:
    """Normalize report_progress inputs from dict or JSON-string tool payloads."""

    payload: dict[str, Any] = {}
    if isinstance(raw_input, dict):
        payload = raw_input
    elif isinstance(raw_input, str):
        try:
            parsed = json.loads(raw_input)
        except json.JSONDecodeError:
            payload = {"message": raw_input}
        else:
            if isinstance(parsed, dict):
                payload = parsed
            else:
                payload = {"message": raw_input}
    message = _sanitize_progress_message(str(payload.get("message", "")).strip())
    kind = str(payload.get("kind", "progress")).strip()
    if kind not in {"planning", "progress"}:
        kind = "progress"
    return {
        "kind": kind,
        "message": message or "Working on it.",
    }


def _sanitize_progress_message(message: str) -> str:
    """Redact secrets and cap public progress text to a small display-safe size."""

    sanitized = " ".join(message.split())
    for pattern in SECRET_PATTERNS:
        sanitized = pattern.sub(_redact_progress_secret_match, sanitized)
    if len(sanitized) <= PROGRESS_MESSAGE_MAX_CHARS:
        return sanitized
    return sanitized[: PROGRESS_MESSAGE_MAX_CHARS - 3].rstrip() + "..."


def _redact_progress_secret_match(match: re.Match[str]) -> str:
    """Return a stable replacement for supported progress secret patterns."""

    if match.lastindex:
        return f"{match.group(1)}=[redacted]"
    return "[redacted]"


def _format_tool_trace_sse(
    request: ChatStreamRequest,
    config: AgentConfig,
    event: dict[str, Any],
    *,
    kind: str,
    tool_call_by_run_id: dict[str, ToolCallSummary] | None = None,
) -> str | None:
    """Build a sanitized public trace SSE for tool start and end runtime events."""

    message = _tool_trace_message(event, kind=kind, tool_call_by_run_id=tool_call_by_run_id)
    # Group start/end of the same tool call under its run_id so the client merges
    # "正在检索..." and "...完成，找到 N 条" onto one line that updates in place.
    return _format_trace_sse(
        request,
        config,
        kind=kind,
        message=message,
        group=_tool_trace_group(event),
    )


def _tool_trace_message(
    event: dict[str, Any],
    *,
    kind: str,
    tool_call_by_run_id: dict[str, ToolCallSummary] | None = None,
) -> str:
    """Return the public progress message for a tool start/end runtime event."""

    tool_name = _trace_tool_name(event, tool_call_by_run_id)
    if tool_name == MEMORY_SEARCH_TOOL_NAME:
        return _memory_search_trace_message(event, kind=kind)
    if tool_name == LONG_TERM_MEMORY_MANAGER_TOOL_NAME:
        return _memory_inspect_trace_message(event, kind=kind)
    return (
        f"正在调用工具: {tool_name}"
        if kind == "tool_start"
        else f"工具完成: {tool_name}"
    )


def _tool_trace_group(event: dict[str, Any]) -> str | None:
    """Return a stable per-tool-call group key derived from the event run_id."""

    run_id = str(event.get("run_id", "")).strip()
    return f"tool:{run_id}" if run_id else None


def _format_graph_node_trace_sse(
    request: ChatStreamRequest,
    config: AgentConfig,
    event: dict[str, Any],
) -> str | None:
    """Build a public trace SSE for Orange outer graph node-start progress events.

    Outer-graph node starts (compliance_review / memory_route_gate / recall …) are
    surfaced to the user-facing thinking stream so slow pre-deepagents stages are
    not silent. All node traces share ``GRAPH_NODE_TRACE_GROUP`` so successive
    nodes collapse onto one line that updates in place rather than accumulating.
    Returns None for non-node events so the caller's dispatch stays stable.
    """

    if (
        event.get("event") != "on_custom_event"
        or event.get("name") != GRAPH_NODE_START_EVENT_NAME
    ):
        return None
    data = _event_data(event)
    if data.get("kind") != GRAPH_NODE_START_KIND:
        return None
    message = str(data.get("message") or "").strip()
    if not message:
        return None
    return _format_trace_sse(
        request,
        config,
        kind=GRAPH_NODE_START_KIND,
        message=message,
        group=GRAPH_NODE_TRACE_GROUP,
    )


def _memory_search_trace_message(event: dict[str, Any], *, kind: str) -> str:
    """Return a safe public trace message for memory_search lifecycle events."""

    if kind == "tool_start":
        return "正在检索历史记忆..."
    return f"历史记忆检索完成，找到 {_memory_search_result_count(event)} 条相关记忆"


def _memory_inspect_trace_message(event: dict[str, Any], *, kind: str) -> str:
    """Return a safe public trace message for long-term memory inspection events."""

    if kind == "tool_start":
        return "正在查看长期记忆..."
    return f"长期记忆查看完成，返回 {_memory_inspect_result_count(event)} 条记忆"


def _memory_inspect_result_count(event: dict[str, Any]) -> int:
    """Parse the long-term memory manager result count from a tool-end event."""

    output = _event_data(event).get("output")
    if not isinstance(output, str):
        return 0
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return 0
    if not isinstance(parsed, dict):
        return 0
    total_items = parsed.get("total_items")
    if isinstance(total_items, int):
        return max(0, total_items)
    groups = parsed.get("groups")
    if not isinstance(groups, list):
        return 0
    count = 0
    for group in groups:
        items = group.get("items") if isinstance(group, dict) else None
        if isinstance(items, list):
            count += len(items)
    return count


def _memory_search_result_count(event: dict[str, Any]) -> int:
    """Parse the sanitized memory_search result count from a tool-end event."""

    output = _event_data(event).get("output")
    if not isinstance(output, str):
        return 0
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return 0
    results = parsed.get("results") if isinstance(parsed, dict) else None
    return len(results) if isinstance(results, list) else 0


def _trace_tool_name(
    event: dict[str, Any],
    tool_call_by_run_id: dict[str, ToolCallSummary] | None = None,
) -> str:
    """Return a public tool name from event metadata or prior start capture."""

    tool_name = str(event.get("name") or "").strip()
    if tool_name:
        return tool_name
    run_id = str(event.get("run_id", "")).strip()
    if tool_call_by_run_id is not None and run_id:
        call = tool_call_by_run_id.get(run_id)
        if call is not None:
            return str(call.get("name") or "unknown").strip() or "unknown"
    return "unknown"


def _format_waiting_trace_sse(
    request: ChatStreamRequest,
    config: AgentConfig,
) -> str | None:
    """Build the sanitized public trace SSE emitted before an interrupt ask event."""

    return _format_trace_sse(
        request,
        config,
        kind="waiting_for_user",
        message="等待用户补充信息",
    )


def _format_heartbeat_trace_sse(
    request: ChatStreamRequest,
    config: AgentConfig,
    *,
    active_step: tuple[str, str] | None,
    elapsed_ms: Any,
) -> str | None:
    """Build a keep-alive trace refreshing the active step's line with elapsed time.

    When a step is active its (message, group) is reused so the client updates that
    same line in place; otherwise a generic processing line under a stable heartbeat
    group is emitted. Returns None when thinking exposure is disabled or no elapsed
    value is available.
    """

    seconds = _heartbeat_elapsed_seconds(elapsed_ms)
    if seconds is None:
        return None
    suffix = f"（已等待 {seconds}s）"
    if active_step is not None:
        base_message, group = active_step
        message = f"{base_message}{suffix}"
    else:
        message = f"正在处理...{suffix}"
        group = HEARTBEAT_TRACE_GROUP
    return _format_trace_sse(
        request,
        config,
        kind=HEARTBEAT_TRACE_KIND,
        message=message,
        group=group,
    )


def _heartbeat_elapsed_seconds(elapsed_ms: Any) -> int | None:
    """Return whole elapsed seconds from a heartbeat event's elapsed_ms, or None."""

    if not isinstance(elapsed_ms, (int, float)):
        return None
    return max(0, int(elapsed_ms // 1000))


def _format_trace_sse(
    request: ChatStreamRequest,
    config: AgentConfig,
    *,
    kind: str,
    message: str,
    group: str | None = None,
) -> str | None:
    """Build a trace SSE payload when sanitized progress exposure is enabled.

    ``group`` is an optional stable key that lets the client collapse repeated
    traces of one logical step (tool start/end, successive graph nodes, idle
    heartbeats) onto a single thinking-stream line that updates in place. When
    empty/None no ``group`` field is emitted, preserving the prior payload shape.
    """

    if not config.expose_thinking:
        return None
    data: dict[str, Any] = {
        "session_id": request.session_id,
        "kind": kind,
        "message": message,
    }
    if group:
        data["group"] = group
    return _format_request_sse(request, "trace", data)


async def _runtime_input(
    request: ChatStreamRequest,
    agent: AgentHandle,
    extra_context: str | None = None,
    attachment_context: dict[str, Any] | None = None,
) -> dict[str, Any] | Command:
    """Build graph runtime input for a new user message or an interrupt resume."""

    _log_runtime_debug(
        agent.config,
        "准备运行时输入：trace=%s session=%s user=%s 恢复interrupt=%s",
        _request_trace_id(request),
        request.session_id,
        request.user_id,
        request.reply_to_interrupt_id is not None,
    )
    if request.reply_to_interrupt_id is not None:
        return Command(resume={request.reply_to_interrupt_id: request.message})
    return _runtime_input_from_messages(
        await _runtime_messages(request, agent),
        extra_context,
        deepagents_event_debug=agent.config.runtime.deepagents_event_debug,
        attachment_context=attachment_context,
    )


def _validate_interrupt_resume_ready(request: ChatStreamRequest, agent: AgentHandle) -> None:
    """Fail fast when an interrupt reply cannot be resumed without a checkpointer."""

    if request.reply_to_interrupt_id is None:
        return
    if _agent_has_checkpointer(agent):
        return
    raise RuntimeError(
        "Interrupt resume requires agent.checkpoint.enabled with a configured checkpointer."
    )


def _agent_has_checkpointer(agent: AgentHandle) -> bool:
    """Return whether the active runtime can persist and resume LangGraph interrupts."""

    if agent.checkpointer is not None:
        return True
    runtime_checkpointer = getattr(agent.runtime, "checkpointer", None)
    if runtime_checkpointer is not None:
        return True
    graph = getattr(agent.runtime, "graph", None)
    return getattr(graph, "checkpointer", None) is not None


def _runtime_input_from_messages(
    messages: list[dict[str, str]],
    extra_context: str | None = None,
    *,
    deepagents_event_debug: bool = False,
    attachment_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return outer graph input, preserving retry context and debug behavior."""

    runtime_input: dict[str, Any] = {"messages": messages}
    if deepagents_event_debug:
        runtime_input["deepagents_event_debug"] = True
    if extra_context is not None and extra_context.strip():
        runtime_input["extra_context"] = extra_context.strip()
    if attachment_context:
        runtime_input[ATTACHMENT_CONTEXT_STATE_KEY] = attachment_context
    return runtime_input


def _estimate_runtime_context_tokens(runtime_input: Any) -> RuntimeContextTokenEstimate:
    """Estimate token, message, and character counts for chat runtime context.

    Only explicit ``{"messages": [...]}`` runtime inputs are treated as context.
    Interrupt resume commands and unknown input shapes return an unknown zero estimate.
    """

    if isinstance(runtime_input, Command) or not isinstance(runtime_input, dict):
        return RuntimeContextTokenEstimate(0, 0, 0, "unknown")
    messages = runtime_input.get("messages")
    if not isinstance(messages, list):
        return RuntimeContextTokenEstimate(0, 0, 0, "unknown")
    rendered_messages = [_render_runtime_context_message(message) for message in messages]
    rendered_context = "\n".join(rendered_messages)
    return RuntimeContextTokenEstimate(
        token_estimate=estimate_tokens(rendered_context),
        message_count=len(messages),
        char_count=len(rendered_context),
        token_source="messages",
    )


def _render_runtime_context_message(message: Any) -> str:
    """Render one runtime message into stable text for low-cost token estimation."""

    if isinstance(message, dict):
        role = _stringify_runtime_context_value(message.get("role", ""))
        content = _stringify_runtime_context_value(message.get("content", ""))
    else:
        role = _stringify_runtime_context_value(
            getattr(message, "role", getattr(message, "type", ""))
        )
        content = _stringify_runtime_context_value(getattr(message, "content", message))
    return f"{role}: {content}"


def _stringify_runtime_context_value(value: Any) -> str:
    """Convert runtime context values to text without raising into the stream path."""

    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if value is None:
        return ""
    try:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return str(value)
    except Exception:  # noqa: BLE001
        return repr(value)


def _extract_interrupt_payload(event: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the first LangGraph interrupt payload from a stream event."""

    interrupt_items = _find_interrupt_items(event)
    if not interrupt_items:
        return None
    interrupt_item = interrupt_items[0]
    if isinstance(interrupt_item, dict):
        interrupt_id = str(
            interrupt_item.get("id") or interrupt_item.get("interrupt_id") or ""
        ).strip()
        value = interrupt_item.get("value", interrupt_item)
    else:
        interrupt_id = str(getattr(interrupt_item, "id", "")).strip()
        value = getattr(interrupt_item, "value", None)
    if not isinstance(value, dict):
        value = {}
    payload = dict(value)
    if interrupt_id:
        payload["interrupt_id"] = interrupt_id
    elif "interrupt_id" not in payload and "id" in payload:
        payload["interrupt_id"] = payload["id"]
    return payload


def _find_interrupt_items(value: Any) -> list[Any]:
    """Recursively find LangGraph interrupt objects in event dictionaries."""

    if isinstance(value, dict):
        found: list[Any] = []
        if "__interrupt__" in value:
            found.extend(_as_list(value["__interrupt__"]))
        for item in value.values():
            found.extend(_find_interrupt_items(item))
        return found
    if isinstance(value, (list, tuple)):
        found = []
        for item in value:
            found.extend(_find_interrupt_items(item))
        return found
    return []


def _as_list(value: Any) -> list[Any]:
    """Return a list representation for scalar, list, or tuple values."""

    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _format_interrupt_sse_data(
    request: ChatStreamRequest,
    interrupt_payload: dict[str, Any],
) -> dict[str, Any]:
    """Normalize an interrupt payload into the public agent SSE ask event."""

    kind = interrupt_payload.get("kind")
    if kind not in {"question", "choice"}:
        kind = "question"

    raw_options = interrupt_payload.get("options")
    options = [str(option) for option in raw_options] if isinstance(raw_options, list) else []

    interrupt_id = str(interrupt_payload.get("interrupt_id", "")).strip()
    message = str(
        interrupt_payload.get("message")
        or interrupt_payload.get("question")
        or "The agent needs more information."
    )
    return {
        "session_id": request.session_id,
        "interrupt_id": interrupt_id,
        "kind": kind,
        "message": message,
        "options": options,
    }


async def _retrieve_experience_lessons_for_error(
    request: ChatStreamRequest,
    agent: AgentHandle,
    exc: Exception,
    capture: RuntimeAttemptCapture,
) -> list[dict[str, Any]]:
    """Best-effort retrieval of experience lessons for a failed runtime attempt."""

    retriever = getattr(agent.experience_lesson_memory, "retrieve_for_error", None)
    if retriever is None:
        return []
    error_message = _safe_error_message(exc, agent.config)
    logger.info(
        "agent.memory.experience.retry_retrieve_start session_id=%s user_id=%s "
        "error=%s user_message=%s runtime_event_count=%s top_k=%s "
        "retry_max_lessons=%s retry_max_lesson_tokens=%s",
        request.session_id,
        request.user_id,
        _preview(error_message, config=agent.config),
        _preview(request.message, config=agent.config),
        len(capture.runtime_events),
        agent.config.memory.experience.similarity_top_k,
        agent.config.memory.experience.retry_max_lessons,
        agent.config.memory.experience.retry_max_lesson_tokens,
    )
    try:
        lessons = await retriever(
            user_id=request.user_id,
            session_id=request.session_id,
            user_message=request.message,
            error_message=error_message,
            runtime_events=capture.runtime_events,
            top_k=agent.config.memory.experience.similarity_top_k,
        )
    except Exception:  # noqa: BLE001
        logger.exception(
            "agent.memory.experience.retry_retrieve_failed session_id=%s user_id=%s",
            request.session_id,
            request.user_id,
        )
        return []
    if not isinstance(lessons, list):
        return []
    valid_lessons = [lesson for lesson in lessons if isinstance(lesson, dict)]
    logger.info(
        "agent.memory.experience.retry_retrieve_done session_id=%s user_id=%s "
        "lesson_count=%s lesson_ids=%s",
        request.session_id,
        request.user_id,
        len(valid_lessons),
        _lesson_id_list(valid_lessons),
    )
    return valid_lessons


def _lesson_id_list(lessons: list[dict[str, Any]]) -> str:
    """Return a compact comma-separated lesson id list for retry retrieval logs."""

    lesson_ids = [str(lesson.get("id", "")).strip() for lesson in lessons]
    return ",".join(lesson_id for lesson_id in lesson_ids if lesson_id) or "none"


def _render_experience_retry_context(
    exc: Exception,
    lessons: list[dict[str, Any]],
    config: AgentConfig,
) -> str:
    """Render optional experience lessons as retry-only system context."""

    lines = [
        "以下经验教训来自历史错误处理记录，仅作为当前错误处理的参考选项，不是强制规则；是否采用由你结合当前错误自行判断。",
        "本轮用户请求优先，经验教训仅用于当前错误恢复，不代表用户当前目标。",
        "恢复后仍需围绕本轮 user_message 输出答案，不要把回答改写成历史错误处理。",
        "如需提及历史错误，只能在答案末尾作为可选后续追问。",
        f"当前错误: {_safe_error_message(exc, config)}",
        "",
        "可参考的经验教训:",
    ]
    for index, lesson in enumerate(lessons, start=1):
        trigger_reasons = lesson.get("trigger_reasons", [])
        if isinstance(trigger_reasons, list):
            trigger_text = ", ".join(str(reason) for reason in trigger_reasons)
        else:
            trigger_text = str(trigger_reasons)
        lines.extend(
            [
                f"{index}. scenario: {lesson.get('scenario', '')}",
                f"   guidance: {lesson.get('guidance', '')}",
                f"   lesson: {lesson.get('lesson', '')}",
                f"   trigger_reasons: {trigger_text}",
                f"   score: {lesson.get('score', '')}",
            ]
        )
    return "\n".join(lines)


async def _runtime_messages(
    request: ChatStreamRequest,
    agent: AgentHandle,
) -> list[dict[str, str]]:
    """Build the raw user message list; graph nodes add memory system contexts."""

    _ = agent
    return [{"role": "user", "content": request.message}]


async def _record_successful_turn(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    tool_calls: list[ToolCallSummary],
    runtime_events: list[dict[str, Any]],
) -> None:
    """Persist a completed turn through durable jobs or local fallback memory tasks."""

    mentioned_at = datetime.now(UTC).isoformat()
    if _should_skip_system_memory(request):
        _log_runtime_debug(
            agent.config,
            (
                "agent.memory.system.skip_source trace_id=%s session_id=%s "
                "user_id=%s source=%s"
            ),
            _request_trace_id(request),
            request.session_id,
            request.user_id,
            request.source,
        )
        return
    recent_history = await _experience_extraction_history(request, agent)
    memory_plan = await _build_memory_write_plan(
        request=request,
        agent=agent,
        agent_output=agent_output,
        runtime_events=runtime_events,
        recent_history=recent_history,
    )
    if _persist_post_turn_jobs(
        request,
        agent,
        agent_output,
        tool_calls,
        runtime_events,
        mentioned_at,
        recent_history,
        memory_plan,
    ):
        return
    _schedule_long_term_memory_update(request, agent, mentioned_at)
    _schedule_memory_updates(
        request,
        agent,
        agent_output,
        tool_calls,
        runtime_events,
        mentioned_at,
        recent_history,
        memory_plan,
    )
    if agent.short_term_queue is None:
        return
    if _should_skip_short_term_memory(request):
        _log_runtime_debug(
            agent.config,
            (
                "agent.memory.short_term.skip_system_source trace_id=%s session_id=%s "
                "user_id=%s source=%s"
            ),
            _request_trace_id(request),
            request.session_id,
            request.user_id,
            request.source,
        )
        return
    turn = ShortTermTurn.create(
        session_id=request.session_id,
        user_id=request.user_id,
        user_message=request.message,
        agent_message=agent_output,
        tool_calls=tool_calls,
        source=request.source,
    )
    try:
        started_at = time.perf_counter()
        compaction = await ShortTermTurnCompactor(config=agent.config).compact_for_queue(turn)
        _log_short_term_turn_compaction(request, agent.config, compaction)
        _schedule_short_term_mongo_write(request, agent, compaction.turn)
        snapshot = await agent.short_term_queue.aappend_turn(compaction.turn)
    except Exception:  # noqa: BLE001
        logger.exception(
            "agent.memory.short_term.write_failed trace_id=%s session_id=%s user_id=%s",
            _request_trace_id(request),
            request.session_id,
            request.user_id,
        )
        return
    _log_runtime_debug(
        agent.config,
        ("agent.memory.short_term.write trace_id=%s session_id=%s user_id=%s "
         "elapsed_ms=%s snapshot_turns=%s"),
        _request_trace_id(request),
        request.session_id,
        request.user_id,
        _elapsed_ms(started_at),
        len(snapshot or []),
    )
    if snapshot:
        _schedule_compression(request, agent, snapshot)


def _persist_post_turn_jobs(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    tool_calls: list[ToolCallSummary],
    runtime_events: list[dict[str, Any]],
    mentioned_at: str,
    recent_history: list[dict[str, Any]],
    memory_plan: MemoryWritePlan,
) -> bool:
    """Persist durable post-turn facts and return whether durable mode owns side effects."""

    if not agent.config.memory.enabled or not agent.config.memory.post_turn_jobs.enabled:
        return False
    try:
        store = MongoPostTurnJobStore.from_config(agent.config)
        turn = PostTurnRecord.create(
            trace_id=_request_trace_id(request),
            user_id=request.user_id,
            session_id=request.session_id,
            source=request.source,
            user_message=request.message,
            agent_output=agent_output,
            tool_calls=[dict(call) for call in tool_calls],
            runtime_events=[dict(event) for event in runtime_events],
            mentioned_at=mentioned_at,
            recent_history=list(recent_history),
        )
        job_types = list(
            dict.fromkeys(
                [
                    JOB_TYPE_SHORT_TERM_MEMORY,
                    JOB_TYPE_MEMORY_COMPRESSION,
                    *memory_plan.enabled_job_types(),
                ]
            )
        )
        job_ids = _create_turn_and_jobs_compatibly(store, turn, job_types)
        _log_runtime_debug(
            agent.config,
            (
                "agent.post_turn_job.created trace_id=%s user_id=%s session_id=%s "
                "turn_id=%s jobs=%s"
            ),
            _request_trace_id(request),
            request.user_id,
            request.session_id,
            turn.turn_id,
            len(job_ids),
        )
        return True
    except Exception:  # noqa: BLE001
        logger.exception(
            "agent.post_turn_job.create_failed trace_id=%s user_id=%s session_id=%s",
            _request_trace_id(request),
            request.user_id,
            request.session_id,
        )
        # Durable persistence failed, so the durable path does NOT own side effects.
        # Return False to let the caller run the in-process fallback memory writes,
        # otherwise this turn's long-term/experience/short-term memory is silently lost.
        return False


def _create_turn_and_jobs_compatibly(
    store: Any,
    turn: PostTurnRecord,
    job_types: list[str],
) -> list[str]:
    """Call the durable job store with or without job type overrides."""

    create_turn_and_jobs = store.create_turn_and_jobs
    try:
        return create_turn_and_jobs(turn, job_types=job_types)
    except TypeError as exc:
        if "job_types" not in str(exc):
            raise
        return create_turn_and_jobs(turn)


async def _build_memory_write_plan(
    *,
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    runtime_events: list[dict[str, Any]],
    recent_history: list[dict[str, Any]],
) -> MemoryWritePlan:
    """Classify one completed turn into the memory systems that should receive it."""

    return await build_memory_write_plan(
        config=agent.config,
        memory_store=agent.memory_store,
        user_id=request.user_id,
        session_id=request.session_id,
        user_message=request.message,
        agent_output=agent_output,
        runtime_events=runtime_events,
        recent_history=recent_history,
    )


def _schedule_memory_updates(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    tool_calls: list[ToolCallSummary],
    runtime_events: list[dict[str, Any]],
    mentioned_at: str,
    recent_history: list[dict[str, Any]],
    memory_plan: MemoryWritePlan,
) -> None:
    """Launch only the background memory tasks selected by the routing plan."""

    if memory_plan.write_user_preferences:
        _schedule_long_term_memory_update(request, agent, mentioned_at)
    if memory_plan.write_recent_profile:
        _schedule_recent_profile_memory_update(
            request,
            agent,
            agent_output,
            mentioned_at,
        )
    if memory_plan.write_experience:
        _schedule_experience_lesson_memory(
            request,
            agent,
            agent_output,
            tool_calls,
            runtime_events,
            mentioned_at,
            recent_history,
        )
    _schedule_reflection_memory(
        request,
        agent,
        agent_output,
        tool_calls,
        runtime_events,
        mentioned_at,
        recent_history,
    )


def _should_skip_short_term_memory(request: ChatStreamRequest) -> bool:
    """Return whether a completed turn should stay out of user short-term memory."""

    return _should_skip_system_memory(request) or request.message.lstrip().startswith("HEARTBEAT:")


def _should_skip_system_memory(request: ChatStreamRequest) -> bool:
    """Return whether a completed turn is system-originated and should skip memory writes."""

    source = request.source.strip().lower()
    return source in SYSTEM_MEMORY_SKIP_SOURCES or request.message.lstrip().startswith("HEARTBEAT:")


def _schedule_short_term_mongo_write(
    request: ChatStreamRequest,
    agent: AgentHandle,
    turn: ShortTermTurn,
) -> None:
    """Launch asynchronous Mongo persistence for the compacted short-term turn."""

    store = agent.memory_store
    writer = getattr(store, "ainsert_short_term_turn", None)
    if writer is None:
        return

    async def run() -> None:
        started_at = time.perf_counter()
        try:
            document_id = await writer(turn)
            _log_runtime_debug(
                agent.config,
                (
                    "agent.memory.short_term.mongo_write trace_id=%s session_id=%s "
                    "user_id=%s turn_id=%s document_id=%s elapsed_ms=%s"
                ),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                turn.turn_id,
                document_id,
                _elapsed_ms(started_at),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                (
                    "agent.memory.short_term.mongo_write_failed trace_id=%s session_id=%s "
                    "user_id=%s turn_id=%s elapsed_ms=%s"
                ),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                turn.turn_id,
                _elapsed_ms(started_at),
            )

    _schedule_background_memory_task(run(), name="short-term-mongo-write")


def _log_short_term_turn_compaction(
    request: ChatStreamRequest,
    config: AgentConfig,
    compaction: Any,
) -> None:
    """Log pre-queue turn compaction diagnostics when runtime debug is enabled."""

    _log_runtime_debug(
        config,
        (
            "agent.memory.short_term.turn_compaction trace_id=%s session_id=%s user_id=%s "
            "turn_id=%s original_tokens=%s tool_compacted_tokens=%s final_tokens=%s "
            "stage=%s used_llm=%s used_fallback=%s"
        ),
        _request_trace_id(request),
        request.session_id,
        request.user_id,
        compaction.turn.turn_id,
        compaction.original_tokens,
        compaction.tool_compacted_tokens,
        compaction.final_tokens,
        compaction.stage,
        compaction.used_llm,
        compaction.used_fallback,
    )


def _schedule_compression(
    request: ChatStreamRequest,
    agent: AgentHandle,
    snapshot: list[dict[str, Any]],
) -> None:
    """Launch asynchronous compression for a pending short-term memory snapshot."""

    if agent.memory_compressor is None:
        logger.error(
            "agent.memory.compression.unavailable trace_id=%s session_id=%s user_id=%s",
            _request_trace_id(request),
            request.session_id,
            request.user_id,
        )
        return

    async def run() -> None:
        started_at = time.perf_counter()
        try:
            await agent.memory_compressor.compress_and_store(snapshot)
            await agent.short_term_queue.aclear_pending(request.user_id, request.session_id)
            _log_runtime_debug(
                agent.config,
                ("agent.memory.compression.done trace_id=%s session_id=%s user_id=%s "
                 "elapsed_ms=%s turns=%s"),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
                len(snapshot),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                ("agent.memory.compression.failed trace_id=%s session_id=%s user_id=%s "
                 "elapsed_ms=%s turns=%s"),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
                len(snapshot),
            )

    _schedule_background_memory_task(run(), name="memory-compression")


def _schedule_experience_lesson_memory(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    tool_calls: list[ToolCallSummary],
    runtime_events: list[dict[str, Any]],
    extracted_at: str,
    recent_history: list[dict[str, Any]],
) -> None:
    """Launch asynchronous experience lesson extraction for a completed turn."""

    if agent.experience_lesson_memory is None:
        return
    if _should_skip_experience_lesson_memory(request):
        _log_runtime_debug(
            agent.config,
            "agent.memory.experience.skip_heartbeat trace_id=%s session_id=%s user_id=%s",
            _request_trace_id(request),
            request.session_id,
            request.user_id,
        )
        return

    async def run() -> None:
        started_at = time.perf_counter()
        try:
            await agent.experience_lesson_memory.store_from_turn(
                ExperienceLessonTurn(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    user_message=request.message,
                    agent_output=agent_output,
                    tool_calls=[dict(call) for call in tool_calls],
                    runtime_events=list(runtime_events),
                    extracted_at=extracted_at,
                    source_turn_id=f"{request.session_id}:{extracted_at}",
                    recent_history=list(recent_history),
                )
            )
            _log_runtime_debug(
                agent.config,
                "agent.memory.experience.done trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.experience.failed trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )

    _schedule_background_memory_task(run(), name="experience-lesson-memory")


def _should_skip_experience_lesson_memory(request: ChatStreamRequest) -> bool:
    """Return whether this system-originated turn should skip experience extraction.

    HEARTBEAT turns are proactive session checks, so they are not persisted as
    experience lessons by default and do not need a background LLM extraction call.
    The message prefix fallback covers callers that did not forward source correctly.
    """

    if request.source.strip().lower() in SYSTEM_MEMORY_SKIP_SOURCES:
        return True
    return request.message.lstrip().startswith("HEARTBEAT:")


async def _experience_extraction_history(
    request: ChatStreamRequest,
    agent: AgentHandle,
) -> list[dict[str, Any]]:
    """Read recent short-term turns before appending the current successful turn."""

    if agent.short_term_queue is None:
        return []
    snapshot_reader = getattr(agent.short_term_queue, "arecent_snapshot", None)
    if snapshot_reader is None:
        return []
    limit = agent.config.memory.experience.extraction_history_turns
    try:
        snapshot = await snapshot_reader(request.user_id, request.session_id)
    except Exception:  # noqa: BLE001
        logger.warning(
            "agent.memory.experience.history_read_failed trace_id=%s session_id=%s user_id=%s",
            _request_trace_id(request),
            request.session_id,
            request.user_id,
            exc_info=True,
        )
        return []
    if not isinstance(snapshot, list):
        return []
    return [dict(turn) for turn in snapshot[-limit:] if isinstance(turn, dict)]


def _schedule_long_term_memory_update(
    request: ChatStreamRequest,
    agent: AgentHandle,
    mentioned_at: str,
) -> None:
    """Launch asynchronous long-term memory extraction for a completed user input.

    Successful future-intent tools register their outcome by trace ID, so this
    method can suppress explicit memory extraction without guessing from text.
    """

    if agent.long_term_memory_updater is None:
        return
    future_intent = current_intent(_request_trace_id(request))
    suppress_explicit_memories = future_intent in {"scheduled_task", "heartbeat"}

    async def run() -> None:
        started_at = time.perf_counter()
        try:
            await agent.long_term_memory_updater.update_from_turn(
                LongTermMemoryTurn(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    user_message=request.message,
                    mentioned_at=mentioned_at,
                    suppress_explicit_memories=suppress_explicit_memories,
                )
            )
            _log_runtime_debug(
                agent.config,
                "agent.memory.long_term.done trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.long_term.failed trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )

    _schedule_background_memory_task(run(), name="long-term-memory-update")


def _schedule_recent_profile_memory_update(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    extracted_at: str,
) -> None:
    """Launch asynchronous recent profile extraction for a completed turn."""

    if agent.recent_profile_memory_updater is None:
        return

    async def run() -> None:
        started_at = time.perf_counter()
        try:
            await agent.recent_profile_memory_updater.update_from_turn(
                RecentProfileTurn(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    user_message=request.message,
                    agent_output=agent_output,
                    source_turn_id=f"{request.session_id}:{extracted_at}",
                )
            )
            _log_runtime_debug(
                agent.config,
                (
                    "agent.memory.recent_profile.done trace_id=%s session_id=%s "
                    "user_id=%s elapsed_ms=%s"
                ),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                (
                    "agent.memory.recent_profile.failed trace_id=%s session_id=%s "
                    "user_id=%s elapsed_ms=%s"
                ),
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )

    _schedule_background_memory_task(run(), name="recent-profile-memory-update")


def _schedule_reflection_memory(
    request: ChatStreamRequest,
    agent: AgentHandle,
    agent_output: str,
    tool_calls: list[ToolCallSummary],
    runtime_events: list[dict[str, Any]],
    mentioned_at: str,
    recent_history: list[dict[str, Any]],
) -> None:
    """Launch asynchronous post-turn reflection for candidate and rule consolidation."""

    reflection = getattr(agent, "reflection_memory", None)
    if reflection is None:
        return

    async def run() -> None:
        """Evaluate the turn and persist reflection artifacts in the background."""

        started_at = time.perf_counter()
        try:
            await reflection.process_turn(
                {
                    "turn_id": f"{request.session_id}:{mentioned_at}",
                    "trace_id": _request_trace_id(request),
                    "user_id": request.user_id,
                    "session_id": request.session_id,
                    "user_message": request.message,
                    "agent_output": agent_output,
                    "tool_calls": [dict(call) for call in tool_calls],
                    "runtime_events": list(runtime_events),
                    "mentioned_at": mentioned_at,
                    "recent_history": list(recent_history),
                }
            )
            _log_runtime_debug(
                agent.config,
                "agent.memory.reflection.done trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.reflection.failed trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                _request_trace_id(request),
                request.session_id,
                request.user_id,
                _elapsed_ms(started_at),
            )

    _schedule_background_memory_task(run(), name="reflection-memory")


def _record_tool_start(
    event: dict[str, Any],
    tool_calls: list[ToolCallSummary],
    tool_call_by_run_id: dict[str, ToolCallSummary],
) -> None:
    """Capture tool start metadata for later completion."""

    run_id = str(event.get("run_id", "")).strip()
    if not run_id:
        return
    call = {
        "name": str(event.get("name", "")).strip() or "unknown",
        "input": serialize_tool_call_input(_event_data(event).get("input")),
        "output": "",
    }
    tool_calls.append(call)
    tool_call_by_run_id[run_id] = call


def _record_tool_end(
    event: dict[str, Any],
    tool_call_by_run_id: dict[str, ToolCallSummary],
    output_line_limit: int,
    output_char_limit: int,
    trace_id: str,
    session_id: str,
    user_id: str,
    config: AgentConfig,
) -> None:
    """Fill in captured tool output after applying short-term memory limits."""

    run_id = str(event.get("run_id", "")).strip()
    if not run_id:
        return
    call = tool_call_by_run_id.get(run_id)
    if call is None:
        return
    truncation = truncate_tool_output_with_metadata(
        _event_data(event).get("output"),
        output_line_limit,
        output_char_limit,
    )
    call["output"] = truncation.text
    _log_runtime_debug(
        config,
        (
            "agent.memory.short_term.tool_output_sanitized trace_id=%s session_id=%s "
            "user_id=%s tool=%s original_chars=%s stored_chars=%s line_count=%s "
            "truncated_by_lines=%s truncated_by_chars=%s"
        ),
        trace_id,
        session_id,
        user_id,
        call["name"],
        truncation.original_chars,
        truncation.stored_chars,
        truncation.line_count,
        truncation.truncated_by_lines,
        truncation.truncated_by_chars,
    )


def _event_data(event: dict[str, Any]) -> dict[str, Any]:
    """Return event data as a mapping, falling back to an empty mapping."""

    data = event.get("data")
    if isinstance(data, dict):
        return data
    return {}


def _is_runtime_event_relevant(event: dict[str, Any]) -> bool:
    """Return whether an event may help detect tool, SKILL, or SubAgent behavior."""

    lowered = f"{event.get('event', '')} {event.get('name', '')}".lower()
    return any(marker in lowered for marker in ("tool", "skill", "subagent", "agent"))


def _record_runtime_event(
    event: dict[str, Any],
    runtime_events: list[dict[str, Any]],
    config: AgentConfig,
    limit: int = 50,
    preview_limit: int = RUNTIME_EVENT_PREVIEW_CHARS,
) -> None:
    """Append a redacted runtime event summary for later experience extraction.

    Experience Memory consumes these summaries, not full LangGraph runtime payloads.
    Non-tool events keep only payload presence and size metadata so chain state and
    message history cannot be copied into the extraction prompt.
    """

    if len(runtime_events) >= limit:
        return
    data = _event_data(event)
    summary: dict[str, Any] = {
        "event": str(event.get("event", "unknown")),
        "name": str(event.get("name", "")),
        "run_id": _runtime_summary_run_id(event.get("run_id")),
        "has_input": "input" in data,
        "has_output": "output" in data,
        "has_error": "error" in data or str(event.get("event", "")).endswith("_error"),
    }
    input_text = _runtime_payload_text(data.get("input")) if "input" in data else ""
    output_text = _runtime_payload_text(data.get("output")) if "output" in data else ""
    error_text = _runtime_error_text(event, data)
    summary["input_chars"] = len(input_text)
    summary["output_chars"] = len(output_text)
    summary["error_chars"] = len(error_text)
    if _is_tool_runtime_event(event):
        if input_text:
            summary["input_preview"] = _preview(input_text, limit=preview_limit, config=config)
        if output_text:
            summary["output_preview"] = _preview(output_text, limit=preview_limit, config=config)
    if error_text:
        summary["error_preview"] = _preview(error_text, limit=preview_limit, config=config)
    runtime_events.append(summary)


def _get_observation_store(app: FastAPI, config: AgentConfig) -> AgentObservationStore | None:
    """Return the configured observation store, lazily constructing Mongo when enabled."""

    if not config.observability.enabled:
        return None
    if getattr(app.state, "observation_store_disabled", False):
        return None
    store = getattr(app.state, "observation_store", None)
    if store is not None:
        return store
    try:
        store = AgentObservationStore.from_config(config)
    except Exception as exc:  # noqa: BLE001
        app.state.observation_store_disabled = True
        logger.warning(
            "agent.observation.store_unavailable trace_id=unknown error_type=%s",
            type(exc).__name__,
        )
        return None
    app.state.observation_store = store
    return store


def _observation_start(
    app: FastAPI,
    request: ChatStreamRequest,
    config: AgentConfig,
) -> tuple[AgentObservationStore | None, AgentObservationRun | None]:
    """Create the initial observation run with best-effort persistence."""

    store = _get_observation_store(app, config)
    if store is None:
        return None, None
    run = new_observation_run(request, config)
    try:
        store.start_run(run)
        store.record_event(
            run,
            kind="request",
            payload={
                "message_chars": len(request.message),
                "source": request.source,
                "timezone": request.timezone,
                "attachment_count": len(request.attachments),
                "reply_to_interrupt": request.reply_to_interrupt_id is not None,
            },
            max_events=config.observability.max_events_per_run,
            preview_chars=config.observability.preview_chars,
        )
    except Exception:  # noqa: BLE001
        logger.warning(
            "agent.observation.start_failed trace_id=%s session_id=%s",
            run.trace_id,
            run.session_id,
            exc_info=True,
        )
    return store, run


def _observe_sse_event(
    store: AgentObservationStore | None,
    run: AgentObservationRun | None,
    config: AgentConfig,
    event_name: str,
    data: dict[str, Any],
) -> None:
    """Capture compact sanitized diagnostics for one outgoing SSE block."""

    if store is None or run is None:
        return
    try:
        if event_name == "delta":
            store.capture_output_delta(
                run,
                data.get("content", ""),
                preview_chars=config.observability.preview_chars,
            )
            return
        if event_name == "trace":
            store.record_event(
                run,
                kind="trace",
                payload={
                    "kind": data.get("kind", ""),
                    "message": data.get("message", ""),
                },
                max_events=config.observability.max_events_per_run,
                preview_chars=config.observability.preview_chars,
            )
            return
        store.record_event(
            run,
            kind=event_name,
            payload={key: value for key, value in data.items() if key != "trace_id"},
            max_events=config.observability.max_events_per_run,
            preview_chars=config.observability.preview_chars,
        )
    except Exception:  # noqa: BLE001
        logger.warning(
            "agent.observation.event_failed trace_id=%s event=%s",
            run.trace_id,
            event_name,
            exc_info=True,
        )


def _observation_finish(
    store: AgentObservationStore | None,
    run: AgentObservationRun | None,
    config: AgentConfig,
    *,
    status: str,
    error_type: str | None,
    error_message: str | None,
) -> None:
    """Persist terminal observation state without blocking the stream caller."""

    if store is None or run is None:
        return
    try:
        store.record_output_summary(
            run,
            preview_chars=config.observability.preview_chars,
            max_artifacts=config.observability.max_events_per_run,
        )
        store.finish_run(
            run,
            status=status,
            error_type=error_type,
            error_message=error_message,
        )
    except Exception:  # noqa: BLE001
        logger.warning(
            "agent.observation.finish_failed trace_id=%s session_id=%s",
            run.trace_id,
            run.session_id,
            exc_info=True,
        )


def _parse_sse_block(block: str) -> tuple[str, dict[str, Any]] | None:
    """Parse one local SSE block into an event name and JSON object payload."""

    event_name = ""
    data: dict[str, Any] | None = None
    for line in block.splitlines():
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            try:
                parsed = json.loads(line.removeprefix("data:").strip())
            except json.JSONDecodeError:
                parsed = {}
            data = parsed if isinstance(parsed, dict) else {}
    if not event_name:
        return None
    return event_name, data or {}


async def _observed_runtime_stream(
    request: ChatStreamRequest,
    app: FastAPI,
    agent: AgentHandle,
    run_handle: ActiveRunHandle,
) -> AsyncIterator[str]:
    """Stream runtime SSE while serializing observation writes outside the event loop."""

    recorder = await ObservationRecorder.start(app, request, agent.config)
    final_status: str | None = None
    final_error_type: str | None = None
    final_error_message: str | None = None
    try:
        async for item in _runtime_stream(
            request,
            agent,
            run_handle,
            attachment_parser=getattr(app.state, "attachment_parser", None),
        ):
            parsed = _parse_sse_block(item)
            if parsed is not None:
                event_name, data = parsed
                recorder.observe_sse_event(event_name, data)
                if event_name == "done":
                    final_status = RUN_STATUS_SUCCEEDED
                elif event_name == "ask":
                    final_status = RUN_STATUS_INTERRUPTED
            yield item
    except AgentRunCanceled:
        final_status = RUN_STATUS_CANCELED
        final_error_type = "AgentRunCanceled"
        raise
    except Exception as exc:
        final_status = RUN_STATUS_FAILED
        final_error_type = type(exc).__name__
        final_error_message = _safe_error_message(exc, agent.config)
        raise
    finally:
        await recorder.finish(
            status=final_status or RUN_STATUS_FAILED,
            error_type=final_error_type,
            error_message=final_error_message,
        )


def _runtime_payload_text(value: Any) -> str:
    """Serialize a runtime payload only long enough to count and preview it."""

    return serialize_tool_call_input(value)


def _runtime_error_text(event: dict[str, Any], data: dict[str, Any]) -> str:
    """Return serialized error payload text from runtime error events."""

    if "error" in data:
        return _runtime_payload_text(data.get("error"))
    if str(event.get("event", "")).endswith("_error"):
        for key in ("exception", "message", "output"):
            if key in data:
                return _runtime_payload_text(data.get(key))
    return ""


def _runtime_summary_run_id(value: Any) -> str:
    """Return the short run ID stored in experience runtime summaries."""

    return str(value or "").strip()[:8]


def _is_tool_runtime_event(event: dict[str, Any]) -> bool:
    """Return whether a runtime event is specifically a tool event."""

    lowered = f"{event.get('event', '')} {event.get('name', '')}".lower()
    return "tool" in lowered


async def _agent_stream(request: ChatStreamRequest, app: FastAPI) -> AsyncIterator[str]:
    """Register and stream one chat run, translating cancellation into SSE."""

    config: AgentConfig | None = None
    trace_id = _request_trace_id(request)
    started_at = time.perf_counter()
    run_handle = ActiveRunHandle(
        session_id=request.session_id,
        user_id=request.user_id,
        trace_id=trace_id,
        event=asyncio.Event(),
    )
    await app.state.active_runs.register(run_handle)
    try:
        agent = await _get_or_build_agent_async(app)
        config = agent.config
        _log_runtime_debug(
            config,
            "Agent 请求进入：trace=%s session=%s user=%s 来源=%s 字符数=%s",
            trace_id,
            request.session_id,
            request.user_id,
            request.source,
            len(request.message),
        )
        async for item in _observed_runtime_stream(request, app, agent, run_handle):
            yield item
    except AgentRunCanceled:
        logger.info(
            "Agent 执行已取消：trace=%s session=%s user=%s 耗时=%sms",
            trace_id,
            request.session_id,
            request.user_id,
            _elapsed_ms(started_at),
        )
        yield _format_request_sse(
            request,
            "canceled",
            {
                "session_id": request.session_id,
            },
        )
    except Exception as exc:  # noqa: BLE001
        safe_message = _safe_error_message(exc, config)
        logger.error(
            (
                "Agent 执行失败：trace=%s session=%s user=%s 耗时=%sms "
                "错误类型=%s status=%s code=%s 可读错误=%s"
            ),
            trace_id,
            request.session_id,
            request.user_id,
            _elapsed_ms(started_at),
            type(exc).__name__,
            _exception_status_code(exc),
            _exception_code(exc),
            safe_message,
        )
        yield _format_request_sse(
            request,
            "error",
            {
                "session_id": request.session_id,
                "message": safe_message,
            },
        )
    finally:
        await app.state.active_runs.unregister(run_handle)


def _request_log_config(app: FastAPI) -> AgentConfig | None:
    """Return the best available config for redacting request logs at HTTP entry."""

    agent = getattr(app.state, "agent", None)
    config = getattr(agent, "config", None)
    if isinstance(config, AgentConfig):
        return config
    state_config = getattr(app.state, "config", None)
    return state_config if isinstance(state_config, AgentConfig) else None


async def _attachment_context_for_request(
    request: ChatStreamRequest,
    agent: AgentHandle,
    attachment_parser: Any | None,
) -> dict[str, Any] | None:
    """Store request attachments and return metadata for the graph state."""

    if not request.attachments:
        return None
    if request.reply_to_interrupt_id is not None:
        raise AttachmentProcessingError("附件不能作为 interrupt 回复发送。")
    _ = attachment_parser
    try:
        return await prepare_attachment_context(
            attachments=request.attachments,
            user_id=request.user_id,
            config=agent.config,
        )
    except AttachmentProcessingError:
        raise
    except Exception as exc:
        raise AttachmentProcessingError(f"附件保存失败：{exc}") from exc


def create_app(
    config: AgentConfig | None = None,
    *,
    agent: AgentHandle | None = None,
    observation_store: AgentObservationStore | None = None,
    graph_config: GraphConfig | None = None,
    graph_config_path: str | None = None,
    config_path: str | None = None,
    provider_name: str = "bailian",
    attachment_parser: Any | None = None,
    onboarding_normalizer_model: Any | None = None,
    heartbeat_prepare_service: Any | None = None,
) -> FastAPI:
    """Create and configure the Orange Agent HTTP application for one provider."""

    app = FastAPI(title="Orange Agent", version="0.1.0")
    app.state.config = config
    app.state.graph_config = graph_config
    app.state.graph_config_path = graph_config_path
    app.state.config_path = config_path
    app.state.provider_name = provider_name
    app.state.agent = agent
    app.state.observation_store = observation_store
    app.state.observation_store_disabled = False
    app.state.attachment_parser = attachment_parser
    app.state.onboarding_normalizer_model = onboarding_normalizer_model
    app.state.heartbeat_prepare_service = heartbeat_prepare_service
    app.state.agent_build_lock = asyncio.Lock()
    app.state.active_runs = ActiveRunRegistry()
    app.state.cancel_bus = None
    readiness_config = config or (agent.config if agent is not None else None)
    _configure_agent_health(app, readiness_config)
    if readiness_config is not None:
        app.state.cancel_bus = RedisCancelBus.from_config(
            config=readiness_config,
            registry=app.state.active_runs,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Return the legacy liveness response without probing optional dependencies."""

        return HealthResponse(status="ok", service="orange-agent")

    @app.get("/ready", response_model=ReadinessResponse)
    def ready() -> ReadinessResponse:
        """Return component-level Agent readiness for runtime dependencies."""

        return ReadinessResponse(**_agent_readiness(app))

    @app.post("/v1/chat/stream")
    def chat_stream(request: ChatStreamRequest) -> StreamingResponse:
        """Return the streaming chat SSE response for one user message."""

        trace_id = _request_trace_id(request)
        logger.info(
            (
                "收到流式对话请求：trace=%s session=%s user=%s 来源=%s 字符数=%s "
                "预览字符数=%s 用户输入预览=\"%s\""
            ),
            trace_id,
            request.session_id,
            request.user_id,
            request.source,
            len(request.message),
            min(len(request.message), CHAT_LOG_PREVIEW_CHARS),
            _preview(
                request.message,
                limit=CHAT_LOG_PREVIEW_CHARS,
                config=_request_log_config(app),
            ),
        )
        return StreamingResponse(
            _agent_stream(request, app),
            media_type="text/event-stream",
        )

    @app.post("/v1/chat/cancel", response_model=ChatCancelResponse)
    async def chat_cancel(request: ChatCancelRequest) -> ChatCancelResponse:
        """Cancel active streaming agent runs for the requesting user's session."""

        trace_id = _request_trace_id(request)
        canceled_count = await app.state.active_runs.cancel_session(
            request.user_id,
            request.session_id,
        )
        status = "canceled" if canceled_count else "not_found"
        logger.info(
            (
                "收到取消对话请求：trace=%s session=%s user=%s status=%s "
                "canceled_count=%s"
            ),
            trace_id,
            request.session_id,
            request.user_id,
            status,
            canceled_count,
        )
        cancel_bus = getattr(app.state, "cancel_bus", None)
        if cancel_bus is not None:
            try:
                await cancel_bus.publish_cancel(request, trace_id=trace_id)
            except Exception:
                logger.warning(
                    "agent.cancel_bus.publish_failed trace_id=%s session_id=%s user_id=%s",
                    trace_id,
                    request.session_id,
                    request.user_id,
                    exc_info=True,
                )
        return ChatCancelResponse(
            status=status,
            session_id=request.session_id,
            canceled_count=canceled_count,
            trace_id=trace_id,
        )

    @app.post("/v1/memory/onboarding", response_model=OnboardingMemoryResponse)
    async def write_onboarding_memory_endpoint(
        request: OnboardingMemoryRequest,
    ) -> OnboardingMemoryResponse:
        """Persist completed onboarding answers into durable user long-term memory."""

        agent = _get_or_build_agent(app)
        if not agent.config.memory.enabled:
            raise HTTPException(status_code=503, detail="Agent memory is disabled.")
        if agent.memory_store is None:
            raise HTTPException(
                status_code=503,
                detail="Agent memory store is not configured.",
            )
        try:
            result = await write_onboarding_identity(
                config=agent.config,
                memory_store=agent.memory_store,
                write=OnboardingMemoryWrite(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    onboarding_id=request.onboarding_id,
                    onboarding_data=request.onboarding_data,
                    execution_id=request.execution_id,
                ),
                normalizer_model=getattr(app.state, "onboarding_normalizer_model", None),
            )
        except IdempotentWriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return OnboardingMemoryResponse(**result)

    @app.post("/v1/memory/onboarding/normalize", response_model=OnboardingNormalizeResponse)
    async def normalize_onboarding_memory_endpoint(
        request: OnboardingMemoryRequest,
    ) -> OnboardingNormalizeResponse:
        """Return LLM-normalized onboarding answers without writing long-term memory."""

        agent = _get_or_build_agent(app)
        if not agent.config.memory.enabled:
            raise HTTPException(status_code=503, detail="Agent memory is disabled.")
        try:
            normalized_data = await normalize_onboarding_data_strict(
                config=agent.config,
                onboarding_data=request.onboarding_data,
                model=getattr(app.state, "onboarding_normalizer_model", None),
            )
        except (RuntimeError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Onboarding normalization returned invalid JSON.",
            ) from exc
        return OnboardingNormalizeResponse(status="ok", onboarding_data=normalized_data)

    @app.post(
        "/v1/memory/onboarding/normalize-and-write",
        response_model=OnboardingNormalizeWriteResponse,
    )
    async def normalize_and_write_onboarding_memory_endpoint(
        request: OnboardingMemoryRequest,
    ) -> OnboardingNormalizeWriteResponse:
        """Strictly normalize onboarding answers and persist only the cleaned data."""

        agent = _get_or_build_agent(app)
        if not agent.config.memory.enabled:
            raise HTTPException(status_code=503, detail="Agent memory is disabled.")
        if agent.memory_store is None:
            raise HTTPException(
                status_code=503,
                detail="Agent memory store is not configured.",
            )
        write = OnboardingMemoryWrite(
            user_id=request.user_id,
            session_id=request.session_id,
            onboarding_id=request.onboarding_id,
            onboarding_data=request.onboarding_data,
            execution_id=request.execution_id,
        )
        try:
            replay = await find_onboarding_identity_replay(
                config=agent.config,
                memory_store=agent.memory_store,
                write=write,
            )
        except IdempotentWriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if replay is not None:
            return OnboardingNormalizeWriteResponse(
                status=str(replay["status"]),
                key=str(replay["key"]),
                entries=int(replay["entries"]),
                onboarding_data=dict(replay.get("onboarding_data") or {}),
            )
        try:
            normalized_data = await normalize_onboarding_data_strict(
                config=agent.config,
                onboarding_data=request.onboarding_data,
                model=getattr(app.state, "onboarding_normalizer_model", None),
            )
        except (RuntimeError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Onboarding normalization returned invalid JSON.",
            ) from exc
        try:
            result = await write_onboarding_identity_with_data(
                config=agent.config,
                memory_store=agent.memory_store,
                write=OnboardingMemoryWrite(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    onboarding_id=request.onboarding_id,
                    onboarding_data=normalized_data,
                    execution_id=request.execution_id,
                    idempotency_data=request.onboarding_data,
                ),
            )
        except IdempotentWriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return OnboardingNormalizeWriteResponse(
            **result,
            onboarding_data=normalized_data,
        )

    @app.post("/v1/memory/user-identity/init", response_model=OnboardingMemoryResponse)
    async def init_user_identity_endpoint(
        request: UserIdentityInitRequest,
    ) -> OnboardingMemoryResponse:
        """Initialize the fixed user identity memory document for a created user."""

        agent = _get_or_build_agent(app)
        if not agent.config.memory.enabled:
            raise HTTPException(status_code=503, detail="Agent memory is disabled.")
        if agent.memory_store is None:
            raise HTTPException(
                status_code=503,
                detail="Agent memory store is not configured.",
            )
        try:
            result = await initialize_user_identity(
                config=agent.config,
                memory_store=agent.memory_store,
                init=UserIdentityInit(
                    user_id=request.user_id,
                    session_id=request.session_id,
                    source=request.source,
                    execution_id=request.execution_id,
                ),
            )
        except IdempotentWriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return OnboardingMemoryResponse(**result)

    @app.post("/v1/heartbeat/prepare", response_model=HeartbeatPrepareResponse)
    async def prepare_heartbeat(
        request: HeartbeatPrepareRequest,
    ) -> HeartbeatPrepareResponse:
        """Organize heartbeat memory and prepare a normal Agent input if needed."""

        agent = _get_or_build_agent(app)
        if not agent.config.heartbeat.enabled:
            return HeartbeatPrepareResponse(
                should_run=False,
                skipped_reason="disabled",
            )
        if not agent.config.memory.enabled:
            return HeartbeatPrepareResponse(
                should_run=False,
                skipped_reason="memory_disabled",
            )
        if agent.memory_store is None:
            raise HTTPException(
                status_code=503,
                detail="Agent memory store is not configured.",
            )
        service = app.state.heartbeat_prepare_service
        if service is None:
            service = HeartbeatPrepareService.from_agent(agent)
            app.state.heartbeat_prepare_service = service
        result = await service.prepare(
            HeartbeatPrepare(
                user_id=request.user_id,
                session_id=request.session_id,
                trace_id=request.trace_id,
                timezone=request.timezone,
                triggered_at=request.triggered_at,
            )
        )
        return HeartbeatPrepareResponse(**_heartbeat_prepare_result_payload(result))

    async def start_cancel_bus() -> None:
        """Start the optional Redis cancel listener for this Agent process."""

        if getattr(app.state, "cancel_bus", None) is None:
            try:
                config = (
                    app.state.agent.config
                    if getattr(app.state, "agent", None) is not None
                    else _resolve_app_config(app)
                )
            except AgentConfigError:
                logger.exception("agent.cancel_bus.config_failed")
                app.state.runtime_health.mark_degraded(
                    "cancel_bus",
                    message="configuration failed",
                    required=False,
                )
                return
            app.state.cancel_bus = RedisCancelBus.from_config(
                config=config,
                registry=app.state.active_runs,
            )
        cancel_bus = getattr(app.state, "cancel_bus", None)
        if cancel_bus is None:
            app.state.runtime_health.mark_disabled("cancel_bus")
            return
        try:
            await cancel_bus.start()
        except Exception:
            logger.exception("agent.cancel_bus.start_failed")
            app.state.runtime_health.mark_degraded(
                "cancel_bus",
                message="startup failed",
                required=False,
            )
        else:
            app.state.runtime_health.mark_ok(
                "cancel_bus",
                message="listening",
                required=False,
            )

    async def close_background_tasks() -> None:
        """Cancel process-local background tasks and optional Redis cancel bus."""

        cancel_bus = getattr(app.state, "cancel_bus", None)
        if cancel_bus is not None:
            await cancel_bus.stop()
        await close_background_task_manager(SUCCESSFUL_TURN_BACKGROUND_MANAGER_NAME)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        """Run Agent startup and shutdown hooks through FastAPI lifespan."""

        await start_cancel_bus()
        try:
            yield
        finally:
            await close_background_tasks()

    app.router.lifespan_context = lifespan

    return app


app = create_app()
