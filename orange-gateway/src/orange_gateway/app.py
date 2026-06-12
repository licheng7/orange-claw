"""FastAPI application factory for the gateway."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect

from orange_gateway.agent_client import (
    AgentCancelError,
    AgentStreamError,
    cancel_agent_session,
    stream_agent_events,
)
from orange_gateway.commands import handle_gateway_command
from orange_gateway.config import GatewayConfig, load_gateway_config
from orange_gateway.models import (
    CapabilitiesResponse,
    ChatCancelRequest,
    ChatCancelResponse,
    HealthResponse,
    ScheduledTaskCancelResponse,
    ScheduledTaskCreateRequest,
    ScheduledTaskListResponse,
    ScheduledTaskResponse,
)
from orange_gateway.scheduler import MongoScheduledTaskStore, ScheduledTaskError
from orange_gateway.session_store import MongoSessionStore

logger = logging.getLogger("orange_gateway")

AgentEventStreamer = Callable[
    [str, dict[str, Any]],
    AsyncIterator[tuple[str, dict[str, Any]]],
]
SessionStoreFactory = Callable[[], Any]
ScheduledTaskStoreFactory = Callable[[], Any]
AgentSessionCanceler = Callable[[str, dict[str, Any]], Any]


def _coerce_message_payload(payload: Any) -> dict[str, Any]:
    """Validate a WebSocket chat payload and return gateway-internal fields."""

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")

    if payload.get("type") != "chat.message":
        raise ValueError("Expected message type 'chat.message'.")

    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content must not be empty.")

    session_id = payload.get("session_id", "default")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Session ID must not be empty.")

    user_id = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("User ID must not be empty.")

    source = payload.get("source", "unknown")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source must not be empty.")

    trace_id = payload.get("trace_id")
    if trace_id is None:
        trace_id = _new_trace_id()
    elif not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("Trace ID must not be empty.")
    else:
        trace_id = trace_id.strip()

    terminal = payload.get("terminal")
    if terminal is not None and not isinstance(terminal, dict):
        raise ValueError("Terminal must be an object when provided.")

    terminal_info: dict[str, Any] = {"source": source}
    if terminal is not None:
        terminal_info["terminal"] = terminal

    reply_to_interrupt_id = payload.get("reply_to_interrupt_id")
    if reply_to_interrupt_id is not None:
        if not isinstance(reply_to_interrupt_id, str) or not reply_to_interrupt_id.strip():
            raise ValueError("Interrupt reply ID must not be empty.")
        reply_to_interrupt_id = reply_to_interrupt_id.strip()

    message_payload = {
        "session_id": session_id,
        "user_id": user_id,
        "trace_id": trace_id,
        "message": content,
        "source": source,
        "terminal_info": terminal_info,
    }
    if reply_to_interrupt_id is not None:
        message_payload["reply_to_interrupt_id"] = reply_to_interrupt_id
    return message_payload


def _coerce_client_hello_payload(payload: Any) -> dict[str, Any]:
    """Validate a client hello payload and return gateway-internal fields."""

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    if payload.get("type") != "client.hello":
        raise ValueError("Expected message type 'client.hello'.")

    user_id = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("User ID must not be empty.")

    session_id = payload.get("session_id", "default")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Session ID must not be empty.")

    source = payload.get("source", "unknown")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source must not be empty.")

    terminal = payload.get("terminal")
    if terminal is not None and not isinstance(terminal, dict):
        raise ValueError("Terminal must be an object when provided.")

    terminal_info: dict[str, Any] = {"source": source.strip()}
    if terminal is not None:
        terminal_info["terminal"] = terminal
    return {
        "user_id": user_id.strip(),
        "session_id": session_id.strip(),
        "terminal_info": terminal_info,
    }


def _coerce_onboarding_reply_payload(payload: Any) -> dict[str, str]:
    """Validate an onboarding reply payload and return normalized fields."""

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    if payload.get("type") != "onboarding.reply":
        raise ValueError("Expected message type 'onboarding.reply'.")

    result: dict[str, str] = {}
    for field_name in ("user_id", "session_id", "onboarding_id", "step", "content"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must not be empty.")
        result[field_name] = value.strip()
    return result


def _coerce_error_message(value: Any, fallback: str) -> str:
    message = str(value).strip() if value is not None else ""
    return message or fallback


def _new_trace_id() -> str:
    """Return a diagnostic trace ID for external clients that omit one."""

    return f"oc-{uuid.uuid4()}"


def _preview(value: str, limit: int = 120) -> str:
    """Return a compact log preview without changing the stored input text."""

    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


async def _send_logged(websocket: WebSocket, payload: dict[str, Any]) -> None:
    """Send a JSON WebSocket payload with gateway output logging."""

    logger.info(
        "gateway.output.websocket type=%s trace_id=%s session_id=%s keys=%s",
        payload.get("type", "unknown"),
        payload.get("trace_id", ""),
        payload.get("session_id", "default"),
        sorted(payload),
    )
    await websocket.send_json(payload)


async def _stream_agent_events_with_heartbeat(
    app: FastAPI,
    *,
    agent_payload: dict[str, Any],
    session_id: str,
    trace_id: str,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield agent events with periodic user-visible wait traces."""

    queue: asyncio.Queue[tuple[str, dict[str, Any]] | BaseException | None] = asyncio.Queue()

    async def consume_agent_stream() -> None:
        """Forward agent stream items into a queue so heartbeats can run concurrently."""

        try:
            async for item in app.state.agent_streamer(
                str(app.state.config.agent_url),
                agent_payload,
            ):
                await queue.put(item)
        except BaseException as exc:  # noqa: BLE001 - propagate stream failures to caller.
            await queue.put(exc)
        else:
            await queue.put(None)

    task = asyncio.create_task(consume_agent_stream())
    heartbeat_seconds = float(app.state.config.agent_wait_heartbeat_seconds)
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
            except TimeoutError:
                yield (
                    "trace",
                    {
                        "trace_id": trace_id,
                        "session_id": session_id,
                        "kind": "waiting_for_model",
                        "message": "正在等待模型响应...",
                    },
                )
                continue
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


def _get_session_store(app: FastAPI) -> Any:
    """Return the app session store, creating the Mongo store on first use."""

    if app.state.session_store is None:
        app.state.session_store = app.state.session_store_factory()
    return app.state.session_store


def _get_scheduled_task_store(app: FastAPI) -> Any:
    """Return the app scheduled task store, creating the Mongo store on first use."""

    if app.state.scheduled_task_store is None:
        app.state.scheduled_task_store = app.state.scheduled_task_store_factory()
    return app.state.scheduled_task_store


def _response_time_ms(started_at: float) -> int:
    """Return elapsed response time in whole milliseconds from a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


async def _create_input_record(
    session_store: Any,
    *,
    user_id: str,
    session_id: str,
    terminal_info: dict[str, Any],
    input_text: str,
) -> str | None:
    """Best-effort insert of a queued input audit record."""

    create = getattr(session_store, "create_input_record", None)
    if create is None:
        return None
    try:
        return await asyncio.to_thread(
            create,
            user_id=user_id,
            session_id=session_id,
            terminal_info=terminal_info,
            input_text=input_text,
        )
    except Exception:
        logger.exception("gateway.audit.create_failed session_id=%s", session_id)
        return None


async def _complete_input_record(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to succeeded."""

    if input_id is None:
        return
    complete = getattr(session_store, "complete_input_record", None)
    if complete is None:
        return
    try:
        await asyncio.to_thread(
            complete,
            input_id=input_id,
            result=result,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.complete_failed input_id=%s", input_id)


async def _fail_input_record(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    error_message: str,
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to failed."""

    if input_id is None:
        return
    fail = getattr(session_store, "fail_input_record", None)
    if fail is None:
        return
    try:
        await asyncio.to_thread(
            fail,
            input_id=input_id,
            result=result,
            error_message=error_message,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.fail_failed input_id=%s", input_id)


async def _cancel_input_record(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to canceled."""

    if input_id is None:
        return
    cancel = getattr(session_store, "cancel_input_record", None)
    if cancel is None:
        return
    try:
        await asyncio.to_thread(
            cancel,
            input_id=input_id,
            result=result,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.cancel_failed input_id=%s", input_id)


def create_app(
    config: GatewayConfig | None = None,
    agent_streamer: AgentEventStreamer = stream_agent_events,
    agent_canceler: AgentSessionCanceler = cancel_agent_session,
    session_store: Any | None = None,
    session_store_factory: SessionStoreFactory | None = None,
    scheduled_task_store: Any | None = None,
    scheduled_task_store_factory: ScheduledTaskStoreFactory | None = None,
) -> FastAPI:
    """Create and configure the Orange Gateway application."""

    resolved_config = config or load_gateway_config()
    app = FastAPI(title="Orange Gateway", version="0.1.0")
    app.state.config = resolved_config
    app.state.agent_streamer = agent_streamer
    app.state.agent_canceler = agent_canceler
    app.state.session_store = session_store
    app.state.session_store_factory = session_store_factory or (
        lambda: MongoSessionStore.from_config(resolved_config.mongodb)
    )
    app.state.scheduled_task_store = scheduled_task_store
    app.state.scheduled_task_store_factory = scheduled_task_store_factory or (
        lambda: MongoScheduledTaskStore.from_config(
            resolved_config.mongodb,
            shard_count=resolved_config.scheduler.shard_count,
            default_max_lifetime_days=resolved_config.scheduler.default_max_lifetime_days,
        )
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service="orange-gateway")

    @app.get("/v1/capabilities", response_model=CapabilitiesResponse)
    def capabilities() -> CapabilitiesResponse:
        return CapabilitiesResponse(
            capabilities=[
                "health",
                "capabilities",
                "websocket",
                "agent-sse",
                "agent-cancel",
                "scheduled-tasks",
            ]
        )

    @app.post("/v1/scheduled-tasks", response_model=ScheduledTaskResponse)
    async def create_scheduled_task(request: ScheduledTaskCreateRequest) -> ScheduledTaskResponse:
        """Create a scheduled task definition without executing it in the API process."""

        store = _get_scheduled_task_store(app)
        try:
            task = await asyncio.to_thread(
                store.create_task,
                user_id=request.user_id,
                task_type=request.task_type,
                payload=request.payload,
                schedule_type=request.schedule_type,
                timezone=request.timezone,
                first_fire_at=request.first_fire_at,
                recurrence_rule=request.recurrence_rule,
                expires_at=request.expires_at,
                max_lifetime_days=request.max_lifetime_days,
                retry_policy=request.retry_policy,
            )
        except ScheduledTaskError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return ScheduledTaskResponse(**task)

    @app.get("/v1/scheduled-tasks", response_model=ScheduledTaskListResponse)
    async def list_scheduled_tasks(
        user_id: str = Query(min_length=1),
        status: str | None = Query(default=None, min_length=1),
    ) -> ScheduledTaskListResponse:
        """List scheduled tasks belonging to one user."""

        store = _get_scheduled_task_store(app)
        tasks = await asyncio.to_thread(store.list_tasks, user_id=user_id.strip(), status=status)
        return ScheduledTaskListResponse(tasks=[ScheduledTaskResponse(**task) for task in tasks])

    @app.get("/v1/scheduled-tasks/{task_id}", response_model=ScheduledTaskResponse)
    async def get_scheduled_task(
        task_id: str,
        user_id: str = Query(min_length=1),
    ) -> ScheduledTaskResponse:
        """Return one scheduled task belonging to a user."""

        store = _get_scheduled_task_store(app)
        task = await asyncio.to_thread(
            store.get_task,
            user_id=user_id.strip(),
            task_id=task_id.strip(),
        )
        if task is None:
            raise HTTPException(status_code=404, detail="Scheduled task not found.")
        return ScheduledTaskResponse(**task)

    @app.delete("/v1/scheduled-tasks/{task_id}", response_model=ScheduledTaskCancelResponse)
    async def cancel_scheduled_task(
        task_id: str,
        user_id: str = Query(min_length=1),
    ) -> ScheduledTaskCancelResponse:
        """Cancel one active or paused scheduled task for a user."""

        store = _get_scheduled_task_store(app)
        task = await asyncio.to_thread(
            store.cancel_task,
            user_id=user_id.strip(),
            task_id=task_id.strip(),
        )
        if task is None:
            raise HTTPException(status_code=404, detail="Scheduled task not found.")
        return ScheduledTaskCancelResponse(
            status=task["status"],
            task_id=task["task_id"],
            user_id=task["user_id"],
        )

    @app.post("/v1/chat/cancel", response_model=ChatCancelResponse)
    async def chat_cancel(request: ChatCancelRequest) -> ChatCancelResponse:
        """Proxy a session cancellation request to the authoritative agent service."""

        trace_id = request.trace_id or _new_trace_id()
        payload = {
            "session_id": request.session_id,
            "user_id": request.user_id,
            "trace_id": trace_id,
        }
        try:
            result = await app.state.agent_canceler(str(app.state.config.agent_url), payload)
        except AgentCancelError:
            logger.exception(
                "gateway.agent.cancel_failed trace_id=%s session_id=%s user_id=%s",
                trace_id,
                request.session_id,
                request.user_id,
            )
            raise
        return ChatCancelResponse(
            status=str(result.get("status") or "not_found"),
            session_id=str(result.get("session_id") or request.session_id),
            canceled_count=int(result.get("canceled_count") or 0),
            trace_id=str(result.get("trace_id") or trace_id),
        )

    @app.websocket("/v1/ws")
    async def websocket_chat(websocket: WebSocket) -> None:
        await websocket.accept()

        while True:
            session_id = "default"
            trace_id = ""
            audit_session_store = None
            audit_input_id = None
            chat_turn_accepted = False
            started_event_sent = False
            audit_started_at = time.perf_counter()
            audit_result_parts: list[str] = []
            try:
                receive_started_at = time.perf_counter()
                payload = await websocket.receive_json()
                receive_finished_at = time.perf_counter()
                logger.info(
                    ("gateway.input.websocket type=%s trace_id=%s session_id=%s "
                    "elapsed_ms=%s stage_ms=%s keys=%s"),
                    payload.get("type", "unknown") if isinstance(payload, dict) else "unknown",
                    (
                        payload.get("trace_id", "")
                        if isinstance(payload, dict)
                        else ""
                    ),
                    (
                        payload.get("session_id", "default")
                        if isinstance(payload, dict)
                        else "default"
                    ),
                    _response_time_ms(receive_started_at),
                    max(0, int((receive_finished_at - receive_started_at) * 1000)),
                    sorted(payload) if isinstance(payload, dict) else [],
                )
                agent_payload = _coerce_message_payload(payload)
                trace_id = agent_payload["trace_id"]
                audit_started_at = time.perf_counter()
                stage_started_at = time.perf_counter()
                session_store = _get_session_store(app)
                audit_session_store = session_store
                terminal_info = agent_payload["terminal_info"]
                command_result = await asyncio.to_thread(
                    handle_gateway_command,
                    content=agent_payload["message"],
                    user_id=agent_payload["user_id"],
                    terminal_info=terminal_info,
                    session_store=session_store,
                )
                logger.info(
                    ("gateway.command.checked trace_id=%s session_id=%s user_id=%s "
                    "elapsed_ms=%s stage_ms=%s handled=%s"),
                    trace_id,
                    agent_payload["session_id"],
                    agent_payload["user_id"],
                    _response_time_ms(audit_started_at),
                    _response_time_ms(stage_started_at),
                    command_result.handled,
                )
                if command_result.handled:
                    if command_result.event is not None:
                        session_id = str(command_result.event.get("session_id", session_id))
                        stage_started_at = time.perf_counter()
                        audit_input_id = await _create_input_record(
                            session_store,
                            user_id=agent_payload["user_id"],
                            session_id=session_id,
                            terminal_info=terminal_info,
                            input_text=agent_payload["message"],
                        )
                        logger.info(
                            ("gateway.audit.create trace_id=%s session_id=%s user_id=%s "
                            "elapsed_ms=%s stage_ms=%s input_id=%s"),
                            trace_id,
                            session_id,
                            agent_payload["user_id"],
                            _response_time_ms(audit_started_at),
                            _response_time_ms(stage_started_at),
                            audit_input_id or "",
                        )
                        command_result.event["trace_id"] = trace_id
                        await _send_logged(websocket, command_result.event)
                        await _complete_input_record(
                            session_store,
                            input_id=audit_input_id,
                            result="",
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    continue

                stage_started_at = time.perf_counter()
                session_id = await asyncio.to_thread(
                    session_store.ensure_active_session,
                    user_id=agent_payload["user_id"],
                    requested_session_id=agent_payload["session_id"],
                    terminal_info=terminal_info,
                )
                logger.info(
                    ("gateway.session.ensure trace_id=%s session_id=%s user_id=%s "
                    "elapsed_ms=%s stage_ms=%s"),
                    trace_id,
                    session_id,
                    agent_payload["user_id"],
                    _response_time_ms(audit_started_at),
                    _response_time_ms(stage_started_at),
                )
                agent_payload["session_id"] = session_id
                stage_started_at = time.perf_counter()
                audit_input_id = await _create_input_record(
                    session_store,
                    user_id=agent_payload["user_id"],
                    session_id=session_id,
                    terminal_info=terminal_info,
                    input_text=agent_payload["message"],
                )
                logger.info(
                    ("gateway.audit.create trace_id=%s session_id=%s user_id=%s "
                            "elapsed_ms=%s stage_ms=%s input_id=%s"),
                    trace_id,
                    session_id,
                    agent_payload["user_id"],
                    _response_time_ms(audit_started_at),
                    _response_time_ms(stage_started_at),
                    audit_input_id or "",
                )
                chat_turn_accepted = True
                del agent_payload["terminal_info"]
                logger.info(
                    ("gateway.input.chat_message trace_id=%s session_id=%s user_id=%s "
                    "source=%s chars=%s preview=%r"),
                    trace_id,
                    session_id,
                    agent_payload["user_id"],
                    agent_payload["source"],
                    len(agent_payload["message"]),
                    _preview(agent_payload["message"]),
                )

                first_event_seen = False
                first_delta_seen = False
                terminal_event_sent = False
                agent_stream_started_at = time.perf_counter()
                logger.info(
                    "gateway.agent.stream_start trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                    trace_id,
                    session_id,
                    agent_payload["user_id"],
                    _response_time_ms(audit_started_at),
                )
                async for event_name, event_data in _stream_agent_events_with_heartbeat(
                    app,
                    agent_payload=agent_payload,
                    session_id=session_id,
                    trace_id=trace_id,
                ):
                    event_session_id = str(event_data.get("session_id") or session_id)
                    event_trace_id = str(event_data.get("trace_id") or trace_id)
                    if not first_event_seen:
                        first_event_seen = True
                        logger.info(
                            ("gateway.agent.first_event trace_id=%s session_id=%s user_id=%s "
                            "elapsed_ms=%s stage_ms=%s event=%s"),
                            event_trace_id,
                            event_session_id,
                            agent_payload["user_id"],
                            _response_time_ms(audit_started_at),
                            _response_time_ms(agent_stream_started_at),
                            event_name,
                        )
                    if not started_event_sent:
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.started",
                                "trace_id": trace_id,
                                "session_id": session_id,
                            },
                        )
                        started_event_sent = True
                    logger.info(
                        ("gateway.input.agent_event event=%s trace_id=%s session_id=%s "
                        "elapsed_ms=%s keys=%s"),
                        event_name,
                        event_trace_id,
                        event_session_id,
                        _response_time_ms(audit_started_at),
                        sorted(event_data),
                    )
                    if event_name == "trace" and terminal_event_sent:
                        logger.info(
                            ("gateway.agent.post_terminal_trace_ignored trace_id=%s "
                            "session_id=%s user_id=%s kind=%s"),
                            event_trace_id,
                            event_session_id,
                            agent_payload["user_id"],
                            str(event_data.get("kind", "")),
                        )
                        continue
                    if event_name == "delta":
                        content = str(event_data.get("content", ""))
                        if not first_delta_seen:
                            first_delta_seen = True
                            logger.info(
                                ("gateway.agent.first_delta trace_id=%s session_id=%s user_id=%s "
                                "elapsed_ms=%s chars=%s preview=%r"),
                                event_trace_id,
                                event_session_id,
                                agent_payload["user_id"],
                                _response_time_ms(audit_started_at),
                                len(content),
                                _preview(content),
                            )
                        audit_result_parts.append(content)
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.delta",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                                "content": content,
                            },
                        )
                    elif event_name == "done":
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.done",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                            },
                        )
                        terminal_event_sent = True
                        logger.info(
                            ("gateway.output.done trace_id=%s session_id=%s user_id=%s "
                            "elapsed_ms=%s result_chars=%s"),
                            event_trace_id,
                            event_session_id,
                            agent_payload["user_id"],
                            _response_time_ms(audit_started_at),
                            sum(len(part) for part in audit_result_parts),
                        )
                        await _complete_input_record(
                            session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    elif event_name == "canceled":
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.canceled",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                            },
                        )
                        terminal_event_sent = True
                        logger.info(
                            ("gateway.output.canceled trace_id=%s session_id=%s user_id=%s "
                            "elapsed_ms=%s result_chars=%s"),
                            event_trace_id,
                            event_session_id,
                            agent_payload["user_id"],
                            _response_time_ms(audit_started_at),
                            sum(len(part) for part in audit_result_parts),
                        )
                        await _cancel_input_record(
                            session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    elif event_name == "ask":
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.ask",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                                "interrupt_id": str(event_data.get("interrupt_id", "")),
                                "kind": str(event_data.get("kind", "question")),
                                "message": str(event_data.get("message", "")),
                                "options": event_data.get("options", []),
                            },
                        )
                    elif event_name == "trace":
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.trace",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                                "kind": str(event_data.get("kind", "")),
                                "message": str(event_data.get("message", "")),
                            },
                        )
                    elif event_name == "error":
                        error_message = _coerce_error_message(
                            event_data.get("message"),
                            "Agent error.",
                        )
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.error",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                                "message": error_message,
                            },
                        )
                        terminal_event_sent = True
                        logger.info(
                            ("gateway.output.error trace_id=%s session_id=%s user_id=%s "
                            "elapsed_ms=%s"),
                            event_trace_id,
                            event_session_id,
                            agent_payload["user_id"],
                            _response_time_ms(audit_started_at),
                        )
                        await _fail_input_record(
                            session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            error_message=error_message,
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    else:
                        error_message = f"Unsupported agent event: {event_name}"
                        await _send_logged(
                            websocket,
                            {
                                "type": "chat.error",
                                "trace_id": event_trace_id,
                                "session_id": event_session_id,
                                "message": error_message,
                            },
                        )
                        terminal_event_sent = True
                        await _fail_input_record(
                            session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            error_message=error_message,
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
            except WebSocketDisconnect:
                if audit_session_store is not None and audit_input_id is not None:
                    await _cancel_input_record(
                        audit_session_store,
                        input_id=audit_input_id,
                        result="".join(audit_result_parts),
                        response_time_ms=_response_time_ms(audit_started_at),
                    )
                logger.info(
                    "gateway.websocket.disconnect trace_id=%s session_id=%s",
                    trace_id,
                    session_id,
                )
                return
            except (AgentStreamError, RuntimeError, ValueError) as exc:
                if not trace_id and isinstance(payload, dict):
                    raw_trace_id = payload.get("trace_id")
                    if isinstance(raw_trace_id, str) and raw_trace_id.strip():
                        trace_id = raw_trace_id.strip()
                    else:
                        trace_id = _new_trace_id()
                error_message = _coerce_error_message(exc, "Gateway error.")
                if audit_session_store is not None and audit_input_id is not None:
                    await _fail_input_record(
                        audit_session_store,
                        input_id=audit_input_id,
                        result="".join(audit_result_parts),
                        error_message=error_message,
                        response_time_ms=_response_time_ms(audit_started_at),
                    )
                    audit_input_id = None
                logger.exception(
                    "gateway.output.error trace_id=%s session_id=%s elapsed_ms=%s",
                    trace_id,
                    session_id,
                    _response_time_ms(audit_started_at),
                )
                if chat_turn_accepted and not started_event_sent:
                    await _send_logged(
                        websocket,
                        {
                            "type": "chat.started",
                            "trace_id": trace_id,
                            "session_id": session_id,
                        },
                    )
                    started_event_sent = True
                await _send_logged(
                    websocket,
                    {
                        "type": "chat.error",
                        "trace_id": trace_id,
                        "session_id": session_id,
                        "message": error_message,
                    },
                )

    return app


app = create_app()
