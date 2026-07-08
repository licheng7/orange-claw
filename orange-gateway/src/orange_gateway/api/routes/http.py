"""HTTP route registration for the Gateway API."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from orange_gateway.api.factory_support import (
    EXPECTED_NEXT_FIRE_AT_QUERY,
    EXPECTED_TASK_CONTENT_QUERY,
    _get_heartbeat_run_store,
    _get_scheduled_task_store,
    _get_session_store,
    _new_trace_id,
)
from orange_gateway.attachments import persist_payload_attachments
from orange_gateway.channel import (
    ChannelBody,
    ChannelCommand,
    ChannelEventSubscription,
    LangChainWebChannelAdapter,
)
from orange_gateway.channel.models import CanonicalInboundMessage, conversation_key_value
from orange_gateway.conversation import MESSAGE_KIND_CANCEL_REQUESTED
from orange_gateway.conversation.redis_queue import ConversationQueueFullError
from orange_gateway.evals import parse_jsonl_dataset, run_eval_cases
from orange_gateway.models import (
    CapabilitiesResponse,
    ChannelMessageResponse,
    ChatCancelRequest,
    ChatCancelResponse,
    EvalCaseResultResponse,
    EvalCaseResultsResponse,
    EvalDatasetUploadResponse,
    EvalRunCreateRequest,
    EvalRunCreateResponse,
    EvalRunResponse,
    HealthResponse,
    HeartbeatRunListResponse,
    HeartbeatRunResponse,
    ReadinessResponse,
    ScheduledTaskCancelResponse,
    ScheduledTaskCreateRequest,
    ScheduledTaskListResponse,
    ScheduledTaskResponse,
    ScheduledTaskRunListResponse,
    ScheduledTaskRunResponse,
    ScheduledTaskUpdateRequest,
    SessionMailboxResolveTargetRequest,
    SessionMailboxResolveTargetResponse,
    SessionMailboxTargetCandidateResponse,
)
from orange_gateway.onboarding.state import user_address
from orange_gateway.scheduler import SCHEDULED_TASK_PRECONDITION_FAILED, ScheduledTaskError
from orange_gateway.session_mailbox import (
    SessionMailboxAckRequest,
    SessionMailboxAckResponse,
    SessionMailboxInactiveReceiverError,
    SessionMailboxInactiveSenderError,
    SessionMailboxMessageTooLargeError,
    SessionMailboxNotificationUnavailableError,
    SessionMailboxReceiveBusyError,
    SessionMailboxReceiveRequest,
    SessionMailboxReceiveResponse,
    SessionMailboxSendRequest,
    SessionMailboxSendResponse,
    SessionMailboxTargetResolver,
)

logger = logging.getLogger("orange_gateway")


async def _cancel_chat_session(app: FastAPI, request: ChatCancelRequest) -> ChatCancelResponse:
    """Accept cancellation by enqueuing it into the Redis conversation queue.

    Cancel requests use a separate idempotency namespace from chat messages so a
    client may safely pass the active turn trace for diagnostics without losing the
    cancel command to duplicate suppression.
    """

    trace_id = request.trace_id or _new_trace_id()
    idempotency_key = f"cancel:{trace_id}"
    inbound = CanonicalInboundMessage(
        message_id=str(uuid4()),
        idempotency_key=idempotency_key,
        conversation_key=conversation_key_value(
            request.source,
            request.user_id,
            request.session_id,
        ),
        channel=request.source,
        tenant_id=request.user_id,
        conversation_id=request.session_id,
        user_id=request.user_id,
        session_id=request.session_id,
        message_kind=MESSAGE_KIND_CANCEL_REQUESTED,
        body="cancel",
        metadata={
            "trace_id": trace_id,
            "idempotency_key": idempotency_key,
            "cancel_scope": "active_only",
            "agent_payload": {
                "session_id": request.session_id,
                "user_id": request.user_id,
                "trace_id": trace_id,
                "source": request.source,
            },
        },
    )
    await app.state.channel_ingress_producer.send(
        key=inbound.conversation_key,
        value=inbound.to_dict(),
    )
    return ChatCancelResponse(
        status="accepted",
        session_id=request.session_id,
        canceled_count=0,
        trace_id=trace_id,
    )


def _langchain_web_adapter(app: FastAPI) -> LangChainWebChannelAdapter:
    """Build the LangChain Web adapter using Gateway configuration defaults."""

    config = app.state.config.langchain_web
    return LangChainWebChannelAdapter(
        channel_name=config.channel_name,
        default_tenant_id=config.default_tenant_id,
        default_session_id=config.default_session_id,
    )


def _persist_command_attachments(app: FastAPI, command: ChannelCommand) -> ChannelCommand:
    """Persist command attachments to workspace and return a path-only command."""

    if not command.body.attachments:
        return command
    payload = {
        "user_id": command.envelope.user_id,
        "attachments": command.body.attachments,
    }
    persisted_payload = persist_payload_attachments(
        payload,
        workspace_dir=app.state.config.attachment_workspace_dir,
    )
    persisted_attachments = list(persisted_payload.get("attachments") or [])
    body = ChannelBody(
        text=command.body.text,
        attachments=persisted_attachments,
        metadata=dict(command.body.metadata),
        locale=command.body.locale,
        timezone=command.body.timezone,
    )
    raw_payload = dict(command.raw_payload)
    raw_payload["attachments"] = persisted_attachments
    return ChannelCommand(
        command_type=command.command_type,
        envelope=command.envelope,
        body=body,
        reply_to_interrupt_id=command.reply_to_interrupt_id,
        raw_payload=raw_payload,
    )


def _get_eval_store(app: FastAPI) -> Any:
    """Return the configured eval store, constructing it lazily when needed."""

    if app.state.eval_store is None:
        app.state.eval_store = app.state.eval_store_factory()
    return app.state.eval_store


async def _read_eval_dataset_upload(request: Request) -> tuple[bytes, str]:
    """Read eval dataset bytes from multipart file uploads or raw JSONL bodies."""

    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        read = getattr(upload, "read", None)
        if read is None:
            raise HTTPException(status_code=422, detail="Multipart upload requires file field.")
        filename = str(getattr(upload, "filename", "") or "")
        return await read(), filename
    return await request.body(), request.headers.get("x-filename", "")


async def _stream_langchain_agent_events(
    app: FastAPI,
    *,
    adapter: LangChainWebChannelAdapter,
    command: Any,
) -> list[dict[str, Any]]:
    """Run local Agent streaming and return LangChain Web channel events."""

    events = [
        adapter.to_channel_payload(
            adapter.from_agent_event("started", {}, command=command)
        )
    ]
    terminal_seen = False
    async for event_name, event_data in app.state.agent_streamer(
        str(app.state.config.agent_url),
        adapter.to_agent_payload(command),
    ):
        if event_name == "trace" and terminal_seen:
            continue
        signal = adapter.from_agent_event(event_name, event_data, command=command)
        events.append(adapter.to_channel_payload(signal))
        if event_name in {"ask", "done", "error", "canceled"}:
            terminal_seen = True
            break
    return events


async def _enqueue_internal_channel_message(
    app: FastAPI,
    payload: dict[str, Any],
 ) -> dict[str, Any]:
    """Write one canonical channel message into Gateway ingress and return its response."""

    adapter = LangChainWebChannelAdapter(
        channel_name=str(payload.get("source") or "tui"),
        default_tenant_id=str(payload.get("user_id") or "default"),
        default_session_id=str(payload.get("session_id") or "default"),
    )
    command = adapter.from_request_payload(payload)
    command = _persist_command_attachments(app, command)
    inbound = adapter.to_canonical_inbound(command)
    await app.state.channel_ingress_producer.send(
        key=inbound.conversation_key,
        value=inbound.to_dict(),
    )
    return {
        "status": "accepted",
        "channel": inbound.channel,
        "tenant_id": inbound.tenant_id,
        "user_id": inbound.user_id,
        "conversation_id": inbound.conversation_id,
        "session_id": inbound.session_id,
        "trace_id": inbound.metadata.get("trace_id", ""),
        "message_id": inbound.message_id,
        "upstream_message_id": inbound.idempotency_key,
        "idempotency_key": inbound.idempotency_key,
    }


def _session_mailbox_target_resolver(app: FastAPI) -> SessionMailboxTargetResolver:
    """Return the lazily constructed mailbox target resolver."""

    resolver = getattr(app.state, "session_mailbox_target_resolver", None)
    if resolver is None:
        resolver = SessionMailboxTargetResolver(session_store=_get_session_store(app))
        app.state.session_mailbox_target_resolver = resolver
    return resolver


async def _normalize_pending_onboarding(
    app: FastAPI,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Normalize one pending onboarding record through the Gateway-owned service."""

    session_store = _get_session_store(app)
    user_id = str(payload.get("user_id") or "").strip()
    if not user_id:
        raise HTTPException(status_code=422, detail="user_id must not be empty.")
    onboarding_data = dict(payload.get("onboarding_data") or {})
    normalized_data = await app.state.onboarding_normalizer(
        str(app.state.config.agent_url),
        {
            "user_id": user_id,
            "session_id": str(payload.get("session_id") or "default"),
            "onboarding_id": str(payload.get("onboarding_id") or f"onboarding:{user_id}"),
            "onboarding_data": onboarding_data,
            "execution_id": str(payload.get("execution_id") or ""),
        },
    )
    normalized_data = dict(normalized_data)
    normalized_data["user_address"] = user_address(normalized_data)
    session_store.complete_pending_onboarding_normalization(
        user_id=user_id,
        onboarding_data=normalized_data,
    )
    return {
        "status": "completed",
        "user_id": user_id,
        "session_id": str(payload.get("session_id") or "default"),
        "onboarding_data": normalized_data,
    }


def _sse_frame(event: dict[str, Any]) -> str:
    """Encode one rendered channel event as an SSE frame."""

    event_name = str(event.get("event") or event.get("type") or "message")
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_name}\ndata: {data}\n\n"


async def _langchain_event_stream(
    app: FastAPI,
    request: Request,
    subscription: ChannelEventSubscription,
) -> AsyncIterator[str]:
    """Yield SSE frames for a LangChain Web channel subscription."""

    broker = app.state.channel_event_broker
    async for event in broker.subscribe(subscription):
        if await request.is_disconnected():
            return
        yield _sse_frame(event)


def register_http_routes(app: FastAPI) -> None:
    """Register Gateway HTTP routes on the provided FastAPI app."""

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Return the legacy liveness response without probing dependencies."""

        return HealthResponse(status="ok", service="orange-gateway")

    @app.get("/ready", response_model=ReadinessResponse)
    def ready() -> ReadinessResponse | JSONResponse:
        """Return Gateway readiness and emit HTTP 503 when required components are down."""

        snapshot_provider = getattr(app.state, "ready_snapshot_provider", None)
        if snapshot_provider is not None:
            snapshot = snapshot_provider()
        else:
            health = getattr(app.state, "runtime_health", None)
            snapshot = (
                health.snapshot()
                if health is not None
                else {"status": "degraded", "service": "orange-gateway", "components": {}}
            )
        if snapshot.get("status") == "unready":
            return JSONResponse(status_code=503, content=jsonable_encoder(snapshot))
        return ReadinessResponse(**snapshot)

    @app.get("/v1/capabilities", response_model=CapabilitiesResponse)
    def capabilities() -> CapabilitiesResponse:
        return CapabilitiesResponse(
            capabilities=[
                "health",
                "readiness",
                "capabilities",
                "websocket",
                "agent-sse",
                "agent-cancel",
                "chat-attachments",
                "scheduled-tasks",
                "heartbeat",
                "heartbeat-runs",
                "session-mailbox",
                "langchain-web-channel",
                "eval-datasets",
                "eval-runs",
            ]
        )

    @app.post("/v1/session-mailbox/messages", response_model=SessionMailboxSendResponse)
    async def send_session_mailbox_message(
        request: SessionMailboxSendRequest,
    ) -> SessionMailboxSendResponse:
        """Send one mailbox message or report delivery failure to the sender mailbox."""

        if not app.state.config.session_mailbox.enabled:
            raise HTTPException(status_code=404, detail="Session mailbox is disabled.")
        try:
            return await app.state.session_mailbox_service.send(request)
        except SessionMailboxInactiveSenderError as exc:
            raise HTTPException(
                status_code=409,
                detail="Sender session is not active.",
            ) from exc
        except SessionMailboxMessageTooLargeError as exc:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Mailbox message is too large "
                    f"({exc.actual_bytes} bytes > {exc.max_bytes} bytes)."
                ),
            ) from exc
        except SessionMailboxNotificationUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail="Sender mailbox is unavailable.",
            ) from exc

    @app.post("/v1/session-mailbox/receive", response_model=SessionMailboxReceiveResponse)
    async def receive_session_mailbox_messages(
        request: SessionMailboxReceiveRequest,
    ) -> SessionMailboxReceiveResponse:
        """Block until one mailbox message is available, then drain a bounded batch."""

        if not app.state.config.session_mailbox.enabled:
            raise HTTPException(status_code=404, detail="Session mailbox is disabled.")
        try:
            return await app.state.session_mailbox_service.receive(request)
        except SessionMailboxInactiveReceiverError as exc:
            raise HTTPException(status_code=409, detail="Session is not active.") from exc
        except SessionMailboxReceiveBusyError as exc:
            raise HTTPException(status_code=429, detail="Too many receive requests.") from exc

    @app.post("/v1/session-mailbox/ack", response_model=SessionMailboxAckResponse)
    async def ack_session_mailbox_messages(
        request: SessionMailboxAckRequest,
    ) -> SessionMailboxAckResponse:
        """Acknowledge one or more claimed mailbox messages."""

        if not app.state.config.session_mailbox.enabled:
            raise HTTPException(status_code=404, detail="Session mailbox is disabled.")
        try:
            return await app.state.session_mailbox_service.ack(request)
        except SessionMailboxInactiveReceiverError as exc:
            raise HTTPException(status_code=409, detail="Session is not active.") from exc

    @app.post("/v1/evals/datasets", response_model=EvalDatasetUploadResponse)
    async def upload_eval_dataset(request: Request) -> EvalDatasetUploadResponse:
        """Upload and validate a JSONL eval dataset from multipart or raw body."""

        body, filename = await _read_eval_dataset_upload(request)
        try:
            cases = parse_jsonl_dataset(body)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        dataset = await asyncio.to_thread(
            _get_eval_store(app).create_dataset,
            cases=cases,
            filename=filename,
        )
        return EvalDatasetUploadResponse(
            dataset_id=dataset["dataset_id"],
            case_count=int(dataset["case_count"]),
            status=str(dataset["status"]),
        )

    @app.post("/v1/evals/runs", response_model=EvalRunCreateResponse)
    async def create_eval_run(request: EvalRunCreateRequest) -> EvalRunCreateResponse:
        """Create an asynchronous eval run and schedule case execution."""

        store = _get_eval_store(app)
        dataset = await asyncio.to_thread(store.get_dataset, request.dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Eval dataset not found.")
        cases = await asyncio.to_thread(store.list_cases, request.dataset_id)
        concurrency = request.concurrency or app.state.config.evals.default_concurrency
        concurrency = min(concurrency, app.state.config.evals.max_concurrency)
        run = await asyncio.to_thread(
            store.create_run,
            dataset_id=request.dataset_id,
            case_count=len(cases),
            concurrency=concurrency,
            tags=request.tags,
        )
        app.state.process_background_tasks.spawn(
            lambda: run_eval_cases(
                store=store,
                eval_run_id=run["eval_run_id"],
                agent_url=str(app.state.config.agent_url),
                agent_streamer=app.state.agent_streamer,
                cases=cases,
                concurrency=concurrency,
                output_preview_chars=app.state.config.evals.output_preview_chars,
                judge=app.state.eval_judge,
            ),
            name=f"eval-run-{run['eval_run_id']}",
        )
        return EvalRunCreateResponse(
            eval_run_id=run["eval_run_id"],
            dataset_id=run["dataset_id"],
            status=run["status"],
            case_count=run["case_count"],
        )

    @app.get("/v1/evals/runs/{eval_run_id}", response_model=EvalRunResponse)
    async def get_eval_run(eval_run_id: str) -> EvalRunResponse:
        """Return eval run progress, counters, and pass rate."""

        run = await asyncio.to_thread(_get_eval_store(app).get_run, eval_run_id.strip())
        if run is None:
            raise HTTPException(status_code=404, detail="Eval run not found.")
        return EvalRunResponse(**run)

    @app.get("/v1/evals/runs/{eval_run_id}/results", response_model=EvalCaseResultsResponse)
    async def list_eval_results(
        eval_run_id: str,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> EvalCaseResultsResponse:
        """Return paginated case results for an eval run."""

        store = _get_eval_store(app)
        run = await asyncio.to_thread(store.get_run, eval_run_id.strip())
        if run is None:
            raise HTTPException(status_code=404, detail="Eval run not found.")
        results = await asyncio.to_thread(
            store.list_results,
            eval_run_id.strip(),
            offset=offset,
            limit=limit,
        )
        return EvalCaseResultsResponse(
            eval_run_id=eval_run_id.strip(),
            offset=offset,
            limit=limit,
            results=[EvalCaseResultResponse(**result) for result in results],
        )

    @app.post(
        "/v1/channels/langchain-web/messages",
        response_model=ChannelMessageResponse,
    )
    async def langchain_web_messages(payload: dict[str, Any]) -> ChannelMessageResponse:
        """Accept LangChain Web UI messages and route them through channel ingress."""

        if not app.state.config.langchain_web.enabled:
            raise HTTPException(status_code=404, detail="LangChain Web channel is disabled.")
        adapter = _langchain_web_adapter(app)
        try:
            command = adapter.from_request_payload(payload)
            command = _persist_command_attachments(app, command)
            inbound = adapter.to_canonical_inbound(command)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        events: list[dict[str, Any]]
        status = "accepted"
        try:
            await app.state.channel_ingress_producer.send(
                key=inbound.conversation_key,
                value=inbound.to_dict(),
            )
        except ConversationQueueFullError as exc:
            raise HTTPException(
                status_code=429,
                detail=f"Conversation session queue is full: {exc.conversation_key}",
            ) from exc
        except Exception as exc:
            logger.exception("gateway.langchain_web.enqueue_failed")
            raise HTTPException(
                status_code=503,
                detail="Conversation ingress is temporarily unavailable.",
            ) from exc
        events = [
            adapter.delivery_ack_payload(command, status="accepted"),
        ]
        return ChannelMessageResponse(
            status=status,
            channel=command.envelope.channel,
            tenant_id=command.envelope.tenant_id,
            user_id=command.envelope.user_id,
            conversation_id=command.envelope.conversation_id,
            session_id=command.envelope.session_id,
            trace_id=command.envelope.trace_id,
            message_id=command.envelope.message_id,
            upstream_message_id=command.envelope.upstream_message_id,
            idempotency_key=command.envelope.idempotency_key,
            events=events,
        )

    @app.post("/v1/internal/channels/messages")
    async def internal_channel_messages(payload: dict[str, Any]) -> dict[str, Any]:
        """Accept one canonical internal channel message and enqueue it through ingress."""

        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="Expected a JSON object.")
        if payload.get("type") != "chat.message":
            raise HTTPException(status_code=422, detail="Expected message type 'chat.message'.")
        try:
            return await _enqueue_internal_channel_message(app, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ConversationQueueFullError as exc:
            raise HTTPException(
                status_code=429,
                detail=f"Conversation session queue is full: {exc.conversation_key}",
            ) from exc
        except Exception as exc:
            logger.exception("gateway.internal_channel.enqueue_failed")
            raise HTTPException(
                status_code=503,
                detail="Conversation ingress is temporarily unavailable.",
            ) from exc

    @app.post(
        "/v1/internal/session-mailbox/resolve-target",
        response_model=SessionMailboxResolveTargetResponse,
    )
    async def resolve_session_mailbox_target(
        request: SessionMailboxResolveTargetRequest,
    ) -> SessionMailboxResolveTargetResponse:
        """Resolve mailbox recipients into active session candidates for DeepAgents."""

        if not app.state.config.session_mailbox.enabled:
            raise HTTPException(status_code=404, detail="Session mailbox is disabled.")
        try:
            candidates = _session_mailbox_target_resolver(app).resolve(
                session_id=request.session_id,
                user_id=request.user_id,
                user_name=request.user_name,
            )
        except ValueError as exc:
            return SessionMailboxResolveTargetResponse(detail=str(exc), candidates=[])
        return SessionMailboxResolveTargetResponse(
            candidates=[
                SessionMailboxTargetCandidateResponse(**candidate.as_dict())
                for candidate in candidates
            ],
            detail="resolved",
        )

    @app.post("/v1/internal/system-tasks/onboarding-normalization")
    async def internal_system_task_onboarding_normalization(
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Normalize one pending onboarding user through the Gateway-owned flow."""

        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="Expected a JSON object.")
        try:
            return await _normalize_pending_onboarding(app, payload)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("gateway.internal.onboarding_normalization_failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/channels/langchain-web/cancel", response_model=ChatCancelResponse)
    async def langchain_web_cancel(payload: dict[str, Any]) -> ChatCancelResponse:
        """Cancel a LangChain Web UI conversation while preserving its channel envelope."""

        if not app.state.config.langchain_web.enabled:
            raise HTTPException(status_code=404, detail="LangChain Web channel is disabled.")
        adapter = _langchain_web_adapter(app)
        try:
            command = adapter.from_request_payload({**payload, "command": "cancel"})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await _cancel_chat_session(
            app,
            ChatCancelRequest(
                session_id=command.envelope.session_id,
                user_id=command.envelope.user_id,
                source=command.envelope.channel,
                trace_id=command.envelope.trace_id,
            ),
        )

    @app.get("/v1/channels/langchain-web/events")
    async def langchain_web_events(
        request: Request,
        tenant_id: str = Query(min_length=1),
        user_id: str = Query(min_length=1),
        conversation_id: str | None = Query(default=None, min_length=1),
        session_id: str | None = Query(default=None, min_length=1),
    ) -> StreamingResponse:
        """Stream LangChain Web UI channel events as server-sent events."""

        if not app.state.config.langchain_web.enabled:
            raise HTTPException(status_code=404, detail="LangChain Web channel is disabled.")
        subscription = ChannelEventSubscription(
            channel=app.state.config.langchain_web.channel_name,
            tenant_id=tenant_id.strip(),
            user_id=user_id.strip(),
            conversation_id=conversation_id.strip() if conversation_id is not None else None,
            session_id=session_id.strip() if session_id is not None else None,
        )
        return StreamingResponse(
            _langchain_event_stream(app, request, subscription),
            media_type="text/event-stream",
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
                recurrence_kind=request.recurrence_kind,
                timezone=request.timezone,
                task_content=request.task_content,
                source_session_id=request.source_session_id,
                source_channel=request.source_channel,
                created_by=request.created_by,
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

    @app.patch("/v1/scheduled-tasks/{task_id}", response_model=ScheduledTaskResponse)
    async def update_scheduled_task(
        task_id: str,
        request: ScheduledTaskUpdateRequest,
        user_id: str = Query(min_length=1),
        expected_next_fire_at: datetime | None = EXPECTED_NEXT_FIRE_AT_QUERY,
        expected_task_content: str | None = EXPECTED_TASK_CONTENT_QUERY,
    ) -> ScheduledTaskResponse:
        """Modify editable fields when optional task identity preconditions match."""

        store = _get_scheduled_task_store(app)
        try:
            task = await asyncio.to_thread(
                store.update_task,
                user_id=user_id.strip(),
                task_id=task_id.strip(),
                updates=request.model_dump(exclude_unset=True),
                expected_next_fire_at=expected_next_fire_at,
                expected_task_content=expected_task_content,
            )
        except ScheduledTaskError as exc:
            if str(exc) == SCHEDULED_TASK_PRECONDITION_FAILED:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=404, detail="Scheduled task not found.")
        return ScheduledTaskResponse(**task)

    @app.get(
        "/v1/scheduled-tasks/{task_id}/runs",
        response_model=ScheduledTaskRunListResponse,
    )
    async def list_scheduled_task_runs(
        task_id: str,
        user_id: str = Query(min_length=1),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> ScheduledTaskRunListResponse:
        """Return recent run history for one scheduled task."""

        store = _get_scheduled_task_store(app)
        runs = await asyncio.to_thread(
            store.list_runs,
            user_id=user_id.strip(),
            task_id=task_id.strip(),
            limit=limit,
        )
        return ScheduledTaskRunListResponse(
            runs=[ScheduledTaskRunResponse(**run) for run in runs]
        )

    @app.delete("/v1/scheduled-tasks/{task_id}", response_model=ScheduledTaskCancelResponse)
    async def cancel_scheduled_task(
        task_id: str,
        user_id: str = Query(min_length=1),
        expected_next_fire_at: datetime | None = EXPECTED_NEXT_FIRE_AT_QUERY,
        expected_task_content: str | None = EXPECTED_TASK_CONTENT_QUERY,
    ) -> ScheduledTaskCancelResponse:
        """Soft-cancel one task when optional identity preconditions still match."""

        store = _get_scheduled_task_store(app)
        try:
            task = await asyncio.to_thread(
                store.cancel_task,
                user_id=user_id.strip(),
                task_id=task_id.strip(),
                expected_next_fire_at=expected_next_fire_at,
                expected_task_content=expected_task_content,
            )
        except ScheduledTaskError as exc:
            if str(exc) == SCHEDULED_TASK_PRECONDITION_FAILED:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=404, detail="Scheduled task not found.")
        return ScheduledTaskCancelResponse(
            status=task["status"],
            task_id=task["task_id"],
            user_id=task["user_id"],
        )

    @app.get("/v1/heartbeat-runs", response_model=HeartbeatRunListResponse)
    async def list_heartbeat_runs(
        user_id: str = Query(min_length=1),
        session_id: str = Query(min_length=1),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> HeartbeatRunListResponse:
        """Return recent Gateway heartbeat runs for one user session."""

        store = _get_heartbeat_run_store(app)
        runs = await asyncio.to_thread(
            store.list_runs,
            user_id=user_id.strip(),
            session_id=session_id.strip(),
            limit=limit,
        )
        return HeartbeatRunListResponse(
            runs=[HeartbeatRunResponse(**run) for run in runs]
        )

    @app.post("/v1/chat/cancel", response_model=ChatCancelResponse)
    async def chat_cancel(request: ChatCancelRequest) -> ChatCancelResponse:
        """Accept cancellation through Kafka orchestration or proxy it in local mode."""

        return await _cancel_chat_session(app, request)
