"""Gateway WebSocket chat handler."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from orange_common.public_text_guard import (
    PUBLIC_TEXT_GUARD_ERROR_MESSAGE,
    guard_public_event_payload,
)
from orange_gateway.agent_client import AgentStreamError
from orange_gateway.api.factory_support import (
    _get_session_store,
    _new_trace_id,
    _preview,
    _response_time_ms,
)
from orange_gateway.api.websocket.audit import (
    _cancel_input_record,
    _complete_input_record,
    _create_input_record,
    _fail_input_record,
    _mark_input_waiting_for_user,
)
from orange_gateway.api.websocket.payloads import (
    _coerce_cancel_payload,
    _coerce_client_hello_payload,
    _coerce_error_message,
    _coerce_message_payload,
    _coerce_onboarding_reply_payload,
)
from orange_gateway.attachments import attachment_audit_summary, persist_payload_attachments
from orange_gateway.channel import WebSocketChannelAdapter
from orange_gateway.channel.models import (
    CHANNEL_SIGNAL_ASK,
    CHANNEL_SIGNAL_CANCELED,
    CHANNEL_SIGNAL_DELTA,
    CHANNEL_SIGNAL_DONE,
    CHANNEL_SIGNAL_ERROR,
    CHANNEL_SIGNAL_REASONING,
    CHANNEL_SIGNAL_STARTED,
    CHANNEL_SIGNAL_TRACE,
    conversation_key_value,
)
from orange_gateway.commands import handle_gateway_command
from orange_gateway.conversation.redis_queue import ConversationQueueFullError
from orange_gateway.onboarding import OnboardingService

logger = logging.getLogger("orange_gateway")

# Stateless renderer shared by all connections: maps canonical agent signals to the WebSocket
# chat.* wire format so emit sites stop hand-building dicts (channel abstraction Phase A).
_WS_ADAPTER = WebSocketChannelAdapter()


def _public_trace_payload(event_data: dict[str, Any]) -> dict[str, Any]:
    """Return the public chat.trace payload, preserving structured plan snapshots."""

    payload: dict[str, Any] = {
        "kind": str(event_data.get("kind", "")),
        "message": str(event_data.get("message", "")),
        "group": str(event_data.get("group", "")),
    }
    todos = event_data.get("todos")
    if isinstance(todos, list):
        payload["todos"] = todos
    total = event_data.get("total")
    if isinstance(total, int) and total >= 0:
        payload["total"] = total
    return payload


def _public_error_message(app: FastAPI) -> str:
    """Return the configured user-visible fallback message for chat.error payloads."""

    return str(app.state.config.public_error_message)


def _websocket_public_error_message(websocket: WebSocket) -> str:
    """Return the configured public error message available from a WebSocket."""

    app = getattr(websocket, "app", None)
    state = getattr(app, "state", None)
    config = getattr(state, "config", None)
    message = getattr(config, "public_error_message", None)
    if message:
        return str(message)
    return PUBLIC_TEXT_GUARD_ERROR_MESSAGE


async def _send_logged(websocket: WebSocket, payload: dict[str, Any]) -> None:
    """Send a JSON WebSocket payload with gateway output logging."""

    guard_result = guard_public_event_payload(
        payload,
        error_message=_websocket_public_error_message(websocket),
    )
    if guard_result.blocked:
        logger.warning(
            "gateway.websocket.public_text_guard_blocked "
            "type=%s trace_id=%s session_id=%s reason=%s",
            payload.get("type", "unknown"),
            payload.get("trace_id", ""),
            payload.get("session_id", "default"),
            guard_result.reason,
        )
        payload = dict(guard_result.payload)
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


async def _cancel_agent_after_stream_failure(
    app: FastAPI,
    *,
    session_id: str,
    user_id: str,
    trace_id: str,
) -> None:
    """Best-effort cancel the agent run after a stream failure/timeout.

    Runs on the error path purely to stop the agent from consuming model tokens
    for an abandoned turn, so any cancel failure is logged and swallowed rather
    than masking the original stream error.
    """

    canceler = getattr(app.state, "agent_canceler", None)
    if canceler is None or not user_id or not session_id:
        return
    try:
        await canceler(
            str(app.state.config.agent_url),
            {"session_id": session_id, "user_id": user_id, "trace_id": trace_id},
        )
    except Exception:  # noqa: BLE001 - cancel is best-effort cleanup on the error path.
        logger.warning(
            "gateway.websocket.agent_cancel_after_failure_failed trace_id=%s session_id=%s",
            trace_id,
            session_id,
        )


async def _send_onboarding_prompt(
    websocket: WebSocket,
    *,
    session_id: str,
    user_id: str,
    onboarding_id: str,
    step_name: str,
    onboarding_data: dict[str, Any] | None = None,
    include_started: bool = False,
) -> None:
    """Send onboarding start and current ask events for a blocked user."""

    session_store = _get_session_store(websocket.app)
    service = OnboardingService(
        session_store=session_store,
        agent_url=str(websocket.app.state.config.agent_url),
        memory_writer=websocket.app.state.onboarding_memory_writer,
        onboarding_normalizer=websocket.app.state.onboarding_normalizer,
        identity_initializer=websocket.app.state.identity_initializer,
    )
    events = service.prompt_events(
        session_id=session_id,
        user_id=user_id,
        onboarding_id=onboarding_id,
        step_name=step_name,
        onboarding_data=onboarding_data,
        include_started=include_started,
    )
    for event in events:
        await _send_logged(websocket, event)


class GatewayWebSocketHandler:
    """Handle Gateway chat, onboarding, command, and agent WebSocket events."""

    def __init__(self, app: FastAPI) -> None:
        """Store the FastAPI app whose state provides Gateway dependencies."""

        self._app = app

    async def _activate_mailbox(self, *, user_id: str, session_id: str) -> None:
        """Activate a session mailbox when mailbox support is enabled, best-effort."""

        if not self._app.state.config.session_mailbox.enabled:
            return
        mailbox_store = getattr(self._app.state, "session_mailbox_store", None)
        if mailbox_store is None:
            return
        try:
            await mailbox_store.activate(user_id=user_id, session_id=session_id)
        except Exception:  # noqa: BLE001 - mailbox ownership must not break chat ingress.
            logger.warning(
                "gateway.session_mailbox.activate_failed user_id=%s session_id=%s",
                user_id,
                session_id,
                exc_info=True,
            )

    async def _release_mailbox_key(self, released_key: tuple[str, str] | None) -> None:
        """Release a mailbox owner for a session key that just lost its last socket."""

        if released_key is None:
            return
        mailbox_store = getattr(self._app.state, "session_mailbox_store", None)
        if mailbox_store is None:
            return
        user_id, session_id = released_key
        try:
            await mailbox_store.release(user_id=user_id, session_id=session_id)
        except Exception:  # noqa: BLE001 - cleanup is best-effort on disconnect paths.
            logger.warning(
                "gateway.session_mailbox.release_failed user_id=%s session_id=%s",
                user_id,
                session_id,
                exc_info=True,
            )

    async def _register_active_session(
        self,
        websocket: WebSocket,
        *,
        user_id: str,
        session_id: str,
    ) -> None:
        """Register a WebSocket for a session, release its prior owner, and activate."""

        released_key = await self._app.state.connection_manager.register(
            user_id,
            session_id,
            websocket,
        )
        await self._release_mailbox_key(released_key)
        await self._activate_mailbox(user_id=user_id, session_id=session_id)

    async def _release_mailbox_for_last_disconnect(self, websocket: WebSocket) -> None:
        """Release a mailbox when the disconnected WebSocket was the last session socket."""

        released_key = await self._app.state.connection_manager.unregister_websocket(websocket)
        await self._release_mailbox_key(released_key)

    async def _enqueue_chat_message(
        self,
        websocket: WebSocket,
        *,
        agent_payload: dict[str, Any],
        session_id: str,
        audit_input_id: str | None,
    ) -> str:
        """Publish one normalized WebSocket chat message into the Redis queue."""

        app = self._app
        adapter = WebSocketChannelAdapter()
        inbound = adapter.from_agent_payload(
            agent_payload,
            session_id=session_id,
            input_id=audit_input_id,
        )
        producer = app.state.channel_ingress_producer
        await producer.send(
            key=inbound.conversation_key,
            value=inbound.to_dict(),
        )
        logger.info(
            "gateway.channel.ingress_enqueued trace_id=%s session_id=%s message_id=%s key=%s",
            inbound.idempotency_key,
            session_id,
            inbound.message_id,
            inbound.conversation_key,
        )
        return inbound.message_id

    async def _enqueue_cancel_request(
        self,
        *,
        cancel_payload: dict[str, Any],
    ) -> str:
        """Publish one WebSocket chat.cancel command into the conversation queue."""

        app = self._app
        adapter = WebSocketChannelAdapter()
        inbound = adapter.from_cancel_payload(cancel_payload)
        producer = app.state.channel_ingress_producer
        await producer.send(
            key=inbound.conversation_key,
            value=inbound.to_dict(),
        )
        logger.info(
            "gateway.channel.cancel_enqueued trace_id=%s session_id=%s message_id=%s key=%s",
            inbound.idempotency_key,
            inbound.session_id,
            inbound.message_id,
            inbound.conversation_key,
        )
        return inbound.message_id

    async def _clear_invalidated_session_queues(
        self,
        *,
        source: str,
        user_id: str,
        new_session_id: str,
        invalidated_session_ids: tuple[str, ...],
        trace_id: str,
    ) -> None:
        """Best-effort clear Redis ingress queues for sessions invalidated by a command."""

        clear_session = getattr(self._app.state.channel_ingress_producer, "clear_session", None)
        if clear_session is None:
            logger.info(
                "gateway.session_queue_cleanup.skipped trace_id=%s user_id=%s "
                "reason=producer_unsupported invalidated_sessions=%s",
                trace_id,
                user_id,
                len(invalidated_session_ids),
            )
            return
        for invalidated_session_id in invalidated_session_ids:
            old_session_id = invalidated_session_id.strip()
            if not old_session_id or old_session_id == new_session_id:
                continue
            try:
                conversation_key = conversation_key_value(source, user_id, old_session_id)
            except ValueError:
                logger.warning(
                    "gateway.session_queue_cleanup.invalid_key trace_id=%s user_id=%s "
                    "session_id=%s source=%s",
                    trace_id,
                    user_id,
                    old_session_id,
                    source,
                )
                continue
            try:
                result = await clear_session(conversation_key)
            except Exception:  # noqa: BLE001 - cleanup must not fail session creation.
                logger.warning(
                    "gateway.session_queue_cleanup.failed trace_id=%s user_id=%s "
                    "session_id=%s conversation_key=%s",
                    trace_id,
                    user_id,
                    old_session_id,
                    conversation_key,
                    exc_info=True,
                )
                continue
            result_payload = result.as_dict() if hasattr(result, "as_dict") else result
            logger.info(
                "gateway.session_queue_cleanup.cleared trace_id=%s user_id=%s "
                "session_id=%s conversation_key=%s result=%s",
                trace_id,
                user_id,
                old_session_id,
                conversation_key,
                result_payload,
            )

    def _schedule_invalidated_session_queue_cleanup(
        self,
        *,
        source: str,
        user_id: str,
        new_session_id: str,
        invalidated_session_ids: tuple[str, ...],
        trace_id: str,
    ) -> None:
        """Submit invalidated-session Redis queue cleanup to the process task manager."""

        cleanup_ids = tuple(
            session_id.strip()
            for session_id in invalidated_session_ids
            if session_id.strip() and session_id.strip() != new_session_id
        )
        if not cleanup_ids:
            return
        task_manager = getattr(self._app.state, "process_background_tasks", None)
        if task_manager is None or getattr(task_manager, "closed", False):
            logger.warning(
                "gateway.session_queue_cleanup.not_scheduled trace_id=%s user_id=%s "
                "reason=task_manager_unavailable invalidated_sessions=%s",
                trace_id,
                user_id,
                len(cleanup_ids),
            )
            return
        try:
            task_manager.spawn(
                lambda: self._clear_invalidated_session_queues(
                    source=source,
                    user_id=user_id,
                    new_session_id=new_session_id,
                    invalidated_session_ids=cleanup_ids,
                    trace_id=trace_id,
                ),
                name="gateway-session-queue-cleanup",
            )
        except RuntimeError:
            logger.warning(
                "gateway.session_queue_cleanup.not_scheduled trace_id=%s user_id=%s "
                "reason=task_manager_closed invalidated_sessions=%s",
                trace_id,
                user_id,
                len(cleanup_ids),
            )

    async def handle(self, websocket: WebSocket) -> None:
        """Accept and process one Gateway WebSocket connection until disconnect."""
        app = self._app

        await websocket.accept()
        deferred_onboarding_users: set[str] = set()

        while True:
            session_id = "default"
            trace_id = ""
            onboarding_context: dict[str, Any] | None = None
            audit_session_store = None
            audit_input_id = None
            chat_turn_accepted = False
            started_event_sent = False
            audit_started_at = time.perf_counter()
            audit_result_parts: list[str] = []
            payload: Any = {}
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
                if isinstance(payload, dict) and payload.get("type") == "client.hello":
                    hello_payload = _coerce_client_hello_payload(payload)
                    released_key = await app.state.connection_manager.register(
                        hello_payload["user_id"],
                        hello_payload["session_id"],
                        websocket,
                    )
                    await self._release_mailbox_key(released_key)
                    stage_started_at = time.perf_counter()
                    session_store = _get_session_store(app)
                    onboarding_service = OnboardingService(
                        session_store=session_store,
                        agent_url=str(app.state.config.agent_url),
                        memory_writer=app.state.onboarding_memory_writer,
                        onboarding_normalizer=app.state.onboarding_normalizer,
                        identity_initializer=app.state.identity_initializer,
                    )
                    onboarding_context, onboarding_events = await onboarding_service.hello_events(
                        user_id=hello_payload["user_id"],
                        requested_session_id=hello_payload["session_id"],
                        terminal_info=hello_payload["terminal_info"],
                    )
                    session_id = str(onboarding_context["session_id"])
                    logger.info(
                        ("gateway.session.hello trace_id=%s session_id=%s user_id=%s "
                        "elapsed_ms=%s stage_ms=%s should_onboard=%s status=%s"),
                        trace_id,
                        session_id,
                        hello_payload["user_id"],
                        _response_time_ms(audit_started_at),
                        _response_time_ms(stage_started_at),
                        onboarding_context["should_onboard"],
                        onboarding_context["onboarding_status"],
                    )
                    await self._register_active_session(
                        websocket,
                        user_id=hello_payload["user_id"],
                        session_id=session_id,
                    )
                    for event in onboarding_events:
                        await _send_logged(websocket, event)
                    continue
                if isinstance(payload, dict) and payload.get("type") == "onboarding.reply":
                    onboarding_reply = _coerce_onboarding_reply_payload(payload)
                    session_store = _get_session_store(app)
                    onboarding_service = OnboardingService(
                        session_store=session_store,
                        agent_url=str(app.state.config.agent_url),
                        memory_writer=app.state.onboarding_memory_writer,
                        onboarding_normalizer=app.state.onboarding_normalizer,
                        identity_initializer=app.state.identity_initializer,
                    )
                    result = await onboarding_service.handle_reply(onboarding_reply)
                    if result.deferred_user_id is not None:
                        deferred_onboarding_users.add(result.deferred_user_id)
                    for event in result.events:
                        await _send_logged(websocket, event)
                    continue
                if isinstance(payload, dict) and payload.get("type") == "chat.cancel":
                    cancel_payload = _coerce_cancel_payload(payload)
                    trace_id = cancel_payload["trace_id"]
                    session_id = cancel_payload["session_id"]
                    await self._register_active_session(
                        websocket,
                        user_id=cancel_payload["user_id"],
                        session_id=session_id,
                    )
                    await self._enqueue_cancel_request(cancel_payload=cancel_payload)
                    continue
                agent_payload = _coerce_message_payload(payload)
                trace_id = agent_payload["trace_id"]
                audit_started_at = time.perf_counter()
                stage_started_at = time.perf_counter()
                session_store = _get_session_store(app)
                audit_session_store = session_store
                get_user = getattr(session_store, "get_user", None)
                current_user = (
                    await asyncio.to_thread(get_user, agent_payload["user_id"])
                    if get_user is not None
                    else None
                )
                current_onboarding_status = (
                    str(current_user.get("onboarding_status")) if current_user is not None else ""
                )
                if (
                    current_onboarding_status in {"in_progress", "deferred"}
                    and agent_payload["user_id"] not in deferred_onboarding_users
                ):
                    await _send_onboarding_prompt(
                        websocket,
                        session_id=agent_payload["session_id"],
                        user_id=agent_payload["user_id"],
                        onboarding_id=f"onboarding:{agent_payload['user_id']}",
                        step_name=str(current_user.get("onboarding_step") or "greeting"),
                        onboarding_data=dict(current_user.get("onboarding_data") or {}),
                    )
                    continue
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
                        await self._register_active_session(
                            websocket,
                            user_id=agent_payload["user_id"],
                            session_id=session_id,
                        )
                        await _send_logged(websocket, command_result.event)
                        self._schedule_invalidated_session_queue_cleanup(
                            source=agent_payload["source"],
                            user_id=agent_payload["user_id"],
                            new_session_id=session_id,
                            invalidated_session_ids=command_result.invalidated_session_ids,
                            trace_id=trace_id,
                        )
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
                await self._register_active_session(
                    websocket,
                    user_id=agent_payload["user_id"],
                    session_id=session_id,
                )
                if "timezone" in agent_payload:
                    await app.state.connection_manager.set_session_timezone(
                        user_id=agent_payload["user_id"],
                        session_id=session_id,
                        timezone=agent_payload["timezone"],
                    )
                stage_started_at = time.perf_counter()
                audit_input_id = await _create_input_record(
                    session_store,
                    user_id=agent_payload["user_id"],
                    session_id=session_id,
                    terminal_info=terminal_info,
                    input_text=agent_payload["message"],
                    reply_to_interrupt_id=agent_payload.get("reply_to_interrupt_id"),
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
                logger.info(
                    ("gateway.input.chat_message trace_id=%s session_id=%s user_id=%s "
                    "source=%s chars=%s attachments=%s preview=%r"),
                    trace_id,
                    session_id,
                    agent_payload["user_id"],
                    agent_payload["source"],
                    len(agent_payload["message"]),
                    attachment_audit_summary(agent_payload.get("attachments", [])),
                    _preview(agent_payload["message"]),
                )
                try:
                    agent_payload = await asyncio.to_thread(
                        persist_payload_attachments,
                        agent_payload,
                        workspace_dir=app.state.config.attachment_workspace_dir,
                    )
                    await self._enqueue_chat_message(
                        websocket,
                        agent_payload=agent_payload,
                        session_id=session_id,
                        audit_input_id=audit_input_id,
                    )
                except ValueError as exc:
                    error_message = f"Attachment persistence failed: {exc}"
                    if audit_session_store is not None and audit_input_id is not None:
                        await _fail_input_record(
                            audit_session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            error_message=error_message,
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    await _send_logged(
                        websocket,
                        _WS_ADAPTER.render_event(
                            CHANNEL_SIGNAL_ERROR,
                            trace_id=trace_id,
                            session_id=session_id,
                            payload={"message": _public_error_message(app)},
                        ),
                    )
                    continue
                except ConversationQueueFullError as exc:
                    error_message = (
                        "Conversation session queue is full: "
                        f"{exc.conversation_key}"
                    )
                    if audit_session_store is not None and audit_input_id is not None:
                        await _fail_input_record(
                            audit_session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            error_message=error_message,
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    await _send_logged(
                        websocket,
                        _WS_ADAPTER.render_event(
                            CHANNEL_SIGNAL_ERROR,
                            trace_id=trace_id,
                            session_id=session_id,
                            payload={"message": _public_error_message(app)},
                        ),
                    )
                    continue
                except Exception as exc:  # noqa: BLE001 - queue failures must be audited.
                    error_message = (
                        "Conversation ingress enqueue failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    logger.exception(
                        "gateway.channel.ingress_enqueue_failed trace_id=%s session_id=%s",
                        trace_id,
                        session_id,
                    )
                    if audit_session_store is not None and audit_input_id is not None:
                        await _fail_input_record(
                            audit_session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            error_message=error_message,
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                    await _send_logged(
                        websocket,
                        _WS_ADAPTER.render_event(
                            CHANNEL_SIGNAL_ERROR,
                            trace_id=trace_id,
                            session_id=session_id,
                            payload={"message": _public_error_message(app)},
                        ),
                    )
                    continue
                audit_input_id = None
                continue

                del agent_payload["terminal_info"]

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
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_STARTED,
                                trace_id=trace_id,
                                session_id=session_id,
                            ),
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
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_DELTA,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                                payload={"content": content},
                            ),
                        )
                    elif event_name == "done":
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_DONE,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                            ),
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
                        break
                    elif event_name == "canceled":
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_CANCELED,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                            ),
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
                        break
                    elif event_name == "ask":
                        interrupt_id = str(event_data.get("interrupt_id", ""))
                        interrupt_kind = str(event_data.get("kind", "question"))
                        interrupt_message = str(event_data.get("message", ""))
                        raw_options = event_data.get("options", [])
                        interrupt_options = raw_options if isinstance(raw_options, list) else []
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_ASK,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                                payload={
                                    "interrupt_id": interrupt_id,
                                    "kind": interrupt_kind,
                                    "message": interrupt_message,
                                    "options": interrupt_options,
                                },
                            ),
                        )
                        terminal_event_sent = True
                        await _mark_input_waiting_for_user(
                            session_store,
                            input_id=audit_input_id,
                            result="".join(audit_result_parts),
                            interrupt_id=interrupt_id,
                            interrupt_kind=interrupt_kind,
                            interrupt_message=interrupt_message,
                            interrupt_options=interrupt_options,
                            response_time_ms=_response_time_ms(audit_started_at),
                        )
                        audit_input_id = None
                        break
                    elif event_name == "trace":
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_TRACE,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                                payload=_public_trace_payload(event_data),
                            ),
                        )
                    elif event_name == "reasoning":
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_REASONING,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                                payload={"content": str(event_data.get("content", ""))},
                            ),
                        )
                    elif event_name == "error":
                        error_message = _coerce_error_message(
                            event_data.get("message"),
                            _public_error_message(app),
                        )
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_ERROR,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                                payload={"message": _public_error_message(app)},
                            ),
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
                        break
                    else:
                        error_message = f"Unsupported agent event: {event_name}"
                        await _send_logged(
                            websocket,
                            _WS_ADAPTER.render_event(
                                CHANNEL_SIGNAL_ERROR,
                                trace_id=event_trace_id,
                                session_id=event_session_id,
                                payload={"message": _public_error_message(app)},
                            ),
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
                        break
            except WebSocketDisconnect:
                await self._release_mailbox_for_last_disconnect(websocket)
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
                # The stream failed (e.g. SSE read timeout): proactively cancel the
                # agent run so it stops consuming model tokens for this abandoned turn.
                # Only when a turn was actually accepted (agent_payload is then set).
                if chat_turn_accepted:
                    await _cancel_agent_after_stream_failure(
                        app,
                        session_id=session_id,
                        user_id=str(agent_payload.get("user_id") or ""),
                        trace_id=trace_id,
                    )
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
                        _WS_ADAPTER.render_event(
                            CHANNEL_SIGNAL_STARTED,
                            trace_id=trace_id,
                            session_id=session_id,
                        ),
                    )
                    started_event_sent = True
                await _send_logged(
                    websocket,
                    _WS_ADAPTER.render_event(
                        CHANNEL_SIGNAL_ERROR,
                        trace_id=trace_id,
                        session_id=session_id,
                        payload={"message": _public_error_message(app)},
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - close corrupt connections after audit.
                if not trace_id and isinstance(payload, dict):
                    raw_trace_id = payload.get("trace_id")
                    trace_id = (
                        raw_trace_id.strip()
                        if isinstance(raw_trace_id, str)
                        else _new_trace_id()
                    )
                error_message = _coerce_error_message(exc, "Gateway error.")
                if audit_session_store is not None and audit_input_id is not None:
                    await _fail_input_record(
                        audit_session_store,
                        input_id=audit_input_id,
                        result="".join(audit_result_parts),
                        error_message=error_message,
                        response_time_ms=_response_time_ms(audit_started_at),
                    )
                logger.exception(
                    "gateway.websocket.unhandled_error trace_id=%s session_id=%s elapsed_ms=%s",
                    trace_id,
                    session_id,
                    _response_time_ms(audit_started_at),
                )
                try:
                    await _send_logged(
                        websocket,
                        _WS_ADAPTER.render_event(
                            CHANNEL_SIGNAL_ERROR,
                            trace_id=trace_id,
                            session_id=session_id,
                            payload={"message": _public_error_message(app)},
                        ),
                    )
                except Exception:  # noqa: BLE001 - the socket may already be closed.
                    logger.warning(
                        "gateway.websocket.error_send_failed trace_id=%s session_id=%s",
                        trace_id,
                        session_id,
                        exc_info=True,
                    )
                await self._release_mailbox_for_last_disconnect(websocket)
                return
