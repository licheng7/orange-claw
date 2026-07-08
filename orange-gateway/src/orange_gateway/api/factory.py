"""FastAPI application factory for the gateway."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import socket
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from orange_common import RuntimeHealth, get_background_task_manager
from orange_gateway.agent_client import (
    cancel_agent_session,
    initialize_user_identity_memory,
    normalize_onboarding_memory,
    prepare_agent_heartbeat,
    stream_agent_events,
    write_onboarding_memory,
)
from orange_gateway.api.factory_support import (
    _get_conversation_store,
    _get_session_store,
    _LazyHeartbeatRunStore,
)
from orange_gateway.channel.egress import ChannelEgressPushWorker, egress_consumer_group_id
from orange_gateway.channel.events import ChannelEventBroker
from orange_gateway.config import GatewayConfig, load_gateway_config
from orange_gateway.conversation import MongoConversationStore
from orange_gateway.conversation.redis_queue import RedisConversationQueueProducer
from orange_gateway.conversation.worker import GatewayConversationWorker
from orange_gateway.evals import MongoEvalStore
from orange_gateway.heartbeat import GatewayHeartbeatRunner, MongoHeartbeatRunStore
from orange_gateway.scheduler import MongoScheduledTaskStore
from orange_gateway.scheduler_notifications import (
    RedisSchedulerNotificationListener,
    dispatch_scheduler_notification,
)
from orange_gateway.session_mailbox import (
    MongoSessionMailboxStore,
    SessionMailboxLifecycleRunner,
    SessionMailboxService,
)
from orange_gateway.session_mailbox.protocols import SessionMailboxStore
from orange_gateway.session_store import MongoSessionStore
from orange_gateway.websocket_manager import ConnectionManager

logger = logging.getLogger("orange_gateway")
DAEMON_RESTART_INITIAL_DELAY_SECONDS = 1.0
DAEMON_RESTART_MAX_DELAY_SECONDS = 30.0

AgentEventStreamer = Callable[
    [str, dict[str, Any]],
    AsyncIterator[tuple[str, dict[str, Any]]],
]
SessionStoreFactory = Callable[[], Any]
ScheduledTaskStoreFactory = Callable[[], Any]
HeartbeatRunStoreFactory = Callable[[], Any]
ConversationStoreFactory = Callable[[], Any]
AgentSessionCanceler = Callable[[str, dict[str, Any]], Any]
AgentOnboardingMemoryWriter = Callable[[str, dict[str, Any]], Any]
AgentOnboardingNormalizer = Callable[[str, dict[str, Any]], Any]
AgentIdentityInitializer = Callable[[str, dict[str, Any]], Any]
AgentHeartbeatPreparer = Callable[[str, dict[str, Any]], Any]
SchedulerNotificationListenerFactory = Callable[[], Any]
ChannelEgressWorkerFactory = Callable[[], Any]
ConversationWorkerFactory = Callable[[], Any]
EvalStoreFactory = Callable[[], Any]
SessionMailboxStoreFactory = Callable[[], Any]


def _runtime_health(app: FastAPI) -> RuntimeHealth:
    """Return the Gateway runtime health tracker attached to the app state."""

    return app.state.runtime_health


def _gateway_ready_snapshot(app: FastAPI) -> dict[str, Any]:
    """Return the current Gateway readiness payload."""

    health = getattr(app.state, "runtime_health", None)
    if health is None:
        return {"status": "degraded", "service": "orange-gateway", "components": {}}
    _refresh_conversation_worker_health(app, health)
    return health.snapshot()


def _component_required(app: FastAPI, component: str) -> bool:
    """Return whether an existing runtime component is required for readiness."""

    health = getattr(app.state, "runtime_health", None)
    if health is None:
        return False
    existing = health.snapshot().get("components", {}).get(component, {})
    return bool(existing.get("required", False))


def _conversation_worker_details(worker: Any) -> dict[str, Any]:
    """Return a defensive health snapshot from the live conversation worker."""

    if worker is None:
        return {}
    health_snapshot = getattr(worker, "health_snapshot", None)
    if health_snapshot is None:
        return {}
    try:
        snapshot = health_snapshot()
    except Exception as exc:
        return {"health_snapshot_error": f"{type(exc).__name__}: {exc}"}
    return dict(snapshot) if isinstance(snapshot, dict) else {"health_snapshot": str(snapshot)}


async def _maybe_await(value: Any) -> Any:
    """Await an async cleanup result while allowing synchronous close methods."""

    if inspect.isawaitable(value):
        return await value
    return value


async def _close_daemon_runner(runner: Any) -> None:
    """Best-effort close one supervised daemon runner after exit or cancellation."""

    close = getattr(runner, "close", None)
    if close is None:
        return
    try:
        await _maybe_await(close())
    except Exception:  # noqa: BLE001 - shutdown cleanup must not mask supervisor state.
        logger.warning(
            "gateway.daemon.close_failed runner=%s",
            type(runner).__name__,
            exc_info=True,
        )


def _mark_daemon_restart(
    app: FastAPI,
    *,
    component: str,
    required: bool,
    message: str,
    restart_count: int,
    restart_delay_seconds: float,
) -> None:
    """Expose a daemon restart attempt through runtime readiness."""

    details = {
        "restart_count": restart_count,
        "restart_delay_seconds": restart_delay_seconds,
    }
    if required:
        _runtime_health(app).mark_unready(
            component,
            message=message,
            required=True,
            details=details,
        )
        return
    _runtime_health(app).mark_degraded(
        component,
        message=message,
        required=False,
        details=details,
    )


async def _run_supervised_daemon(
    app: FastAPI,
    *,
    component: str,
    required: bool,
    runner_factory: Callable[[], Any],
    run_runner: Callable[[Any], Any],
    assign_runner: Callable[[Any | None], None],
    initial_runner: Any | None = None,
    running_message: str = "running",
) -> None:
    """Run and restart one long-lived Gateway daemon with bounded backoff."""

    restart_count = 0
    restart_delay_seconds = DAEMON_RESTART_INITIAL_DELAY_SECONDS
    runner = initial_runner
    while True:
        try:
            if runner is None:
                runner = runner_factory()
                assign_runner(runner)
            _runtime_health(app).mark_ok(
                component,
                message=running_message,
                required=required,
            )
            await _maybe_await(run_runner(runner))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            restart_count += 1
            logger.exception(
                "gateway.daemon.failed component=%s restart_count=%s delay_seconds=%s",
                component,
                restart_count,
                restart_delay_seconds,
            )
            _mark_daemon_restart(
                app,
                component=component,
                required=required,
                message=f"task failed: {type(exc).__name__}; restarting",
                restart_count=restart_count,
                restart_delay_seconds=restart_delay_seconds,
            )
        else:
            restart_count += 1
            logger.error(
                "gateway.daemon.exited component=%s restart_count=%s delay_seconds=%s",
                component,
                restart_count,
                restart_delay_seconds,
            )
            _mark_daemon_restart(
                app,
                component=component,
                required=required,
                message="task exited; restarting",
                restart_count=restart_count,
                restart_delay_seconds=restart_delay_seconds,
            )
        finally:
            if runner is not None:
                await _close_daemon_runner(runner)
                assign_runner(None)
                runner = None
        await asyncio.sleep(restart_delay_seconds)
        restart_delay_seconds = min(
            DAEMON_RESTART_MAX_DELAY_SECONDS,
            max(
                DAEMON_RESTART_INITIAL_DELAY_SECONDS,
                restart_delay_seconds * 2,
            ),
        )


def _task_done_message(task: asyncio.Task[Any]) -> str:
    """Return a readiness message for a completed background task."""

    if task.cancelled():
        return "task cancelled"
    try:
        exception = task.exception()
    except asyncio.CancelledError:
        return "task cancelled"
    if exception is None:
        return "task exited"
    return f"task failed: {type(exception).__name__}"


def _redis_consumer_poll_is_stale(details: dict[str, Any]) -> bool:
    """Return whether the Redis consumer has been polling past its timeout budget."""

    consumer = details.get("ingress_consumer")
    if not isinstance(consumer, dict) or consumer.get("status") != "polling":
        return False
    started_at = consumer.get("last_poll_started_at")
    completed_at = consumer.get("last_poll_completed_at")
    if not isinstance(started_at, (int, float)):
        return False
    if isinstance(completed_at, (int, float)) and completed_at >= started_at:
        return False
    command_timeout = float(consumer.get("command_timeout_seconds") or 10.0)
    poll_timeout = float(consumer.get("poll_timeout_seconds") or 1.0)
    return time.time() - float(started_at) > command_timeout + poll_timeout + 1.0


def _refresh_conversation_worker_health(app: FastAPI, health: RuntimeHealth) -> None:
    """Update conversation worker readiness from live task and loop state."""

    worker = getattr(app.state, "conversation_worker", None)
    task = getattr(app.state, "conversation_worker_task", None)
    details = _conversation_worker_details(worker)
    if task is None:
        health.mark_degraded(
            "conversation_worker",
            message="not started",
            required=True,
            details=details,
        )
        return
    if worker is None:
        health.mark_unready(
            "conversation_worker",
            message="restarting",
            required=True,
            details=details,
        )
        return
    if task.done():
        health.mark_unready(
            "conversation_worker",
            message=_task_done_message(task),
            required=True,
            details=details,
        )
        return
    loops = details.get("loops") if isinstance(details.get("loops"), dict) else {}
    ingress_status = str(loops.get("ingress") or "")
    if ingress_status in {"failed", "cancelled"}:
        health.mark_unready(
            "conversation_worker",
            message=f"ingress loop {ingress_status}",
            required=True,
            details=details,
        )
        return
    recovery_status = str(loops.get("recovery") or "")
    if recovery_status in {"failed", "cancelled"}:
        health.mark_unready(
            "conversation_worker",
            message=f"recovery loop {recovery_status}",
            required=True,
            details=details,
        )
        return
    if recovery_status == "recovering":
        health.mark_degraded(
            "conversation_worker",
            message="recovery loop retrying",
            required=True,
            details=details,
        )
        return
    consumer = details.get("ingress_consumer")
    consumer_status = consumer.get("status") if isinstance(consumer, dict) else None
    if consumer_status == "recovering":
        health.mark_degraded(
            "conversation_worker",
            message="redis consumer recovering",
            required=True,
            details=details,
        )
        return
    if _redis_consumer_poll_is_stale(details):
        health.mark_unready(
            "conversation_worker",
            message="redis consumer poll timed out",
            required=True,
            details=details,
        )
        return
    health.mark_ok(
        "conversation_worker",
        message="running",
        required=True,
        details=details,
    )


def _initialize_gateway_health(app: FastAPI, config: GatewayConfig) -> None:
    """Initialize Gateway component readiness from static configuration."""

    health = RuntimeHealth(service="orange-gateway")
    health.mark_degraded("channel_ingress_producer", message="not started", required=True)
    health.mark_degraded("conversation_worker", message="not started", required=True)
    health.mark_degraded("channel_egress_worker", message="not started", required=False)
    if config.scheduler.notification.enabled:
        health.mark_degraded("scheduler_notifications", message="not started", required=False)
    else:
        health.mark_disabled("scheduler_notifications")
    if config.heartbeat.enabled:
        health.mark_degraded("heartbeat_loop", message="not started", required=False)
    else:
        health.mark_disabled("heartbeat_loop")
    if config.session_mailbox.enabled:
        health.mark_degraded("session_mailbox", message="not started", required=False)
    else:
        health.mark_disabled("session_mailbox")
    health.mark_ok("conversation_store", message="lazy")
    health.mark_ok("session_store", message="lazy")
    app.state.runtime_health = health


def _build_session_mailbox_service(
    *,
    config: GatewayConfig,
    mailbox_store: SessionMailboxStore,
    session_store_provider: Callable[[], Any],
) -> SessionMailboxService:
    """Create the mailbox service from config limits and injected dependencies."""

    return SessionMailboxService(
        mailbox_store=mailbox_store,
        session_store_provider=session_store_provider,
        receive_max_count=config.session_mailbox.receive_max_count,
        receive_max_timeout_seconds=config.session_mailbox.receive_max_timeout_seconds,
        receive_max_concurrency=config.session_mailbox.receive_max_concurrency,
        message_max_bytes=config.session_mailbox.message_max_bytes,
    )


def _mark_task_failure(app: FastAPI, component: str, task: asyncio.Task[Any]) -> None:
    """Update Gateway readiness when a background task exits unexpectedly."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except asyncio.CancelledError:
        return
    required = _component_required(app, component)
    if exception is None:
        if required:
            _runtime_health(app).mark_unready(
                component,
                message="task exited",
                required=True,
            )
        else:
            _runtime_health(app).mark_degraded(
                component,
                message="task exited",
                required=False,
            )
        return
    if required:
        _runtime_health(app).mark_unready(
            component,
            message=f"task failed: {type(exception).__name__}",
            required=True,
        )
    else:
        _runtime_health(app).mark_degraded(
            component,
            message=f"task failed: {type(exception).__name__}",
            required=False,
        )


async def _run_scheduler_notification_listener(app: FastAPI, listener: Any) -> None:
    """Subscribe to scheduler notifications and route events without affecting chat."""

    try:
        langchain_web_enabled = bool(app.state.config.langchain_web.enabled)
        await listener.listen(
            lambda payload: dispatch_scheduler_notification(
                payload,
                connection_manager=app.state.connection_manager,
                channel_event_broker=(
                    app.state.channel_event_broker if langchain_web_enabled else None
                ),
                langchain_web_channel=app.state.config.langchain_web.channel_name,
            )
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("gateway.scheduler_notifications.stopped")


async def _run_gateway_heartbeat(app: FastAPI, runner: GatewayHeartbeatRunner) -> None:
    """Run the Gateway heartbeat loop and log unexpected exits."""

    try:
        await runner.run_forever()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("gateway.heartbeat.stopped")


async def _run_session_mailbox_lifecycle(
    app: FastAPI,
    runner: SessionMailboxLifecycleRunner,
) -> None:
    """Run the session mailbox lifecycle loop and log unexpected exits."""

    try:
        await runner.run_forever()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("gateway.session_mailbox.stopped")


def _log_scheduler_notification_task_done(task: asyncio.Task[Any]) -> None:
    """Log unexpected scheduler notification listener exits from its task callback."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except asyncio.CancelledError:
        return
    if exception is not None:
        logger.error(
            "gateway.scheduler_notifications.task_failed",
            exc_info=(type(exception), exception, exception.__traceback__),
        )


def _log_heartbeat_task_done(task: asyncio.Task[Any]) -> None:
    """Log unexpected Gateway heartbeat task failures."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except asyncio.CancelledError:
        return
    if exception is not None:
        logger.error(
            "gateway.heartbeat.task_failed",
            exc_info=(type(exception), exception, exception.__traceback__),
        )


def _log_session_mailbox_task_done(task: asyncio.Task[Any]) -> None:
    """Log unexpected session mailbox lifecycle task failures."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except asyncio.CancelledError:
        return
    if exception is not None:
        logger.error(
            "gateway.session_mailbox.task_failed",
            exc_info=(type(exception), exception, exception.__traceback__),
        )


def _log_channel_egress_task_done(task: asyncio.Task[Any]) -> None:
    """Log unexpected channel egress worker failures."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except asyncio.CancelledError:
        return
    if exception is not None:
        logger.error(
            "gateway.channel.egress.task_failed",
            exc_info=(type(exception), exception, exception.__traceback__),
        )


def _bind_shared_agent_http_client(app: FastAPI) -> None:
    """Create a shared HTTP client and reuse it for the real short agent RPCs.

    Pooling keeps connections warm across cancel/onboarding/heartbeat calls in the
    API process. Only dependencies still set to their real implementations are
    rebound, so injected test/custom callables are left untouched.
    """

    shared_client = httpx.AsyncClient(timeout=30.0)
    app.state.agent_http_client = shared_client
    rebinds = (
        ("agent_canceler", cancel_agent_session),
        ("heartbeat_preparer", prepare_agent_heartbeat),
        ("onboarding_memory_writer", write_onboarding_memory),
        ("onboarding_normalizer", normalize_onboarding_memory),
        ("identity_initializer", initialize_user_identity_memory),
    )
    for attr, real_fn in rebinds:
        if getattr(app.state, attr, None) is real_fn:
            setattr(app.state, attr, functools.partial(real_fn, client=shared_client))


async def _close_shared_agent_http_client(app: FastAPI) -> None:
    """Close the shared agent HTTP client created for the process lifetime."""

    shared_client = getattr(app.state, "agent_http_client", None)
    if shared_client is not None:
        await shared_client.aclose()
        app.state.agent_http_client = None


def create_app(
    config: GatewayConfig | None = None,
    agent_streamer: AgentEventStreamer = stream_agent_events,
    agent_canceler: AgentSessionCanceler = cancel_agent_session,
    heartbeat_preparer: AgentHeartbeatPreparer = prepare_agent_heartbeat,
    onboarding_memory_writer: AgentOnboardingMemoryWriter = write_onboarding_memory,
    onboarding_normalizer: AgentOnboardingNormalizer = normalize_onboarding_memory,
    identity_initializer: AgentIdentityInitializer = initialize_user_identity_memory,
    session_store: Any | None = None,
    session_store_factory: SessionStoreFactory | None = None,
    scheduled_task_store: Any | None = None,
    scheduled_task_store_factory: ScheduledTaskStoreFactory | None = None,
    heartbeat_run_store: Any | None = None,
    heartbeat_run_store_factory: HeartbeatRunStoreFactory | None = None,
    conversation_store: Any | None = None,
    conversation_store_factory: ConversationStoreFactory | None = None,
    scheduler_notification_listener_factory: SchedulerNotificationListenerFactory | None = None,
    channel_ingress_producer: Any | None = None,
    channel_egress_worker_factory: ChannelEgressWorkerFactory | None = None,
    conversation_worker_factory: ConversationWorkerFactory | None = None,
    eval_store: Any | None = None,
    eval_store_factory: EvalStoreFactory | None = None,
    eval_judge: Any | None = None,
    session_mailbox_store: Any | None = None,
    session_mailbox_store_factory: SessionMailboxStoreFactory | None = None,
) -> FastAPI:
    """Create and configure the Orange Gateway application."""

    resolved_config = config or load_gateway_config()
    app = FastAPI(title="Orange Gateway", version="0.1.0")
    if resolved_config.langchain_web.enabled and resolved_config.langchain_web.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_config.langchain_web.allowed_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    app.state.config = resolved_config
    _initialize_gateway_health(app, resolved_config)
    app.state.ready_snapshot_provider = lambda: _gateway_ready_snapshot(app)
    # Bind the configured SSE read timeout onto the real streamer so all call sites
    # keep the (agent_url, payload) shape and injected test fakes stay unchanged.
    if agent_streamer is stream_agent_events:
        app.state.agent_streamer = functools.partial(
            stream_agent_events,
            read_timeout=float(resolved_config.agent_stream_read_timeout_seconds),
        )
    else:
        app.state.agent_streamer = agent_streamer
    app.state.agent_canceler = agent_canceler
    app.state.heartbeat_preparer = heartbeat_preparer
    app.state.onboarding_memory_writer = onboarding_memory_writer
    app.state.onboarding_normalizer = onboarding_normalizer
    app.state.identity_initializer = identity_initializer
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
    app.state.heartbeat_run_store = heartbeat_run_store
    app.state.heartbeat_run_store_factory = heartbeat_run_store_factory or (
        lambda: MongoHeartbeatRunStore.from_config(resolved_config.mongodb)
    )
    app.state.conversation_store = conversation_store
    app.state.conversation_store_factory = conversation_store_factory or (
        lambda: MongoConversationStore.from_config(resolved_config.mongodb)
    )
    app.state.eval_store = eval_store
    app.state.eval_store_factory = eval_store_factory or (
        lambda: MongoEvalStore.from_config(resolved_config.mongodb)
    )
    app.state.eval_judge = eval_judge
    app.state.channel_ingress_producer = channel_ingress_producer or (
        RedisConversationQueueProducer.from_config(resolved_config.conversation.redis_queue)
    )
    app.state.channel_event_broker = ChannelEventBroker()
    app.state.connection_manager = ConnectionManager()
    app.state.instance_id = f"{socket.gethostname()}:{uuid4()}"
    app.state.conversation_worker = None
    app.state.conversation_worker_task = None
    app.state.channel_egress_worker = None
    app.state.channel_egress_task = None
    app.state.session_mailbox_store = session_mailbox_store
    app.state.session_mailbox_store_factory = session_mailbox_store_factory or (
        lambda: MongoSessionMailboxStore.from_config(
            resolved_config.mongodb,
            resolved_config.session_mailbox,
            owner_id=app.state.instance_id,
        )
    )
    app.state.session_mailbox_service = (
        _build_session_mailbox_service(
            config=resolved_config,
            mailbox_store=session_mailbox_store,
            session_store_provider=lambda: _get_session_store(app),
        )
        if session_mailbox_store is not None
        else None
    )
    app.state.session_mailbox_runner = None
    app.state.session_mailbox_task = None
    app.state.scheduler_notification_listener = None
    app.state.scheduler_notification_task = None
    app.state.heartbeat_runner = None
    app.state.heartbeat_task = None
    app.state.process_background_tasks = get_background_task_manager(
        "orange-gateway.process-background",
        max_concurrency=4,
        logger_name="orange_gateway",
    )
    app.state.scheduler_notification_listener_factory = (
        scheduler_notification_listener_factory
        or (lambda: RedisSchedulerNotificationListener.from_config(
            resolved_config.scheduler.notification.redis
        ))
    )
    app.state.channel_egress_worker_factory = channel_egress_worker_factory or (
        lambda: ChannelEgressPushWorker(
            config=resolved_config.conversation.kafka,
            connection_manager=app.state.connection_manager,
            channel_event_broker=app.state.channel_event_broker,
            consumer_group_id=egress_consumer_group_id(
                resolved_config.conversation.kafka,
                app.state.instance_id,
            ),
        )
    )
    app.state.conversation_worker_factory = conversation_worker_factory or (
        lambda: GatewayConversationWorker(
            config=resolved_config,
            store=_get_conversation_store(app),
            worker_id=f"{app.state.instance_id}-conversation",
            session_store=_get_session_store(app),
            heartbeat_run_store=(
                app.state.heartbeat_run_store
                if app.state.heartbeat_run_store is not None
                else _LazyHeartbeatRunStore(app.state.heartbeat_run_store_factory)
            ),
        )
    )

    async def start_channel_ingress_producer() -> None:
        """Start the Redis conversation queue producer during API startup."""

        try:
            await app.state.channel_ingress_producer.start()
        except Exception as exc:
            _runtime_health(app).mark_unready(
                "channel_ingress_producer",
                message=f"startup failed: {type(exc).__name__}",
                required=True,
            )
            raise
        _runtime_health(app).mark_ok(
            "channel_ingress_producer",
            message="started",
            required=True,
            details={"queue": resolved_config.conversation.redis_queue.key_prefix},
        )

    async def stop_channel_ingress_producer() -> None:
        """Close the Redis conversation queue producer on process shutdown."""

        producer_close = getattr(app.state.channel_ingress_producer, "stop", None)
        if producer_close is not None:
            await producer_close()

    async def start_conversation_worker() -> None:
        """Start the Redis conversation consumer and Kafka publisher in-process."""

        try:
            worker = app.state.conversation_worker_factory()
            app.state.conversation_worker = worker
            app.state.conversation_worker_task = app.state.process_background_tasks.spawn(
                lambda: _run_supervised_daemon(
                    app,
                    component="conversation_worker",
                    required=True,
                    runner_factory=app.state.conversation_worker_factory,
                    run_runner=lambda runner: runner.run_forever(),
                    assign_runner=lambda runner: setattr(
                        app.state,
                        "conversation_worker",
                        runner,
                    ),
                    initial_runner=worker,
                    running_message="running",
                ),
                name="gateway-conversation-worker-supervisor",
                on_done=lambda task: _mark_task_failure(app, "conversation_worker", task),
                daemon=True,
            )
        except Exception as exc:
            _runtime_health(app).mark_degraded(
                "conversation_worker",
                message=f"startup failed: {type(exc).__name__}",
                required=True,
            )
            raise
        _runtime_health(app).mark_ok(
            "conversation_worker",
            message="running",
            required=True,
            details={
                "event_topic": resolved_config.conversation.kafka.event_topic,
                "egress_topic": resolved_config.conversation.kafka.egress_topic,
            },
        )

    async def stop_conversation_worker() -> None:
        """Stop the in-process conversation worker and close its resources."""

        task = app.state.conversation_worker_task
        if task is not None:
            app.state.conversation_worker_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        worker = app.state.conversation_worker
        close = getattr(worker, "close", None)
        if close is not None:
            await _maybe_await(close())
        app.state.conversation_worker = None

    async def start_channel_egress_worker() -> None:
        """Start the Kafka channel egress consumer when conversation Kafka is enabled."""

        try:
            worker = app.state.channel_egress_worker_factory()
            app.state.channel_egress_worker = worker
            app.state.channel_egress_task = app.state.process_background_tasks.spawn(
                lambda: _run_supervised_daemon(
                    app,
                    component="channel_egress_worker",
                    required=False,
                    runner_factory=app.state.channel_egress_worker_factory,
                    run_runner=lambda runner: runner.run_forever(),
                    assign_runner=lambda runner: setattr(
                        app.state,
                        "channel_egress_worker",
                        runner,
                    ),
                    initial_runner=worker,
                    running_message="running",
                ),
                name="gateway-channel-egress-supervisor",
                on_done=lambda task: _mark_task_failure(app, "channel_egress_worker", task),
                daemon=True,
            )
            app.state.channel_egress_task.add_done_callback(_log_channel_egress_task_done)
        except Exception as exc:
            _runtime_health(app).mark_degraded(
                "channel_egress_worker",
                message=f"startup failed: {type(exc).__name__}",
                required=False,
            )
            raise
        _runtime_health(app).mark_ok(
            "channel_egress_worker",
            message="running",
            required=False,
            details={"topic": resolved_config.conversation.kafka.egress_topic},
        )

    async def stop_channel_egress_worker() -> None:
        """Close Kafka channel egress resources on process shutdown."""

        task = app.state.channel_egress_task
        if task is not None:
            app.state.channel_egress_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        worker = app.state.channel_egress_worker
        close = getattr(worker, "close", None)
        if close is not None:
            await _maybe_await(close())
        app.state.channel_egress_worker = None

    async def start_gateway_heartbeat() -> None:
        """Start the Gateway heartbeat loop for online WebSocket sessions."""

        if not resolved_config.heartbeat.enabled:
            _runtime_health(app).mark_disabled("heartbeat_loop")
            return
        runner = GatewayHeartbeatRunner(
            agent_url=str(resolved_config.agent_url),
            connection_manager=app.state.connection_manager,
            heartbeat_preparer=app.state.heartbeat_preparer,
            channel_ingress_producer=app.state.channel_ingress_producer,
            interval_seconds=resolved_config.heartbeat.interval_seconds,
            heartbeat_run_store=(
                app.state.heartbeat_run_store
                if app.state.heartbeat_run_store is not None
                else _LazyHeartbeatRunStore(app.state.heartbeat_run_store_factory)
            ),
            background_task_manager=get_background_task_manager(
                "orange-gateway.heartbeat-sessions",
                max_concurrency=8,
                logger_name="orange_gateway",
            ),
        )
        app.state.heartbeat_runner = runner
        app.state.heartbeat_task = app.state.process_background_tasks.spawn(
            lambda: _run_supervised_daemon(
                app,
                component="heartbeat_loop",
                required=False,
                runner_factory=lambda: GatewayHeartbeatRunner(
                    agent_url=str(resolved_config.agent_url),
                    connection_manager=app.state.connection_manager,
                    heartbeat_preparer=app.state.heartbeat_preparer,
                    channel_ingress_producer=app.state.channel_ingress_producer,
                    interval_seconds=resolved_config.heartbeat.interval_seconds,
                    heartbeat_run_store=(
                        app.state.heartbeat_run_store
                        if app.state.heartbeat_run_store is not None
                        else _LazyHeartbeatRunStore(app.state.heartbeat_run_store_factory)
                    ),
                    background_task_manager=get_background_task_manager(
                        "orange-gateway.heartbeat-sessions",
                        max_concurrency=8,
                        logger_name="orange_gateway",
                    ),
                ),
                run_runner=lambda active_runner: active_runner.run_forever(),
                assign_runner=lambda active_runner: setattr(
                    app.state,
                    "heartbeat_runner",
                    active_runner,
                ),
                initial_runner=runner,
                running_message="running",
            ),
            name="gateway-heartbeat-loop-supervisor",
            on_done=lambda task: _mark_task_failure(app, "heartbeat_loop", task),
            daemon=True,
        )
        _runtime_health(app).mark_ok("heartbeat_loop", message="running", required=False)

    async def stop_gateway_heartbeat() -> None:
        """Cancel the Gateway heartbeat loop on process shutdown."""

        task = app.state.heartbeat_task
        if task is not None:
            app.state.heartbeat_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        runner = app.state.heartbeat_runner
        close = getattr(runner, "close", None)
        if close is not None:
            await _maybe_await(close())
        app.state.heartbeat_runner = None

    async def start_session_mailbox() -> None:
        """Start durable session mailbox lifecycle management when enabled."""

        if not resolved_config.session_mailbox.enabled:
            _runtime_health(app).mark_disabled("session_mailbox")
            return
        try:
            if app.state.session_mailbox_store is None:
                app.state.session_mailbox_store = app.state.session_mailbox_store_factory()
            if app.state.session_mailbox_service is None:
                app.state.session_mailbox_service = _build_session_mailbox_service(
                    config=resolved_config,
                    mailbox_store=app.state.session_mailbox_store,
                    session_store_provider=lambda: _get_session_store(app),
                )

            def mark_mailbox_stats(stats: dict[str, Any]) -> None:
                """Expose latest session mailbox lifecycle stats through readiness."""

                _runtime_health(app).mark_ok(
                    "session_mailbox",
                    message="running",
                    required=False,
                    details=stats,
                )

            runner = SessionMailboxLifecycleRunner(
                connection_manager=app.state.connection_manager,
                mailbox_store=app.state.session_mailbox_store,
                session_store_provider=lambda: _get_session_store(app),
                refresh_interval_seconds=resolved_config.session_mailbox.refresh_interval_seconds,
                refresh_concurrency=resolved_config.session_mailbox.refresh_concurrency,
                stats_callback=mark_mailbox_stats,
            )
            app.state.session_mailbox_runner = runner
            app.state.session_mailbox_task = app.state.process_background_tasks.spawn(
                lambda: _run_supervised_daemon(
                    app,
                    component="session_mailbox",
                    required=False,
                    runner_factory=lambda: SessionMailboxLifecycleRunner(
                        connection_manager=app.state.connection_manager,
                        mailbox_store=app.state.session_mailbox_store,
                        session_store_provider=lambda: _get_session_store(app),
                        refresh_interval_seconds=(
                            resolved_config.session_mailbox.refresh_interval_seconds
                        ),
                        refresh_concurrency=(
                            resolved_config.session_mailbox.refresh_concurrency
                        ),
                        stats_callback=mark_mailbox_stats,
                    ),
                    run_runner=lambda active_runner: active_runner.run_forever(),
                    assign_runner=lambda active_runner: setattr(
                        app.state,
                        "session_mailbox_runner",
                        active_runner,
                    ),
                    initial_runner=runner,
                    running_message="running",
                ),
                name="gateway-session-mailbox-supervisor",
                on_done=lambda task: _mark_task_failure(app, "session_mailbox", task),
                daemon=True,
            )
            app.state.session_mailbox_task.add_done_callback(_log_session_mailbox_task_done)
        except Exception as exc:
            _runtime_health(app).mark_degraded(
                "session_mailbox",
                message=f"startup failed: {type(exc).__name__}",
                required=False,
            )
            raise
        _runtime_health(app).mark_ok("session_mailbox", message="running", required=False)

    async def stop_session_mailbox() -> None:
        """Cancel mailbox lifecycle work and close Mongo resources on shutdown."""

        task = app.state.session_mailbox_task
        if task is not None:
            app.state.session_mailbox_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        close = getattr(app.state.session_mailbox_store, "close", None)
        if close is not None:
            await _maybe_await(close())
        app.state.session_mailbox_runner = None
        app.state.session_mailbox_service = None

    async def start_scheduler_notifications() -> None:
        """Start the Redis scheduler notification listener in the Gateway process."""

        if not resolved_config.scheduler.notification.enabled:
            _runtime_health(app).mark_disabled("scheduler_notifications")
            return
        channel = resolved_config.scheduler.notification.redis.channel
        logger.info("gateway.scheduler_notifications.started channel=%s", channel)
        try:
            listener = app.state.scheduler_notification_listener_factory()
            app.state.scheduler_notification_listener = listener

            async def run_scheduler_listener(active_listener: Any) -> None:
                """Run one scheduler notification listener instance until it exits."""

                langchain_web_enabled = bool(app.state.config.langchain_web.enabled)
                await active_listener.listen(
                    lambda payload: dispatch_scheduler_notification(
                        payload,
                        connection_manager=app.state.connection_manager,
                        channel_event_broker=(
                            app.state.channel_event_broker if langchain_web_enabled else None
                        ),
                        langchain_web_channel=app.state.config.langchain_web.channel_name,
                    )
                )

            app.state.scheduler_notification_task = app.state.process_background_tasks.spawn(
                lambda: _run_supervised_daemon(
                    app,
                    component="scheduler_notifications",
                    required=False,
                    runner_factory=app.state.scheduler_notification_listener_factory,
                    run_runner=run_scheduler_listener,
                    assign_runner=lambda active_listener: setattr(
                        app.state,
                        "scheduler_notification_listener",
                        active_listener,
                    ),
                    initial_runner=listener,
                    running_message="listening",
                ),
                name="gateway-scheduler-notifications-supervisor",
                on_done=lambda task: _mark_task_failure(
                    app,
                    "scheduler_notifications",
                    task,
                ),
                daemon=True,
            )
        except Exception as exc:
            _runtime_health(app).mark_degraded(
                "scheduler_notifications",
                message=f"startup failed: {type(exc).__name__}",
                required=False,
            )
            raise
        _runtime_health(app).mark_ok(
            "scheduler_notifications",
            message="listening",
            required=False,
            details={"channel": channel},
        )

    async def stop_scheduler_notifications() -> None:
        """Cancel the scheduler notification listener and close Redis resources."""

        task = app.state.scheduler_notification_task
        if task is not None:
            app.state.scheduler_notification_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        listener = app.state.scheduler_notification_listener
        close = getattr(listener, "close", None)
        if close is not None:
            await _maybe_await(close())
        app.state.scheduler_notification_listener = None

    async def close_process_background_tasks() -> None:
        """Cancel shared process-local background tasks after other shutdown hooks."""

        await stop_conversation_worker()
        await stop_channel_egress_worker()
        await stop_gateway_heartbeat()
        await stop_session_mailbox()
        await stop_scheduler_notifications()
        await app.state.process_background_tasks.close()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        """Run Gateway startup probes, background loops, and shutdown cleanup."""

        _bind_shared_agent_http_client(app)
        try:
            await start_channel_ingress_producer()
            await start_conversation_worker()
            await start_channel_egress_worker()
            await start_gateway_heartbeat()
            await start_session_mailbox()
            await start_scheduler_notifications()
            yield
        finally:
            await close_process_background_tasks()
            await _close_shared_agent_http_client(app)

    app.router.lifespan_context = lifespan

    from orange_gateway.api.routes.http import register_http_routes

    register_http_routes(app)

    from orange_gateway.api.websocket.handler import GatewayWebSocketHandler

    @app.websocket("/v1/ws")
    async def websocket_chat(websocket: WebSocket) -> None:
        """Handle Gateway chat WebSocket traffic through the extracted handler."""

        await GatewayWebSocketHandler(app).handle(websocket)

    return app


app = create_app()
