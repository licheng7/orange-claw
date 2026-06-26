"""FastAPI application factory for the gateway."""

from __future__ import annotations

import asyncio
import functools
import logging
import socket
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
    _get_session_store,
    _LazyHeartbeatRunStore,
)
from orange_gateway.channel.egress import ChannelEgressPushWorker, egress_consumer_group_id
from orange_gateway.channel.events import ChannelEventBroker
from orange_gateway.config import GatewayConfig, load_gateway_config
from orange_gateway.conversation import MongoConversationStore
from orange_gateway.conversation.kafka_bus import KafkaJsonProducer
from orange_gateway.evals import MongoEvalStore
from orange_gateway.heartbeat import GatewayHeartbeatRunner, MongoHeartbeatRunStore
from orange_gateway.scheduler import MongoScheduledTaskStore
from orange_gateway.scheduler_notifications import (
    RedisSchedulerNotificationListener,
    dispatch_scheduler_notification,
)
from orange_gateway.session_mailbox import (
    RedisSessionMailboxStore,
    SessionMailboxLifecycleRunner,
    SessionMailboxService,
)
from orange_gateway.session_mailbox.protocols import SessionMailboxStore
from orange_gateway.session_store import MongoSessionStore
from orange_gateway.websocket_manager import ConnectionManager

logger = logging.getLogger("orange_gateway")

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
    return health.snapshot()


def _initialize_gateway_health(app: FastAPI, config: GatewayConfig) -> None:
    """Initialize Gateway component readiness from static configuration."""

    health = RuntimeHealth(service="orange-gateway")
    if config.conversation.kafka.enabled:
        health.mark_degraded("kafka_ingress_producer", message="not started", required=True)
        health.mark_degraded("channel_egress_worker", message="not started", required=False)
    else:
        health.mark_disabled("kafka_ingress_producer")
        health.mark_disabled("channel_egress_worker")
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
    if exception is None:
        _runtime_health(app).mark_degraded(
            component,
            message="task exited",
            required=False,
        )
        return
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
    app.state.channel_ingress_producer = channel_ingress_producer or KafkaJsonProducer(
        resolved_config.conversation.kafka
    )
    app.state.channel_egress_worker = None
    app.state.channel_egress_task = None
    app.state.channel_event_broker = ChannelEventBroker()
    app.state.connection_manager = ConnectionManager()
    app.state.instance_id = f"{socket.gethostname()}:{uuid4()}"
    app.state.session_mailbox_store = session_mailbox_store
    app.state.session_mailbox_store_factory = session_mailbox_store_factory or (
        lambda: RedisSessionMailboxStore.from_config(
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

    async def start_channel_ingress_producer() -> None:
        """Start the Kafka ingress producer during API startup when required."""

        if not resolved_config.conversation.kafka.enabled:
            _runtime_health(app).mark_disabled("kafka_ingress_producer")
            return
        try:
            await app.state.channel_ingress_producer.start()
        except Exception as exc:
            _runtime_health(app).mark_unready(
                "kafka_ingress_producer",
                message=f"startup failed: {type(exc).__name__}",
                required=True,
            )
            raise
        _runtime_health(app).mark_ok(
            "kafka_ingress_producer",
            message="started",
            required=True,
            details={"topic": resolved_config.conversation.kafka.ingress_topic},
        )

    async def start_channel_egress_worker() -> None:
        """Start the Kafka channel egress consumer when conversation Kafka is enabled."""

        if not resolved_config.conversation.kafka.enabled:
            _runtime_health(app).mark_disabled("channel_egress_worker")
            return
        try:
            worker = app.state.channel_egress_worker_factory()
            app.state.channel_egress_worker = worker
            app.state.channel_egress_task = app.state.process_background_tasks.spawn(
                worker.run_forever,
                name="gateway-channel-egress",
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
        """Close Kafka channel ingress and egress resources on process shutdown."""

        task = app.state.channel_egress_task
        if task is not None:
            app.state.channel_egress_task = None
        worker = app.state.channel_egress_worker
        close = getattr(worker, "close", None)
        if close is not None:
            await close()
        app.state.channel_egress_worker = None
        producer_close = getattr(app.state.channel_ingress_producer, "stop", None)
        if producer_close is not None:
            await producer_close()

    async def start_gateway_heartbeat() -> None:
        """Start the Gateway heartbeat loop for online WebSocket sessions."""

        if not resolved_config.heartbeat.enabled:
            _runtime_health(app).mark_disabled("heartbeat_loop")
            return
        runner = GatewayHeartbeatRunner(
            agent_url=str(resolved_config.agent_url),
            connection_manager=app.state.connection_manager,
            heartbeat_preparer=app.state.heartbeat_preparer,
            agent_streamer=app.state.agent_streamer,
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
            lambda: _run_gateway_heartbeat(app, runner),
            name="gateway-heartbeat-loop",
            on_done=lambda task: _mark_task_failure(app, "heartbeat_loop", task),
            daemon=True,
        )
        _runtime_health(app).mark_ok("heartbeat_loop", message="running", required=False)

    async def stop_gateway_heartbeat() -> None:
        """Cancel the Gateway heartbeat loop on process shutdown."""

        task = app.state.heartbeat_task
        if task is not None:
            app.state.heartbeat_task = None
        runner = app.state.heartbeat_runner
        close = getattr(runner, "close", None)
        if close is not None:
            await close()
        app.state.heartbeat_runner = None

    async def start_session_mailbox() -> None:
        """Start Redis session mailbox lifecycle management when enabled."""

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
                lambda: _run_session_mailbox_lifecycle(app, runner),
                name="gateway-session-mailbox",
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
        """Cancel mailbox lifecycle work and close Redis resources on shutdown."""

        task = app.state.session_mailbox_task
        if task is not None:
            app.state.session_mailbox_task = None
        close = getattr(app.state.session_mailbox_store, "close", None)
        if close is not None:
            await close()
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
            app.state.scheduler_notification_task = app.state.process_background_tasks.spawn(
                lambda: _run_scheduler_notification_listener(app, listener),
                name="gateway-scheduler-notifications",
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
        listener = app.state.scheduler_notification_listener
        close = getattr(listener, "close", None)
        if close is not None:
            await close()
        app.state.scheduler_notification_listener = None

    async def close_process_background_tasks() -> None:
        """Cancel shared process-local background tasks after other shutdown hooks."""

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
