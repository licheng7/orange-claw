"""Command line interface for the gateway package."""

import argparse
import asyncio
import logging
import os
import signal
import socket
import uuid

from orange_common import setup_logging

from orange_gateway.config import load_gateway_config
from orange_gateway.conversation.worker import run_conversation_worker
from orange_gateway.scheduler import (
    AgentTaskExecutor,
    GatewaySchedulerWorker,
    MongoScheduledTaskStore,
    ZooKeeperShardCoordinator,
)
from orange_gateway.scheduler_config import load_scheduler_config
from orange_gateway.scheduler_notifications import RedisSchedulerNotificationPublisher
from orange_gateway.session_store import MongoSessionStore
from orange_gateway.system_tasks import (
    ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
    ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
    MongoSystemTaskStore,
    default_system_task_registry,
)


def run(
    host: str = "127.0.0.1",
    port: int = 8080,
    reload: bool = False,
    agent_url: str | None = None,
) -> None:
    logger = setup_logging("orange-gateway")
    config = load_gateway_config(agent_url=agent_url)
    resolved_agent_url = str(config.agent_url)
    logger.info(
        "Starting Orange Gateway on %s:%s with agent URL %s",
        host,
        port,
        resolved_agent_url,
    )

    try:
        import uvicorn
    except ImportError as exc:
        logger.exception("uvicorn is required to run the orange-gateway CLI")
        raise RuntimeError("uvicorn is required to run the orange-gateway CLI.") from exc

    os.environ["ORANGE_AGENT_URL"] = resolved_agent_url
    uvicorn.run("orange_gateway.app:app", host=host, port=port, reload=reload)


def run_scheduler_worker(
    worker_id: str | None = None,
    *,
    config_path: str | None = None,
    gateway_url: str | None = None,
) -> None:
    """Run a gateway scheduler worker that scans ZooKeeper-owned logical shards.

    The worker ID is resolved from the CLI, then the environment, and finally a
    generated unique fallback so multiple workers can start without coordination.
    Fatal startup and polling errors are logged before being re-raised so service
    supervisors and log files expose the concrete exit reason; Ctrl+C or task
    cancellation logs a clean shutdown message and returns without a traceback.
    """

    logger = setup_logging("orange-gateway-sw")
    _attach_scheduler_worker_loggers(logger)
    try:
        config = load_scheduler_config(config_path)
        if gateway_url is not None:
            if hasattr(config, "model_copy"):
                config = config.model_copy(update={"gateway_url": gateway_url})
            else:
                config.gateway_url = gateway_url
        resolved_worker_id = worker_id or os.environ.get("ORANGE_SCHEDULER_WORKER_ID")
        store = MongoScheduledTaskStore.from_config(
            config.mongodb,
            shard_count=config.shard_count,
            default_max_lifetime_days=config.default_max_lifetime_days,
            runs_retention_days=config.runs_retention_days,
        )
        session_store = MongoSessionStore.from_config(config.mongodb)
        system_task_store = None
        system_task_registry = None
        if config.system_tasks.enabled:
            system_task_store = MongoSystemTaskStore.from_config(config.mongodb)
            system_task_store.register_default_task(
                task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
                task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
                interval_seconds=config.system_tasks.interval_seconds,
            )
            system_task_registry = default_system_task_registry(
                session_store=session_store,
                gateway_url=str(config.gateway_url),
                batch_size=config.system_tasks.batch_size,
            )
        if resolved_worker_id is None:
            resolved_worker_id = _generate_scheduler_worker_id()
        coordinator = ZooKeeperShardCoordinator(
            hosts=config.zookeeper.hosts,
            namespace=config.zookeeper.namespace,
            worker_id=resolved_worker_id,
            shard_count=config.shard_count,
        )
        notification_config = config.notification
        notification_redis = notification_config.redis
        logger.info(
            "gateway.scheduler_worker.notifications "
            "enabled=%s redis_host=%s redis_port=%s redis_db=%s channel=%s",
            notification_config.enabled,
            notification_redis.host,
            notification_redis.port,
            notification_redis.db,
            notification_redis.channel,
        )
        worker = GatewaySchedulerWorker(
            store=store,
            coordinator=coordinator,
            executor=AgentTaskExecutor(
                gateway_url=str(config.gateway_url),
                timeout_seconds=config.gateway_request_timeout_seconds,
            ),
            completion_publisher=(
                RedisSchedulerNotificationPublisher.from_config(config.notification.redis)
                if config.notification.enabled
                else None
            ),
            session_store=session_store,
            worker_id=resolved_worker_id,
            poll_interval_seconds=config.poll_interval_seconds,
            lease_seconds=config.lease_seconds,
            batch_size=config.batch_size,
            max_concurrency=config.max_concurrency,
            heartbeat_enabled=config.heartbeat.enabled,
            heartbeat_interval_seconds=config.heartbeat.interval_seconds,
            system_task_store=system_task_store,
            system_task_registry=system_task_registry,
            system_tasks_enabled=config.system_tasks.enabled,
            system_tasks_interval_seconds=config.system_tasks.interval_seconds,
            system_tasks_lease_seconds=config.system_tasks.lease_seconds,
            system_tasks_batch_size=config.system_tasks.batch_size,
            lease_renewal_enabled=config.lease_renewal_enabled,
            lease_renewal_interval_seconds=config.lease_renewal_interval_seconds,
            reaper_enabled=config.reaper.enabled,
            reaper_interval_seconds=config.reaper.interval_seconds,
            reaper_orphan_after_seconds=config.reaper.orphan_after_seconds,
        )
        logger.info("Starting gateway scheduler worker id=%s", resolved_worker_id)
        asyncio.run(_run_scheduler_worker_with_signals(worker, logger))
    except asyncio.CancelledError:
        logger.info("Gateway scheduler worker interrupted.")
        return
    except KeyboardInterrupt:
        logger.info("Gateway scheduler worker interrupted.")
        return
    except Exception:
        logger.exception("Gateway scheduler worker exited with an unhandled error.")
        raise


async def _run_scheduler_worker_with_signals(
    worker: GatewaySchedulerWorker,
    logger: logging.Logger,
) -> None:
    """Run the worker, requesting graceful shutdown on SIGTERM/SIGINT.

    Registering loop signal handlers lets the worker drain the in-flight task and release its
    shard ownership cleanly on the supervisor's normal stop signal (SIGTERM), instead of being
    killed mid-run and leaving an abandoned lease that another worker would re-execute. On
    platforms without add_signal_handler support, the worker still runs and relies on
    KeyboardInterrupt-driven shutdown.
    """

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    installed_signals: list[signal.Signals] = []
    if loop is not None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, worker.request_shutdown)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            installed_signals.append(sig)
    try:
        await worker.run_forever()
    finally:
        if loop is not None:
            for sig in installed_signals:
                try:
                    loop.remove_signal_handler(sig)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass


def run_conversation_worker_cli(worker_id: str | None = None) -> None:
    """Run the Kafka conversation worker and bind runtime logs to its worker file."""

    logger = setup_logging("orange-gateway", log_name="gateway-conversation-worker")
    _attach_conversation_worker_loggers(logger)
    try:
        config = load_gateway_config()
        if not config.conversation.kafka.enabled:
            logger.warning("Gateway conversation Kafka is disabled; worker will still start.")
        asyncio.run(run_conversation_worker(config, worker_id=worker_id))
    except KeyboardInterrupt:
        logger.info("Gateway conversation worker interrupted.")
        raise
    except Exception:
        logger.exception("Gateway conversation worker exited with an unhandled error.")
        raise


def _attach_conversation_worker_loggers(worker_logger: logging.Logger) -> None:
    """Attach conversation runtime logs to the worker's managed handlers."""

    conversation_logger = logging.getLogger("orange_gateway")
    conversation_logger.setLevel(logging.INFO)
    conversation_logger.propagate = False

    for handler in list(conversation_logger.handlers):
        if getattr(handler, "_orange_common_managed", False):
            conversation_logger.removeHandler(handler)

    for handler in worker_logger.handlers:
        if getattr(handler, "_orange_common_managed", False):
            conversation_logger.addHandler(handler)


def _attach_scheduler_worker_loggers(worker_logger: logging.Logger) -> None:
    """Attach scheduler runtime logs to the worker's managed handlers."""

    scheduler_logger = logging.getLogger("orange_gateway.scheduler")
    scheduler_logger.setLevel(logging.INFO)
    scheduler_logger.propagate = False

    for handler in list(scheduler_logger.handlers):
        if getattr(handler, "_orange_common_managed", False):
            scheduler_logger.removeHandler(handler)

    for handler in worker_logger.handlers:
        if getattr(handler, "_orange_common_managed", False):
            scheduler_logger.addHandler(handler)


def _generate_scheduler_worker_id() -> str:
    """Build a unique default worker ID for scheduler worker startup."""

    hostname = socket.gethostname()
    process_id = os.getpid()
    unique_suffix = uuid.uuid4().hex[:8]
    return f"orange-gateway-sw-{hostname}-{process_id}-{unique_suffix}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Orange Gateway skeleton CLI.")
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI gateway server.")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    serve_parser.add_argument("--port", default=8080, type=int, help="Port to bind.")
    serve_parser.add_argument("--reload", action="store_true", help="Enable Uvicorn reload mode.")
    serve_parser.add_argument(
        "--agent-url",
        default=None,
        help="Base URL for the Orange Agent service.",
    )

    worker_parser = subparsers.add_parser(
        "scheduler-worker",
        help="Run the distributed scheduled task worker.",
    )
    worker_parser.add_argument(
        "--worker-id",
        default=None,
        help="Optional stable worker ID to register in ZooKeeper; defaults to a generated ID.",
    )
    worker_parser.add_argument(
        "--config",
        default=None,
        help="Path to orange-gateway-sw.yaml.",
    )
    worker_parser.add_argument(
        "--gateway-url",
        default=None,
        help="Base URL for the Orange Gateway message ingress API.",
    )

    conversation_worker_parser = subparsers.add_parser(
        "conversation-worker",
        help="Run the Kafka conversation orchestration worker.",
    )
    conversation_worker_parser.add_argument(
        "--worker-id",
        default=None,
        help="Optional stable worker ID; defaults to a generated ID.",
    )

    parser.add_argument("--host", default=None, help="Host interface to bind.")
    parser.add_argument("--port", default=None, type=int, help="Port to bind.")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn reload mode.")
    parser.add_argument(
        "--agent-url",
        default=None,
        help="Base URL for the Orange Agent service.",
    )
    args = parser.parse_args(argv)

    if args.command == "scheduler-worker":
        run_scheduler_worker(
            worker_id=args.worker_id,
            config_path=args.config,
            gateway_url=args.gateway_url,
        )
        return
    if args.command == "conversation-worker":
        run_conversation_worker_cli(worker_id=args.worker_id)
        return
    run(
        host=args.host or "127.0.0.1",
        port=args.port or 8080,
        reload=args.reload,
        agent_url=args.agent_url,
    )
