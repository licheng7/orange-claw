"""Command line interface for the gateway package."""

import argparse
import asyncio
import os

from orange_common import setup_logging

from orange_gateway.config import load_gateway_config
from orange_gateway.scheduler import (
    GatewaySchedulerWorker,
    MongoScheduledTaskStore,
    NoopTaskExecutor,
    ZooKeeperShardCoordinator,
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


def run_scheduler_worker(worker_id: str | None = None) -> None:
    """Run a gateway scheduler worker that scans ZooKeeper-owned logical shards."""

    logger = setup_logging("gateway-scheduler-worker")
    config = load_gateway_config()
    resolved_worker_id = worker_id or os.environ.get("ORANGE_SCHEDULER_WORKER_ID")
    store = MongoScheduledTaskStore.from_config(
        config.mongodb,
        shard_count=config.scheduler.shard_count,
        default_max_lifetime_days=config.scheduler.default_max_lifetime_days,
    )
    if resolved_worker_id is None:
        resolved_worker_id = "gateway-scheduler-worker"
    coordinator = ZooKeeperShardCoordinator(
        hosts=config.scheduler.zookeeper.hosts,
        namespace=config.scheduler.zookeeper.namespace,
        worker_id=resolved_worker_id,
        shard_count=config.scheduler.shard_count,
    )
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=coordinator,
        executor=NoopTaskExecutor(),
        worker_id=resolved_worker_id,
        poll_interval_seconds=config.scheduler.poll_interval_seconds,
        lease_seconds=config.scheduler.lease_seconds,
        batch_size=config.scheduler.batch_size,
    )
    logger.info("Starting gateway scheduler worker id=%s", resolved_worker_id)
    asyncio.run(worker.run_forever())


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
        help="Stable worker ID to register in ZooKeeper.",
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
        run_scheduler_worker(worker_id=args.worker_id)
        return
    run(
        host=args.host or "127.0.0.1",
        port=args.port or 8080,
        reload=args.reload,
        agent_url=args.agent_url,
    )
