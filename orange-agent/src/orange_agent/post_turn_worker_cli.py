"""CLI for the durable Agent post-turn memory worker."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from orange_common import setup_logging

from orange_agent.agent import build_agent
from orange_agent.config import load_agent_config, load_graph_config
from orange_agent.post_turn_jobs import run_post_turn_worker


def run(
    *,
    provider: str = "bailian",
    config_path: str | None = None,
    graph_config_path: str | None = None,
    worker_id: str | None = None,
) -> None:
    """Load configuration, build the Agent runtime, and run the job worker."""

    setup_logging(
        "orange-agent",
        config_path=config_path,
        log_name="agent-post-turn-worker",
    )
    config = load_agent_config(path=config_path, provider_name=provider)
    graph_config = load_graph_config(path=graph_config_path)
    asyncio.run(
        run_post_turn_worker(
            config=config,
            agent_factory=lambda: build_agent(config, graph_config=graph_config),
            worker_id=worker_id,
        )
    )


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and start the durable post-turn worker."""

    parser = argparse.ArgumentParser(description="Orange Agent durable post-turn worker.")
    parser.add_argument(
        "--provider",
        default="bailian",
        help="Provider key under api_keys in config/orange-agent.yaml.",
    )
    parser.add_argument(
        "--config",
        default=None,
        type=Path,
        help="Path to orange-agent.yaml. Defaults to the repository config.",
    )
    parser.add_argument(
        "--graph-config",
        default=None,
        type=Path,
        help="Path to graph settings. Defaults to the repository orange-agent.yaml.",
    )
    parser.add_argument(
        "--worker-id",
        default=None,
        help="Stable worker identifier for logs and Mongo job leases.",
    )
    args = parser.parse_args(argv)
    run(
        provider=args.provider,
        config_path=args.config,
        graph_config_path=args.graph_config,
        worker_id=args.worker_id,
    )


if __name__ == "__main__":
    main()
