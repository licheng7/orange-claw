"""Command line entry point for gateway scheduler workers."""

from orange_gateway.cli import run_scheduler_worker


def main(argv: list[str] | None = None) -> None:
    """Run the scheduler worker CLI entry point."""

    import argparse

    parser = argparse.ArgumentParser(description="Orange Gateway scheduler worker.")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to orange-gateway-sw.yaml.",
    )
    parser.add_argument(
        "--worker-id",
        default=None,
        help="Optional stable worker ID to register in ZooKeeper; defaults to a generated ID.",
    )
    parser.add_argument(
        "--gateway-url",
        default=None,
        help="Base URL for the Orange Gateway message ingress API.",
    )
    args = parser.parse_args(argv)
    run_scheduler_worker(
        worker_id=args.worker_id,
        config_path=args.config,
        gateway_url=args.gateway_url,
    )
