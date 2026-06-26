"""Command line entry point for gateway conversation workers."""

from orange_gateway.cli import run_conversation_worker_cli


def main(argv: list[str] | None = None) -> None:
    """Run the conversation worker CLI entry point."""

    import argparse

    parser = argparse.ArgumentParser(description="Orange Gateway conversation worker.")
    parser.add_argument(
        "--worker-id",
        default=None,
        help="Optional stable worker ID; defaults to a generated ID.",
    )
    args = parser.parse_args(argv)
    run_conversation_worker_cli(worker_id=args.worker_id)
