"""Command line interface for the TUI package."""

import argparse

from orange_common import setup_logging

from orange_tui.app import OrangeTuiApp
from orange_tui.config import TuiConfig


def run(gateway_url: str = "http://127.0.0.1:8080", user_id: str | None = None) -> None:
    """Start the Textual TUI with file-only logging and an optional user ID override."""

    logger = setup_logging("orange-tui", console=False)
    logger.info("Starting Orange TUI with gateway URL %s", gateway_url)

    config_kwargs = {"gateway_url": gateway_url}
    if user_id is not None:
        config_kwargs["default_user_id"] = user_id
    OrangeTuiApp(TuiConfig(**config_kwargs)).run()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Orange TUI skeleton CLI.")
    parser.add_argument(
        "--gateway-url",
        default="http://127.0.0.1:8080",
        help="Base URL for the Orange Gateway.",
    )
    parser.add_argument(
        "--user-id",
        default=None,
        help="User identifier for long-term agent memory. Omit to use this device's persistent ID.",
    )
    args = parser.parse_args(argv)

    run(gateway_url=args.gateway_url, user_id=args.user_id)
