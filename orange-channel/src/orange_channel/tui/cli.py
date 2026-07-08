"""Command line interface for the TUI channel package."""

import argparse

from orange_common import setup_logging

from orange_channel.tui.app import TEXTUAL_MOUSE_REPORTING_ENABLED, OrangeTuiApp
from orange_channel.tui.config import TuiChannelConfig, load_tui_config


def run(
    gateway_url: str | None = None,
    user_id: str | None = None,
    config_path: str | None = None,
) -> None:
    """Start the Textual TUI after validating the channel config and CLI overrides.

    Disabled channel configs exit before any app is constructed so the command
    behaves like a fast no-op instead of launching Textual and failing later.
    """

    values = load_tui_config(config_path) if config_path is not None else load_tui_config()
    values = values.model_dump()
    config = TuiChannelConfig(**values)
    if not config.enabled:
        raise SystemExit("Orange TUI is disabled in channel config.")
    if gateway_url is not None:
        values = config.model_dump()
        values["gateway_url"] = gateway_url
        config = TuiChannelConfig(**values)
    if user_id is not None:
        values = config.model_dump()
        values["default_user_id"] = user_id
        config = TuiChannelConfig(**values)
    logger = setup_logging("orange-channel-tui", console=False)
    logger.info("Starting Orange TUI with gateway URL %s", config.gateway_url)

    OrangeTuiApp(config).run(mouse=TEXTUAL_MOUSE_REPORTING_ENABLED)


def main(argv: list[str] | None = None) -> None:
    """Parse TUI command-line arguments and start the interactive app."""

    parser = argparse.ArgumentParser(description="Orange channel TUI CLI.")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to orange-channel-tui.yaml.",
    )
    parser.add_argument(
        "--gateway-url",
        default=None,
        help="Base URL for the Orange Gateway.",
    )
    parser.add_argument(
        "--user-id",
        default=None,
        help="User identifier for long-term agent memory. Omit to use this device's persistent ID.",
    )
    args = parser.parse_args(argv)

    run(gateway_url=args.gateway_url, user_id=args.user_id, config_path=args.config)


if __name__ == "__main__":
    main()
