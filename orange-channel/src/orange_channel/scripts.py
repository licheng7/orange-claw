"""One-shot launcher scripts for Orange channel clients."""

from orange_channel.cli import main as channel_main
from orange_channel.tui.cli import run as run_tui
from orange_channel.web_ui.cli import run as run_web_ui
from orange_channel.web_ui.cli import stop as stop_web_ui


def tui_start() -> None:
    """Start the terminal UI with the default channel configuration."""

    run_tui()


def tui_stop() -> None:
    """Stop a background terminal UI process recorded by the channel CLI."""

    channel_main(["tui", "stop"])


def web_ui_start() -> None:
    """Start the bundled browser UI with the default channel configuration."""

    run_web_ui()


def web_ui_stop() -> None:
    """Stop a background browser UI process recorded by the Web UI CLI."""

    stop_web_ui()
