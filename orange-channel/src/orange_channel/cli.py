"""Unified command line interface for Orange channel clients."""

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

from orange_channel.tui.cli import run as run_tui
from orange_channel.web_ui.cli import run as run_web_ui
from orange_channel.web_ui.cli import stop as stop_web_ui

TUI_PID_FILE = Path(".orange-channel-tui.pid")


def main(argv: list[str] | None = None) -> None:
    """Parse channel CLI arguments and dispatch to the selected channel package."""

    parser = argparse.ArgumentParser(description="Orange channel client manager.")
    subparsers = parser.add_subparsers(dest="channel", required=True)

    tui_parser = subparsers.add_parser("tui", help="Manage the terminal UI channel.")
    tui_subparsers = tui_parser.add_subparsers(dest="command")
    tui_start = tui_subparsers.add_parser("start", help="Start the TUI in the foreground.")
    tui_start.add_argument("--gateway-url", default=None, help="Orange Gateway base URL.")
    tui_start.add_argument("--user-id", default=None, help="TUI user ID.")
    tui_start.add_argument(
        "--background",
        action="store_true",
        help="Start the TUI in a background process and record a PID file.",
    )
    tui_subparsers.add_parser("stop", help="Stop a background TUI process.")

    web_parser = subparsers.add_parser("web-ui", help="Manage the bundled Web UI channel.")
    web_subparsers = web_parser.add_subparsers(dest="command")
    web_start = web_subparsers.add_parser("start", help="Start the bundled Web UI.")
    web_start.add_argument(
        "--config",
        default=None,
        help="Path to orange-channel-web.yaml.",
    )
    web_start.add_argument("--host", default=None, help="Host to bind.")
    web_start.add_argument("--port", type=int, default=None, help="Port to bind.")
    web_start.add_argument("--gateway-url", default=None, help="Orange Gateway base URL.")
    web_subparsers.add_parser("stop", help="Stop the bundled Web UI.")

    args = parser.parse_args(argv)
    command = args.command or "start"
    if args.channel == "tui":
        _handle_tui_command(args, command)
        return
    if command == "stop":
        stop_web_ui()
        return
    run_web_ui(
        config_path=args.config,
        host=args.host,
        port=args.port,
        gateway_url=args.gateway_url,
    )


def _handle_tui_command(args: argparse.Namespace, command: str) -> None:
    """Run or stop the TUI while keeping background process handling isolated."""

    if command == "stop":
        _stop_pid(TUI_PID_FILE, "Orange TUI")
        return
    if args.background:
        _start_tui_background(args)
        return
    run_tui(gateway_url=args.gateway_url, user_id=args.user_id)


def _start_tui_background(args: argparse.Namespace) -> None:
    """Start the TUI command in the background and record its process ID."""

    command = [sys.executable, "-m", "orange_channel.tui.cli"]
    if args.gateway_url is not None:
        command.extend(["--gateway-url", args.gateway_url])
    if args.user_id is not None:
        command.extend(["--user-id", args.user_id])
    process = subprocess.Popen(command)  # noqa: S603
    TUI_PID_FILE.write_text(str(process.pid), encoding="utf-8")
    print(f"Started Orange TUI process {process.pid}.")


def _stop_pid(path: Path, name: str) -> None:
    """Terminate a process by PID file and remove stale files."""

    if not path.exists():
        print(f"{name} is not running.")
        return
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        path.unlink(missing_ok=True)
        print(f"{name} PID file was invalid and has been removed.")
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        path.unlink(missing_ok=True)
        print(f"{name} process is not running; removed stale PID file.")
        return
    print(f"Stopped {name} process {pid}.")


if __name__ == "__main__":
    main()
