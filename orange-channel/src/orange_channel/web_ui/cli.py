"""Command line interface for the bundled Orange Web UI channel."""

import argparse
import os
import signal
import sys
from pathlib import Path

from orange_common import setup_logging

from orange_channel.web_ui.app import create_web_ui_app
from orange_channel.web_ui.config import (
    WebUiChannelConfig,
    WebUiChannelConfigError,
    load_web_ui_channel_config,
)

PID_FILE = Path(".orange-channel-web-ui.pid")


def run(
    *,
    config_path: str | None = None,
    host: str | None = None,
    port: int | None = None,
    gateway_url: str | None = None,
) -> None:
    """Start the bundled Web UI server until the process is interrupted."""

    logger = setup_logging("orange-channel-web-ui")
    config = _load_web_ui_config(config_path, host=host, port=port, gateway_url=gateway_url)
    if not config.enabled:
        raise SystemExit("Orange Web UI is disabled in channel config.")
    logger.info(
        "Starting Orange Web UI on %s:%s with gateway URL %s",
        config.host,
        config.port,
        config.gateway_url,
    )
    _write_pid(PID_FILE, os.getpid())
    try:
        import uvicorn

        uvicorn.run(create_web_ui_app(config), host=config.host, port=config.port)
    finally:
        _remove_pid(PID_FILE)


def stop(pid_file: Path = PID_FILE) -> None:
    """Stop a previously started Web UI process recorded in the PID file."""

    pid = _read_pid(pid_file)
    if pid is None:
        print("Orange Web UI is not running.")
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        print("Orange Web UI process is not running; removing stale PID file.")
        _remove_pid(pid_file)
        return
    print(f"Stopped Orange Web UI process {pid}.")


def main(argv: list[str] | None = None) -> None:
    """Parse Web UI CLI arguments and dispatch start or stop commands."""

    parser = argparse.ArgumentParser(description="Orange Web UI channel CLI.")
    subparsers = parser.add_subparsers(dest="command")

    start_parser = subparsers.add_parser("start", help="Start the bundled Web UI.")
    start_parser.add_argument(
        "--config",
        default=None,
        help="Path to orange-channel-web.yaml.",
    )
    start_parser.add_argument("--host", default=None, help="Host to bind.")
    start_parser.add_argument("--port", type=int, default=None, help="Port to bind.")
    start_parser.add_argument("--gateway-url", default=None, help="Orange Gateway base URL.")

    stop_parser = subparsers.add_parser("stop", help="Stop the bundled Web UI.")
    stop_parser.add_argument("--pid-file", default=str(PID_FILE), help="PID file path.")

    args = parser.parse_args(argv)
    command = args.command or "start"
    if command == "stop":
        stop(Path(args.pid_file))
        return
    try:
        run(
            config_path=args.config,
            host=args.host,
            port=args.port,
            gateway_url=args.gateway_url,
        )
    except WebUiChannelConfigError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


def _load_web_ui_config(
    config_path: str | None,
    *,
    host: str | None,
    port: int | None,
    gateway_url: str | None,
) -> WebUiChannelConfig:
    """Load Web UI config and apply explicit command-line overrides."""

    values = load_web_ui_channel_config(config_path).model_dump()
    if host is not None:
        values["host"] = host
    if port is not None:
        values["port"] = port
    if gateway_url is not None:
        values["gateway_url"] = gateway_url
    return WebUiChannelConfig(**values)


def _write_pid(path: Path, pid: int) -> None:
    """Persist the running Web UI process ID for the stop command."""

    path.write_text(str(pid), encoding="utf-8")


def _read_pid(path: Path) -> int | None:
    """Read a stored PID, returning None when no valid PID file exists."""

    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        _remove_pid(path)
        return None


def _remove_pid(path: Path) -> None:
    """Remove the PID file when it points at a completed or stale process."""

    try:
        path.unlink()
    except FileNotFoundError:
        return
