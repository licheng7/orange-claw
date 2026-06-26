"""Process launcher used to keep sandbox execution fork-safe."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Chdir into the workspace, isolate the process group, and exec the target command."""

    parser = argparse.ArgumentParser(description="Launch an Orange sandbox subprocess.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--setsid", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = _command_after_separator(args.command)
    if not command:
        print("Sandbox launcher error: missing command.", file=sys.stderr)
        return 1

    workspace_dir = Path(args.workspace).expanduser().resolve()
    try:
        os.chdir(workspace_dir)
        if args.setsid:
            os.setsid()
        _close_inherited_fds()
        os.execvpe(command[0], command, os.environ.copy())
    except Exception as exc:  # noqa: BLE001
        print(f"Sandbox launcher error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def _command_after_separator(command: list[str]) -> list[str]:
    """Return command arguments after an optional argparse remainder separator."""

    if command and command[0] == "--":
        return command[1:]
    return command


def _close_inherited_fds() -> None:
    """Close parent service descriptors that subprocess posix_spawn must inherit briefly."""

    try:
        max_fd = os.sysconf("SC_OPEN_MAX")
    except (OSError, ValueError):
        max_fd = 256
    os.closerange(3, int(max_fd))


if __name__ == "__main__":
    raise SystemExit(main())
