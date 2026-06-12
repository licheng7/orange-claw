"""RestrictedPython subprocess runner for Orange sandbox scripts."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

_ALLOWED_IMPORT_ROOTS = {
    "base64",
    "collections",
    "datetime",
    "decimal",
    "email",
    "fractions",
    "hashlib",
    "hmac",
    "http",
    "ipaddress",
    "itertools",
    "json",
    "math",
    "random",
    "re",
    "socket",
    "ssl",
    "statistics",
    "string",
    "time",
    "types",
    "urllib",
    "uuid",
}


class SandboxViolation(RuntimeError):
    """Raised when a script attempts to access files outside the workspace."""


def main(argv: list[str] | None = None) -> int:
    """Run a workspace script with RestrictedPython and guarded file access."""

    parser = argparse.ArgumentParser(description="Run an Orange sandbox Python script.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--script", required=True)
    args = parser.parse_args(argv)

    workspace_dir = Path(args.workspace).expanduser().resolve()
    script_path = Path(args.script).expanduser().resolve()
    try:
        script_path.relative_to(workspace_dir)
    except ValueError:
        print("Sandbox error: script path must stay inside the workspace.", file=sys.stderr)
        return 1

    try:
        source = script_path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Sandbox error: could not read script: {exc}", file=sys.stderr)
        return 1

    try:
        restricted_globals = _restricted_globals(workspace_dir, script_path)
        code = _compile_restricted(source, str(script_path))
        _install_audit_hook(workspace_dir)
        exec(code, restricted_globals, restricted_globals)
        print_output = restricted_globals.get("_print")
        if print_output is not None:
            collected = print_output()
            if collected:
                print(collected, end="")
    except Exception as exc:  # noqa: BLE001
        print(f"Sandbox error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def _compile_restricted(source: str, filename: str) -> Any:
    """Compile a script using RestrictedPython, failing clearly when unavailable."""

    try:
        from RestrictedPython import compile_restricted
    except ImportError as exc:
        raise RuntimeError(
            "RestrictedPython is not installed; install project dependencies before executing "
            "Python scripts."
        ) from exc
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Prints, but never reads 'printed' variable.*",
            category=SyntaxWarning,
        )
        return compile_restricted(source, filename, "exec")


def _restricted_globals(workspace_dir: Path, script_path: Path) -> dict[str, Any]:
    """Create the RestrictedPython global namespace for a script."""

    try:
        from RestrictedPython.Eval import default_guarded_getiter
        from RestrictedPython.Guards import (
            guarded_iter_unpack_sequence,
            guarded_unpack_sequence,
            safe_builtins,
            safer_getattr,
        )
        from RestrictedPython.PrintCollector import PrintCollector
    except ImportError as exc:
        raise RuntimeError(
            "RestrictedPython is not installed; install project dependencies before executing "
            "Python scripts."
        ) from exc

    builtins = dict(safe_builtins)
    builtins["open"] = _guarded_open_factory(workspace_dir)
    builtins["__import__"] = _restricted_import

    return {
        "__builtins__": builtins,
        "__file__": str(script_path),
        "__name__": "__main__",
        "_getattr_": safer_getattr,
        "_getiter_": default_guarded_getiter,
        "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        "_print_": PrintCollector,
        "_unpack_sequence_": guarded_unpack_sequence,
        "_write_": lambda value: value,
    }


def _guarded_open_factory(workspace_dir: Path):
    """Create an open implementation that only permits workspace paths."""

    def guarded_open(
        file: str | Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
        closefd: bool = True,
        opener: Any | None = None,
    ):
        """Open a file after resolving it under the sandbox workspace."""

        if opener is not None:
            raise SandboxViolation("custom openers are not allowed.")
        if not isinstance(file, str | Path):
            raise SandboxViolation("open() requires a string or Path-like file path.")
        resolved = _resolve_workspace_path(file, workspace_dir)
        if _is_disallowed_mode(mode):
            raise SandboxViolation(f"open mode is not allowed: {mode}")
        return open(
            resolved,
            mode,
            buffering=buffering,
            encoding=encoding,
            errors=errors,
            newline=newline,
            closefd=closefd,
        )

    return guarded_open


def _resolve_workspace_path(raw_path: str | Path, workspace_dir: Path) -> Path:
    """Resolve a user path and reject traversal or symlink escapes."""

    path = Path(raw_path).expanduser()
    raw_resolved = path if path.is_absolute() else workspace_dir / path
    _reject_symlink_escape(raw_resolved, workspace_dir)
    resolved = raw_resolved.resolve()
    try:
        resolved.relative_to(workspace_dir)
    except ValueError:
        raise SandboxViolation("file access must stay inside the sandbox workspace.") from None
    return resolved


def _reject_symlink_escape(path: Path, workspace_dir: Path) -> None:
    """Reject any path component that is a symlink to outside the workspace."""

    if not path.exists():
        existing_parent = path.parent
        while not existing_parent.exists() and existing_parent != workspace_dir:
            existing_parent = existing_parent.parent
        path = existing_parent
    try:
        relative_parts = path.relative_to(workspace_dir).parts
    except ValueError:
        raise SandboxViolation("file access must stay inside the sandbox workspace.") from None
    current = workspace_dir
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            try:
                current.resolve().relative_to(workspace_dir)
            except ValueError:
                raise SandboxViolation("symlink targets must stay inside the workspace.") from None


def _is_disallowed_mode(mode: str) -> bool:
    """Return whether an open mode is unsupported by the sandbox."""

    return "+" in mode


def _restricted_import(
    name: str,
    globals: dict[str, Any] | None = None,  # noqa: A002
    locals: dict[str, Any] | None = None,  # noqa: A002
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> ModuleType:
    """Import only modules that do not provide direct host process control."""

    if level != 0:
        raise ImportError("relative imports are not allowed in the sandbox.")
    root = name.partition(".")[0]
    if root not in _ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"module is not allowed in the sandbox: {name}")
    return __import__(name, globals, locals, fromlist, level)


def _install_audit_hook(workspace_dir: Path) -> None:
    """Install an audit hook that rejects path-based file opens outside workspace."""

    def audit(event: str, args: tuple[Any, ...]) -> None:
        """Validate CPython file open audit events."""

        if event != "open" or not args:
            return
        target = args[0]
        if not isinstance(target, str | Path):
            return
        if _is_interpreter_path(target):
            return
        _resolve_workspace_path(target, workspace_dir)

    sys.addaudithook(audit)


def _is_interpreter_path(path: str | Path) -> bool:
    """Return whether a file path belongs to the running Python installation."""

    try:
        resolved = Path(path).resolve()
    except OSError:
        return False
    allowed_roots = [
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path(__file__).resolve().parents[1],
    ]
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


if __name__ == "__main__":
    raise SystemExit(main())
