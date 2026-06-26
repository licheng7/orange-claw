"""Restricted local script backend for Orange Agent."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from shlex import quote as shell_quote
from shlex import split as shell_split

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse
from deepagents.backends.sandbox import SandboxBackendProtocol

from orange_agent.cancellation import AgentRunCanceled, current_run_handle
from orange_agent.config import AgentSandboxConfig
from orange_agent.middleware.legacy import (
    _all_command_path_targets,
    _is_virtual_workspace_absolute_path,
    _is_workspace_path_target,
    _shell_tokens,
    _workspace_virtual_relative_path,
)

_SHELL_ISOLATION_ERROR = (
    "shell execution is disabled by agent.sandbox.shell_isolation."
)
_SHELL_WRAPPED_COMMANDS = (
    "ls",
    "cat",
    "head",
    "tail",
    "stat",
    "wc",
    "touch",
    "mkdir",
    "rm",
    "unlink",
    "rmdir",
    "shred",
    "cp",
    "mv",
    "chmod",
    "chown",
    "chgrp",
    "ln",
    "install",
    "find",
    "grep",
    "rg",
    "sed",
    "tee",
    "truncate",
    "dd",
    "tar",
    "zip",
    "unzip",
    "curl",
    "wget",
    "python",
    "python3",
    "node",
    "npm",
    "deno",
)
_SHELL_WRAPPED_INTERPRETERS = (
    "bash",
    "sh",
    "zsh",
)
_PROCESS_POLL_SECONDS = 0.05

class OrangeSandboxBackend(FilesystemBackend, SandboxBackendProtocol):
    """DeepAgents sandbox backend for configured local script and shell execution."""

    def __init__(self, config: AgentSandboxConfig) -> None:
        """Initialize the backend and create the configured workspace directory."""

        self.config = config
        self.workspace_dir = config.workspace_dir.expanduser().resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._shell_tmp_dir = self.workspace_dir / ".orange-tmp"
        super().__init__(root_dir=self.workspace_dir, virtual_mode=True)
        self._sandbox_id = f"orange-{uuid.uuid4().hex[:8]}"
        self._python_executable = _resolve_executable(
            config.python_executable,
            ("python3", "python"),
        )
        self._deno_executable = _resolve_executable(config.deno_executable, ("deno",))
        self._shell_executable = _resolve_executable(config.shell_executable, ("bash", "sh"))

    @property
    def id(self) -> str:
        """Return a unique identifier for this backend instance."""

        return self._sandbox_id

    @classmethod
    def from_config(cls, config: AgentSandboxConfig) -> OrangeSandboxBackend:
        """Build an Orange sandbox backend from validated agent configuration."""

        return cls(config)

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Execute an approved script or isolated workspace shell command."""

        if not isinstance(command, str) or not command.strip():
            return _error_response("Error: Command must be a non-empty string.")

        effective_timeout = timeout if timeout is not None else self.config.default_timeout_seconds
        if effective_timeout <= 0:
            return _error_response(f"Error: timeout must be positive, got {effective_timeout}.")
        if effective_timeout > self.config.max_timeout_seconds:
            return _error_response(
                "Error: timeout exceeds sandbox max_timeout_seconds "
                f"({self.config.max_timeout_seconds})."
            )

        try:
            process_args = self._build_process_args(command)
        except ValueError as exc:
            return _error_response(f"Error: {exc}")

        return self._run_process(process_args, effective_timeout)

    def _build_process_args(self, command: str) -> list[str]:
        """Translate a command string into script or process-runner shell arguments."""

        try:
            parts = shell_split(command)
        except ValueError as exc:
            raise ValueError(f"invalid command syntax: {exc}") from exc

        if not parts:
            raise ValueError("command must not be empty.")

        if _is_python_script_command(parts):
            return self._build_python_args(parts)
        if _is_deno_script_command(parts):
            return self._build_deno_args(parts)
        return self._build_shell_args(command)

    def _build_python_args(self, parts: list[str]) -> list[str]:
        """Build runner subprocess arguments for an approved Python script."""

        if not self.config.python_enabled:
            raise ValueError("Python execution is disabled.")
        if len(parts) != 2:
            raise ValueError("Python commands must be exactly 'python <workspace file.py>'.")
        if self._python_executable is None:
            raise ValueError(
                "No Python executable found; configure agent.sandbox.python_executable."
            )

        script_path = self._resolve_workspace_script(parts[1], ".py")
        return [
            self._python_executable,
            str(Path(__file__).with_name("sandbox_python_runner.py")),
            "--workspace",
            str(self.workspace_dir),
            "--script",
            str(script_path),
        ]

    def _build_deno_args(self, parts: list[str]) -> list[str]:
        """Build Deno subprocess arguments for an approved TypeScript script."""

        if not self.config.typescript_enabled:
            raise ValueError("TypeScript execution is disabled.")
        if len(parts) != 3 or parts[1] != "run":
            raise ValueError("TypeScript commands must be exactly 'deno run <workspace file.ts>'.")
        if self._deno_executable is None:
            raise ValueError("No Deno executable found; configure agent.sandbox.deno_executable.")

        script_path = self._resolve_workspace_script(parts[2], ".ts")
        args = [
            self._deno_executable,
            "run",
            f"--allow-read={self.workspace_dir}",
            f"--allow-write={self.workspace_dir}",
        ]
        if self.config.network_enabled:
            args.append("--allow-net")
        args.append(str(script_path))
        return args

    def _build_shell_args(self, command: str) -> list[str]:
        """Build process-runner shell subprocess arguments for a workspace command."""

        if not self.config.shell_enabled:
            raise ValueError(
                "only 'python <file.py>', 'python3 <file.py>', or 'deno run <file.ts>' "
                "are allowed when shell execution is disabled."
            )
        if self.config.shell_isolation == "disabled":
            raise ValueError(_SHELL_ISOLATION_ERROR)
        if self._shell_executable is None:
            raise ValueError("No shell executable found; configure agent.sandbox.shell_executable.")
        if _workspace_contains_symlink_escape(self.workspace_dir):
            raise ValueError("workspace symlink targets must stay inside the sandbox workspace.")
        outside_target = _first_outside_workspace_shell_target(command, self.workspace_dir)
        if outside_target is not None:
            raise ValueError(
                "shell path target must stay inside the sandbox workspace: "
                f"{outside_target}"
            )
        return [self._shell_executable, "-lc", self._build_shell_command(command)]

    def _build_shell_command(self, command: str) -> str:
        """Prefix a shell command with workspace virtual-path wrappers."""

        return f"{self._build_shell_prelude()}\n{command}"

    def _build_shell_prelude(self) -> str:
        """Return shell functions that map DeepAgents absolute paths to workspace paths."""

        workspace = shell_quote(str(self.workspace_dir))
        tmp_dir = shell_quote(str(self._shell_tmp_dir))
        setup = _build_shell_prelude_setup(workspace, tmp_dir)
        definitions = _build_shell_prelude_definitions()
        file_body = f"{setup}{definitions}"
        return (
            setup
            + "command cat > \"$__orange_prelude_file\" <<'__ORANGE_PRELUDE__'\n"
            + file_body
            + "__ORANGE_PRELUDE__\n"
            + definitions
        )

    def _resolve_workspace_script(self, raw_path: str, suffix: str) -> Path:
        """Resolve host or virtual workspace script paths without escaping the workspace.

        Absolute host paths that already live under the current workspace are reused
        directly. Other absolute paths continue to be treated as virtual workspace paths.
        """

        path = Path(raw_path).expanduser()
        if path.is_absolute():
            if path == self.workspace_dir or self.workspace_dir in path.parents:
                raw_resolved = path
            elif _is_virtual_workspace_absolute_path(path):
                raw_resolved = self.workspace_dir / _workspace_virtual_relative_path(path)
            else:
                raise ValueError("script path must stay inside the sandbox workspace.")
        else:
            raw_resolved = self.workspace_dir / path
        if _escapes_workspace_via_symlink(raw_resolved, self.workspace_dir):
            raise ValueError("script symlink target must stay inside the sandbox workspace.")
        resolved = raw_resolved.resolve()
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError:
            raise ValueError("script path must stay inside the sandbox workspace.") from None
        if resolved.suffix != suffix:
            raise ValueError(f"script path must end with {suffix}.")
        if not resolved.is_file():
            raise ValueError(f"script not found: {raw_path}")
        return resolved

    def _run_process(self, args: list[str], timeout: int) -> ExecuteResponse:
        """Run a subprocess with stdin closed, timeout, cancellation, and output truncation."""

        process: subprocess.Popen[str] | None = None
        try:
            self._shell_tmp_dir.mkdir(parents=True, exist_ok=True)
            run_handle = current_run_handle()
            process = subprocess.Popen(
                self._build_launcher_args(args),
                cwd=None,
                env=self._build_process_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=False,
                close_fds=False,
            )
            stdout, stderr = _communicate_with_cancel(process, timeout, run_handle)
        except AgentRunCanceled:
            if process is not None:
                _terminate_process_group(process)
            raise
        except subprocess.TimeoutExpired:
            if process is not None:
                _terminate_process_group(process)
            return ExecuteResponse(
                output=f"Error: Command timed out after {timeout} seconds.",
                exit_code=124,
                truncated=False,
            )
        except Exception as exc:  # noqa: BLE001
            return _error_response(f"Error executing command ({type(exc).__name__}): {exc}")

        output, truncated = _combine_output(stdout, stderr, self.config.max_output_bytes)
        if process.returncode != 0:
            if process.returncode is not None and process.returncode < 0:
                signal_number = abs(process.returncode)
                output = (
                    f"{output.rstrip()}\n"
                    "Error: command was terminated by sandbox isolation "
                    f"or signal {signal_number}."
                )
            output = f"{output.rstrip()}\n\nExit code: {process.returncode}"
        return ExecuteResponse(
            output=output,
            exit_code=process.returncode,
            truncated=truncated,
        )

    def _build_process_env(self) -> dict[str, str]:
        """Return a minimal subprocess environment without service credentials."""

        tmp_dir = str(self._shell_tmp_dir)
        env = {
            "HOME": str(self.workspace_dir),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", os.environ.get("LANG", "C.UTF-8")),
            "PATH": os.environ.get(
                "PATH",
                "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            ),
            "PWD": str(self.workspace_dir),
            "TMPDIR": tmp_dir,
            "TMP": tmp_dir,
            "TEMP": tmp_dir,
        }
        python_path = os.environ.get("PYTHONPATH")
        if python_path:
            env["PYTHONPATH"] = python_path
        return env

    def _build_launcher_args(self, args: list[str]) -> list[str]:
        """Wrap subprocess args in a fork-safe launcher that prepares workspace state."""

        return [
            sys.executable,
            str(Path(__file__).with_name("sandbox_process_runner.py")),
            "--workspace",
            str(self.workspace_dir),
            "--setsid",
            "--",
            *args,
        ]


def _build_shell_prelude_setup(workspace: str, tmp_dir: str) -> str:
    """Return shell variable setup shared by the outer and nested shell preludes."""

    return (
        f"__orange_workspace={workspace}\n"
        f"__orange_tmp_dir={tmp_dir}\n"
        '__orange_prelude_file="$__orange_tmp_dir/shell-prelude.sh"\n'
        'export TMPDIR="$__orange_tmp_dir" TMP="$__orange_tmp_dir" '
        'TEMP="$__orange_tmp_dir"\n'
        'command mkdir -p "$__orange_tmp_dir"\n'
    )


def _build_shell_prelude_definitions() -> str:
    """Return shell functions that map only the explicit orange workspace virtual root."""

    filesystem_wrappers = "\n".join(
        f'{name}() {{ __orange_map_and_run {shell_quote(name)} "$@"; }}'
        for name in _SHELL_WRAPPED_COMMANDS
    )
    shell_wrappers = "\n".join(
        f'{name}() {{ __orange_shell_and_run {shell_quote(name)} "$@"; }}'
        for name in _SHELL_WRAPPED_INTERPRETERS
    )
    return (
        "__orange_map_path() {\n"
        "  case \"$1\" in\n"
        "    /orange_workspace) printf '%s\\n' \"$__orange_workspace\" ;;\n"
        "    /orange_workspace/*) printf '%s/%s\\n' "
        "\"$__orange_workspace\" \"${1#/orange_workspace/}\" ;;\n"
        "    \"$__orange_workspace\") printf '%s\\n' \"$1\" ;;\n"
        "    \"$__orange_workspace\"/*) printf '%s\\n' \"$1\" ;;\n"
        "    /*) printf '%s\\n' \"$1\" ;;\n"
        "    ../*|*/../*|..|*/..) printf '%s\\n' \"$1\" ;;\n"
        "    *) printf '%s\\n' \"$1\" ;;\n"
        "  esac\n"
        "}\n"
        "__orange_should_map_arg() {\n"
        "  case \"$1\" in\n"
        "    /|/*|../*|*/../*|..|*/..) return 0 ;;\n"
        "    *) return 1 ;;\n"
        "  esac\n"
        "}\n"
        "__orange_append_mapped_arg() {\n"
        "  __orange_arg=\"$1\"\n"
        "  case \"$__orange_arg\" in\n"
        "    *=*)\n"
        "      __orange_key=\"${__orange_arg%%=*}\"\n"
        "      __orange_value=\"${__orange_arg#*=}\"\n"
        "      if __orange_should_map_arg \"$__orange_value\"; then\n"
        "        __orange_mapped_arg=\"$__orange_key=$(__orange_map_path \"$__orange_value\")\"\n"
        "      else\n"
        "        __orange_mapped_arg=\"$__orange_arg\"\n"
        "      fi ;;\n"
        "    *)\n"
        "      if __orange_should_map_arg \"$__orange_arg\"; then\n"
        "        __orange_mapped_arg=\"$(__orange_map_path \"$__orange_arg\")\"\n"
        "      else\n"
        "        __orange_mapped_arg=\"$__orange_arg\"\n"
        "      fi ;;\n"
        "  esac\n"
        "}\n"
        "__orange_map_and_run() {\n"
        "  __orange_cmd=\"$1\"\n"
        "  shift\n"
        "  __orange_count=$#\n"
        "  __orange_i=0\n"
        "  while [ \"$__orange_i\" -lt \"$__orange_count\" ]; do\n"
        "    __orange_arg=\"$1\"\n"
        "    shift\n"
        "    __orange_append_mapped_arg \"$__orange_arg\"\n"
        "    set -- \"$@\" \"$__orange_mapped_arg\"\n"
        "    __orange_i=$((__orange_i + 1))\n"
        "  done\n"
        "  command \"$__orange_cmd\" \"$@\"\n"
        "}\n"
        "__orange_cd_and_run() {\n"
        "  __orange_count=$#\n"
        "  __orange_i=0\n"
        "  while [ \"$__orange_i\" -lt \"$__orange_count\" ]; do\n"
        "    __orange_arg=\"$1\"\n"
        "    shift\n"
        "    __orange_append_mapped_arg \"$__orange_arg\"\n"
        "    set -- \"$@\" \"$__orange_mapped_arg\"\n"
        "    __orange_i=$((__orange_i + 1))\n"
        "  done\n"
        "  command cd \"$@\"\n"
        "  __orange_status=$?\n"
        "  if [ \"$__orange_status\" -eq 0 ]; then\n"
        "    PWD=\"$(command pwd)\"\n"
        "    export PWD\n"
        "  fi\n"
        "  return \"$__orange_status\"\n"
        "}\n"
        "__orange_dir_stack_and_run() {\n"
        "  __orange_cmd=\"$1\"\n"
        "  shift\n"
        "  __orange_count=$#\n"
        "  __orange_i=0\n"
        "  while [ \"$__orange_i\" -lt \"$__orange_count\" ]; do\n"
        "    __orange_arg=\"$1\"\n"
        "    shift\n"
        "    __orange_append_mapped_arg \"$__orange_arg\"\n"
        "    set -- \"$@\" \"$__orange_mapped_arg\"\n"
        "    __orange_i=$((__orange_i + 1))\n"
        "  done\n"
        "  if command -v builtin >/dev/null 2>&1; then\n"
        "    builtin \"$__orange_cmd\" \"$@\"\n"
        "  else\n"
        "    command \"$__orange_cmd\" \"$@\"\n"
        "  fi\n"
        "  __orange_status=$?\n"
        "  if [ \"$__orange_status\" -eq 0 ]; then\n"
        "    PWD=\"$(command pwd)\"\n"
        "    export PWD\n"
        "  fi\n"
        "  return \"$__orange_status\"\n"
        "}\n"
        "__orange_shell_and_run() {\n"
        "  __orange_cmd=\"$1\"\n"
        "  shift\n"
        "  __orange_count=$#\n"
        "  __orange_i=0\n"
        "  while [ \"$__orange_i\" -lt \"$__orange_count\" ]; do\n"
        "    __orange_arg=\"$1\"\n"
        "    shift\n"
        "    if [ \"$__orange_arg\" = \"-c\" ] && "
        "[ \"$__orange_i\" -lt \"$__orange_count\" ]; then\n"
        "      __orange_script=\"$1\"\n"
        "      shift\n"
        "      set -- \"$@\" \"$__orange_arg\" \". \\\"$__orange_prelude_file\\\"\n"
        "$__orange_script\"\n"
        "      __orange_i=$((__orange_i + 2))\n"
        "      continue\n"
        "    fi\n"
        "    __orange_append_mapped_arg \"$__orange_arg\"\n"
        "    set -- \"$@\" \"$__orange_mapped_arg\"\n"
        "    __orange_i=$((__orange_i + 1))\n"
        "  done\n"
        "  command \"$__orange_cmd\" \"$@\"\n"
        "}\n"
        "cd() { __orange_cd_and_run \"$@\"; }\n"
        "pushd() { __orange_dir_stack_and_run pushd \"$@\"; }\n"
        "popd() { __orange_dir_stack_and_run popd \"$@\"; }\n"
        f"{filesystem_wrappers}\n"
        f"{shell_wrappers}\n"
    )

def _resolve_executable(configured: str | None, candidates: tuple[str, ...]) -> str | None:
    """Resolve a configured executable or auto-discover the first candidate."""

    if configured is not None:
        return configured
    for candidate in candidates:
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


def _is_python_script_command(parts: list[str]) -> bool:
    """Return whether a command matches the legacy Python script execution form."""

    return len(parts) == 2 and parts[0] in {"python", "python3"} and parts[1].endswith(".py")


def _is_deno_script_command(parts: list[str]) -> bool:
    """Return whether a command matches the legacy Deno script execution form."""

    return len(parts) == 3 and parts[0] == "deno" and parts[1] == "run" and parts[2].endswith(".ts")


def _first_outside_workspace_shell_target(command: str, workspace_dir: Path) -> str | None:
    """Return the first explicit shell path target that escapes the workspace."""

    tokens = _shell_tokens(command)
    if not tokens:
        return command
    for target in _all_command_path_targets(tokens):
        if not _is_workspace_path_target(target, workspace_dir):
            return target
    return None


def _escapes_workspace_via_symlink(path: Path, workspace_dir: Path) -> bool:
    """Return whether any symlink in a path resolves outside the workspace."""

    current = workspace_dir
    try:
        relative_parts = path.relative_to(workspace_dir).parts
    except ValueError:
        return False
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            try:
                current.resolve().relative_to(workspace_dir)
            except ValueError:
                return True
    return False


def _workspace_contains_symlink_escape(workspace_dir: Path) -> bool:
    """Return whether an existing workspace symlink resolves outside the workspace.

    This is a security check run before every shell command, so its result is intentionally
    NOT cached: a command could create an escaping symlink that a later command exploits, and a
    stale "clean" verdict would permit the escape. The traversal uses os.scandir so symlink/dir
    classification reuses the scan's cached stat instead of issuing a fresh lstat per entry.
    """

    stack = [workspace_dir]
    while stack:
        current_dir = stack.pop()
        try:
            entries = list(os.scandir(current_dir))
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                try:
                    Path(entry.path).resolve().relative_to(workspace_dir)
                except ValueError:
                    return True
                # Do not descend into symlinked directories.
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(Path(entry.path))
    return False


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    """Terminate a timed-out subprocess group without waiting indefinitely."""

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
    process.communicate()


def _communicate_with_cancel(
    process: subprocess.Popen[str],
    timeout: int,
    run_handle: object | None,
) -> tuple[str, str]:
    """Poll subprocess completion so active run cancellation can kill it promptly."""

    deadline = time.monotonic() + timeout
    while True:
        if _run_is_canceled(run_handle):
            raise AgentRunCanceled
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            return process.communicate(timeout=min(_PROCESS_POLL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                raise


def _run_is_canceled(run_handle: object | None) -> bool:
    """Return whether the current agent run handle has been canceled."""

    checker = getattr(run_handle, "is_canceled", None)
    if checker is None:
        return False
    return bool(checker())


def _combine_output(stdout: str, stderr: str, max_output_bytes: int) -> tuple[str, bool]:
    """Combine stdout and stderr and truncate to the configured byte limit."""

    output_parts: list[str] = []
    if stdout:
        output_parts.append(stdout)
    if stderr:
        output_parts.extend(f"[stderr] {line}" for line in stderr.rstrip().splitlines())
    output = "\n".join(output_parts) if output_parts else "<no output>"

    encoded = output.encode("utf-8")
    if len(encoded) <= max_output_bytes:
        return output, False

    truncated = encoded[:max_output_bytes].decode("utf-8", errors="ignore")
    return f"{truncated}\n\n... Output truncated at {max_output_bytes} bytes.", True


def _error_response(message: str) -> ExecuteResponse:
    """Create a standard failed execute response."""

    return ExecuteResponse(output=message, exit_code=1, truncated=False)
