import os
import platform
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest
from deepagents.backends.sandbox import SandboxBackendProtocol
from orange_agent.agent import _user_sandbox_backend_factory
from orange_agent.cancellation import (
    AgentRunCanceled,
    reset_current_run_handle,
    set_current_run_handle,
)
from orange_agent.config import AgentConfig, AgentSandboxConfig
from orange_agent.sandbox import _SHELL_ISOLATION_ERROR, OrangeSandboxBackend
from orange_agent.workspace import UserWorkspaceManager


class FakeRuntime:
    """Minimal runtime object that exposes DeepAgents-style request context."""

    def __init__(self, user_id: str | None) -> None:
        """Store the runtime context used by the sandbox backend factory."""

        self.context = {"user_id": user_id} if user_id is not None else {}


def _backend(workspace: Path, **overrides) -> OrangeSandboxBackend:  # noqa: ANN003
    values = {
        "enabled": True,
        "workspace_dir": workspace,
        "python_executable": sys.executable,
        "default_timeout_seconds": 2,
        "max_timeout_seconds": 5,
        "max_output_bytes": 10_000,
    }
    values.update(overrides)
    config = AgentSandboxConfig(**values)
    return OrangeSandboxBackend.from_config(config)


@pytest.mark.parametrize(
    "command",
    [
        "python script.py extra.py",
        "deno main.ts",
    ],
)
def test_execute_rejects_non_script_commands_when_shell_disabled(
    tmp_path: Path,
    command: str,
) -> None:
    backend = _backend(tmp_path, shell_enabled=False)

    response = backend.execute(command)

    assert response.exit_code == 1
    assert "Error:" in response.output


def test_backend_implements_deepagents_sandbox_protocol(tmp_path: Path) -> None:
    backend = _backend(tmp_path)

    assert isinstance(backend, SandboxBackendProtocol)


def test_user_sandbox_backend_factory_isolates_default_files(tmp_path: Path) -> None:
    """Route default DeepAgents files to the current user's workspace directory."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        sandbox={"enabled": True, "workspace_dir": tmp_path},
    )
    backend_for_runtime = _user_sandbox_backend_factory(config, UserWorkspaceManager(tmp_path))

    user_1_backend = backend_for_runtime(FakeRuntime("user-1"))
    user_2_backend = backend_for_runtime(FakeRuntime("user-2"))

    user_1_backend.write("/notes.txt", "alpha")

    assert (tmp_path / "user-1" / "notes.txt").read_text(encoding="utf-8") == "alpha"
    assert not (tmp_path / "user-2" / "notes.txt").exists()
    assert user_2_backend.workspace_dir == tmp_path.resolve() / "user-2"


def test_user_sandbox_backend_factory_rejects_missing_user_id(tmp_path: Path) -> None:
    """Fail sandbox resolution instead of falling back to a shared default user."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        sandbox={"enabled": True, "workspace_dir": tmp_path},
    )
    backend_for_runtime = _user_sandbox_backend_factory(config, UserWorkspaceManager(tmp_path))

    with pytest.raises(RuntimeError, match="Invalid user_id"):
        backend_for_runtime(FakeRuntime(None))


def test_execute_rejects_scripts_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n", encoding="utf-8")
    backend = _backend(workspace)

    relative_response = backend.execute("python ../outside.py")
    absolute_response = backend.execute(f"python {outside}")

    assert relative_response.exit_code == 1
    assert "inside the sandbox workspace" in relative_response.output
    assert absolute_response.exit_code == 1
    assert "inside the sandbox workspace" in absolute_response.output


def test_execute_maps_virtual_absolute_python_script_to_workspace(tmp_path: Path) -> None:
    pytest.importorskip("RestrictedPython")
    script_dir = tmp_path / "log"
    script_dir.mkdir()
    script = script_dir / "bubble_sort.py"
    script.write_text("print('sorted from workspace')\n", encoding="utf-8")
    backend = _backend(tmp_path)

    response = backend.execute("python /log/bubble_sort.py")

    assert response.exit_code == 0
    assert response.output == "sorted from workspace\n"


def test_python_script_runs_in_separate_restricted_process(tmp_path: Path) -> None:
    pytest.importorskip("RestrictedPython")
    script = tmp_path / "script.py"
    script.write_text("print('hello from sandbox')\n", encoding="utf-8")
    backend = _backend(tmp_path)

    response = backend.execute("python script.py")

    assert response.exit_code == 0
    assert response.output == "hello from sandbox\n"
    assert not response.truncated


def test_python_open_can_write_inside_workspace(tmp_path: Path) -> None:
    pytest.importorskip("RestrictedPython")
    script = tmp_path / "write_file.py"
    script.write_text(
        "f = open('created.txt', 'w')\n"
        "f.write('created in workspace')\n"
        "f.close()\n",
        encoding="utf-8",
    )
    backend = _backend(tmp_path)

    response = backend.execute("python write_file.py")

    assert response.exit_code == 0
    assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "created in workspace"


@pytest.mark.parametrize(
    "source",
    [
        "print(open('../outside.txt').read())\n",
        "print(open('/etc/passwd').read())\n",
    ],
)
def test_python_open_rejects_paths_outside_workspace(tmp_path: Path, source: str) -> None:
    pytest.importorskip("RestrictedPython")
    (tmp_path / "outside.txt").write_text("outside", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    script = workspace / "read_outside.py"
    script.write_text(source, encoding="utf-8")
    backend = _backend(workspace)

    response = backend.execute("python read_outside.py")

    assert response.exit_code == 1
    assert "Sandbox error" in response.output


def test_python_open_rejects_symlink_escape(tmp_path: Path) -> None:
    pytest.importorskip("RestrictedPython")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        os.symlink(outside, workspace / "link.txt")
    except (AttributeError, NotImplementedError, OSError):
        pytest.skip("symlink creation is unavailable")
    script = workspace / "read_link.py"
    script.write_text("print(open('link.txt').read())\n", encoding="utf-8")
    backend = _backend(workspace)

    response = backend.execute("python read_link.py")

    assert response.exit_code == 1
    assert "Sandbox error" in response.output


def test_execute_times_out_and_truncates_output(tmp_path: Path) -> None:
    pytest.importorskip("RestrictedPython")
    timeout_script = tmp_path / "timeout.py"
    timeout_script.write_text("while True:\n    pass\n", encoding="utf-8")
    output_script = tmp_path / "output.py"
    output_script.write_text("print('x' * 200)\n", encoding="utf-8")
    backend = _backend(tmp_path, max_output_bytes=20)

    timeout_response = backend.execute("python timeout.py", timeout=1)
    output_response = backend.execute("python output.py")

    assert timeout_response.exit_code == 124
    assert "timed out" in timeout_response.output
    assert output_response.truncated
    assert "Output truncated" in output_response.output


@pytest.mark.parametrize(
    "command",
    [
        "echo ok",
        "python -c 'print(1)'",
        "printf 'a\\nb\\n' | tail -n 1",
        "echo created > created.txt && cat created.txt",
    ],
)
def test_shell_commands_run_with_operators_inside_workspace(
    tmp_path: Path,
    command: str,
) -> None:
    backend = _backend(tmp_path)

    response = backend.execute(command)

    _skip_if_nested_macos_sandbox_is_unavailable(response)
    assert response.exit_code == 0
    assert response.output.strip().endswith(("ok", "b", "created"))


def test_shell_commands_can_modify_workspace_files(tmp_path: Path) -> None:
    existing = tmp_path / "existing.txt"
    existing.write_text("old", encoding="utf-8")
    backend = _backend(tmp_path)

    response = backend.execute("mkdir dir && touch dir/created.txt && rm existing.txt")

    _skip_if_nested_macos_sandbox_is_unavailable(response)
    assert response.exit_code == 0
    assert (tmp_path / "dir" / "created.txt").is_file()
    assert not existing.exists()


@pytest.mark.parametrize(
    "command",
    [
        'rm -f "/joke.txt"',
        'unlink "/joke.txt"',
        'bash -c \'rm -f "/joke.txt"\'',
    ],
)
def test_shell_virtual_absolute_path_deletes_workspace_file(
    tmp_path: Path,
    command: str,
) -> None:
    joke = tmp_path / "joke.txt"
    joke.write_text("old", encoding="utf-8")
    backend = _backend(tmp_path)

    response = backend.execute(command)

    _skip_if_nested_macos_sandbox_is_unavailable(response)
    assert response.exit_code == 0
    assert not joke.exists()


def test_shell_ls_virtual_root_lists_workspace(tmp_path: Path) -> None:
    (tmp_path / "joke.txt").write_text("old", encoding="utf-8")
    backend = _backend(tmp_path)

    response = backend.execute('ls "/"')

    _skip_if_nested_macos_sandbox_is_unavailable(response)
    assert response.exit_code == 0
    assert "joke.txt" in response.output
    assert "Applications" not in response.output


@pytest.mark.parametrize(
    "command",
    [
        "cat /etc/passwd",
        "cat ../outside.txt",
        "echo x > ../outside.txt",
        "rm ../outside.txt",
    ],
)
def test_shell_commands_cannot_access_files_outside_workspace(
    tmp_path: Path,
    command: str,
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    backend = _backend(workspace)

    response = backend.execute(command)

    _skip_if_nested_macos_sandbox_is_unavailable(response)
    assert response.exit_code != 0
    assert outside.read_text(encoding="utf-8") == "outside"


def test_shell_command_rejects_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        os.symlink(outside, workspace / "link.txt")
    except (AttributeError, NotImplementedError, OSError):
        pytest.skip("symlink creation is unavailable")
    backend = _backend(workspace)

    response = backend.execute("cat link.txt")

    assert response.exit_code != 0
    assert "workspace symlink targets" in response.output


def test_shell_timeout_and_output_truncation(tmp_path: Path) -> None:
    backend = _backend(tmp_path, max_output_bytes=20)

    timeout_response = backend.execute("while true; do :; done", timeout=1)
    output_response = backend.execute("printf '%s' 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'")

    _skip_if_nested_macos_sandbox_is_unavailable(timeout_response)
    _skip_if_nested_macos_sandbox_is_unavailable(output_response)
    assert timeout_response.exit_code == 124
    assert "timed out" in timeout_response.output
    assert output_response.truncated
    assert "Output truncated" in output_response.output


def test_python_execute_cancellation_terminates_process(tmp_path: Path) -> None:
    class FakeRunHandle:
        def __init__(self) -> None:
            self.canceled = threading.Event()

        def is_canceled(self) -> bool:
            return self.canceled.is_set()

    pid_file = tmp_path / "child.pid"
    backend = _backend(tmp_path)
    handle = FakeRunHandle()
    result: dict[str, object] = {}

    def run_execute() -> None:
        token = set_current_run_handle(handle)
        try:
            backend._run_process(
                [
                    sys.executable,
                    "-c",
                    "import pathlib, sys, time\n"
                    "pathlib.Path(sys.argv[1]).write_text(str(__import__('os').getpid()))\n"
                    "time.sleep(30)\n",
                    str(pid_file),
                ],
                timeout=5,
            )
        except AgentRunCanceled:
            result["canceled"] = True
        finally:
            reset_current_run_handle(token)

    started_at = time.perf_counter()
    thread = threading.Thread(target=run_execute)
    thread.start()
    while not pid_file.exists() and thread.is_alive():
        time.sleep(0.01)
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8"))

    handle.canceled.set()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert result == {"canceled": True}
    assert time.perf_counter() - started_at < 2
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_shell_command_rejected_when_disabled(tmp_path: Path) -> None:
    backend = _backend(tmp_path, shell_enabled=False)

    response = backend.execute("echo ok")

    assert response.exit_code == 1
    assert "shell execution is disabled" in response.output


def test_shell_command_rejected_without_isolation_backend(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr("orange_agent.sandbox.platform.system", lambda: "Linux")
    backend = _backend(tmp_path)

    response = backend.execute("echo ok")

    assert response.exit_code == 1
    assert _SHELL_ISOLATION_ERROR in response.output


def test_shell_args_use_sandbox_exec_profile_with_network_rule(tmp_path: Path) -> None:
    backend = _backend(
        tmp_path,
        shell_executable="/bin/sh",
        network_enabled=True,
    )
    backend._sandbox_exec = "/usr/bin/sandbox-exec"

    args = backend._build_process_args("echo ok && touch created.txt")

    assert args[:3] == ["/usr/bin/sandbox-exec", "-p", args[2]]
    assert args[3:5] == ["/bin/sh", "-lc"]
    assert args[5].endswith("echo ok && touch created.txt")
    assert "__orange_map_path" in args[5]
    assert 'rm() { __orange_map_and_run rm "$@"; }' in args[5]
    assert 'unlink() { __orange_map_and_run unlink "$@"; }' in args[5]
    assert 'rmdir() { __orange_map_and_run rmdir "$@"; }' in args[5]
    assert 'chmod() { __orange_map_and_run chmod "$@"; }' in args[5]
    assert 'tee() { __orange_map_and_run tee "$@"; }' in args[5]
    assert 'truncate() { __orange_map_and_run truncate "$@"; }' in args[5]
    assert 'bash() { __orange_shell_and_run bash "$@"; }' in args[5]
    assert 'sh() { __orange_shell_and_run sh "$@"; }' in args[5]
    assert 'zsh() { __orange_shell_and_run zsh "$@"; }' in args[5]
    assert '. \\"$__orange_prelude_file\\"' in args[5]
    assert 'ls() { __orange_map_and_run ls "$@"; }' in args[5]
    assert f"__orange_workspace={tmp_path.resolve()}" in args[5]
    assert f"__orange_tmp_dir={tmp_path.resolve() / '.orange-tmp'}" in args[5]
    assert "/*) printf '%s/%s\\n' \"$__orange_workspace\" \"${1#/}\" ;;" in args[5]
    assert f'(allow file-read* (subpath "{tmp_path.resolve()}"))' in args[2]
    assert f'(allow file-read-metadata (subpath "{tmp_path.resolve()}"))' in args[2]
    assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' in args[2]
    assert f'(allow file-write-create (subpath "{tmp_path.resolve()}"))' in args[2]
    assert f'(allow file-write-unlink (subpath "{tmp_path.resolve()}"))' in args[2]
    assert f'(literal "{tmp_path.resolve().parent}")' in args[2]
    assert '(allow file-write* (subpath "/usr/bin"))' not in args[2]
    assert '(literal "/etc/passwd")' not in args[2]
    assert "(allow network*)" in args[2]


def test_shell_args_omit_network_when_disabled(tmp_path: Path) -> None:
    backend = _backend(
        tmp_path,
        shell_executable="/bin/sh",
        network_enabled=False,
    )
    backend._sandbox_exec = "/usr/bin/sandbox-exec"

    args = backend._build_process_args("echo ok")

    assert "(allow network*)" not in args[2]


def test_deno_args_map_virtual_absolute_path_to_workspace(tmp_path: Path) -> None:
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    script = script_dir / "main.ts"
    script.write_text("console.log('ok')\n", encoding="utf-8")
    backend = _backend(
        tmp_path,
        deno_executable="/usr/bin/deno",
        network_enabled=False,
    )

    args = backend._build_process_args("deno run /scripts/main.ts")

    assert args == [
        "/usr/bin/deno",
        "run",
        f"--allow-read={tmp_path.resolve()}",
        f"--allow-write={tmp_path.resolve()}",
        str(script.resolve()),
    ]


def test_deno_args_allow_network_by_default(tmp_path: Path) -> None:
    script = tmp_path / "main.ts"
    script.write_text("console.log('ok')\n", encoding="utf-8")
    backend = _backend(tmp_path, deno_executable="/usr/bin/deno")

    args = backend._build_process_args("deno run main.ts")

    assert "--allow-net" in args


def _skip_if_nested_macos_sandbox_is_unavailable(response) -> None:  # noqa: ANN001
    """Skip real shell isolation assertions when this process cannot apply sandbox-exec."""

    if (
        platform.system() == "Darwin"
        and shutil.which("sandbox-exec") is not None
        and (
            "sandbox_apply: Operation not permitted" in response.output
            or (response.exit_code == 71 and "sandbox-exe" in response.output)
        )
    ):
        pytest.skip("sandbox-exec cannot be nested in this test environment")
