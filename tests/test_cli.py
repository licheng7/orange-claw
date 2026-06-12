import json
import logging
from pathlib import Path

import pytest
from orange_common.logging import MODULE_NAMES


@pytest.fixture(autouse=True)
def _restore_orange_loggers():
    """Remove CLI-configured logging handlers so tests do not leak closed streams."""

    yield
    for module_name in MODULE_NAMES:
        logger = logging.getLogger(module_name.replace("-", "_"))
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        logger.propagate = True
        logger.setLevel(logging.NOTSET)


def _write_agent_config(path: Path) -> None:
    path.write_text(
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
""",
        encoding="utf-8",
    )


def test_cli_entrypoints_are_loadable() -> None:
    from orange_agent.cli import main as agent_main
    from orange_gateway.cli import main as gateway_main
    from orange_tui.cli import main as tui_main

    assert callable(agent_main)
    assert callable(gateway_main)
    assert callable(tui_main)


def test_cli_help_is_loadable(capsys) -> None:
    from orange_agent.cli import main as agent_main
    from orange_gateway.cli import main as gateway_main
    from orange_tui.cli import main as tui_main

    for entrypoint in (agent_main, gateway_main, tui_main):
        try:
            entrypoint(["--help"])
        except SystemExit as exc:
            assert exc.code == 0

    output = capsys.readouterr().out
    assert "Orange Agent skeleton CLI" in output
    assert "Orange Gateway skeleton CLI" in output
    assert "Orange TUI skeleton CLI" in output
    assert "[ORANGE-TUI]" not in output
    assert "--migrate-memory-collections" not in output
    assert "--dry-run" not in output
    assert "--delete-source" not in output


def test_agent_cli_defaults_to_service_mode(monkeypatch, tmp_path: Path) -> None:
    from orange_agent.cli import main as agent_main

    config_path = tmp_path / "orange-claw.yaml"
    _write_agent_config(config_path)
    calls = []

    def fake_uvicorn_run(app, host: str, port: int) -> None:  # noqa: ANN001
        calls.append((app, host, port))

    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)

    agent_main(["--config", str(config_path)])

    assert len(calls) == 1
    _, host, port = calls[0]
    assert host == "127.0.0.1"
    assert port == 8081


def test_agent_cli_check_mode_does_not_start_service(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    from orange_agent.cli import main as agent_main

    config_path = tmp_path / "orange-claw.yaml"
    _write_agent_config(config_path)

    def fail_uvicorn_run(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
        raise AssertionError("uvicorn.run should not be called in --check mode")

    monkeypatch.setattr("uvicorn.run", fail_uvicorn_run)

    agent_main(["--config", str(config_path), "--check"])

    assert "Orange agent configuration ready" in capsys.readouterr().out


def test_tui_cli_uses_file_only_logging(monkeypatch, capsys) -> None:
    """Verify explicit CLI user IDs override the device identity for one run."""

    from orange_tui import cli

    setup_calls = []
    app_configs = []

    class FakeLogger:
        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

    class FakeApp:
        def __init__(self, config) -> None:  # noqa: ANN001
            app_configs.append(config)

        def run(self) -> None:
            return None

    def fake_setup_logging(*args, **kwargs):  # noqa: ANN002, ANN003
        setup_calls.append((args, kwargs))
        return FakeLogger()

    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)

    cli.run(gateway_url="http://gateway.test", user_id="user-1")

    assert "[ORANGE-TUI]" not in capsys.readouterr().out
    assert setup_calls == [(("orange-tui",), {"console": False})]
    assert len(app_configs) == 1
    assert str(app_configs[0].gateway_url) == "http://gateway.test/"
    assert app_configs[0].default_user_id == "user-1"


def test_tui_cli_uses_persistent_device_user_id_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify omitted --user-id uses the persisted local identity."""

    from orange_tui import cli, user_identity

    path = tmp_path / "tui-user.json"
    app_configs = []

    class FakeLogger:
        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Ignore log lines during CLI construction."""

            return None

    class FakeApp:
        def __init__(self, config) -> None:  # noqa: ANN001
            """Capture the config passed to the Textual app."""

            app_configs.append(config)

        def run(self) -> None:
            """Skip launching the actual Textual app."""

            return None

    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: FakeLogger())
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)
    monkeypatch.setattr(user_identity, "device_user_id_path", lambda: path)

    cli.run(gateway_url="http://gateway.test")

    assert len(app_configs) == 1
    assert app_configs[0].default_user_id.startswith("device-")
    assert (
        json.loads(path.read_text(encoding="utf-8"))["user_id"]
        == app_configs[0].default_user_id
    )


def test_tui_cli_explicit_user_id_does_not_overwrite_device_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify explicit --user-id does not change the persisted device identity file."""

    from orange_tui import cli, user_identity

    path = tmp_path / "tui-user.json"
    path.write_text(
        json.dumps({"version": 1, "user_id": "device-22222222222222222222222222222222"}),
        encoding="utf-8",
    )
    app_configs = []

    class FakeLogger:
        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Ignore log lines during CLI construction."""

            return None

    class FakeApp:
        def __init__(self, config) -> None:  # noqa: ANN001
            """Capture the config passed to the Textual app."""

            app_configs.append(config)

        def run(self) -> None:
            """Skip launching the actual Textual app."""

            return None

    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: FakeLogger())
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)
    monkeypatch.setattr(user_identity, "device_user_id_path", lambda: path)

    cli.run(gateway_url="http://gateway.test", user_id="user-1")

    assert app_configs[0].default_user_id == "user-1"
    assert json.loads(path.read_text(encoding="utf-8"))["user_id"] == (
        "device-22222222222222222222222222222222"
    )
