import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from orange_common.logging import MODULE_NAMES


@pytest.fixture(autouse=True)
def _restore_orange_loggers():
    """Remove CLI-configured logging handlers so tests do not leak closed streams."""

    yield
    logger_names = [module_name.replace("-", "_") for module_name in MODULE_NAMES]
    logger_names.extend(
        name
        for name in logging.root.manager.loggerDict
        if isinstance(name, str) and name.startswith("orange_")
    )
    for logger_name in set(logger_names):
        logger = logging.getLogger(logger_name)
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
    from orange_channel.tui.cli import main as tui_main
    from orange_gateway.cli import main as gateway_main

    assert callable(agent_main)
    assert callable(gateway_main)
    assert callable(tui_main)


def test_cli_help_is_loadable(capsys) -> None:
    from orange_agent.cli import main as agent_main
    from orange_channel.tui.cli import main as tui_main
    from orange_gateway.cli import main as gateway_main

    for entrypoint in (agent_main, gateway_main, tui_main):
        try:
            entrypoint(["--help"])
        except SystemExit as exc:
            assert exc.code == 0

    output = capsys.readouterr().out
    assert "Orange Agent skeleton CLI" in output
    assert "Orange Gateway skeleton CLI" in output
    assert "Orange channel TUI CLI" in output
    assert "[ORANGE-CHANNEL-TUI]" not in output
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

    from orange_channel.tui import cli
    from orange_channel.tui.config import TuiConfig

    setup_calls = []
    load_calls = []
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

    def fake_load_tui_config(*args, **kwargs):  # noqa: ANN002, ANN003
        """Capture config loading and return a YAML-like config."""

        load_calls.append((args, kwargs))
        return TuiConfig()

    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    monkeypatch.setattr(cli, "load_tui_config", fake_load_tui_config)
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)

    cli.run(gateway_url="http://gateway.test", user_id="user-1")

    assert "[ORANGE-CHANNEL-TUI]" not in capsys.readouterr().out
    assert setup_calls == [(("orange-channel-tui",), {"console": False})]
    assert load_calls == [((), {})]
    assert len(app_configs) == 1
    assert str(app_configs[0].gateway_url) == "http://gateway.test/"
    assert app_configs[0].default_user_id == "user-1"


def test_tui_cli_uses_persistent_device_user_id_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify omitted --user-id uses the persisted local identity."""

    from orange_channel.tui import cli, user_identity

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


def test_tui_cli_omitted_gateway_url_allows_yaml_default(monkeypatch) -> None:
    """Verify omitted --gateway-url does not overwrite the YAML TUI config value."""

    from orange_channel.tui import cli
    from orange_channel.tui.config import TuiConfig

    load_calls = []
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

    def fake_load_tui_config(*args, **kwargs):  # noqa: ANN002, ANN003
        """Capture omitted CLI overrides and return a YAML-like config."""

        load_calls.append((args, kwargs))
        return TuiConfig(gateway_url="http://yaml-gateway.test")

    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: FakeLogger())
    monkeypatch.setattr(cli, "load_tui_config", fake_load_tui_config)
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)

    cli.main([])

    assert load_calls == [((), {})]
    assert str(app_configs[0].gateway_url) == "http://yaml-gateway.test/"


def test_tui_cli_explicit_user_id_does_not_overwrite_device_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify explicit --user-id does not change the persisted device identity file."""

    from orange_channel.tui import cli, user_identity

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


def test_channel_tui_cli_stops_before_app_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify disabled channel config exits before Textual app construction."""

    from orange_channel.tui import cli
    from orange_channel.tui.config import TuiChannelConfig

    setup_calls = []
    app_configs = []

    class FakeLogger:
        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Ignore startup logs when the channel is disabled."""

            return None

    class FakeApp:
        def __init__(self, config) -> None:  # noqa: ANN001
            """Fail the test if the CLI reaches app construction."""

            app_configs.append(config)

        def run(self) -> None:
            raise AssertionError("OrangeTuiApp.run should not be called when disabled")

    def fake_setup_logging(*args, **kwargs):  # noqa: ANN002, ANN003
        setup_calls.append((args, kwargs))
        return FakeLogger()

    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    monkeypatch.setattr(
        cli,
        "load_tui_config",
        lambda *args, **kwargs: TuiChannelConfig(enabled=False),
    )
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)

    with pytest.raises(SystemExit, match="disabled"):
        cli.run(gateway_url="http://gateway.test", user_id="user-1")

    assert setup_calls == []
    assert app_configs == []


def test_channel_tui_cli_uses_supported_logging_module_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the TUI CLI writes into the accepted orange-common module log tree."""

    from orange_channel.tui import cli
    from orange_channel.tui.config import TuiChannelConfig

    setup_calls = []
    app_configs = []

    class FakeLogger:
        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Ignore startup logs during the wiring check."""

            return None

    class FakeApp:
        def __init__(self, config) -> None:  # noqa: ANN001
            """Capture the config passed to the Textual app."""

            app_configs.append(config)

        def run(self) -> None:
            """Skip launching the actual Textual app."""

            return None

    def fake_setup_logging(*args, **kwargs):  # noqa: ANN002, ANN003
        setup_calls.append((args, kwargs))
        return FakeLogger()

    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    monkeypatch.setattr(
        cli,
        "load_tui_config",
        lambda *args, **kwargs: TuiChannelConfig(
            enabled=True,
            gateway_url="http://yaml-gateway.test",
            default_user_id="yaml-user",
        ),
    )
    monkeypatch.setattr(cli, "OrangeTuiApp", FakeApp)

    cli.run(gateway_url="http://gateway.test", user_id="user-1")

    assert setup_calls == [(("orange-channel-tui",), {"console": False})]
    assert len(app_configs) == 1
    assert str(app_configs[0].gateway_url) == "http://gateway.test/"
    assert app_configs[0].default_user_id == "user-1"


def test_channel_web_ui_cli_uses_supported_logging_module_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the Web UI CLI writes into the accepted orange-common module log tree."""

    from orange_channel.web_ui import cli
    from orange_channel.web_ui.config import WebUiChannelConfig

    setup_calls = []
    app_configs = []
    uvicorn_calls = []

    class FakeLogger:
        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Ignore startup logs during the wiring check."""

            return None

    def fake_setup_logging(*args, **kwargs):  # noqa: ANN002, ANN003
        setup_calls.append((args, kwargs))
        return FakeLogger()

    def fake_create_web_ui_app(config) -> object:  # noqa: ANN001
        """Capture the config passed to the Web UI app factory."""

        app_configs.append(config)
        return object()

    def fake_uvicorn_run(app, host: str, port: int) -> None:  # noqa: ANN001
        """Capture the Uvicorn launch parameters without starting a server."""

        uvicorn_calls.append((app, host, port))

    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    monkeypatch.setattr(
        cli,
        "load_web_ui_channel_config",
        lambda *args, **kwargs: WebUiChannelConfig(enabled=True),
    )
    monkeypatch.setattr(cli, "create_web_ui_app", fake_create_web_ui_app)
    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)

    cli.run(host="0.0.0.0", port=3100, gateway_url="http://gateway.test")

    assert setup_calls == [(("orange-channel-web-ui",), {})]
    assert len(app_configs) == 1
    assert app_configs[0].host == "0.0.0.0"
    assert app_configs[0].port == 3100
    assert str(app_configs[0].gateway_url) == "http://gateway.test/"
    assert len(uvicorn_calls) == 1
    assert uvicorn_calls[0][1:] == ("0.0.0.0", 3100)


def _run_scheduler_worker_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    worker_id: str | None = None,
    gateway_url: str | None = None,
) -> tuple[list, list, list, list, list, list, list]:
    """Run scheduler worker CLI wiring with external services replaced by fakes."""

    from orange_gateway import cli

    setup_calls = []
    coordinator_configs = []
    worker_configs = []
    system_task_registrations = []
    system_task_registry_configs = []
    run_coroutines = []
    info_calls = []

    class FakeLogger:
        handlers = []

        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Record info logs while capturing CLI wiring."""

            info_calls.append((args, kwargs))

    class FakeStore:
        @classmethod
        def from_config(cls, mongodb, **kwargs):  # noqa: ANN001, ANN003
            """Return a fake scheduled task store without opening Mongo connections."""

            return cls()

        def register_default_task(self, **kwargs) -> None:  # noqa: ANN003
            """Accept default system task registration arguments."""

            return None

    class FakeSessionStore:
        @classmethod
        def from_config(cls, mongodb):  # noqa: ANN001
            """Return a fake session store without opening Mongo connections."""

            return cls()

    class FakeSystemTaskStore:
        @classmethod
        def from_config(cls, mongodb):  # noqa: ANN001
            """Return a fake system task store without opening Mongo connections."""

            return cls()

        def register_default_task(self, **kwargs) -> None:  # noqa: ANN003
            """Capture default system task registration arguments."""

            system_task_registrations.append(kwargs)

    class FakeCoordinator:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            """Capture ZooKeeper coordinator configuration."""

            coordinator_configs.append(kwargs)

    class FakeWorker:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            """Capture scheduler worker configuration."""

            worker_configs.append(kwargs)

        async def run_forever(self) -> None:
            """Provide a coroutine compatible with asyncio.run."""

            return None

    def fake_setup_logging(*args, **kwargs):  # noqa: ANN002, ANN003
        """Capture setup_logging arguments for the scheduler worker CLI."""

        setup_calls.append((args, kwargs))
        return FakeLogger()

    def fake_asyncio_run(coroutine):  # noqa: ANN001
        """Close the worker coroutine instead of entering the polling loop."""

        run_coroutines.append(coroutine)
        coroutine.close()

    fake_config = SimpleNamespace(
        agent_url="http://agent.test",
        gateway_url="http://gateway.test",
        mongodb=SimpleNamespace(),
        shard_count=64,
        poll_interval_seconds=2,
        max_concurrency=4,
        gateway_request_timeout_seconds=10,
        lease_seconds=15,
        lease_renewal_enabled=True,
        lease_renewal_interval_seconds=4,
        batch_size=5,
        default_max_lifetime_days=30,
        runs_retention_days=30,
        zookeeper=SimpleNamespace(
            hosts="zk.test:2181",
            namespace="/orange/test/scheduler",
        ),
        heartbeat=SimpleNamespace(enabled=True, interval_seconds=900),
        system_tasks=SimpleNamespace(
            enabled=True,
            interval_seconds=120,
            lease_seconds=45,
            batch_size=3,
        ),
        reaper=SimpleNamespace(
            enabled=True,
            interval_seconds=300,
            orphan_after_seconds=900,
        ),
        notification=SimpleNamespace(
            enabled=False,
            redis=SimpleNamespace(
                host="redis.test",
                port=6379,
                db=2,
                channel="events",
            ),
        ),
    )
    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    monkeypatch.setattr(cli, "load_scheduler_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(cli, "MongoScheduledTaskStore", FakeStore)
    monkeypatch.setattr(cli, "MongoSessionStore", FakeSessionStore)
    monkeypatch.setattr(cli, "MongoSystemTaskStore", FakeSystemTaskStore)
    monkeypatch.setattr(
        cli,
        "default_system_task_registry",
        lambda **kwargs: system_task_registry_configs.append(kwargs) or object(),
    )
    monkeypatch.setattr(cli, "ZooKeeperShardCoordinator", FakeCoordinator)
    monkeypatch.setattr(cli, "GatewaySchedulerWorker", FakeWorker)
    monkeypatch.setattr(cli.asyncio, "run", fake_asyncio_run)

    cli.run_scheduler_worker(worker_id=worker_id, gateway_url=gateway_url)

    return (
        setup_calls,
        coordinator_configs,
        worker_configs,
        run_coroutines,
        info_calls,
        system_task_registrations,
        system_task_registry_configs,
    )


def test_gateway_scheduler_worker_uses_dedicated_log_name_and_worker_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify scheduler logging name stays fixed while worker identity is configurable."""

    (
        setup_calls,
        coordinator_configs,
        worker_configs,
        run_coroutines,
        info_calls,
        system_task_registrations,
        system_task_registry_configs,
    ) = (
        _run_scheduler_worker_with_fakes(monkeypatch, worker_id="worker-1")
    )

    assert setup_calls == [(("orange-gateway-sw",), {})]
    assert coordinator_configs[0]["worker_id"] == "worker-1"
    assert worker_configs[0]["worker_id"] == "worker-1"
    assert worker_configs[0]["poll_interval_seconds"] == 2
    assert worker_configs[0]["lease_renewal_enabled"] is True
    assert worker_configs[0]["lease_renewal_interval_seconds"] == 4
    assert any(
        call[0]
        and call[0][0]
        == (
            "gateway.scheduler_worker.notifications "
            "enabled=%s redis_host=%s redis_port=%s redis_db=%s channel=%s"
        )
        and call[0][1:] == (False, "redis.test", 6379, 2, "events")
        for call in info_calls
    )
    assert isinstance(worker_configs[0]["session_store"], object)
    assert worker_configs[0]["heartbeat_enabled"] is True
    assert worker_configs[0]["heartbeat_interval_seconds"] == 900
    assert worker_configs[0]["system_tasks_enabled"] is True
    assert worker_configs[0]["system_tasks_interval_seconds"] == 120
    assert worker_configs[0]["system_tasks_lease_seconds"] == 45
    assert worker_configs[0]["system_tasks_batch_size"] == 3
    assert system_task_registrations[0]["task_id"] == "onboarding_pending_normalization"
    assert system_task_registry_configs[0]["gateway_url"] == "http://gateway.test"
    assert system_task_registry_configs[0]["batch_size"] == 3
    assert len(run_coroutines) == 1


def test_gateway_scheduler_worker_uses_cli_gateway_url_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the scheduler worker CLI forwards an explicit gateway URL override."""

    (
        _setup_calls,
        _coordinator_configs,
        _worker_configs,
        _run_coroutines,
        _info_calls,
        _system_task_registrations,
        system_task_registry_configs,
    ) = _run_scheduler_worker_with_fakes(
        monkeypatch,
        worker_id="worker-1",
        gateway_url="http://override-gateway.test",
    )

    assert system_task_registry_configs[0]["gateway_url"] == "http://override-gateway.test"


def test_gateway_scheduler_worker_uses_environment_worker_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify omitted CLI worker ID falls back to the scheduler worker environment ID."""

    monkeypatch.setenv("ORANGE_SCHEDULER_WORKER_ID", "env-worker-1")

    _, coordinator_configs, worker_configs, _, _, _, _ = _run_scheduler_worker_with_fakes(
        monkeypatch
    )

    assert coordinator_configs[0]["worker_id"] == "env-worker-1"
    assert worker_configs[0]["worker_id"] == "env-worker-1"


def test_gateway_scheduler_worker_generates_worker_id_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify omitted CLI and environment worker IDs generate a unique worker ID."""

    from orange_gateway import cli

    monkeypatch.delenv("ORANGE_SCHEDULER_WORKER_ID", raising=False)
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "host-a")
    monkeypatch.setattr(cli.os, "getpid", lambda: 4321)
    monkeypatch.setattr(cli.uuid, "uuid4", lambda: SimpleNamespace(hex="abcdef1234567890"))

    _, coordinator_configs, worker_configs, _, _, _, _ = _run_scheduler_worker_with_fakes(
        monkeypatch
    )

    assert coordinator_configs[0]["worker_id"] == "orange-gateway-sw-host-a-4321-abcdef12"
    assert worker_configs[0]["worker_id"] == "orange-gateway-sw-host-a-4321-abcdef12"


def test_gateway_scheduler_worker_logs_unhandled_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify worker startup failures are logged before being re-raised."""

    from orange_gateway import cli

    exception_calls = []

    class FakeLogger:
        handlers = []

        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Ignore normal worker startup logs."""

            return None

        def exception(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Record fatal worker log calls."""

            exception_calls.append((args, kwargs))

    class FakeStore:
        @classmethod
        def from_config(cls, mongodb, **kwargs):  # noqa: ANN001, ANN003
            """Return a fake scheduled task store without opening Mongo connections."""

            return cls()

    class FakeSessionStore:
        @classmethod
        def from_config(cls, mongodb):  # noqa: ANN001
            """Return a fake session store without opening Mongo connections."""

            return cls()

    class FakeSystemTaskStore:
        @classmethod
        def from_config(cls, mongodb):  # noqa: ANN001
            """Return a fake system task store without opening Mongo connections."""

            return cls()

        def register_default_task(self, **kwargs) -> None:  # noqa: ANN003
            """Accept default system task registration arguments."""

            return None

    class FakeCoordinator:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            """Accept ZooKeeper coordinator settings without opening a session."""

    class FakeWorker:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            """Accept scheduler worker dependencies."""

        async def run_forever(self) -> None:
            """Raise a deterministic worker failure."""

            raise RuntimeError("worker failed")

    def fake_asyncio_run(coroutine):  # noqa: ANN001
        """Drive the worker coroutine so the CLI error path is exercised."""

        try:
            coroutine.send(None)
        finally:
            coroutine.close()

    fake_config = SimpleNamespace(
        agent_url="http://agent.test",
        gateway_url="http://gateway.test",
        mongodb=SimpleNamespace(),
        shard_count=64,
        poll_interval_seconds=2,
        max_concurrency=4,
        gateway_request_timeout_seconds=10,
        lease_seconds=15,
        lease_renewal_enabled=True,
        lease_renewal_interval_seconds=4,
        batch_size=5,
        default_max_lifetime_days=30,
        runs_retention_days=30,
        zookeeper=SimpleNamespace(
            hosts="zk.test:2181",
            namespace="/orange/test/scheduler",
        ),
        heartbeat=SimpleNamespace(enabled=True, interval_seconds=900),
        system_tasks=SimpleNamespace(
            enabled=False,
            interval_seconds=120,
            lease_seconds=45,
            batch_size=3,
        ),
        reaper=SimpleNamespace(
            enabled=True,
            interval_seconds=300,
            orphan_after_seconds=900,
        ),
        notification=SimpleNamespace(
            enabled=False,
            redis=SimpleNamespace(
                host="redis.test",
                port=6379,
                db=2,
                channel="events",
            ),
        ),
    )
    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: FakeLogger())
    monkeypatch.setattr(cli, "load_scheduler_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(cli, "MongoScheduledTaskStore", FakeStore)
    monkeypatch.setattr(cli, "MongoSessionStore", FakeSessionStore)
    monkeypatch.setattr(cli, "MongoSystemTaskStore", FakeSystemTaskStore)
    monkeypatch.setattr(cli, "default_system_task_registry", lambda **kwargs: object())
    monkeypatch.setattr(cli, "ZooKeeperShardCoordinator", FakeCoordinator)
    monkeypatch.setattr(cli, "GatewaySchedulerWorker", FakeWorker)
    monkeypatch.setattr(cli.asyncio, "run", fake_asyncio_run)

    with pytest.raises(RuntimeError, match="worker failed"):
        cli.run_scheduler_worker(worker_id="worker-1")

    assert exception_calls == [
        (("Gateway scheduler worker exited with an unhandled error.",), {})
    ]


def test_gateway_scheduler_worker_returns_cleanly_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Ctrl+C-style cancellation exits the scheduler worker without a traceback."""

    from orange_gateway import cli

    info_calls = []
    exception_calls = []

    class FakeLogger:
        handlers = []

        def info(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Record clean shutdown logs."""

            info_calls.append((args, kwargs))

        def exception(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            """Fail the test if Ctrl+C falls into the fatal error path."""

            exception_calls.append((args, kwargs))

    class FakeStore:
        @classmethod
        def from_config(cls, mongodb, **kwargs):  # noqa: ANN001, ANN003
            """Return a fake scheduled task store without opening Mongo connections."""

            return cls()

    class FakeSessionStore:
        @classmethod
        def from_config(cls, mongodb):  # noqa: ANN001
            """Return a fake session store without opening Mongo connections."""

            return cls()

    class FakeCoordinator:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            """Accept ZooKeeper coordinator settings without opening a session."""

        def start(self) -> None:
            """Allow the worker to start before the interrupt is raised."""

            return None

        def stop(self) -> None:
            """Accept shutdown without side effects."""

            return None

    class FakeWorker:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            """Accept scheduler worker dependencies."""

        async def run_forever(self) -> None:
            """Simulate an immediate cancellation during worker execution."""

            raise cli.asyncio.CancelledError

    def fake_asyncio_run(coroutine):  # noqa: ANN001
        """Drive the worker coroutine so the interrupt path is exercised."""

        try:
            coroutine.send(None)
        finally:
            coroutine.close()

    fake_config = SimpleNamespace(
        agent_url="http://agent.test",
        gateway_url="http://gateway.test",
        mongodb=SimpleNamespace(),
        shard_count=64,
        poll_interval_seconds=2,
        max_concurrency=4,
        gateway_request_timeout_seconds=10,
        lease_seconds=15,
        lease_renewal_enabled=True,
        lease_renewal_interval_seconds=4,
        batch_size=5,
        default_max_lifetime_days=30,
        runs_retention_days=30,
        zookeeper=SimpleNamespace(
            hosts="zk.test:2181",
            namespace="/orange/test/scheduler",
        ),
        heartbeat=SimpleNamespace(enabled=True, interval_seconds=900),
        system_tasks=SimpleNamespace(
            enabled=False,
            interval_seconds=120,
            lease_seconds=45,
            batch_size=3,
        ),
        reaper=SimpleNamespace(
            enabled=True,
            interval_seconds=300,
            orphan_after_seconds=900,
        ),
        notification=SimpleNamespace(
            enabled=False,
            redis=SimpleNamespace(
                host="redis.test",
                port=6379,
                db=2,
                channel="events",
            ),
        ),
    )
    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: FakeLogger())
    monkeypatch.setattr(cli, "load_scheduler_config", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(cli, "MongoScheduledTaskStore", FakeStore)
    monkeypatch.setattr(cli, "MongoSessionStore", FakeSessionStore)
    monkeypatch.setattr(cli, "MongoSystemTaskStore", FakeStore)
    monkeypatch.setattr(cli, "default_system_task_registry", lambda **kwargs: object())
    monkeypatch.setattr(cli, "ZooKeeperShardCoordinator", FakeCoordinator)
    monkeypatch.setattr(cli, "GatewaySchedulerWorker", FakeWorker)
    monkeypatch.setattr(cli.asyncio, "run", fake_asyncio_run)

    assert cli.run_scheduler_worker(worker_id="worker-1") is None
    assert any(
        args == ("Gateway scheduler worker interrupted.",)
        for args, _kwargs in info_calls
    )
    assert exception_calls == []


def test_scheduler_worker_attaches_scheduler_runtime_logs() -> None:
    """Verify scheduler runtime messages reuse the worker logging handlers."""

    from orange_gateway import cli

    records = []

    class RecordingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            """Capture emitted records without writing to the filesystem."""

            records.append(record)

    worker_logger = logging.getLogger("orange_gateway.gateway_scheduler_worker")
    worker_logger.setLevel(logging.INFO)
    worker_logger.propagate = False
    handler = RecordingHandler()
    handler.setLevel(logging.INFO)
    handler._orange_common_managed = True
    worker_logger.addHandler(handler)

    cli._attach_scheduler_worker_loggers(worker_logger)

    scheduler_logger = logging.getLogger("orange_gateway.scheduler")
    scheduler_logger.info("scheduler runtime message")

    assert scheduler_logger.level == logging.INFO
    assert scheduler_logger.propagate is False
    assert scheduler_logger.handlers == [handler]
    assert [record.getMessage() for record in records] == ["scheduler runtime message"]


def test_conversation_worker_attaches_gateway_runtime_logs() -> None:
    """Verify conversation runtime messages reuse the worker logging handlers."""

    from orange_gateway import cli

    records = []

    class RecordingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            """Capture emitted records without writing to the filesystem."""

            records.append(record)

    worker_logger = logging.getLogger("orange_gateway.gateway_conversation_worker")
    worker_logger.setLevel(logging.INFO)
    worker_logger.propagate = False
    handler = RecordingHandler()
    handler.setLevel(logging.INFO)
    handler._orange_common_managed = True
    worker_logger.addHandler(handler)

    cli._attach_conversation_worker_loggers(worker_logger)

    gateway_logger = logging.getLogger("orange_gateway")
    gateway_logger.info("conversation runtime message")

    assert gateway_logger.level == logging.INFO
    assert gateway_logger.propagate is False
    assert gateway_logger.handlers == [handler]
    assert [record.getMessage() for record in records] == ["conversation runtime message"]


def test_scheduler_worker_logger_attach_is_idempotent() -> None:
    """Verify repeated scheduler logger attachment does not duplicate handlers."""

    from orange_gateway import cli

    worker_logger = logging.getLogger("orange_gateway.gateway_scheduler_worker")
    worker_logger.setLevel(logging.INFO)
    worker_logger.propagate = False
    handler = logging.NullHandler()
    handler._orange_common_managed = True
    worker_logger.addHandler(handler)

    cli._attach_scheduler_worker_loggers(worker_logger)
    cli._attach_scheduler_worker_loggers(worker_logger)

    scheduler_logger = logging.getLogger("orange_gateway.scheduler")

    assert scheduler_logger.handlers == [handler]
