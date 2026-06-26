import logging
from datetime import date

import pytest
from orange_common.logging import MODULE_NAMES, setup_logging


@pytest.fixture(autouse=True)
def _restore_orange_loggers():
    """Remove Orange logging handlers created during a test case."""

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


def _flush_handlers(logger) -> None:
    for handler in logger.handlers:
        handler.flush()


def _log_file(log_dir, module_name: str):
    return log_dir / date.today().isoformat() / module_name / f"{module_name}.log"


def _named_log_file(log_dir, module_name: str, log_name: str):
    """Return the expected path for a named log file under a module directory."""

    return log_dir / date.today().isoformat() / module_name / f"{log_name}.log"


def test_setup_logging_creates_expected_directories_and_files_without_config(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    today = date.today().isoformat()

    for module_name in MODULE_NAMES:
        logger = setup_logging(module_name)
        logger.info("message from %s", module_name)
        _flush_handlers(logger)

    log_root = tmp_path / "log" / today
    assert log_root.is_dir()

    for module_name in MODULE_NAMES:
        module_dir = log_root / module_name
        log_file = module_dir / f"{module_name}.log"

        assert module_dir.is_dir()
        assert log_file.is_file()
        assert f"message from {module_name}" in log_file.read_text(encoding="utf-8")


def test_setup_logging_defaults_to_info_level(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-agent", console=False)
    logger.debug("hidden debug")
    logger.info("visible info")
    _flush_handlers(logger)

    log_text = _log_file(tmp_path / "log", "orange-agent").read_text(encoding="utf-8")
    assert logger.level == logging.INFO
    assert "visible info" in log_text
    assert "hidden debug" not in log_text


def test_setup_logging_debug_level_writes_debug_to_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text(
        "logging:\n  log_dir: log\n  level: DEBUG\n",
        encoding="utf-8",
    )

    logger = setup_logging("orange-agent", config_path=config_path, console=False)
    logger.debug("debug diagnostics")
    _flush_handlers(logger)

    assert "debug diagnostics" in _log_file(tmp_path / "log", "orange-agent").read_text(
        encoding="utf-8"
    )


def test_setup_logging_file_and_console_levels_are_independent(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text(
        "\n".join(
            [
                "logging:",
                "  log_dir: log",
                "  level: DEBUG",
                "  file_level: DEBUG",
                "  console_level: WARNING",
            ]
        ),
        encoding="utf-8",
    )

    logger = setup_logging("orange-agent", config_path=config_path)
    logger.debug("file debug only")
    logger.info("file info only")
    logger.warning("console warning")
    _flush_handlers(logger)

    log_text = _log_file(tmp_path / "log", "orange-agent").read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "file debug only" in log_text
    assert "file info only" in log_text
    assert "console warning" in log_text
    assert "file debug only" not in captured.err
    assert "file info only" not in captured.err
    assert "console warning" in captured.err


def test_setup_logging_adds_console_handler_by_default(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-agent")

    assert any(type(handler) is logging.StreamHandler for handler in logger.handlers)


def test_setup_logging_can_disable_console_handler(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-channel-tui", console=False)
    logger.info("file only")
    _flush_handlers(logger)

    assert any(isinstance(handler, logging.FileHandler) for handler in logger.handlers)
    assert not any(type(handler) is logging.StreamHandler for handler in logger.handlers)
    assert "file only" in _log_file(tmp_path / "log", "orange-channel-tui").read_text(
        encoding="utf-8"
    )


def test_setup_logging_can_use_distinct_log_name_under_module_dir(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    logger = setup_logging(
        "orange-gateway",
        log_name="gateway-scheduler-worker",
        console=False,
    )
    logger.info("worker message")
    _flush_handlers(logger)

    log_file = _named_log_file(
        tmp_path / "log",
        "orange-gateway",
        "gateway-scheduler-worker",
    )
    assert "worker message" in log_file.read_text(encoding="utf-8")
    assert logger.name == "orange_gateway.gateway_scheduler_worker"


def test_setup_logging_named_log_does_not_replace_module_logger_handlers(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    gateway_logger = setup_logging("orange-gateway", console=False)
    worker_logger = setup_logging(
        "orange-gateway",
        log_name="gateway-scheduler-worker",
        console=False,
    )
    gateway_logger.info("gateway message")
    worker_logger.info("worker message")
    _flush_handlers(gateway_logger)
    _flush_handlers(worker_logger)

    gateway_text = _log_file(tmp_path / "log", "orange-gateway").read_text(
        encoding="utf-8"
    )
    worker_text = _named_log_file(
        tmp_path / "log",
        "orange-gateway",
        "gateway-scheduler-worker",
    ).read_text(encoding="utf-8")
    assert "gateway message" in gateway_text
    assert "worker message" not in gateway_text
    assert "worker message" in worker_text
    assert "gateway message" not in worker_text


def test_setup_logging_uses_relative_configured_log_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text("logging:\n  log_dir: custom-log\n", encoding="utf-8")

    logger = setup_logging("orange-agent", config_path=config_path)
    logger.info("configured relative log dir")
    _flush_handlers(logger)

    log_file = (
        tmp_path
        / "custom-log"
        / date.today().isoformat()
        / "orange-agent"
        / "orange-agent.log"
    )
    assert "configured relative log dir" in log_file.read_text(encoding="utf-8")


def test_setup_logging_uses_project_root_default_config_from_root(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "orange-agent.yaml").write_text("logging:\n  log_dir: log\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-agent")
    logger.info("project root default config")
    _flush_handlers(logger)

    assert "project root default config" in _log_file(
        tmp_path / "log", "orange-agent"
    ).read_text(encoding="utf-8")


def test_setup_logging_uses_project_root_default_config_from_subdirectory(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "orange-agent.yaml").write_text("logging:\n  log_dir: log\n", encoding="utf-8")
    work_dir = tmp_path / "orange-agent" / "src"
    work_dir.mkdir(parents=True)
    monkeypatch.chdir(work_dir)

    logger = setup_logging("orange-agent")
    logger.info("project root from subdirectory")
    _flush_handlers(logger)

    assert "project root from subdirectory" in _log_file(
        tmp_path / "log", "orange-agent"
    ).read_text(encoding="utf-8")
    assert not (work_dir / "log").exists()


def test_setup_logging_uses_project_root_for_default_config_relative_log_dir(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "orange-agent.yaml").write_text(
        "logging:\n  log_dir: custom-log\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path / "config")

    logger = setup_logging("orange-agent")
    logger.info("project root relative log dir")
    _flush_handlers(logger)

    assert "project root relative log dir" in _log_file(
        tmp_path / "custom-log", "orange-agent"
    ).read_text(encoding="utf-8")


def test_setup_logging_uses_project_root_for_explicit_config_relative_log_dir(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "orange-channel-tui.yaml"
    config_path.write_text("logging:\n  log_dir: log\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-agent", config_path=config_path)
    logger.info("explicit legacy config relative log dir")
    _flush_handlers(logger)

    assert "explicit legacy config relative log dir" in _log_file(
        tmp_path / "log", "orange-agent"
    ).read_text(encoding="utf-8")
    assert not (config_dir / "log").exists()


def test_setup_logging_uses_pyproject_root_when_default_config_is_missing(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'example'\n", encoding="utf-8")
    work_dir = tmp_path / "orange-common" / "src"
    work_dir.mkdir(parents=True)
    monkeypatch.chdir(work_dir)

    logger = setup_logging("orange-gateway")
    logger.info("pyproject fallback root")
    _flush_handlers(logger)

    assert "pyproject fallback root" in _log_file(
        tmp_path / "log", "orange-gateway"
    ).read_text(encoding="utf-8")
    assert not (work_dir / "log").exists()


def test_setup_logging_uses_template_config_when_local_default_is_missing(
    tmp_path, monkeypatch
) -> None:
    """Verify gateway default logging discovery falls back to its service template."""

    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'example'\n", encoding="utf-8")
    template_dir = tmp_path / "config" / "templates"
    template_dir.mkdir(parents=True)
    (template_dir / "orange-gateway.yaml").write_text(
        "logging:\n  log_dir: template-log\n",
        encoding="utf-8",
    )
    work_dir = tmp_path / "orange-common" / "src"
    work_dir.mkdir(parents=True)
    monkeypatch.chdir(work_dir)

    logger = setup_logging("orange-gateway")
    logger.info("template fallback root")
    _flush_handlers(logger)

    assert "template fallback root" in _log_file(
        tmp_path / "template-log", "orange-gateway"
    ).read_text(encoding="utf-8")
    assert not (work_dir / "template-log").exists()


def test_setup_logging_default_does_not_fall_back_to_legacy_template(
    tmp_path,
    monkeypatch,
) -> None:
    """Verify service logging defaults ignore the legacy monolithic template."""

    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'example'\n", encoding="utf-8")
    template_dir = tmp_path / "config" / "templates"
    template_dir.mkdir(parents=True)
    (template_dir / "orange-claw.yaml").write_text(
        "logging:\n  log_dir: legacy-template-log\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-agent")
    logger.info("legacy template ignored")
    _flush_handlers(logger)

    assert "legacy template ignored" in _log_file(
        tmp_path / "log", "orange-agent"
    ).read_text(encoding="utf-8")
    assert not (tmp_path / "legacy-template-log").exists()


def test_setup_logging_explicit_default_config_path_falls_back_to_template(
    tmp_path, monkeypatch
) -> None:
    """Verify explicit TUI default config path uses the matching template fallback."""

    config_dir = tmp_path / "config"
    template_dir = config_dir / "templates"
    template_dir.mkdir(parents=True)
    (template_dir / "orange-channel-tui.yaml").write_text(
        "logging:\n  log_dir: template-log\n",
        encoding="utf-8",
    )
    work_dir = tmp_path / "orange-channel-tui"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    logger = setup_logging("orange-channel-tui", config_path=config_dir / "orange-channel-tui.yaml")
    logger.info("explicit template fallback")
    _flush_handlers(logger)

    assert "explicit template fallback" in _log_file(
        tmp_path / "template-log", "orange-channel-tui"
    ).read_text(encoding="utf-8")


def test_setup_logging_uses_project_root_for_explicit_default_config_path(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "orange-channel-tui.yaml"
    config_path.write_text("logging:\n  log_dir: custom-log\n", encoding="utf-8")
    work_dir = tmp_path / "orange-channel-tui"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    logger = setup_logging("orange-channel-tui", config_path=config_path)
    logger.info("explicit default config path")
    _flush_handlers(logger)

    assert "explicit default config path" in _log_file(
        tmp_path / "custom-log", "orange-channel-tui"
    ).read_text(encoding="utf-8")


def test_setup_logging_uses_absolute_configured_log_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    absolute_log_dir = tmp_path / "absolute-log"
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text(f"logging:\n  log_dir: {absolute_log_dir}\n", encoding="utf-8")

    logger = setup_logging("orange-gateway", config_path=config_path)
    logger.info("configured absolute log dir")
    _flush_handlers(logger)

    log_file = (
        absolute_log_dir
        / date.today().isoformat()
        / "orange-gateway"
        / "orange-gateway.log"
    )
    assert "configured absolute log dir" in log_file.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("config_text", "match"),
    [
        ("logging:\n  log_dir: 123\n", "logging.log_dir must be a string"),
        ('logging:\n  log_dir: ""\n', "logging.log_dir must not be empty"),
        ('logging:\n  log_dir: "   "\n', "logging.log_dir must not be empty"),
    ],
)
def test_setup_logging_rejects_invalid_configured_log_dir(
    tmp_path, monkeypatch, config_text, match
) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text(config_text, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        setup_logging("orange-channel-tui", config_path=config_path)


@pytest.mark.parametrize(
    ("config_text", "match"),
    [
        ("logging:\n  level: VERBOSE\n", "logging.level must be one of"),
        ("logging:\n  level: 10\n", "logging.level must be a string"),
        ("logging:\n  level: INFO\n  file_level: TRACE\n", "logging.file_level must be one of"),
        (
            "logging:\n  level: INFO\n  console_level: false\n",
            "logging.console_level must be a string",
        ),
    ],
)
def test_setup_logging_rejects_invalid_log_levels(
    tmp_path, monkeypatch, config_text, match
) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text(config_text, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        setup_logging("orange-agent", config_path=config_path)


def test_setup_logging_wraps_yaml_parse_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-agent.yaml"
    config_path.write_text("logging: [\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match=f"Failed to parse YAML config file {config_path}"):
        setup_logging("orange-agent", config_path=config_path)


def test_setup_logging_rejects_unknown_module_name(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="module_name must be one of"):
        setup_logging("orange-unknown")


@pytest.mark.parametrize("log_name", ["", "   ", "bad/name", "bad\\name", ".", ".."])
def test_setup_logging_rejects_invalid_log_name(tmp_path, monkeypatch, log_name) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="log_name"):
        setup_logging("orange-gateway", log_name=log_name)
