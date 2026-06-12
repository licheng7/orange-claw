import logging
from datetime import date

import pytest
from orange_common.logging import MODULE_NAMES, setup_logging


@pytest.fixture(autouse=True)
def _restore_orange_loggers():
    yield
    for module_name in MODULE_NAMES:
        logger = logging.getLogger(module_name.replace("-", "_"))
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


def test_setup_logging_adds_console_handler_by_default(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-agent")

    assert any(type(handler) is logging.StreamHandler for handler in logger.handlers)


def test_setup_logging_can_disable_console_handler(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    logger = setup_logging("orange-tui", console=False)
    logger.info("file only")
    _flush_handlers(logger)

    assert any(isinstance(handler, logging.FileHandler) for handler in logger.handlers)
    assert not any(type(handler) is logging.StreamHandler for handler in logger.handlers)
    assert "file only" in _log_file(tmp_path / "log", "orange-tui").read_text(
        encoding="utf-8"
    )


def test_setup_logging_uses_relative_configured_log_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-claw.yaml"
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
    (config_dir / "orange-claw.yaml").write_text("logging:\n  log_dir: log\n", encoding="utf-8")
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
    (config_dir / "orange-claw.yaml").write_text("logging:\n  log_dir: log\n", encoding="utf-8")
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
    (config_dir / "orange-claw.yaml").write_text(
        "logging:\n  log_dir: custom-log\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path / "config")

    logger = setup_logging("orange-agent")
    logger.info("project root relative log dir")
    _flush_handlers(logger)

    assert "project root relative log dir" in _log_file(
        tmp_path / "custom-log", "orange-agent"
    ).read_text(encoding="utf-8")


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


def test_setup_logging_uses_project_root_for_explicit_default_config_path(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "orange-claw.yaml"
    config_path.write_text("logging:\n  log_dir: custom-log\n", encoding="utf-8")
    work_dir = tmp_path / "orange-tui"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    logger = setup_logging("orange-tui", config_path=config_path)
    logger.info("explicit default config path")
    _flush_handlers(logger)

    assert "explicit default config path" in _log_file(
        tmp_path / "custom-log", "orange-tui"
    ).read_text(encoding="utf-8")


def test_setup_logging_uses_absolute_configured_log_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    absolute_log_dir = tmp_path / "absolute-log"
    config_path = tmp_path / "orange-claw.yaml"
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
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(config_text, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        setup_logging("orange-tui", config_path=config_path)


def test_setup_logging_wraps_yaml_parse_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text("logging: [\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match=f"Failed to parse YAML config file {config_path}"):
        setup_logging("orange-agent", config_path=config_path)


def test_setup_logging_rejects_unknown_module_name(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="module_name must be one of"):
        setup_logging("orange-unknown")
