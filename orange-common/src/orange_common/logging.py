"""Logging setup shared by Orange Claw entry points."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import yaml

MODULE_NAMES = ("orange-agent", "orange-gateway", "orange-tui")

_DEFAULT_CONFIG_PATH = Path("config/orange-claw.yaml")
_DEFAULT_LOG_DIR = "log"
_HANDLER_MARKER = "_orange_common_managed"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def _find_parent_containing(start: Path, marker: Path) -> Path | None:
    for directory in (start, *start.parents):
        if (directory / marker).is_file():
            return directory
    return None


def _default_config_and_root() -> tuple[Path, Path]:
    cwd = Path.cwd()

    project_root = _find_parent_containing(cwd, _DEFAULT_CONFIG_PATH)
    if project_root is not None:
        return project_root / _DEFAULT_CONFIG_PATH, project_root

    project_root = _find_parent_containing(cwd, Path("pyproject.toml"))
    if project_root is not None:
        return project_root / _DEFAULT_CONFIG_PATH, project_root

    return cwd / _DEFAULT_CONFIG_PATH, cwd


def _explicit_config_and_root(config_path: str | Path) -> tuple[Path, Path]:
    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path

    is_default_config_name = path.name == _DEFAULT_CONFIG_PATH.name
    is_default_config_dir = path.parent.name == _DEFAULT_CONFIG_PATH.parent.name
    if is_default_config_name and is_default_config_dir:
        return path, path.parent.parent

    return path, path.parent


def _load_log_dir(config_path: str | Path | None) -> Path:
    path, relative_base = (
        _explicit_config_and_root(config_path)
        if config_path is not None
        else _default_config_and_root()
    )
    log_dir = _DEFAULT_LOG_DIR

    if path.is_file():
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise RuntimeError(f"Failed to parse YAML config file {path}: {exc}") from exc

        if isinstance(config, Mapping):
            logging_config = config.get("logging")
            if isinstance(logging_config, Mapping) and "log_dir" in logging_config:
                log_dir = logging_config["log_dir"]

    if not isinstance(log_dir, str):
        raise ValueError("logging.log_dir must be a string")

    log_dir_path = Path(log_dir)
    if not log_dir.strip() or not log_dir_path.parts:
        raise ValueError("logging.log_dir must not be empty")

    if log_dir_path.is_absolute():
        return log_dir_path
    return relative_base / log_dir_path


def setup_logging(
    module_name: str,
    config_path: str | Path | None = None,
    *,
    console: bool = True,
) -> logging.Logger:
    """Configure file logging and optional console logging for one Orange Claw module."""

    if module_name not in MODULE_NAMES:
        valid_names = ", ".join(MODULE_NAMES)
        raise ValueError(f"module_name must be one of: {valid_names}")

    log_root = _load_log_dir(config_path) / date.today().isoformat()
    for name in MODULE_NAMES:
        (log_root / name).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(module_name.replace("-", "_"))
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(_LOG_FORMAT)
    log_file = log_root / module_name / f"{module_name}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    setattr(file_handler, _HANDLER_MARKER, True)

    logger.addHandler(file_handler)
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        setattr(console_handler, _HANDLER_MARKER, True)
        logger.addHandler(console_handler)

    return logger
