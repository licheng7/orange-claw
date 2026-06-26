"""Logging setup shared by Orange Claw entry points."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from orange_common.runtime import default_or_template_config_path

MODULE_NAMES = (
    "orange-agent",
    "orange-gateway",
    "orange-gateway-sw",
    "orange-channel-tui",
    "orange-channel-web-ui",
)

_DEFAULT_CONFIG_FILENAMES = {
    "orange-agent": "orange-agent.yaml",
    "orange-gateway": "orange-gateway.yaml",
    "orange-gateway-sw": "orange-gateway-sw.yaml",
    "orange-channel-tui": "orange-channel-tui.yaml",
    "orange-channel-web-ui": "orange-channel-web.yaml",
}
_DEFAULT_CONFIG_DIR = Path("config")
_DEFAULT_TEMPLATE_CONFIG_DIR = Path("config/templates")
_DEFAULT_LOG_DIR = "log"
_DEFAULT_LOG_LEVEL = "INFO"
_HANDLER_MARKER = "_orange_common_managed"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


@dataclass(frozen=True)
class _LoggingConfig:
    """Store resolved logging output path and logger or handler thresholds."""

    log_dir: Path
    level: int
    file_level: int
    console_level: int


def _find_parent_containing(start: Path, marker: Path) -> Path | None:
    """Return the nearest parent whose marker file exists."""

    for directory in (start, *start.parents):
        if (directory / marker).is_file():
            return directory
    return None


def _default_config_and_root(module_name: str) -> tuple[Path, Path]:
    """Resolve a service-specific logging config path and project-relative root."""

    cwd = Path.cwd()
    config_filename = _DEFAULT_CONFIG_FILENAMES[module_name]
    config_marker = _DEFAULT_CONFIG_DIR / config_filename
    template_marker = _DEFAULT_TEMPLATE_CONFIG_DIR / config_filename

    project_root = _find_parent_containing(cwd, config_marker)
    if project_root is not None:
        return (
            default_or_template_config_path(project_root, config_filename),
            project_root,
        )

    project_root = _find_parent_containing(cwd, template_marker)
    if project_root is not None:
        return (
            default_or_template_config_path(project_root, config_filename),
            project_root,
        )

    project_root = _find_parent_containing(cwd, Path("pyproject.toml"))
    if project_root is not None:
        return (
            default_or_template_config_path(project_root, config_filename),
            project_root,
        )

    return default_or_template_config_path(cwd, config_filename), cwd


def _explicit_config_and_root(
    config_path: str | Path,
    module_name: str,
) -> tuple[Path, Path]:
    """Resolve an explicit config path while honoring the service template fallback."""

    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path

    config_filename = _DEFAULT_CONFIG_FILENAMES[module_name]
    is_default_config_name = path.name == config_filename
    is_default_config_dir = path.parent.name == _DEFAULT_CONFIG_DIR.name
    if is_default_config_name and is_default_config_dir:
        root = path.parent.parent
        return default_or_template_config_path(root, path.name), root

    is_default_template_name = path.name == config_filename
    is_default_template_dir = path.parent.name == "templates"
    is_default_template_parent = path.parent.parent.name == _DEFAULT_CONFIG_DIR.name
    if is_default_template_name and is_default_template_dir and is_default_template_parent:
        return path, path.parent.parent.parent

    if path.parent.name == _DEFAULT_CONFIG_DIR.name:
        return path, path.parent.parent
    if path.parent.name == "templates" and path.parent.parent.name == _DEFAULT_CONFIG_DIR.name:
        return path, path.parent.parent.parent

    return path, path.parent


def _parse_log_level(value: object, field_name: str) -> int:
    """Return a standard logging level or reject an invalid YAML value."""

    if not isinstance(value, str):
        raise ValueError(f"logging.{field_name} must be a string")

    level_name = value.strip().upper()
    if level_name not in _LOG_LEVELS:
        valid_names = ", ".join(_LOG_LEVELS)
        raise ValueError(f"logging.{field_name} must be one of: {valid_names}")
    return _LOG_LEVELS[level_name]


def _load_logging_config(
    config_path: str | Path | None,
    module_name: str,
) -> _LoggingConfig:
    """Load log directory and level thresholds with service-specific fallbacks."""

    path, relative_base = (
        _explicit_config_and_root(config_path, module_name)
        if config_path is not None
        else _default_config_and_root(module_name)
    )
    log_dir = _DEFAULT_LOG_DIR
    level = _DEFAULT_LOG_LEVEL
    file_level: object | None = None
    console_level: object | None = None

    if path.is_file():
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise RuntimeError(f"Failed to parse YAML config file {path}: {exc}") from exc

        if isinstance(config, Mapping):
            logging_config = config.get("logging")
            if isinstance(logging_config, Mapping):
                if "log_dir" in logging_config:
                    log_dir = logging_config["log_dir"]
                if "level" in logging_config:
                    level = logging_config["level"]
                if "file_level" in logging_config:
                    file_level = logging_config["file_level"]
                if "console_level" in logging_config:
                    console_level = logging_config["console_level"]

    if not isinstance(log_dir, str):
        raise ValueError("logging.log_dir must be a string")

    log_dir_path = Path(log_dir)
    if not log_dir.strip() or not log_dir_path.parts:
        raise ValueError("logging.log_dir must not be empty")

    if log_dir_path.is_absolute():
        resolved_log_dir = log_dir_path
    else:
        resolved_log_dir = relative_base / log_dir_path

    parsed_level = _parse_log_level(level, "level")
    return _LoggingConfig(
        log_dir=resolved_log_dir,
        level=parsed_level,
        file_level=(
            parsed_level
            if file_level is None
            else _parse_log_level(file_level, "file_level")
        ),
        console_level=(
            parsed_level
            if console_level is None
            else _parse_log_level(console_level, "console_level")
        ),
    )


def _validate_log_name(log_name: str | None) -> str | None:
    """Validate an optional log file name stem and return it unchanged."""

    if log_name is None:
        return None
    if not isinstance(log_name, str):
        raise ValueError("log_name must be a string when provided")
    if not log_name.strip():
        raise ValueError("log_name must not be empty")
    if log_name in {".", ".."} or "/" in log_name or "\\" in log_name:
        raise ValueError("log_name must be a single file name fragment")
    return log_name


def _logger_name(module_name: str, log_name: str | None) -> str:
    """Build a stable logger name without sharing handlers across log files."""

    base_name = module_name.replace("-", "_")
    if log_name is None:
        return base_name
    return f"{base_name}.{log_name.replace('-', '_')}"


def setup_logging(
    module_name: str,
    config_path: str | Path | None = None,
    *,
    console: bool = True,
    log_name: str | None = None,
) -> logging.Logger:
    """Configure service file logging from that service's YAML logging section."""

    if module_name not in MODULE_NAMES:
        valid_names = ", ".join(MODULE_NAMES)
        raise ValueError(f"module_name must be one of: {valid_names}")
    log_name = _validate_log_name(log_name)

    logging_config = _load_logging_config(config_path, module_name)
    log_root = logging_config.log_dir / date.today().isoformat()
    for name in MODULE_NAMES:
        (log_root / name).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(_logger_name(module_name, log_name))
    logger.setLevel(logging_config.level)
    logger.propagate = False

    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(_LOG_FORMAT)
    log_file_name = log_name or module_name
    log_file = log_root / module_name / f"{log_file_name}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging_config.file_level)
    file_handler.setFormatter(formatter)
    setattr(file_handler, _HANDLER_MARKER, True)

    logger.addHandler(file_handler)
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging_config.console_level)
        console_handler.setFormatter(formatter)
        setattr(console_handler, _HANDLER_MARKER, True)
        logger.addHandler(console_handler)

    return logger
