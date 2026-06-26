"""Configuration for the Orange TUI channel client."""

from pathlib import Path
from typing import Any

import yaml
from orange_common import default_or_template_config_path
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, ValidationError, field_validator

from orange_channel.tui import user_identity


class TuiChannelConfigError(RuntimeError):
    """Raised when TUI channel configuration is missing or invalid."""


class TuiChannelConfig(BaseModel):
    """Runtime settings for the terminal UI channel package."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Whether the terminal UI channel startup command is enabled by default.",
    )
    gateway_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8080",
        description="Base URL for the Orange Gateway.",
    )
    gateway_retry_attempts: int = Field(
        default=20,
        ge=1,
        description="Maximum retry attempts after gateway connection failures before exit.",
    )
    gateway_retry_interval_seconds: float = Field(
        default=3.0,
        gt=0,
        description="Seconds to wait between gateway connection retry attempts.",
    )
    default_user_id: str | None = Field(
        default=None,
        validate_default=True,
        description="Optional default user identifier; omitted values use the device ID.",
    )

    @field_validator("default_user_id")
    @classmethod
    def _resolve_default_user_id(cls, value: str | None) -> str:
        """Trim configured TUI user IDs and resolve empty values to the device identity."""

        if value is None:
            return user_identity.load_or_create_device_user_id()
        cleaned = value.strip()
        return cleaned or user_identity.load_or_create_device_user_id()


def default_config_path() -> Path:
    """Return the local TUI channel config path or the published template."""

    return default_or_template_config_path(
        Path(__file__).resolve().parents[4],
        "orange-channel-tui.yaml",
    )


def load_tui_channel_config(path: str | Path | None = None) -> TuiChannelConfig:
    """Load TUI channel configuration from dedicated YAML.

    The loader accepts a top-level logging section for shared log setup, but
    strips it before model validation so channel settings stay isolated.
    """

    config_path = Path(path) if path is not None else default_config_path()
    values: dict[str, Any] = {}
    if config_path.exists():
        try:
            raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise TuiChannelConfigError(
                f"TUI channel config file is invalid YAML: {config_path}"
            ) from exc
        if raw_config is None:
            raw_config = {}
        if not isinstance(raw_config, dict):
            raise TuiChannelConfigError("TUI channel config must be a YAML mapping.")
        allowed_keys = {
            "logging",
            "enabled",
            "gateway_url",
            "gateway_retry_attempts",
            "gateway_retry_interval_seconds",
            "default_user_id",
        }
        extra_keys = sorted(key for key in raw_config if key not in allowed_keys)
        if extra_keys:
            raise TuiChannelConfigError(
                "TUI channel config contains unsupported top-level keys: "
                + ", ".join(extra_keys)
            )
        values.update({key: value for key, value in raw_config.items() if key != "logging"})
    try:
        return TuiChannelConfig(**values)
    except ValidationError as exc:
        raise TuiChannelConfigError(f"TUI channel config is invalid: {exc}") from exc


TuiConfig = TuiChannelConfig
TuiConfigError = TuiChannelConfigError
load_tui_config = load_tui_channel_config
