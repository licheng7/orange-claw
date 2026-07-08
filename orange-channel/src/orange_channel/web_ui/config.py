"""Configuration for the bundled Orange Web UI channel."""

from pathlib import Path
from typing import Any

import yaml
from orange_common import default_or_template_config_path
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, ValidationError, field_validator


class WebUiChannelConfigError(RuntimeError):
    """Raised when Web UI channel configuration is missing or invalid."""


class WebUiChannelConfig(BaseModel):
    """Runtime settings for the bundled browser Web UI channel package."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Whether the bundled Web UI startup command is enabled by default.",
    )
    host: str = Field(
        default="127.0.0.1",
        min_length=1,
        description="Interface that the Python static-file server binds.",
    )
    port: int = Field(
        default=3000,
        ge=1,
        le=65535,
        description="Port that the Python static-file server binds.",
    )
    gateway_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8080",
        description="Base URL used by the browser to derive Gateway /v1/ws and HTTP routes.",
    )
    default_tenant_id: str = Field(
        default="default",
        min_length=1,
        description=(
            "Legacy browser tenant fallback retained for config compatibility; the /v1/ws "
            "flow keys conversations by source, user_id, and session_id."
        ),
    )
    default_user_id: str = Field(
        default="default",
        min_length=1,
        description="Fallback browser user ID when device ID generation is disabled.",
    )
    default_session_id: str = Field(
        default="default",
        min_length=1,
        description="Initial browser session ID before Gateway session synchronization.",
    )
    auto_generate_user_id: bool = Field(
        default=True,
        description=(
            "When true, the browser generates a persistent device-<hex> user ID stored in "
            "localStorage instead of using default_user_id. When false, default_user_id is used."
        ),
    )
    page_title: str = Field(
        default="Orange Claw Web UI",
        min_length=1,
        description="Browser page title for the bundled React Web UI.",
    )

    @field_validator(
        "host",
        "default_tenant_id",
        "default_user_id",
        "default_session_id",
        "page_title",
    )
    @classmethod
    def _trim_required_text(cls, value: str) -> str:
        """Trim required Web UI text fields and reject blank values."""

        cleaned = value.strip()
        if not cleaned:
            raise ValueError("value must not be blank.")
        return cleaned


def default_config_path() -> Path:
    """Return the local Web UI channel config path or the published template."""

    return default_or_template_config_path(
        Path(__file__).resolve().parents[4],
        "orange-channel-web.yaml",
    )


def load_web_ui_channel_config(path: str | Path | None = None) -> WebUiChannelConfig:
    """Load Web UI channel configuration from dedicated YAML.

    The loader accepts a top-level logging section for shared log setup, but
    strips it before model validation so browser channel settings stay isolated.
    """

    config_path = Path(path) if path is not None else default_config_path()
    values: dict[str, Any] = {}
    if config_path.exists():
        try:
            raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise WebUiChannelConfigError(
                f"Web UI channel config file is invalid YAML: {config_path}"
            ) from exc
        if raw_config is None:
            raw_config = {}
        if not isinstance(raw_config, dict):
            raise WebUiChannelConfigError("Web UI channel config must be a YAML mapping.")
        allowed_keys = {
            "logging",
            "enabled",
            "host",
            "port",
            "gateway_url",
            "default_tenant_id",
            "default_user_id",
            "default_session_id",
            "auto_generate_user_id",
            "page_title",
        }
        extra_keys = sorted(key for key in raw_config if key not in allowed_keys)
        if extra_keys:
            raise WebUiChannelConfigError(
                "Web UI channel config contains unsupported top-level keys: "
                + ", ".join(extra_keys)
            )
        values.update({key: value for key, value in raw_config.items() if key != "logging"})
    try:
        return WebUiChannelConfig(**values)
    except ValidationError as exc:
        raise WebUiChannelConfigError(f"Web UI channel config is invalid: {exc}") from exc


ChannelConfigError = WebUiChannelConfigError
load_channel_config = load_web_ui_channel_config
