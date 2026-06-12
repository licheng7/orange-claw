"""Configuration for the Orange TUI."""

import re

from pydantic import AnyHttpUrl, BaseModel, Field, field_validator

from orange_tui import user_identity

SECRET_PATTERN = re.compile(r"\b(?:sk|tvly)-(?:[A-Za-z0-9_-]+)")


def _default_user_id() -> str:
    """Return the persisted local TUI user ID used when no explicit override exists."""

    return user_identity.load_or_create_device_user_id()


class TuiConfig(BaseModel):
    gateway_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8080",
        description="Base URL for the Orange Gateway.",
    )
    default_user_id: str = Field(
        default_factory=_default_user_id,
        min_length=1,
        description="Default local user identifier sent with chat messages.",
    )

    @field_validator("default_user_id")
    @classmethod
    def _redact_secret_user_id(cls, value: str) -> str:
        """Prevent key-shaped values from being displayed or sent as user IDs."""

        redacted = SECRET_PATTERN.sub("[redacted]", value.strip())
        return redacted or "default"
