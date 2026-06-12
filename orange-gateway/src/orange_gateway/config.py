"""Configuration models and loaders for the Orange Gateway."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr, ValidationError, field_validator


class GatewayConfigError(RuntimeError):
    """Raised when gateway configuration is missing or invalid."""


def _strip_required(value: str) -> str:
    """Return a stripped non-empty string or raise a validation error."""

    value = value.strip()
    if not value:
        raise ValueError("Value must not be empty.")
    return value


class MongoSessionConfig(BaseModel):
    """MongoDB connection details for gateway users, sessions, and input audit records."""

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=27017, ge=1, le=65535)
    username: str | None = Field(default="orange")
    password: SecretStr | None = Field(default=SecretStr("orange123"))
    auth_source: str = Field(default="admin", min_length=1)
    database: str = Field(default="orange_claw", min_length=1)
    users_collection: str = Field(default="gateway_users", min_length=1)
    sessions_collection: str = Field(default="gateway_sessions", min_length=1)
    inputs_collection: str = Field(default="gateway_inputs", min_length=1)
    scheduled_tasks_collection: str = Field(default="scheduled_tasks", min_length=1)
    scheduled_task_runs_collection: str = Field(default="scheduled_task_runs", min_length=1)

    @field_validator(
        "host",
        "auth_source",
        "database",
        "users_collection",
        "sessions_collection",
        "inputs_collection",
        "scheduled_tasks_collection",
        "scheduled_task_runs_collection",
    )
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)

    @field_validator("username", mode="before")
    @classmethod
    def _empty_username_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("password", mode="before")
    @classmethod
    def _empty_password_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class SchedulerZooKeeperConfig(BaseModel):
    """ZooKeeper settings for distributed scheduler worker coordination."""

    hosts: str = Field(default="127.0.0.1:2181", min_length=1)
    namespace: str = Field(default="/orange-claw/gateway-scheduler", min_length=1)

    @field_validator("hosts", "namespace")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)


class SchedulerConfig(BaseModel):
    """Runtime configuration for gateway scheduler workers."""

    shard_count: int = Field(default=1024, ge=1)
    poll_interval_seconds: float = Field(default=1.0, gt=0)
    lease_seconds: int = Field(default=30, ge=1)
    batch_size: int = Field(default=10, ge=1)
    default_max_lifetime_days: int = Field(default=90, ge=1)
    zookeeper: SchedulerZooKeeperConfig = Field(default_factory=SchedulerZooKeeperConfig)


class GatewayConfig(BaseModel):
    """Runtime configuration for the gateway service."""

    agent_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8081",
        description="Base URL for the Orange Agent service.",
    )
    agent_wait_heartbeat_seconds: float = Field(
        default=15.0,
        gt=0,
        description="Seconds between chat.trace heartbeats while waiting for the agent stream.",
    )
    mongodb: MongoSessionConfig = Field(default_factory=MongoSessionConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)


def default_config_path() -> Path:
    """Return the repository default config path."""

    return Path(__file__).resolve().parents[3] / "config" / "orange-claw.yaml"


def load_gateway_config(
    path: str | Path | None = None,
    *,
    agent_url: str | None = None,
) -> GatewayConfig:
    """Load gateway configuration from orange-claw YAML, applying CLI overrides."""

    config_path = Path(path) if path is not None else default_config_path()
    values: dict[str, Any] = {}

    if config_path.exists():
        try:
            raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise GatewayConfigError(f"Gateway config file is invalid YAML: {config_path}") from exc

        if not isinstance(raw_config, dict):
            raise GatewayConfigError("Gateway config must be a YAML mapping.")

        gateway_config = raw_config.get("gateway", {})
        if gateway_config is None:
            gateway_config = {}
        if not isinstance(gateway_config, dict):
            raise GatewayConfigError("Gateway config field 'gateway' must be a mapping.")
        values.update(gateway_config)

    if agent_url is not None:
        if not agent_url.strip():
            raise GatewayConfigError("Gateway agent_url override cannot be empty.")
        values["agent_url"] = agent_url.strip()
    else:
        environment_agent_url = os.environ.get("ORANGE_AGENT_URL")
        if environment_agent_url is not None:
            if not environment_agent_url.strip():
                raise GatewayConfigError("ORANGE_AGENT_URL cannot be empty.")
            values["agent_url"] = environment_agent_url.strip()

    try:
        return GatewayConfig(**values)
    except ValidationError as exc:
        raise GatewayConfigError(f"Gateway config validation failed: {exc}") from exc
