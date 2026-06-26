"""Dedicated configuration for the gateway scheduler worker."""

from pathlib import Path
from typing import Any

import yaml
from orange_common import default_or_template_config_path
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from orange_gateway.config import (
    MongoSessionConfig,
    SchedulerNotificationConfig,
)


class SchedulerConfigError(RuntimeError):
    """Raised when scheduler worker configuration is missing or invalid."""


def _strip_required(value: str) -> str:
    """Return a stripped non-empty string or raise a validation error."""

    value = value.strip()
    if not value:
        raise ValueError("Value must not be empty.")
    return value


class SchedulerZooKeeperConfig(BaseModel):
    """ZooKeeper settings for distributed scheduler worker coordination."""

    model_config = ConfigDict(extra="forbid")

    hosts: str = Field(default="10.88.7.104:2181", min_length=1)
    namespace: str = Field(default="/orange-claw/gateway-scheduler", min_length=1)

    @field_validator("hosts", "namespace")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim required ZooKeeper text fields and reject blank values."""

        return _strip_required(value)


class SchedulerHeartbeatConfig(BaseModel):
    """Active session heartbeat scan settings for scheduler workers."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    interval_seconds: float = Field(default=900.0, gt=0)


class SchedulerSystemTasksConfig(BaseModel):
    """System maintenance task scan settings for scheduler workers."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    interval_seconds: float = Field(default=900.0, gt=0)
    lease_seconds: int = Field(default=300, ge=1)
    batch_size: int = Field(default=10, ge=1)


class SchedulerReaperConfig(BaseModel):
    """Settings for the periodic sweep that fails runs abandoned by crashed workers."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    interval_seconds: float = Field(default=300.0, gt=0)
    orphan_after_seconds: float = Field(default=900.0, gt=0)


class SchedulerWorkerConfig(BaseModel):
    """Runtime configuration for gateway scheduler workers."""

    model_config = ConfigDict(extra="forbid")

    agent_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8081",
        description="Base URL for the Orange Agent service.",
    )
    gateway_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8080",
        description="Base URL for the Orange Gateway service.",
    )
    mongodb: MongoSessionConfig = Field(default_factory=MongoSessionConfig)
    shard_count: int = Field(default=1024, ge=1)
    poll_interval_seconds: float = Field(default=5.0, gt=0)
    max_concurrency: int = Field(default=4, ge=1)
    gateway_request_timeout_seconds: float = Field(default=10.0, gt=0)
    lease_seconds: int = Field(default=30, ge=1)
    lease_renewal_enabled: bool = Field(default=True)
    lease_renewal_interval_seconds: float | None = Field(default=None, gt=0)
    batch_size: int = Field(default=10, ge=1)
    default_max_lifetime_days: int = Field(default=90, ge=1)
    runs_retention_days: int = Field(default=30, ge=1)
    zookeeper: SchedulerZooKeeperConfig = Field(default_factory=SchedulerZooKeeperConfig)
    notification: SchedulerNotificationConfig = Field(default_factory=SchedulerNotificationConfig)
    heartbeat: SchedulerHeartbeatConfig = Field(default_factory=SchedulerHeartbeatConfig)
    system_tasks: SchedulerSystemTasksConfig = Field(default_factory=SchedulerSystemTasksConfig)
    reaper: SchedulerReaperConfig = Field(default_factory=SchedulerReaperConfig)

    @model_validator(mode="after")
    def _validate_lease_renewal_fits_lease(self) -> "SchedulerWorkerConfig":
        """Ensure the lock-renewal cadence is short enough to refresh before the lease expires.

        When lease_renewal_interval_seconds is left unset the worker derives a safe cadence
        (lease_seconds / 3). When it is set explicitly it must stay below lease_seconds, otherwise
        the renewal fires only after the lease has already lapsed and the task can be double-claimed
        by another worker mid-execution.
        """

        if (
            self.lease_renewal_enabled
            and self.lease_renewal_interval_seconds is not None
            and self.lease_renewal_interval_seconds >= self.lease_seconds
        ):
            raise ValueError(
                "lease_renewal_interval_seconds must be smaller than lease_seconds so the lock "
                "is renewed before it expires."
            )
        return self


def default_config_path() -> Path:
    """Return the local scheduler worker config path or the published template."""

    return default_or_template_config_path(
        Path(__file__).resolve().parents[3],
        "orange-gateway-sw.yaml",
    )


def load_scheduler_config(path: str | Path | None = None) -> SchedulerWorkerConfig:
    """Load scheduler worker configuration from dedicated YAML.

    The loader accepts a top-level logging section for shared log setup, but
    strips it before model validation so worker settings stay isolated.
    """

    config_path = Path(path) if path is not None else default_config_path()
    values: dict[str, Any] = {}
    if config_path.exists():
        try:
            raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise SchedulerConfigError(
                f"Scheduler worker config file is invalid YAML: {config_path}"
            ) from exc
        if raw_config is None:
            raw_config = {}
        if not isinstance(raw_config, dict):
            raise SchedulerConfigError("Scheduler worker config must be a YAML mapping.")
        allowed_keys = {
            "logging",
            "agent_url",
            "gateway_url",
            "mongodb",
            "shard_count",
            "poll_interval_seconds",
            "max_concurrency",
            "gateway_request_timeout_seconds",
            "lease_seconds",
            "lease_renewal_enabled",
            "lease_renewal_interval_seconds",
            "batch_size",
            "default_max_lifetime_days",
            "runs_retention_days",
            "zookeeper",
            "notification",
            "heartbeat",
            "system_tasks",
            "reaper",
        }
        extra_keys = sorted(key for key in raw_config if key not in allowed_keys)
        if extra_keys:
            raise SchedulerConfigError(
                "Scheduler worker config contains unsupported top-level keys: "
                + ", ".join(extra_keys)
            )
        values.update({key: value for key, value in raw_config.items() if key != "logging"})
    try:
        return SchedulerWorkerConfig(**values)
    except ValidationError as exc:
        raise SchedulerConfigError(f"Scheduler worker config is invalid: {exc}") from exc


SchedulerConfig = SchedulerWorkerConfig
