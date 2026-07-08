"""Configuration models and loaders for the Orange Gateway."""

import os
from pathlib import Path
from typing import Any

import yaml
from orange_common import default_or_template_config_path
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)


class GatewayConfigError(RuntimeError):
    """Raised when gateway configuration is missing or invalid."""


def _strip_required(value: str) -> str:
    """Return a stripped non-empty string or raise a validation error."""

    value = value.strip()
    if not value:
        raise ValueError("Value must not be empty.")
    return value


class MongoSessionConfig(BaseModel):
    """MongoDB connection details for gateway users, sessions, and worker records."""

    model_config = ConfigDict(extra="forbid")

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
    heartbeat_runs_collection: str = Field(default="heartbeat_runs", min_length=1)
    system_tasks_collection: str = Field(default="system_tasks", min_length=1)
    system_task_runs_collection: str = Field(default="system_task_runs", min_length=1)
    channel_messages_collection: str = Field(default="channel_messages", min_length=1)
    conversation_state_collection: str = Field(default="conversation_state", min_length=1)
    channel_deliveries_collection: str = Field(default="channel_deliveries", min_length=1)
    interrupt_sessions_collection: str = Field(default="interrupt_sessions", min_length=1)
    session_mailbox_state_collection: str = Field(
        default="session_mailbox_state",
        min_length=1,
    )
    session_mailbox_messages_collection: str = Field(
        default="session_mailbox_messages",
        min_length=1,
    )
    eval_datasets_collection: str = Field(default="eval_datasets", min_length=1)
    eval_cases_collection: str = Field(default="eval_cases", min_length=1)
    eval_runs_collection: str = Field(default="eval_runs", min_length=1)
    eval_case_results_collection: str = Field(default="eval_case_results", min_length=1)
    server_selection_timeout_ms: int = Field(default=10_000, ge=1)
    connect_timeout_ms: int = Field(default=10_000, ge=1)
    socket_timeout_ms: int = Field(default=30_000, ge=1)

    def client_timeout_kwargs(self) -> dict[str, int]:
        """Return MongoClient timeout kwargs that bound hung connect/select/operations.

        socketTimeoutMS in particular defaults to infinite in PyMongo, so a slow or
        stalled query could otherwise block a worker indefinitely; bounding it lets
        the call raise and the loop recover instead of hanging.
        """

        return {
            "serverSelectionTimeoutMS": self.server_selection_timeout_ms,
            "connectTimeoutMS": self.connect_timeout_ms,
            "socketTimeoutMS": self.socket_timeout_ms,
        }

    @field_validator(
        "host",
        "auth_source",
        "database",
        "users_collection",
        "sessions_collection",
        "inputs_collection",
        "scheduled_tasks_collection",
        "scheduled_task_runs_collection",
        "heartbeat_runs_collection",
        "system_tasks_collection",
        "system_task_runs_collection",
        "channel_messages_collection",
        "conversation_state_collection",
        "channel_deliveries_collection",
        "interrupt_sessions_collection",
        "session_mailbox_state_collection",
        "session_mailbox_messages_collection",
        "eval_datasets_collection",
        "eval_cases_collection",
        "eval_runs_collection",
        "eval_case_results_collection",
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


class SchedulerConfig(BaseModel):
    """Gateway-facing scheduler storage and notification settings."""

    model_config = ConfigDict(extra="forbid")

    shard_count: int = Field(default=1024, ge=1)
    default_max_lifetime_days: int = Field(default=90, ge=1)
    notification: "SchedulerNotificationConfig" = Field(
        default_factory=lambda: SchedulerNotificationConfig()
    )


class SchedulerNotificationRedisConfig(BaseModel):
    """Redis connection details for scheduler completion notifications."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=6379, ge=1, le=65535)
    username: str | None = Field(default=None)
    password: SecretStr | None = Field(default=None)
    db: int = Field(default=0, ge=0)
    channel: str = Field(default="orange-claw:gateway:scheduler-events", min_length=1)

    @field_validator("host", "channel")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim required Redis fields and reject blank values."""

        return _strip_required(value)

    @field_validator("username", mode="before")
    @classmethod
    def _empty_username_to_none(cls, value: object) -> object:
        """Treat blank Redis usernames as unset."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("password", mode="before")
    @classmethod
    def _empty_password_to_none(cls, value: object) -> object:
        """Treat blank Redis passwords as unset."""

        if isinstance(value, str) and not value.strip():
            return None
        return value


class SchedulerNotificationConfig(BaseModel):
    """Notification settings for scheduler completion pushes."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    redis: SchedulerNotificationRedisConfig = Field(
        default_factory=SchedulerNotificationRedisConfig
    )


class GatewayHeartbeatConfig(BaseModel):
    """Gateway process heartbeat loop settings for online WebSocket sessions."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    interval_seconds: float = Field(default=1800.0, gt=0)


class SessionMailboxRedisConfig(BaseModel):
    """Redis connection settings for Gateway session mailboxes."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=6379, ge=1, le=65535)
    username: str | None = Field(default=None)
    password: SecretStr | None = Field(default=None)
    db: int = Field(default=0, ge=0)
    max_connections: int = Field(default=50, ge=1)
    blocking_max_connections: int = Field(default=100, ge=1)

    @field_validator("host")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim the Redis host and reject blank values."""

        return _strip_required(value)

    @field_validator("username", mode="before")
    @classmethod
    def _empty_username_to_none(cls, value: object) -> object:
        """Treat blank Redis usernames as unset."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("password", mode="before")
    @classmethod
    def _empty_password_to_none(cls, value: object) -> object:
        """Treat blank Redis passwords as unset."""

        if isinstance(value, str) and not value.strip():
            return None
        return value


class GatewaySessionMailboxConfig(BaseModel):
    """Runtime settings for durable Gateway session mailboxes."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    redis: SessionMailboxRedisConfig = Field(default_factory=SessionMailboxRedisConfig)
    key_prefix: str = Field(default="orange-claw:gateway:session-mailbox", min_length=1)
    queue_max_messages: int = Field(default=100, ge=1)
    receive_max_count: int = Field(default=20, ge=1)
    receive_max_timeout_seconds: float = Field(default=30.0, ge=0)
    owner_ttl_seconds: int = Field(default=60, ge=1)
    refresh_interval_seconds: float = Field(default=15.0, gt=0)
    refresh_concurrency: int = Field(default=16, ge=1)
    receive_max_concurrency: int = Field(default=100, ge=1)
    message_max_bytes: int = Field(default=262_144, ge=1)
    claim_visibility_timeout_seconds: float = Field(default=300.0, gt=0)
    acked_message_retention_seconds: int = Field(default=604_800, ge=1)

    @field_validator("key_prefix")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim the Redis key prefix and reject blank values."""

        return _strip_required(value)

    @model_validator(mode="after")
    def _validate_owner_ttl_window(self) -> "GatewaySessionMailboxConfig":
        """Ensure owner TTL leaves enough room for delayed refresh iterations."""

        if self.owner_ttl_seconds < self.refresh_interval_seconds * 3:
            raise ValueError(
                "session_mailbox.owner_ttl_seconds must be at least "
                "3 * refresh_interval_seconds."
            )
        return self


class GatewayEvalConfig(BaseModel):
    """Gateway eval dataset and asynchronous run settings."""

    model_config = ConfigDict(extra="forbid")

    default_concurrency: int = Field(default=2, ge=1)
    max_concurrency: int = Field(default=8, ge=1)
    output_preview_chars: int = Field(default=1000, ge=1)

    @model_validator(mode="after")
    def _validate_concurrency(self) -> "GatewayEvalConfig":
        """Ensure default eval concurrency does not exceed the configured cap."""

        if self.default_concurrency > self.max_concurrency:
            raise ValueError("eval default_concurrency must not exceed max_concurrency.")
        return self


class LangChainWebChannelConfig(BaseModel):
    """Runtime settings for the LangChain Agent Chat UI Gateway channel."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    channel_name: str = Field(default="langchain-web", min_length=1)
    transport: str = Field(default="sse", min_length=1)
    allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    ui_submodule_path: str = Field(default="web/agent-chat-ui", min_length=1)
    default_tenant_id: str = Field(default="default", min_length=1)
    default_session_id: str = Field(default="default", min_length=1)

    @field_validator(
        "channel_name",
        "transport",
        "ui_submodule_path",
        "default_tenant_id",
        "default_session_id",
    )
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim required LangChain Web channel fields and reject blank values."""

        return _strip_required(value)

    @field_validator("transport")
    @classmethod
    def _validate_transport(cls, value: str) -> str:
        """Restrict the first Web UI channel implementation to SSE transport."""

        value = value.strip()
        if value != "sse":
            raise ValueError("transport must be 'sse'.")
        return value

    @field_validator("allowed_origins")
    @classmethod
    def _validate_allowed_origins(cls, value: list[str]) -> list[str]:
        """Trim CORS origins and keep an empty list as an explicit deny-by-default value."""

        origins: list[str] = []
        for origin in value:
            if not isinstance(origin, str) or not origin.strip():
                raise ValueError("allowed_origins cannot contain blank values.")
            origins.append(origin.strip())
        return origins


class ConversationKafkaConfig(BaseModel):
    """Kafka connection and topic settings for gateway egress and conversation events."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=9092, ge=1, le=65535)
    egress_topic: str = Field(default="channel.egress", min_length=1)
    event_topic: str = Field(default="conversation.event", min_length=1)
    consumer_group: str = Field(default="orange-gateway-conversation", min_length=1)
    request_timeout_ms: int = Field(default=40_000, ge=1)
    retry_backoff_ms: int = Field(default=500, ge=1)

    @field_validator(
        "egress_topic",
        "event_topic",
        "consumer_group",
    )
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim required Kafka text fields and reject blank values."""

        return _strip_required(value)

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        """Trim the Kafka host and reject blank values."""

        return _strip_required(value)


class ConversationRedisQueueConfig(BaseModel):
    """Redis settings for per-session conversation ingress queues."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=6379, ge=1, le=65535)
    username: str | None = Field(default=None)
    password: SecretStr | None = Field(default=None)
    db: int = Field(default=0, ge=0)
    max_connections: int = Field(default=50, ge=1)
    blocking_max_connections: int = Field(default=100, ge=1)
    key_prefix: str = Field(default="orange-claw:gateway:conversation-queue", min_length=1)
    queue_max_messages: int = Field(default=10, ge=1)
    idle_ttl_seconds: int = Field(default=1800, ge=1)
    command_timeout_seconds: float = Field(default=10.0, gt=0)

    @field_validator("host", "key_prefix")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim required Redis queue fields and reject blank values."""

        return _strip_required(value)

    @field_validator("username", mode="before")
    @classmethod
    def _empty_username_to_none(cls, value: object) -> object:
        """Treat blank Redis usernames as unset."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("password", mode="before")
    @classmethod
    def _empty_password_to_none(cls, value: object) -> object:
        """Treat blank Redis passwords as unset."""

        if isinstance(value, str) and not value.strip():
            return None
        return value


class GatewayConversationConfig(BaseModel):
    """Runtime configuration for server-side conversation orchestration components."""

    model_config = ConfigDict(extra="forbid")

    kafka: ConversationKafkaConfig = Field(default_factory=ConversationKafkaConfig)
    redis_queue: ConversationRedisQueueConfig = Field(
        default_factory=ConversationRedisQueueConfig
    )
    lease_seconds: int = Field(default=120, ge=1)
    lease_renewal_interval_seconds: float = Field(default=30.0, gt=0)
    stuck_scan_interval_seconds: float = Field(default=30.0, gt=0)
    recovery_batch_size: int = Field(default=20, ge=1)
    max_actor_count: int = Field(default=1000, ge=1)
    actor_queue_size: int = Field(default=100, ge=1)


class GatewayConfig(BaseModel):
    """Runtime configuration for the gateway service."""

    model_config = ConfigDict(extra="forbid")

    agent_url: AnyHttpUrl = Field(
        default="http://127.0.0.1:8081",
        description="Base URL for the Orange Agent service.",
    )
    agent_wait_heartbeat_seconds: float = Field(
        default=15.0,
        gt=0,
        description="Seconds between chat.trace heartbeats while waiting for the agent stream.",
    )
    agent_stream_read_timeout_seconds: float = Field(
        default=960.0,
        gt=0,
        description=(
            "Idle read timeout (seconds) for the agent SSE stream. Slightly longer than the "
            "agent's own response timeout so it acts as a backstop; on timeout the gateway "
            "cancels the agent run so it stops consuming model tokens."
        ),
    )
    attachment_workspace_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "orange_workspace",
        description=(
            "Workspace root where Gateway stores uploaded attachment bytes before queueing "
            "path-only metadata for Agent execution."
        ),
    )
    mongodb: MongoSessionConfig = Field(default_factory=MongoSessionConfig)
    conversation: GatewayConversationConfig = Field(default_factory=GatewayConversationConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    heartbeat: GatewayHeartbeatConfig = Field(default_factory=GatewayHeartbeatConfig)
    session_mailbox: GatewaySessionMailboxConfig = Field(
        default_factory=GatewaySessionMailboxConfig
    )
    evals: GatewayEvalConfig = Field(default_factory=GatewayEvalConfig)
    langchain_web: LangChainWebChannelConfig = Field(default_factory=LangChainWebChannelConfig)
    public_error_message: str = Field(
        default="服务暂时遇到问题，请稍后重试。",
        description="Public chat.error message shown to users for all outbound channels.",
    )

    @field_validator("public_error_message")
    @classmethod
    def _validate_public_error_message(cls, value: str) -> str:
        """Trim the public fallback text and reject blank user-visible error messages."""

        return _strip_required(value)

    @field_validator("attachment_workspace_dir", mode="before")
    @classmethod
    def _validate_attachment_workspace_dir(cls, value: object) -> object:
        """Reject blank attachment workspace paths before Path coercion."""

        if isinstance(value, str) and not value.strip():
            raise ValueError("Value must not be empty.")
        return value

    @model_validator(mode="after")
    def _resolve_attachment_workspace_dir(self) -> "GatewayConfig":
        """Normalize the attachment workspace root to an absolute path."""

        self.attachment_workspace_dir = _resolve_attachment_workspace_dir(
            self.attachment_workspace_dir
        )
        return self


def default_config_path() -> Path:
    """Return the local gateway config path, falling back to the published template."""

    return default_or_template_config_path(
        Path(__file__).resolve().parents[3],
        "orange-gateway.yaml",
    )


def load_gateway_config(
    path: str | Path | None = None,
    *,
    agent_url: str | None = None,
) -> GatewayConfig:
    """Load gateway configuration from orange-gateway YAML, applying CLI overrides."""

    config_path = Path(path) if path is not None else default_config_path()
    values: dict[str, Any] = {}

    if config_path.exists():
        try:
            raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise GatewayConfigError(f"Gateway config file is invalid YAML: {config_path}") from exc

        if not isinstance(raw_config, dict):
            raise GatewayConfigError("Gateway config must be a YAML mapping.")
        extra_keys = sorted(key for key in raw_config if key not in {"logging", "gateway"})
        if extra_keys:
            raise GatewayConfigError(
                "Gateway config contains unsupported top-level keys: " + ", ".join(extra_keys)
            )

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


def _resolve_attachment_workspace_dir(workspace_dir: Path) -> Path:
    """Resolve Gateway attachment workspace paths against the project root."""

    resolved = workspace_dir.expanduser()
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[3] / resolved
    return resolved.resolve()
