"""Configuration models and loaders for Orange Agent."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticUseDefault

from orange_agent.tool_registry import SUBAGENT_TOOL_GROUP_NAMES, SUBAGENT_TOOL_NAMES

DEFAULT_REDIS_TTL_SECONDS = 15 * 24 * 60 * 60
DEFAULT_COMPLIANCE_BLOCKED_RESPONSE = "orange无法回复这个问题"
DEFAULT_SAFE_SHELL_COMMAND_ALLOWLIST = [
    "pwd",
    "ls",
    "cat",
    "head",
    "tail",
    "grep",
    "rg",
    "wc",
    "stat",
    "date",
    "mkdir -p",
    "touch",
    "pytest",
    "python -m pytest",
    "npm test",
    "npm run test",
    "npm run build",
]
class AgentConfigError(RuntimeError):
    """Raised when agent model configuration is missing or invalid."""


class GraphConfigError(RuntimeError):
    """Raised when LangGraph orchestration configuration is missing or invalid."""


def _strip_required(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("Value must not be empty.")
    return value


def _service_config_candidates(root: Path, filenames: tuple[str, ...]) -> list[Path]:
    """Build service config candidates across current and legacy filenames."""

    candidates = [root / "config" / filename for filename in filenames]
    candidates.extend(root / "config" / "templates" / filename for filename in filenames)
    return candidates


def _resolve_project_root_from_config_path(path: Path) -> Path | None:
    """Return the project root for a config path under config/ or config/templates/."""

    if path.parent.name == "config":
        return path.parent.parent
    if path.parent.name == "templates" and path.parent.parent.name == "config":
        return path.parent.parent.parent
    return None


def _resolve_service_config_path(path: str | Path | None, filenames: tuple[str, ...]) -> Path:
    """Resolve a service config path with fallbacks across supported filenames."""

    if path is None:
        project_root = Path(__file__).resolve().parents[3]
        for candidate in _service_config_candidates(project_root, filenames):
            if candidate.exists():
                return candidate
        return _service_config_candidates(project_root, filenames)[0]

    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    if config_path.exists():
        return config_path

    project_root = _resolve_project_root_from_config_path(config_path)
    if project_root is None:
        return config_path

    for candidate in _service_config_candidates(project_root, filenames):
        if candidate.exists():
            return candidate
    return _service_config_candidates(project_root, filenames)[0]


class MongoMemoryConfig(BaseModel):
    """MongoDB connection details for long-term agent memory."""

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=27017, ge=1, le=65535)
    timeout_seconds: float = Field(default=5.0, gt=0)
    username: str | None = Field(default="orange")
    password: SecretStr | None = Field(default=SecretStr("orange123"))
    auth_source: str = Field(default="admin", min_length=1)
    database: str = Field(default="orange_claw", min_length=1)
    long_term_collection: str = Field(default="agent_long_term_memory", min_length=1)
    compressed_collection: str = Field(default="agent_compressed_memory", min_length=1)
    recent_profile_collection: str = Field(
        default="agent_recent_profile_memory",
        min_length=1,
    )
    reflection_candidate_collection: str = Field(
        default="agent_reflection_candidates",
        min_length=1,
    )
    reflection_evaluation_collection: str = Field(
        default="agent_reflection_evaluations",
        min_length=1,
    )

    @field_validator(
        "host",
        "auth_source",
        "database",
        "long_term_collection",
        "compressed_collection",
        "recent_profile_collection",
        "reflection_candidate_collection",
        "reflection_evaluation_collection",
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


class ShortTermRedisConfig(BaseModel):
    """Redis key settings for short-term turn memory queues."""

    key_prefix: str = Field(default="orange-claw:agent:short-term", min_length=1)
    ttl_seconds: int | None = Field(default=DEFAULT_REDIS_TTL_SECONDS, gt=0)

    @field_validator("key_prefix")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)


class ShortTermMemoryConfig(BaseModel):
    """Two-level short-term turn queue settings."""

    enabled: bool = True
    recent_turn_limit: int = Field(default=20, ge=1)
    pending_compression_limit: int = Field(default=10, ge=1)
    single_turn_token_limit: int = Field(default=5000, ge=1)
    tool_output_line_limit: int = Field(default=200, ge=1)
    tool_output_char_limit: int = Field(default=8000, ge=1)
    topic_compression_rate: float = Field(default=0.3, gt=0, le=1)
    content_compression_rate: float = Field(default=0.5, gt=0, le=1)
    min_compression_tokens: int = Field(default=500, ge=1)
    max_compressed_tokens: int = Field(default=8000, ge=1)
    llm_timeout_seconds: float = Field(default=8.0, gt=0)
    redis: ShortTermRedisConfig = Field(default_factory=ShortTermRedisConfig)


class ExperienceMemoryConfig(BaseModel):
    """LLM-extracted experience lesson memory settings."""

    enabled: bool = False
    collection: str = Field(default="agent_experience_lessons", min_length=1)
    extraction_history_turns: int = Field(default=5, ge=1)
    lookback_days: int = Field(default=7, ge=1)
    similarity_top_k: int = Field(default=5, ge=1)
    similarity_threshold: float = Field(default=0.78, ge=0, le=1)
    retry_max_lessons: int = Field(default=3, ge=1)
    retry_max_lesson_tokens: int = Field(default=20_000, ge=1)
    llm_timeout_seconds: float = Field(default=45.0, gt=0)
    tool_failure_injection_enabled: bool = False

    @field_validator("collection")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)


class RecentProfileMemoryConfig(BaseModel):
    """Session-scoped structured recent user profile memory settings."""

    enabled: bool = True
    max_items_per_session: int = Field(default=30, gt=0)


class LongTermMemoryUpdateConfig(BaseModel):
    """LLM extraction settings for post-turn long-term memory updates."""

    llm_timeout_seconds: float = Field(default=45.0, gt=0)


class MemoryPredictionConfig(BaseModel):
    """Fact-derived prediction memory settings."""

    write_enabled: bool = False
    search_enabled: bool = False
    collection: str = Field(default="agent_memory_predictions", min_length=1)
    max_predictions_per_fact: int = Field(default=3, gt=0)

    @field_validator("collection")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip collection names and reject empty values."""

        return _strip_required(value)


class MemoryConflictResolutionConfig(BaseModel):
    """Memory write-side conflict resolution settings for facts and predictions."""

    enabled: bool = True
    fact_top_k: int = Field(default=5, ge=1)
    prediction_top_k: int = Field(default=5, ge=1)
    llm_timeout_seconds: float = Field(default=8.0, gt=0)
    delete_mode: Literal["soft_then_physical"] = "soft_then_physical"

    @field_validator("delete_mode")
    @classmethod
    def _validate_delete_mode(cls, value: str) -> str:
        """Strip delete mode text and reject unsupported values."""

        return _strip_required(value)


class ReflectionMemoryConfig(BaseModel):
    """Post-turn reflection gating and consolidation settings."""

    enabled: bool = True
    candidate_support_threshold: int = Field(default=2, ge=1)
    candidate_expiry_days: int = Field(default=14, ge=1)
    max_rules_per_user: int = Field(default=50, ge=1)


class PostTurnKafkaConfig(BaseModel):
    """Kafka transport settings for durable post-turn event delivery."""

    enabled: bool = False
    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=9092, ge=1, le=65535)
    topic: str = Field(default="orange-claw.agent.post-turn", min_length=1)
    partitions: int = Field(default=32, ge=1)
    dead_letter_topic: str = Field(
        default="orange-claw.agent.post-turn.dlq",
        min_length=1,
    )
    consumer_group: str = Field(default="orange-agent-post-turn", min_length=1)
    message_key_field: Literal["session_id", "user_id"] = "session_id"
    acks: Literal["all", "1", "0"] = "all"
    retries: int = Field(default=5, ge=0)
    request_timeout_ms: int = Field(default=40_000, ge=1)
    retry_backoff_ms: int = Field(default=500, ge=1)
    session_timeout_ms: int = Field(default=30_000, ge=1)
    max_poll_interval_ms: int = Field(default=300_000, ge=1)
    max_poll_records: int = Field(default=1, ge=1)
    auto_offset_reset: Literal["earliest", "latest"] = "earliest"

    @field_validator("host", "topic", "dead_letter_topic", "consumer_group")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip Kafka transport text fields and reject blanks."""

        return _strip_required(value)


class PostTurnJobConfig(BaseModel):
    """Durable post-turn settings for the Kafka-backed event pipeline."""

    enabled: bool = True
    kafka: PostTurnKafkaConfig = Field(default_factory=PostTurnKafkaConfig)


class MemorySearchConfig(BaseModel):
    """Runtime historical compressed-memory search tool settings."""

    enabled: bool = True
    keyword_top_k: int = Field(default=5, ge=1)
    vector_top_k: int = Field(default=5, ge=1)
    max_subqueries: int = Field(default=5, ge=1)
    final_selection_limit: int = Field(default=10, ge=1)
    scope: Literal["user_all_sessions"] = "user_all_sessions"


class MemoryInspectConfig(BaseModel):
    """Read-only long-term memory inspection tool settings."""

    enabled: bool = False


class OnboardingNormalizationConfig(BaseModel):
    """LLM cleanup settings for first-login onboarding answers before memory writes."""

    enabled: bool = False
    model: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    timeout_seconds: float = Field(default=5.0, gt=0)

    @field_validator("model", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional provider strings as unset for fallback-only startup."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty normalization API key as missing credentials."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured provider strings while preserving unset values."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether onboarding normalization can call an LLM."""

        return self.model is not None and self.url is not None and self.api_key is not None


class AgentMemoryConfig(BaseModel):
    """Long-term memory settings for the agent runtime."""

    enabled: bool = False
    source_path: str = Field(default="config/ORANGE-AGENT.md", min_length=1)
    namespace_prefix: str = Field(default="orange-agent", min_length=1)
    mongodb: MongoMemoryConfig = Field(default_factory=MongoMemoryConfig)
    short_term: ShortTermMemoryConfig = Field(default_factory=ShortTermMemoryConfig)
    experience: ExperienceMemoryConfig = Field(default_factory=ExperienceMemoryConfig)
    long_term_update: LongTermMemoryUpdateConfig = Field(
        default_factory=LongTermMemoryUpdateConfig
    )
    recent_profile: RecentProfileMemoryConfig = Field(default_factory=RecentProfileMemoryConfig)
    prediction: MemoryPredictionConfig = Field(default_factory=MemoryPredictionConfig)
    conflict_resolution: MemoryConflictResolutionConfig = Field(
        default_factory=MemoryConflictResolutionConfig
    )
    reflection: ReflectionMemoryConfig = Field(default_factory=ReflectionMemoryConfig)
    post_turn_jobs: PostTurnJobConfig = Field(default_factory=PostTurnJobConfig)
    search: MemorySearchConfig = Field(default_factory=MemorySearchConfig)
    inspect: MemoryInspectConfig = Field(default_factory=MemoryInspectConfig)
    onboarding_normalization: OnboardingNormalizationConfig = Field(
        default_factory=OnboardingNormalizationConfig
    )

    @field_validator("source_path", "namespace_prefix")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)


class RedisCheckpointConfig(BaseModel):
    """Redis connection details for LangGraph checkpoints."""

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=6379, ge=1, le=65535)
    username: str | None = None
    password: SecretStr | None = None
    db: int = Field(default=0, ge=0)
    key_prefix: str = Field(default="orange-claw:agent:checkpoint", min_length=1)
    ttl_seconds: int | None = Field(default=DEFAULT_REDIS_TTL_SECONDS, gt=0)

    @field_validator("host", "key_prefix")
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


class AgentCancelBusConfig(BaseModel):
    """Redis Pub/Sub settings for cross-process chat cancellation."""

    enabled: bool = False
    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=6379, ge=1, le=65535)
    username: str | None = None
    password: SecretStr | None = None
    db: int = Field(default=0, ge=0)
    channel: str = Field(default="orange-claw:agent:cancel", min_length=1)

    @field_validator("host", "channel")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip required Redis cancel bus text fields and reject blanks."""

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


class AgentCheckpointConfig(BaseModel):
    """Checkpoint persistence settings for the agent runtime."""

    enabled: bool = False
    redis: RedisCheckpointConfig = Field(default_factory=RedisCheckpointConfig)
    max_model_messages: int = Field(default=20, ge=1)
    max_checkpoints_per_thread: int | None = Field(default=50, ge=1)
    prune_on_put: bool = True


class AgentRuntimeConfig(BaseModel):
    """Runtime streaming guardrails and debug logging switches for model calls."""

    first_token_timeout_seconds: float = Field(default=120.0, gt=0)
    response_timeout_seconds: float = Field(default=900.0, gt=0)
    recursion_limit: int = Field(default=100, ge=1)
    deepagents_event_debug: bool = False
    deepagents_wait_debug_interval_seconds: float = Field(default=10.0, gt=0)
    web_tool_loop_guard_enabled: bool = True
    web_tool_final_answer_after_rounds: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _validate_timeout_order(self) -> "AgentRuntimeConfig":
        """Ensure the first-token timeout fits within the total response timeout."""

        if self.first_token_timeout_seconds > self.response_timeout_seconds:
            raise ValueError(
                "first_token_timeout_seconds must not exceed response_timeout_seconds."
            )
        return self


class AgentHooksConfig(BaseModel):
    """Internal lifecycle hook switches for prompt/tool/final/post-turn guardrails."""

    enabled: bool = True
    hook_errors_fail_closed: bool = False
    user_prompt_submit_enabled: bool = True
    max_user_prompt_chars: int | None = Field(default=None, ge=1)
    sensitive_prompt_block_enabled: bool = False
    pre_tool_use_enabled: bool = True
    pre_tool_blocked_tool_names: list[str] = Field(default_factory=list)
    pre_tool_block_local_urls: bool = True
    pre_tool_blocked_hosts: list[str] = Field(default_factory=list)
    post_tool_use_enabled: bool = True
    post_tool_output_max_chars: int | None = Field(default=20_000, ge=1)
    before_final_answer_enabled: bool = True
    post_turn_enabled: bool = True

    @field_validator("pre_tool_blocked_tool_names", "pre_tool_blocked_hosts")
    @classmethod
    def _validate_string_list(cls, value: list[str]) -> list[str]:
        """Strip hook string-list entries and reject blank values."""

        return [_strip_required(item) for item in value]


class AgentObservabilityConfig(BaseModel):
    """Mongo-backed Agent run and event observation settings."""

    enabled: bool = True
    runs_collection: str = Field(default="agent_observation_runs", min_length=1)
    events_collection: str = Field(default="agent_observation_events", min_length=1)
    artifacts_collection: str = Field(default="agent_observation_artifacts", min_length=1)
    max_events_per_run: int = Field(default=200, ge=1)
    preview_chars: int = Field(default=500, ge=1)

    @field_validator("runs_collection", "events_collection", "artifacts_collection")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip Mongo collection names and reject empty values."""

        return _strip_required(value)


class AgentSandboxConfig(BaseModel):
    """Local script sandbox settings for DeepAgents execute support."""

    enabled: bool = False
    workspace_dir: Path = Field(default_factory=lambda: default_workspace_dir())
    python_enabled: bool = True
    typescript_enabled: bool = True
    shell_enabled: bool = True
    safe_script_fast_lane_enabled: bool = True
    safe_shell_allowlist_enabled: bool = True
    safe_shell_command_allowlist: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SAFE_SHELL_COMMAND_ALLOWLIST)
    )
    python_executable: str | None = None
    deno_executable: str | None = None
    shell_executable: str | None = None
    shell_isolation: Literal["process", "disabled"] = "process"
    network_enabled: bool = True
    default_timeout_seconds: int = Field(default=30, gt=0)
    max_timeout_seconds: int = Field(default=120, gt=0)
    max_output_bytes: int = Field(default=100_000, gt=0)

    @field_validator("workspace_dir", mode="before")
    @classmethod
    def _validate_workspace_dir(cls, value: object) -> object:
        """Reject empty workspace paths before normal Path coercion."""

        if isinstance(value, str) and not value.strip():
            raise ValueError("workspace_dir must not be empty.")
        return value

    @field_validator("python_executable", "deno_executable", "shell_executable", mode="before")
    @classmethod
    def _empty_executable_to_none(cls, value: object) -> object:
        """Treat empty executable config as auto-discovery."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("python_executable", "deno_executable", "shell_executable")
    @classmethod
    def _validate_optional_executable(cls, value: str | None) -> str | None:
        """Strip configured executable names and reject whitespace-only values."""

        if value is None:
            return None
        return _strip_required(value)

    @field_validator("safe_shell_command_allowlist", mode="before")
    @classmethod
    def _none_allowlist_to_default(cls, value: object) -> object:
        """Treat null allowlist config as omitted so default safe commands still apply."""

        if value is None:
            raise PydanticUseDefault()
        return value

    @field_validator("safe_shell_command_allowlist")
    @classmethod
    def _validate_safe_shell_allowlist(cls, value: list[str]) -> list[str]:
        """Strip safe shell allowlist entries and reject blank entries."""

        normalized = []
        for item in value:
            normalized.append(_strip_required(item))
        return normalized

    @model_validator(mode="after")
    def _validate_limits(self) -> "AgentSandboxConfig":
        """Ensure default timeouts cannot exceed the per-command cap."""

        if self.default_timeout_seconds > self.max_timeout_seconds:
            raise ValueError("default_timeout_seconds must not exceed max_timeout_seconds.")
        return self


class AgentShellAuditConfig(BaseModel):
    """LLM audit settings for shell interpreter commands before execute runs them."""

    enabled: bool = False
    model: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    timeout_seconds: float = Field(default=10.0, gt=0)

    @field_validator("model", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional provider strings as unset for disabled audit configs."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat empty audit API keys as missing credentials."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured provider strings while preserving disabled-node nulls."""

        if value is None:
            return None
        return _strip_required(value)

    @model_validator(mode="after")
    def _validate_enabled_fields(self) -> "AgentShellAuditConfig":
        """Require model connection fields when shell audit is enabled."""

        if not self.enabled:
            return self
        missing = [
            field_name
            for field_name in ("model", "url", "api_key")
            if getattr(self, field_name) is None
        ]
        if missing:
            raise ValueError("shell_audit requires model, url, and api_key when enabled.")
        return self


class AgentInterpreterConfig(BaseModel):
    """QuickJS code interpreter settings for in-loop structured computation."""

    enabled: bool = True
    tool_name: str = Field(default="eval", min_length=1)
    timeout_seconds: float = Field(default=5.0, gt=0)
    memory_limit_bytes: int = Field(default=67_108_864, gt=0)
    max_result_chars: int = Field(default=4_000, gt=0)
    max_ptc_calls: int = Field(default=64, ge=0)
    capture_console: bool = True
    snapshot_between_turns: bool = True

    @field_validator("tool_name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        """Strip interpreter tool names and reject whitespace-only values."""

        return _strip_required(value)


class AgentEmbeddingConfig(BaseModel):
    """Embedding provider settings for compressed memory vectors."""

    api_key: SecretStr | None = None
    base_url: str | None = None
    model: str = Field(default="text-embedding-3-small", min_length=1)
    dimension: int = Field(default=1536, ge=1)
    timeout_seconds: float = Field(default=10.0, gt=0)

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("base_url", mode="before")
    @classmethod
    def _empty_base_url_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _strip_required(value)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_required(value)


class AgentMilvusConfig(BaseModel):
    """Milvus settings for compressed memory vectors."""

    enabled: bool = True
    uri: str = Field(default="http://10.88.7.104:19530", min_length=1)
    timeout_seconds: float = Field(default=5.0, gt=0)
    token: SecretStr | None = None
    database: str = Field(default="orange_claw", min_length=1)
    collection: str = Field(default="agent_memory_vectors", min_length=1)
    metric_type: str = Field(default="COSINE", min_length=1)

    @field_validator("uri", "database", "collection", "metric_type")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)

    @field_validator("token", mode="before")
    @classmethod
    def _empty_token_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class WebImageReaderConfig(BaseModel):
    """Multimodal web-image reading tool settings (extract_page_images + read_image)."""

    enabled: bool = True
    model: str = "qwen3.7-plus"
    url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: SecretStr | None = None
    max_images_per_page: int = Field(default=20, ge=1)
    fetch_timeout_seconds: float = Field(default=180.0, gt=0)
    max_image_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    prefer_url_passthrough: bool = True

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty image-reader API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    def is_configured(self) -> bool:
        """Return whether the multimodal model endpoint is fully configured."""

        return bool(self.model and self.url and self.api_key)


class AgentWebConfig(BaseModel):
    """Web research tool settings for Bailian built-ins or Tavily integrations."""

    enabled: bool = False
    provider: Literal["bailian", "tavily"] = "bailian"
    tavily_api_key: SecretStr | None = None
    image_reader: WebImageReaderConfig = Field(default_factory=WebImageReaderConfig)
    search_max_results: int = Field(default=5, ge=1)
    search_topic: Literal["general", "news", "finance"] = "general"
    extract_depth: Literal["basic", "advanced"] = "basic"
    tavily_crawl_enabled: bool = False
    tavily_map_enabled: bool = False
    tavily_crawl_max_depth: int = Field(default=1, ge=1)
    tavily_crawl_max_breadth: int = Field(default=20, ge=1)
    tavily_crawl_limit: int = Field(default=50, ge=1)
    tavily_map_max_depth: int = Field(default=1, ge=1)
    tavily_map_max_breadth: int = Field(default=20, ge=1)
    tavily_map_limit: int = Field(default=50, ge=1)
    exa_enabled: bool = False
    exa_api_key: SecretStr | None = None
    exa_max_results: int = Field(default=5, ge=1)

    @field_validator("tavily_api_key", "exa_api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat empty web provider API keys as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_enabled_key(self) -> "AgentWebConfig":
        """Require third-party keys only for provider branches that can use them."""

        if self.enabled and self.provider == "tavily" and self.tavily_api_key is None:
            raise ValueError(
                "tavily_api_key is required when agent.web.enabled is true "
                "and agent.web.provider is 'tavily'."
            )
        if self.exa_enabled and self.provider != "tavily":
            raise ValueError("agent.web.exa_enabled is only supported with provider 'tavily'.")
        if self.exa_enabled and self.exa_api_key is None:
            raise ValueError("exa_api_key is required when agent.web.exa_enabled is true.")
        return self


class AgentDocumentsConfig(BaseModel):
    """Workspace-scoped document tool settings for agent file parsing and generation."""

    enabled: bool = True
    max_read_chars: int = Field(default=100_000, gt=0)
    max_table_rows: int = Field(default=500, gt=0)
    max_pdf_pages: int = Field(default=50, gt=0)


class AgentScheduledTasksConfig(BaseModel):
    """Gateway-backed scheduled task tool settings."""

    enabled: bool = True
    gateway_url: str = Field(default="http://127.0.0.1:8080", min_length=1)
    default_timezone: str = Field(default="UTC", min_length=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    max_lifetime_days: int = Field(default=90, ge=1, le=90)

    @field_validator("gateway_url", "default_timezone")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip scheduled task tool strings and reject empty values."""

        return _strip_required(value)


class AgentHeartbeatConfig(BaseModel):
    """Proactive heartbeat memory and model settings."""

    enabled: bool = True
    max_records: int = Field(default=50, ge=1)
    model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("model", "base_url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty heartbeat provider strings as a request to use defaults."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty heartbeat API key as a request to use the default key."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "base_url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip optional provider settings while preserving unset fallback values."""

        if value is None:
            return None
        return _strip_required(value)


class AgentSkillsConfig(BaseModel):
    """DeepAgents skill source settings for agent runtime prompt extensions."""

    paths: list[Path] = Field(default_factory=lambda: [default_skill_dir()])

    @field_validator("paths", mode="before")
    @classmethod
    def _validate_paths(cls, value: object) -> object:
        """Reject empty skill path entries while allowing an empty list to disable skills."""

        if value is None:
            return value
        if isinstance(value, list):
            for path in value:
                if isinstance(path, str) and not path.strip():
                    raise ValueError("skill paths must not contain empty entries.")
            return value
        return value


class AgentSubAgentDefinitionConfig(BaseModel):
    """Declarative DeepAgents SubAgent definition loaded from agent.subagents."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    tools: list[str] | None = None
    model: str | None = None
    skills: list[str] | None = None
    response_format: dict[str, Any] | None = None

    @field_validator("name", "description", "system_prompt")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip required subagent text fields and reject blank values."""

        return _strip_required(value)

    @field_validator("model", mode="before")
    @classmethod
    def _empty_model_to_none(cls, value: object) -> object:
        """Treat an empty subagent model as inheritance from the main agent."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model")
    @classmethod
    def _validate_optional_model(cls, value: str | None) -> str | None:
        """Strip optional model names while preserving unset inheritance."""

        if value is None:
            return None
        return _strip_required(value)

    @field_validator("tools")
    @classmethod
    def _validate_tools(cls, value: list[str] | None) -> list[str] | None:
        """Reject blank or unknown subagent tool allowlist entries when provided."""

        if value is None:
            return None
        tools = [_strip_required(tool) for tool in value]
        if not tools:
            raise ValueError("subagent tools must not be empty when provided.")
        allowed_tools = SUBAGENT_TOOL_NAMES | SUBAGENT_TOOL_GROUP_NAMES
        unknown_tools = [tool for tool in tools if tool not in allowed_tools]
        if unknown_tools:
            raise ValueError(
                "subagent tools must be known tool names or groups: "
                + ", ".join(unknown_tools)
            )
        return tools

    @field_validator("skills")
    @classmethod
    def _validate_skills(cls, value: list[str] | None) -> list[str] | None:
        """Reject blank subagent skill source entries while allowing inheritance."""

        if value is None:
            return None
        return [_strip_required(skill) for skill in value]


class AgentSubAgentsConfig(BaseModel):
    """Configuration for optional DeepAgents task-tool SubAgent delegation."""

    enabled: bool = True
    general_purpose_enabled: bool = True
    branch_task_enabled: bool = True
    branch_task_max_model_calls: int = Field(default=12, ge=1)
    task_timeout_seconds: float = Field(default=300.0, gt=0)
    task_retry_attempts: int = Field(default=1, ge=0)
    definitions: list[AgentSubAgentDefinitionConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_names(self) -> "AgentSubAgentsConfig":
        """Reject duplicate or built-in-conflicting SubAgent names before runtime build."""

        names = [definition.name for definition in self.definitions]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                "agent.subagents.definitions names must be unique: "
                + ", ".join(duplicates)
            )
        if self.branch_task_enabled and "branch_task" in names:
            raise ValueError(
                "agent.subagents.definitions name 'branch_task' conflicts with the "
                "built-in branch_task SubAgent; set branch_task_enabled=false to override."
            )
        return self


class AgentAsyncSubAgentCallbackConfig(BaseModel):
    """Kafka callback settings for one remote DeepAgents AsyncSubAgent."""

    enabled: bool = False
    topic: str | None = None

    @field_validator("topic", mode="before")
    @classmethod
    def _empty_topic_to_none(cls, value: object) -> object:
        """Treat an empty callback topic as disabled callback metadata."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("topic")
    @classmethod
    def _validate_optional_topic(cls, value: str | None) -> str | None:
        """Strip configured Kafka topics while preserving disabled callback configs."""

        if value is None:
            return None
        return _strip_required(value)

    @model_validator(mode="after")
    def _validate_enabled_fields(self) -> "AgentAsyncSubAgentCallbackConfig":
        """Require a Kafka topic when the completion callback is enabled."""

        if self.enabled and self.topic is None:
            raise ValueError(
                "agent.async_subagents.definitions callback.topic is required "
                "when callback.enabled is true."
            )
        return self


class AgentAsyncSubAgentDefinitionConfig(BaseModel):
    """Declarative remote AsyncSubAgent definition loaded from agent.async_subagents."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    graph_id: str = Field(min_length=1)
    url: str = Field(min_length=1)
    headers: dict[str, str] | None = None
    callback: AgentAsyncSubAgentCallbackConfig = Field(
        default_factory=AgentAsyncSubAgentCallbackConfig
    )

    @field_validator("name", "description", "graph_id", "url")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Strip required async subagent text fields and reject blanks."""

        return _strip_required(value)

    @field_validator("headers")
    @classmethod
    def _validate_headers(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        """Strip async subagent headers and reject blank header names or values."""

        if value is None:
            return None
        normalized: dict[str, str] = {}
        for header_name, header_value in value.items():
            normalized[_strip_required(header_name)] = _strip_required(header_value)
        return normalized


class AgentAsyncSubAgentsConfig(BaseModel):
    """Configuration for optional remote DeepAgents AsyncSubAgent delegation."""

    enabled: bool = True
    definitions: list[AgentAsyncSubAgentDefinitionConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_names(self) -> "AgentAsyncSubAgentsConfig":
        """Reject duplicate async SubAgent names before building the agent runtime."""

        names = [definition.name for definition in self.definitions]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                "agent.async_subagents.definitions names must be unique: "
                + ", ".join(duplicates)
            )
        return self


class NodeExecutionGuardConfig(BaseModel):
    """Common timeout and retry guard settings for LangGraph node execution."""

    timeout_seconds: float = Field(default=120.0, gt=0)
    retry_attempts: int = Field(default=1, ge=0)


class UserResidentMemoryNodeConfig(NodeExecutionGuardConfig):
    """User resident memory node settings.

    Runs unconditionally after compliance review and before the route gate to load the
    mandatory system constraints plus resident long-term documents into graph state.
    """


class CurrentTaskContractNodeConfig(NodeExecutionGuardConfig):
    """Deterministic current-turn task contract node settings."""

    enabled: bool = True
    llm_enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    max_requirements: int = Field(default=8, gt=0)
    requirement_char_limit: int = Field(default=500, gt=0)
    extraction_timeout_seconds: float = Field(default=10.0, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional model fields as unset for deterministic fallback."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving deterministic defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the node can call an LLM for structured extraction."""

        return self.model is not None and self.url is not None and self.api_key is not None


class CurrentTaskContractGateNodeConfig(NodeExecutionGuardConfig):
    """Final-answer contract gate settings for retry and optional fail-closed behavior."""

    enabled: bool = True
    fail_closed: bool = False
    max_revision_attempts: int = Field(default=1, ge=0)
    min_keyword_overlap: float = Field(default=0.2, ge=0.0, le=1.0)
    min_keyword_hits: int = Field(default=1, ge=0)
    safe_response_prefix: str = "我还不能给出稳定答复"


class ComplianceReviewNodeConfig(NodeExecutionGuardConfig):
    """LLM-backed compliance review node settings for user input routing."""

    enabled: bool = False
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    sensitive_words: list[str] = Field(default_factory=list)
    blocked_response: str = DEFAULT_COMPLIANCE_BLOCKED_RESPONSE
    review_timeout_seconds: float = Field(default=10.0, gt=0)
    review_retry_attempts: int = Field(default=1, ge=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for disabled-node configs."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("sensitive_words", mode="before")
    @classmethod
    def _validate_sensitive_words(cls, value: object) -> object:
        """Strip sensitive words and reject empty entries."""

        if value is None:
            return value
        if not isinstance(value, list):
            return value
        words: list[str] = []
        for item in value:
            if not isinstance(item, str):
                return value
            word = item.strip()
            if not word:
                raise ValueError("sensitive_words must not contain empty entries.")
            words.append(word)
        return words

    @field_validator("blocked_response")
    @classmethod
    def _validate_blocked_response(cls, value: str) -> str:
        """Strip and require the user-visible response for blocked inputs."""

        return _strip_required(value)

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving disabled-node nulls."""

        if value is None:
            return None
        return _strip_required(value)

    @model_validator(mode="after")
    def _validate_enabled_fields(self) -> "ComplianceReviewNodeConfig":
        """Require model connection fields only when the review node is enabled."""

        if not self.enabled:
            return self
        missing = [
            field_name
            for field_name in ("model", "url", "api_key")
            if getattr(self, field_name) is None
        ]
        if missing:
            raise ValueError(
                "compliance_review requires model, url, and api_key when enabled."
            )
        return self


class AttachmentParseNodeConfig(NodeExecutionGuardConfig):
    """Stored attachment parsing node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    text_edge_chars: int = Field(default=8000, gt=0)
    max_document_pages: int = Field(default=10, gt=0)
    context_window: int = Field(default=4096, gt=0)
    model_timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for non-model parse modes."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether provider settings can support model-backed parsing."""

        return self.model is not None and self.url is not None and self.api_key is not None


class LongTermMemoryLoadNodeConfig(NodeExecutionGuardConfig):
    """Deterministic recall-time long-term memory loading node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    recent_profile_limit: int = Field(default=30, gt=0)
    compressed_memory_limit: int = Field(default=3, ge=0)
    experience_lesson_limit: int = Field(default=3, ge=0)
    experience_lesson_lookback_days: int = Field(default=180, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for safe default startup."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether legacy model fields are populated for config compatibility."""

        return self.model is not None and self.url is not None and self.api_key is not None


class ShortTermMemoryLoadNodeConfig(NodeExecutionGuardConfig):
    """Outer-graph short-term memory loading node settings."""

    enabled: bool = True


class QueryRewriteNodeConfig(NodeExecutionGuardConfig):
    """LLM-backed user query rewrite node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for safe fallback behavior."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the node has enough LLM settings to rewrite queries."""

        return self.model is not None and self.url is not None and self.api_key is not None


class MemoryRouteGateNodeConfig(NodeExecutionGuardConfig):
    """Lightweight route gate settings for memory recall flow selection."""

    deep_reasoning_mode: Literal["auto"] | bool = "auto"
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    model_timeout_seconds: float = Field(default=30.0, gt=0)
    model_max_retries: int = Field(default=1, ge=0)
    low_confidence_fast_path: bool = True
    min_route_confidence: float = Field(default=0.35, ge=0.0, le=1.0)

    @field_validator("deep_reasoning_mode", mode="before")
    @classmethod
    def _validate_deep_reasoning_mode(cls, value: object) -> object:
        """Accept auto or explicit booleans while rejecting ambiguous strings."""

        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "auto":
                return "auto"
            if normalized == "true":
                return True
            if normalized == "false":
                return False
        raise ValueError("deep_reasoning_mode must be one of: auto, true, false.")

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for conservative fallback."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured for model-backed routing."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured provider text while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the route gate can call its fallback classifier model."""

        return self.model is not None and self.url is not None and self.api_key is not None


class IntentSplitNodeConfig(NodeExecutionGuardConfig):
    """LLM-backed user intent splitting node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    max_sub_intents: int = Field(default=5, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for safe fallback behavior."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the node has enough LLM settings to split intents."""

        return self.model is not None and self.url is not None and self.api_key is not None


class QueryAnalysisNodeConfig(NodeExecutionGuardConfig):
    """LLM-backed combined query rewrite and intent splitting node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    max_sub_intents: int = Field(default=5, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for safe fallback behavior."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the node can call an LLM for query analysis."""

        return self.model is not None and self.url is not None and self.api_key is not None


class IntentMemoryRecallNodeConfig(NodeExecutionGuardConfig):
    """LLM-backed intent memory recall node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    top_k: int = Field(default=5, gt=0)
    recall_lookback_days: int = Field(default=180, gt=0)
    max_concurrency: int = Field(default=15, gt=0)
    max_intents: int = Field(default=3, gt=0)
    rerank_enabled: bool = True
    rerank_min_candidates: int = Field(default=2, gt=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for safe recall fallback."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving unset defaults."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the node has enough LLM settings to rank recall results."""

        return self.model is not None and self.url is not None and self.api_key is not None


class MessageContextComposeNodeConfig(NodeExecutionGuardConfig):
    """Deterministic message context composition node settings."""

    include_short_term_history: bool = True
    short_term_summary_limit: int = Field(default=3, ge=0)
    context_char_limit: int = Field(default=12_000, gt=0)
    context_token_limit: int | None = Field(default=None, gt=0)
    long_term_relevance_fallback_count: int = Field(default=0, ge=0)
    render_mode: Literal["natural_language", "json"] = "natural_language"
    attachment_into_user_message: bool = True
    intent_recall_advisory_note: bool = True
    state_log_enabled: bool = False
    output_state_log_enabled: bool = False
    context_log_enabled: bool = False


class ResponseRelevanceReviewNodeConfig(NodeExecutionGuardConfig):
    """LLM-backed final-response relevance review node settings."""

    enabled: bool = False
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    min_relevance_score: float = Field(default=0.85, ge=0.0, le=1.0)
    min_deepagents_steps: int = Field(
        default=10,
        ge=0,
        description="DeepAgents 内部步数必须严格大于该阈值才执行回复相关度评分。",
    )
    max_revision_attempts: int = Field(
        default=2,
        ge=0,
        description="低分后允许额外重跑 DeepAgents 的次数；0 表示只评审不重跑。",
    )
    context_window: int = Field(default=4096, gt=0)
    review_timeout_seconds: float = Field(default=10.0, gt=0)
    review_retry_attempts: int = Field(default=1, ge=0)

    @field_validator("model", "address", "url", mode="before")
    @classmethod
    def _empty_text_to_none(cls, value: object) -> object:
        """Treat empty optional text fields as unset for disabled-node configs."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: object) -> object:
        """Treat an empty API key as unconfigured."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", "address", "url")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Strip configured text values while preserving disabled-node nulls."""

        if value is None:
            return None
        return _strip_required(value)

    def is_model_configured(self) -> bool:
        """Return whether the node has enough LLM settings to review responses."""

        return self.model is not None and self.url is not None and self.api_key is not None

    @model_validator(mode="after")
    def _validate_enabled_fields(self) -> "ResponseRelevanceReviewNodeConfig":
        """Require review model connection fields only when the node is enabled."""

        if not self.enabled:
            return self
        missing = [
            field_name
            for field_name in ("model", "url", "api_key")
            if getattr(self, field_name) is None
        ]
        if missing:
            raise ValueError(
                "response_relevance_review requires model, url, and api_key when enabled."
            )
        return self


class DeepAgentsNodeConfig(NodeExecutionGuardConfig):
    """Core DeepAgents node invocation diagnostics settings."""

    timeout_seconds: float = Field(default=900.0, gt=0)
    context_log_enabled: bool = False


class GraphNodesConfig(BaseModel):
    """Configuration for optional LangGraph orchestration nodes."""

    compliance_review: ComplianceReviewNodeConfig = Field(
        default_factory=ComplianceReviewNodeConfig
    )
    user_resident_memory: UserResidentMemoryNodeConfig = Field(
        default_factory=UserResidentMemoryNodeConfig
    )
    attachment_parse: AttachmentParseNodeConfig = Field(default_factory=AttachmentParseNodeConfig)
    short_term_memory_load: ShortTermMemoryLoadNodeConfig = Field(
        default_factory=ShortTermMemoryLoadNodeConfig
    )
    long_term_memory_load: LongTermMemoryLoadNodeConfig = Field(
        default_factory=LongTermMemoryLoadNodeConfig
    )
    memory_route_gate: MemoryRouteGateNodeConfig = Field(
        default_factory=MemoryRouteGateNodeConfig
    )
    query_rewrite: QueryRewriteNodeConfig = Field(default_factory=QueryRewriteNodeConfig)
    intent_split: IntentSplitNodeConfig = Field(default_factory=IntentSplitNodeConfig)
    query_analysis: QueryAnalysisNodeConfig = Field(default_factory=QueryAnalysisNodeConfig)
    intent_memory_recall: IntentMemoryRecallNodeConfig = Field(
        default_factory=IntentMemoryRecallNodeConfig
    )
    current_task_contract: CurrentTaskContractNodeConfig = Field(
        default_factory=CurrentTaskContractNodeConfig
    )
    current_task_contract_gate: CurrentTaskContractGateNodeConfig = Field(
        default_factory=CurrentTaskContractGateNodeConfig
    )
    message_context_compose: MessageContextComposeNodeConfig = Field(
        default_factory=MessageContextComposeNodeConfig
    )
    response_relevance_review: ResponseRelevanceReviewNodeConfig = Field(
        default_factory=ResponseRelevanceReviewNodeConfig
    )
    deepagents: DeepAgentsNodeConfig = Field(default_factory=DeepAgentsNodeConfig)


class GraphConfig(BaseModel):
    """Top-level LangGraph orchestration configuration."""

    model_config = ConfigDict(extra="forbid")

    nodes: GraphNodesConfig = Field(default_factory=GraphNodesConfig)


class AgentConfig(BaseModel):
    """Configuration for building an agent runtime."""

    model_config = ConfigDict(extra="forbid")

    provider_name: str = Field(
        default="bailian",
        min_length=1,
        description="Provider entry under api_keys in config/orange-agent.yaml.",
    )
    api_key: SecretStr = Field(
        description="API key for the selected OpenAI-compatible provider.",
    )
    base_url: str = Field(
        min_length=1,
        description="OpenAI-compatible base URL for the selected provider.",
    )
    model: str = Field(
        min_length=1,
        description="Model identifier for the selected provider.",
    )
    reasoning_effort: str | None = Field(
        default=None,
        description="Optional reasoning effort for models that support it.",
    )
    system_prompt: str = Field(
        default="You are Orange Agent, a pragmatic coding assistant.",
        description="Default system prompt for the DeepAgents runtime.",
    )
    expose_thinking: bool = Field(
        default=True,
        description="Expose sanitized planning and progress trace events, not raw reasoning.",
    )
    expose_reasoning: bool = Field(
        default=True,
        description=(
            "Stream the model's native reasoning_content as chat.reasoning events. "
            "Independent of expose_thinking (sanitized progress); default True exposes "
            "the model's raw reasoning to channels."
        ),
    )
    memory: AgentMemoryConfig = Field(default_factory=AgentMemoryConfig)
    checkpoint: AgentCheckpointConfig = Field(default_factory=AgentCheckpointConfig)
    runtime: AgentRuntimeConfig = Field(default_factory=AgentRuntimeConfig)
    hooks: AgentHooksConfig = Field(default_factory=AgentHooksConfig)
    observability: AgentObservabilityConfig = Field(
        default_factory=AgentObservabilityConfig
    )
    sandbox: AgentSandboxConfig = Field(default_factory=AgentSandboxConfig)
    shell_audit: AgentShellAuditConfig = Field(default_factory=AgentShellAuditConfig)
    interpreter: AgentInterpreterConfig = Field(default_factory=AgentInterpreterConfig)
    embedding: AgentEmbeddingConfig = Field(default_factory=AgentEmbeddingConfig)
    milvus: AgentMilvusConfig = Field(default_factory=AgentMilvusConfig)
    web: AgentWebConfig = Field(default_factory=AgentWebConfig)
    documents: AgentDocumentsConfig = Field(default_factory=AgentDocumentsConfig)
    scheduled_tasks: AgentScheduledTasksConfig = Field(
        default_factory=AgentScheduledTasksConfig
    )
    heartbeat: AgentHeartbeatConfig = Field(default_factory=AgentHeartbeatConfig)
    cancel_bus: AgentCancelBusConfig = Field(default_factory=AgentCancelBusConfig)
    skills: AgentSkillsConfig = Field(default_factory=AgentSkillsConfig)
    subagents: AgentSubAgentsConfig = Field(default_factory=AgentSubAgentsConfig)
    async_subagents: AgentAsyncSubAgentsConfig = Field(
        default_factory=AgentAsyncSubAgentsConfig
    )

def default_config_path() -> Path:
    """Return the primary local agent config path or its template fallback."""

    return _resolve_service_config_path(None, ("orange-agent.yaml",))


def default_graph_config_path() -> Path:
    """Return the merged agent config path used as the LangGraph source of truth."""

    return _resolve_service_config_path(None, ("orange-agent.yaml",))


def default_workspace_dir() -> Path:
    """Return the default local script workspace path."""

    return Path(__file__).resolve().parents[3] / "orange_workspace"


def default_skill_dir() -> Path:
    """Return the default project-level DeepAgents skill source directory."""

    return Path(__file__).resolve().parents[3] / "skill"


def split_model_reasoning_effort(model: str) -> tuple[str, str | None]:
    """Split legacy model strings like 'gpt-5.5 high' into model and effort."""

    normalized_model = model.strip()
    model_name, separator, effort = normalized_model.rpartition(" ")
    if separator and effort.lower() in {"minimal", "low", "medium", "high"}:
        return model_name.strip(), effort.lower()
    return normalized_model, None


def load_agent_config(
    path: str | Path | None = None,
    provider_name: str = "bailian",
    system_prompt: str | None = None,
) -> AgentConfig:
    """Load one agent provider configuration from the primary agent YAML."""

    config_path = _resolve_service_config_path(path, ("orange-agent.yaml",))
    if not config_path.exists():
        raise AgentConfigError(f"Agent config file not found: {config_path}")

    try:
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise AgentConfigError(f"Agent config file is invalid YAML: {config_path}") from exc

    if not isinstance(raw_config, dict):
        raise AgentConfigError("Agent config must be a YAML mapping.")

    _validate_agent_config_keys(raw_config)

    api_keys = raw_config.get("api_keys")
    if not isinstance(api_keys, dict):
        raise AgentConfigError("Agent config is missing required mapping: api_keys")

    provider = api_keys.get(provider_name)
    if provider is None:
        raise AgentConfigError(f"Agent provider '{provider_name}' is missing from api_keys.")
    if not isinstance(provider, dict):
        raise AgentConfigError(f"Agent provider '{provider_name}' must be a mapping.")

    values: dict[str, Any] = {"provider_name": provider_name}
    for field_name in ("api_key", "base_url", "model"):
        value = provider.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise AgentConfigError(
                f"Agent provider '{provider_name}' is missing required field: {field_name}"
            )
        values[field_name] = value.strip()

    model_name, reasoning_effort = split_model_reasoning_effort(values["model"])
    values["model"] = model_name

    explicit_reasoning_effort = provider.get("reasoning_effort")
    if explicit_reasoning_effort is not None:
        if not isinstance(explicit_reasoning_effort, str) or not explicit_reasoning_effort.strip():
            raise AgentConfigError(
                f"Agent provider '{provider_name}' field reasoning_effort must be non-empty."
            )
        reasoning_effort = explicit_reasoning_effort.strip().lower()

    if reasoning_effort is not None:
        if reasoning_effort not in {"minimal", "low", "medium", "high"}:
            raise AgentConfigError(
                f"Agent provider '{provider_name}' field reasoning_effort is invalid."
            )
        values["reasoning_effort"] = reasoning_effort

    if system_prompt is not None:
        if not system_prompt.strip():
            raise AgentConfigError("Agent system prompt cannot be empty.")
        values["system_prompt"] = system_prompt

    agent_config = raw_config.get("agent", {})
    if agent_config is None:
        agent_config = {}
    if not isinstance(agent_config, dict):
        raise AgentConfigError("Agent config field 'agent' must be a mapping.")
    if "default_user_id" in agent_config:
        raise AgentConfigError(
            "Agent config field 'agent.default_user_id' is no longer supported."
        )

    for field_name in (
        "expose_thinking",
        "expose_reasoning",
        "memory",
        "checkpoint",
        "runtime",
        "hooks",
        "sandbox",
        "shell_audit",
        "interpreter",
        "embedding",
        "milvus",
        "web",
        "documents",
        "scheduled_tasks",
        "heartbeat",
        "cancel_bus",
        "skills",
        "subagents",
        "async_subagents",
    ):
        if field_name in agent_config:
            values[field_name] = agent_config[field_name]

    try:
        config = AgentConfig(**values)
    except ValidationError as exc:
        raise AgentConfigError(f"Agent config validation failed: {exc}") from exc

    return config.model_copy(
        update={
            "sandbox": _normalize_sandbox_workspace(config.sandbox, config_path),
            "skills": _normalize_skill_paths(config.skills),
        }
    )


def load_graph_config(path: str | Path | None = None) -> GraphConfig:
    """Load LangGraph orchestration configuration from the merged agent YAML.

    The loader accepts a top-level logging section for shared log setup, but
    strips it before model validation so graph nodes stay isolated.
    """

    config_path = _resolve_service_config_path(path, ("orange-agent.yaml",))
    if not config_path.exists():
        raise GraphConfigError(f"Graph config file not found: {config_path}")

    try:
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise GraphConfigError(f"Graph config file is invalid YAML: {config_path}") from exc

    if raw_config is None:
        raw_config = {}
    if not isinstance(raw_config, dict):
        raise GraphConfigError("Graph config must be a YAML mapping.")

    _validate_graph_config_keys(raw_config)
    graph_values = {"nodes": raw_config.get("nodes", {})}

    try:
        return GraphConfig(**graph_values)
    except ValidationError as exc:
        raise GraphConfigError(f"Graph config validation failed: {exc}") from exc


def _validate_agent_config_keys(raw_config: dict[str, Any]) -> None:
    """Reject non-agent top-level YAML keys before model parsing."""

    allowed_keys = {"logging", "api_keys", "agent", "nodes"}
    extra_keys = sorted(key for key in raw_config if key not in allowed_keys)
    if extra_keys:
        raise AgentConfigError(
            "Agent config contains unsupported top-level keys: " + ", ".join(extra_keys)
        )


def _validate_graph_config_keys(raw_config: dict[str, Any]) -> None:
    """Reject top-level YAML keys that do not belong to agent graph config."""

    allowed_keys = {"logging", "api_keys", "agent", "nodes"}
    extra_keys = sorted(key for key in raw_config if key not in allowed_keys)
    if extra_keys:
        raise GraphConfigError(
            "Graph config contains unsupported top-level keys: " + ", ".join(extra_keys)
        )


def _normalize_sandbox_workspace(
    sandbox: AgentSandboxConfig,
    config_path: Path,
) -> AgentSandboxConfig:
    """Resolve sandbox workspace paths after the YAML path is known."""

    workspace_dir = sandbox.workspace_dir.expanduser()
    if not workspace_dir.is_absolute():
        workspace_dir = config_path.resolve().parent / workspace_dir
    return sandbox.model_copy(update={"workspace_dir": workspace_dir.resolve()})


def _normalize_skill_paths(skills: AgentSkillsConfig) -> AgentSkillsConfig:
    """Resolve configured skill source paths relative to the project root."""

    project_root = Path(__file__).resolve().parents[3]
    normalized_paths = []
    for path in skills.paths:
        resolved_path = path.expanduser()
        if not resolved_path.is_absolute():
            resolved_path = project_root / resolved_path
        normalized_paths.append(resolved_path.resolve())
    return skills.model_copy(update={"paths": normalized_paths})
