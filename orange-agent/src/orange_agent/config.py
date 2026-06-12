"""Configuration models and loaders for Orange Agent."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, ValidationError, field_validator, model_validator

DEFAULT_REDIS_TTL_SECONDS = 15 * 24 * 60 * 60
DEFAULT_COMPLIANCE_BLOCKED_RESPONSE = "orange无法回复这个问题"


class AgentConfigError(RuntimeError):
    """Raised when agent model configuration is missing or invalid."""


class GraphConfigError(RuntimeError):
    """Raised when LangGraph orchestration configuration is missing or invalid."""


def _strip_required(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("Value must not be empty.")
    return value


class MongoMemoryConfig(BaseModel):
    """MongoDB connection details for long-term agent memory."""

    host: str = Field(default="10.88.7.104", min_length=1)
    port: int = Field(default=27017, ge=1, le=65535)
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

    @field_validator(
        "host",
        "auth_source",
        "database",
        "long_term_collection",
        "compressed_collection",
        "recent_profile_collection",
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

    enabled: bool = False
    recent_turn_limit: int = Field(default=20, ge=1)
    pending_compression_limit: int = Field(default=10, ge=1)
    single_turn_token_limit: int = Field(default=5000, ge=1)
    tool_output_line_limit: int = Field(default=200, ge=1)
    tool_output_char_limit: int = Field(default=8000, ge=1)
    topic_compression_rate: float = Field(default=0.3, gt=0, le=1)
    content_compression_rate: float = Field(default=0.5, gt=0, le=1)
    min_compression_tokens: int = Field(default=500, ge=1)
    max_compressed_tokens: int = Field(default=8000, ge=1)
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

    @field_validator("collection")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _strip_required(value)


class RecentProfileMemoryConfig(BaseModel):
    """Session-scoped structured recent user profile memory settings."""

    enabled: bool = True
    max_items_per_session: int = Field(default=30, gt=0)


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


class AgentMemoryConfig(BaseModel):
    """Long-term memory settings for the agent runtime."""

    enabled: bool = False
    source_path: str = Field(default="/memories/AGENTS.md", min_length=1)
    namespace_prefix: str = Field(default="orange-agent", min_length=1)
    mongodb: MongoMemoryConfig = Field(default_factory=MongoMemoryConfig)
    short_term: ShortTermMemoryConfig = Field(default_factory=ShortTermMemoryConfig)
    experience: ExperienceMemoryConfig = Field(default_factory=ExperienceMemoryConfig)
    recent_profile: RecentProfileMemoryConfig = Field(default_factory=RecentProfileMemoryConfig)
    prediction: MemoryPredictionConfig = Field(default_factory=MemoryPredictionConfig)
    search: MemorySearchConfig = Field(default_factory=MemorySearchConfig)
    inspect: MemoryInspectConfig = Field(default_factory=MemoryInspectConfig)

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
    response_timeout_seconds: float = Field(default=300.0, gt=0)
    recursion_limit: int = Field(default=60, ge=1)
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


class AgentSandboxConfig(BaseModel):
    """Local script sandbox settings for DeepAgents execute support."""

    enabled: bool = False
    workspace_dir: Path = Field(default_factory=lambda: default_workspace_dir())
    python_enabled: bool = True
    typescript_enabled: bool = True
    shell_enabled: bool = True
    python_executable: str | None = None
    deno_executable: str | None = None
    shell_executable: str | None = None
    shell_isolation: Literal["auto"] = "auto"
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

    @model_validator(mode="after")
    def _validate_limits(self) -> "AgentSandboxConfig":
        """Ensure default timeouts cannot exceed the per-command cap."""

        if self.default_timeout_seconds > self.max_timeout_seconds:
            raise ValueError("default_timeout_seconds must not exceed max_timeout_seconds.")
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


class AgentWebConfig(BaseModel):
    """Official web research tool settings for Tavily and Exa integrations."""

    enabled: bool = False
    tavily_api_key: SecretStr | None = None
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
        """Require explicit API keys before registering enabled web provider tools."""

        if self.enabled and self.tavily_api_key is None:
            raise ValueError("tavily_api_key is required when agent.web.enabled is true.")
        if self.exa_enabled and self.exa_api_key is None:
            raise ValueError("exa_api_key is required when agent.web.exa_enabled is true.")
        return self


class AgentDocumentsConfig(BaseModel):
    """Workspace-scoped document tool settings for agent file parsing and generation."""

    enabled: bool = True
    max_read_chars: int = Field(default=100_000, gt=0)
    max_table_rows: int = Field(default=500, gt=0)
    max_pdf_pages: int = Field(default=50, gt=0)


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


class ComplianceReviewNodeConfig(BaseModel):
    """LLM-backed compliance review node settings for user input routing."""

    enabled: bool = False
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    sensitive_words: list[str] = Field(default_factory=list)
    blocked_response: str = DEFAULT_COMPLIANCE_BLOCKED_RESPONSE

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


class LongTermMemoryLoadNodeConfig(BaseModel):
    """LLM-backed long-term memory loading node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    recent_profile_limit: int = Field(default=30, gt=0)
    compressed_memory_limit: int = Field(default=3, ge=0)
    experience_lesson_limit: int = Field(default=3, ge=0)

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
        """Return whether the node has enough LLM settings to organize memories."""

        return self.model is not None and self.url is not None and self.api_key is not None


class ShortTermMemoryLoadNodeConfig(BaseModel):
    """Outer-graph short-term memory loading node settings."""

    enabled: bool = True


class QueryRewriteNodeConfig(BaseModel):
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


class IntentSplitNodeConfig(BaseModel):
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


class IntentMemoryRecallNodeConfig(BaseModel):
    """LLM-backed intent memory recall node settings."""

    enabled: bool = True
    model: str | None = None
    address: str | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    context_window: int = Field(default=4096, gt=0)
    top_k: int = Field(default=5, gt=0)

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


class MessageContextComposeNodeConfig(BaseModel):
    """Deterministic message context composition node settings."""

    enabled: bool = True
    include_short_term_history: bool = False
    short_term_summary_limit: int = Field(default=3, ge=0)
    context_char_limit: int = Field(default=12_000, gt=0)


class DeepAgentsNodeConfig(BaseModel):
    """Core DeepAgents node invocation diagnostics settings."""

    context_log_enabled: bool = True


class GraphNodesConfig(BaseModel):
    """Configuration for optional LangGraph orchestration nodes."""

    compliance_review: ComplianceReviewNodeConfig = Field(
        default_factory=ComplianceReviewNodeConfig
    )
    short_term_memory_load: ShortTermMemoryLoadNodeConfig = Field(
        default_factory=ShortTermMemoryLoadNodeConfig
    )
    long_term_memory_load: LongTermMemoryLoadNodeConfig = Field(
        default_factory=LongTermMemoryLoadNodeConfig
    )
    query_rewrite: QueryRewriteNodeConfig = Field(default_factory=QueryRewriteNodeConfig)
    intent_split: IntentSplitNodeConfig = Field(default_factory=IntentSplitNodeConfig)
    intent_memory_recall: IntentMemoryRecallNodeConfig = Field(
        default_factory=IntentMemoryRecallNodeConfig
    )
    message_context_compose: MessageContextComposeNodeConfig = Field(
        default_factory=MessageContextComposeNodeConfig
    )
    deepagents: DeepAgentsNodeConfig = Field(default_factory=DeepAgentsNodeConfig)


class GraphConfig(BaseModel):
    """Top-level LangGraph orchestration configuration."""

    nodes: GraphNodesConfig = Field(default_factory=GraphNodesConfig)


class AgentConfig(BaseModel):
    """Configuration for building an agent runtime."""

    provider_name: str = Field(
        default="bailian",
        min_length=1,
        description="Provider entry under api_keys in config/orange-claw.yaml.",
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
    default_user_id: str = Field(
        default="default",
        min_length=1,
        description="Default user identifier for clients that need one.",
    )
    expose_thinking: bool = Field(
        default=True,
        description="Expose sanitized planning and progress trace events, not raw reasoning.",
    )
    memory: AgentMemoryConfig = Field(default_factory=AgentMemoryConfig)
    checkpoint: AgentCheckpointConfig = Field(default_factory=AgentCheckpointConfig)
    runtime: AgentRuntimeConfig = Field(default_factory=AgentRuntimeConfig)
    sandbox: AgentSandboxConfig = Field(default_factory=AgentSandboxConfig)
    interpreter: AgentInterpreterConfig = Field(default_factory=AgentInterpreterConfig)
    embedding: AgentEmbeddingConfig = Field(default_factory=AgentEmbeddingConfig)
    milvus: AgentMilvusConfig = Field(default_factory=AgentMilvusConfig)
    web: AgentWebConfig = Field(default_factory=AgentWebConfig)
    documents: AgentDocumentsConfig = Field(default_factory=AgentDocumentsConfig)
    skills: AgentSkillsConfig = Field(default_factory=AgentSkillsConfig)

    @field_validator("default_user_id")
    @classmethod
    def _validate_default_user_id(cls, value: str) -> str:
        return _strip_required(value)


def default_config_path() -> Path:
    """Return the repository default config path."""

    return Path(__file__).resolve().parents[3] / "config" / "orange-claw.yaml"


def default_graph_config_path() -> Path:
    """Return the repository default LangGraph orchestration config path."""

    return Path(__file__).resolve().parents[3] / "config" / "graph-config.yaml"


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
    """Load a selected agent provider configuration from orange-claw YAML."""

    config_path = Path(path) if path is not None else default_config_path()
    if not config_path.exists():
        raise AgentConfigError(f"Agent config file not found: {config_path}")

    try:
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise AgentConfigError(f"Agent config file is invalid YAML: {config_path}") from exc

    if not isinstance(raw_config, dict):
        raise AgentConfigError("Agent config must be a YAML mapping.")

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

    for field_name in (
        "default_user_id",
        "expose_thinking",
        "memory",
        "checkpoint",
        "runtime",
        "sandbox",
        "interpreter",
        "embedding",
        "milvus",
        "web",
        "documents",
        "skills",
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
    """Load LangGraph orchestration configuration from graph-config YAML."""

    config_path = Path(path) if path is not None else default_graph_config_path()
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

    try:
        return GraphConfig(**raw_config)
    except ValidationError as exc:
        raise GraphConfigError(f"Graph config validation failed: {exc}") from exc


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
