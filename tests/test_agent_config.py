from pathlib import Path

import pytest
from orange_agent.config import DEFAULT_REDIS_TTL_SECONDS, AgentConfigError, load_agent_config


def _write_config(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def test_load_agent_config_reads_provider(tmp_path: Path) -> None:
    """Verify the default provider fields are loaded and secrets stay redacted."""

    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
""",
    )

    config = load_agent_config(config_path)

    assert config.provider_name == "bailian"
    assert config.api_key.get_secret_value() == "secret-key"
    assert config.base_url == "https://example.test/v1"
    assert config.model == "fake-model"
    assert config.reasoning_effort is None
    assert config.default_user_id == "default"
    assert config.expose_thinking
    assert not config.memory.enabled
    assert not config.memory.experience.enabled
    assert config.memory.experience.extraction_history_turns == 5
    assert config.memory.experience.retry_max_lessons == 3
    assert config.memory.experience.retry_max_lesson_tokens == 20000
    assert not config.memory.prediction.write_enabled
    assert not config.memory.prediction.search_enabled
    assert config.memory.prediction.collection == "agent_memory_predictions"
    assert config.memory.prediction.max_predictions_per_fact == 3
    assert config.memory.recent_profile.enabled
    assert config.memory.recent_profile.max_items_per_session == 30
    assert config.memory.search.enabled
    assert config.memory.search.keyword_top_k == 5
    assert config.memory.search.vector_top_k == 5
    assert config.memory.search.max_subqueries == 5
    assert config.memory.search.final_selection_limit == 10
    assert config.memory.search.scope == "user_all_sessions"
    assert not config.memory.inspect.enabled
    assert not config.checkpoint.enabled
    assert config.checkpoint.max_model_messages == 20
    assert config.checkpoint.max_checkpoints_per_thread == 50
    assert config.checkpoint.prune_on_put
    assert config.memory.short_term.redis.ttl_seconds == DEFAULT_REDIS_TTL_SECONDS
    assert config.memory.short_term.single_turn_token_limit == 5000
    assert config.memory.mongodb.recent_profile_collection == "agent_recent_profile_memory"
    assert config.checkpoint.redis.ttl_seconds == DEFAULT_REDIS_TTL_SECONDS
    assert config.runtime.first_token_timeout_seconds == 120
    assert config.runtime.response_timeout_seconds == 300
    assert config.runtime.recursion_limit == 60
    assert not config.runtime.deepagents_event_debug
    assert config.runtime.deepagents_wait_debug_interval_seconds == 10.0
    assert config.runtime.web_tool_loop_guard_enabled
    assert config.runtime.web_tool_final_answer_after_rounds == 2
    assert not config.sandbox.enabled
    assert config.interpreter.enabled
    assert config.interpreter.tool_name == "eval"
    assert config.interpreter.timeout_seconds == 5.0
    assert config.interpreter.memory_limit_bytes == 67_108_864
    assert config.interpreter.max_result_chars == 4_000
    assert config.interpreter.max_ptc_calls == 64
    assert config.interpreter.capture_console
    assert config.interpreter.snapshot_between_turns
    assert config.documents.enabled
    assert config.documents.max_read_chars == 100_000
    assert config.documents.max_table_rows == 500
    assert config.documents.max_pdf_pages == 50
    assert config.skills.paths == [Path(__file__).resolve().parents[1] / "skill"]
    assert not config.web.enabled
    assert config.web.tavily_api_key is None
    assert not config.web.tavily_map_enabled
    assert not config.web.tavily_crawl_enabled
    assert config.sandbox.workspace_dir == Path(__file__).resolve().parents[1] / "orange_workspace"
    assert config.sandbox.python_executable is None
    assert config.sandbox.deno_executable is None
    assert config.sandbox.shell_enabled
    assert config.sandbox.shell_executable is None
    assert config.sandbox.shell_isolation == "auto"
    assert "secret-key" not in repr(config)


def test_load_agent_config_reads_named_multimodal_provider(tmp_path: Path) -> None:
    """Verify callers can explicitly load the Bailian multimodal provider."""

    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "text-secret-key"
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: "qwen3.7-max"
  bailian_multimodal:
    api_key: "multimodal-secret-key"
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: "qwen3.7-plus"
""",
    )

    config = load_agent_config(config_path, provider_name="bailian_multimodal")

    assert config.provider_name == "bailian_multimodal"
    assert config.api_key.get_secret_value() == "multimodal-secret-key"
    assert config.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert config.model == "qwen3.7-plus"


def test_load_agent_config_reads_persistence_settings(tmp_path: Path) -> None:
    """Verify persistence, runtime, sandbox, web, and tool settings load together."""

    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  default_user_id: "user-default"
  expose_thinking: false
  memory:
    enabled: true
    source_path: "/memories/AGENTS.md"
    namespace_prefix: "orange-agent"
    short_term:
      enabled: true
      recent_turn_limit: 3
      pending_compression_limit: 2
      single_turn_token_limit: 321
      tool_output_line_limit: 123
      tool_output_char_limit: 4567
      topic_compression_rate: 0.5
      content_compression_rate: 0.25
      min_compression_tokens: 123
      max_compressed_tokens: 456
      redis:
        key_prefix: "orange:test:memory"
        ttl_seconds: 111
    experience:
      enabled: true
      collection: "agent_experience_lessons_test"
      extraction_history_turns: 4
      lookback_days: 14
      similarity_top_k: 3
      similarity_threshold: 0.82
      retry_max_lessons: 2
      retry_max_lesson_tokens: 12345
    recent_profile:
      enabled: false
      max_items_per_session: 12
    prediction:
      write_enabled: true
      search_enabled: true
      collection: "agent_memory_predictions_test"
      max_predictions_per_fact: 2
    search:
      enabled: true
      keyword_top_k: 2
      vector_top_k: 4
      max_subqueries: 3
      final_selection_limit: 6
      scope: "user_all_sessions"
    inspect:
      enabled: true
    mongodb:
      host: "mongo.test"
      port: 27017
      username: "orange"
      password: "orange123"
      auth_source: "admin"
      database: "orange_claw"
      long_term_collection: "agent_long_term_memory_test"
      compressed_collection: "agent_compressed_memory_test"
      recent_profile_collection: "agent_recent_profile_memory_test"
  checkpoint:
    enabled: true
    max_model_messages: 12
    max_checkpoints_per_thread: null
    prune_on_put: false
    redis:
      host: "redis.test"
      port: 6379
      username: ""
      password: ""
      db: 1
      key_prefix: "orange:test"
      ttl_seconds: 222
  runtime:
    first_token_timeout_seconds: 7
    response_timeout_seconds: 9
    recursion_limit: 55
    deepagents_event_debug: true
    deepagents_wait_debug_interval_seconds: 2.5
    web_tool_loop_guard_enabled: false
    web_tool_final_answer_after_rounds: 3
  sandbox:
    enabled: true
    workspace_dir: "sandbox-workspace"
    python_enabled: true
    typescript_enabled: false
    shell_enabled: true
    python_executable: ""
    deno_executable: null
    shell_executable: ""
    shell_isolation: "auto"
    network_enabled: true
    default_timeout_seconds: 5
    max_timeout_seconds: 10
    max_output_bytes: 4096
  interpreter:
    enabled: false
    tool_name: "quick_eval"
    timeout_seconds: 2.5
    memory_limit_bytes: 1024
    max_result_chars: 256
    max_ptc_calls: 3
    capture_console: false
    snapshot_between_turns: false
  documents:
    enabled: false
    max_read_chars: 1234
    max_table_rows: 12
    max_pdf_pages: 3
  skills:
    paths:
      - "./skills-one"
      - "/tmp/orange-skills-two"
  embedding:
    api_key: ""
    base_url: ""
    model: "text-embedding-3-small"
    dimension: 1536
  milvus:
    enabled: true
    uri: "http://milvus.test:19530"
    token: ""
    database: "orange_claw"
    collection: "agent_memory_vectors"
    metric_type: "COSINE"
  web:
    enabled: true
    tavily_api_key: "tvly-test"
    search_max_results: 7
    search_topic: "news"
    extract_depth: "advanced"
    tavily_crawl_enabled: false
    tavily_map_enabled: true
    tavily_crawl_max_depth: 2
    tavily_crawl_max_breadth: 11
    tavily_crawl_limit: 12
    tavily_map_max_depth: 3
    tavily_map_max_breadth: 13
    tavily_map_limit: 14
    exa_enabled: true
    exa_api_key: "exa-test"
    exa_max_results: 9
""",
    )

    config = load_agent_config(config_path)

    assert config.default_user_id == "user-default"
    assert not config.expose_thinking
    assert config.memory.enabled
    assert config.memory.mongodb.host == "mongo.test"
    assert config.memory.mongodb.password is not None
    assert config.memory.mongodb.password.get_secret_value() == "orange123"
    assert config.memory.mongodb.long_term_collection == "agent_long_term_memory_test"
    assert config.memory.mongodb.compressed_collection == "agent_compressed_memory_test"
    assert config.memory.mongodb.recent_profile_collection == "agent_recent_profile_memory_test"
    assert config.memory.short_term.enabled
    assert config.memory.short_term.recent_turn_limit == 3
    assert config.memory.short_term.pending_compression_limit == 2
    assert config.memory.short_term.single_turn_token_limit == 321
    assert config.memory.short_term.tool_output_line_limit == 123
    assert config.memory.short_term.tool_output_char_limit == 4567
    assert config.memory.short_term.min_compression_tokens == 123
    assert config.memory.short_term.max_compressed_tokens == 456
    assert config.memory.short_term.redis.key_prefix == "orange:test:memory"
    assert config.memory.short_term.redis.ttl_seconds == 111
    assert config.memory.experience.enabled
    assert config.memory.experience.collection == "agent_experience_lessons_test"
    assert config.memory.experience.extraction_history_turns == 4
    assert config.memory.experience.lookback_days == 14
    assert config.memory.experience.similarity_top_k == 3
    assert config.memory.experience.similarity_threshold == 0.82
    assert config.memory.experience.retry_max_lessons == 2
    assert config.memory.experience.retry_max_lesson_tokens == 12345
    assert config.memory.prediction.write_enabled
    assert config.memory.prediction.search_enabled
    assert config.memory.inspect.enabled
    assert config.memory.prediction.collection == "agent_memory_predictions_test"
    assert config.memory.prediction.max_predictions_per_fact == 2
    assert not config.memory.recent_profile.enabled
    assert config.memory.recent_profile.max_items_per_session == 12
    assert config.memory.search.enabled
    assert config.memory.search.keyword_top_k == 2
    assert config.memory.search.vector_top_k == 4
    assert config.memory.search.max_subqueries == 3
    assert config.memory.search.final_selection_limit == 6
    assert config.memory.search.scope == "user_all_sessions"
    assert config.checkpoint.enabled
    assert config.checkpoint.max_model_messages == 12
    assert config.checkpoint.max_checkpoints_per_thread is None
    assert not config.checkpoint.prune_on_put
    assert config.checkpoint.redis.host == "redis.test"
    assert config.checkpoint.redis.username is None
    assert config.checkpoint.redis.password is None
    assert config.checkpoint.redis.db == 1
    assert config.checkpoint.redis.ttl_seconds == 222
    assert config.runtime.first_token_timeout_seconds == 7
    assert config.runtime.response_timeout_seconds == 9
    assert config.runtime.recursion_limit == 55
    assert config.runtime.deepagents_event_debug
    assert config.runtime.deepagents_wait_debug_interval_seconds == 2.5
    assert not config.runtime.web_tool_loop_guard_enabled
    assert config.runtime.web_tool_final_answer_after_rounds == 3
    assert config.sandbox.enabled
    assert config.sandbox.workspace_dir == config_path.parent / "sandbox-workspace"
    assert config.sandbox.python_enabled
    assert not config.sandbox.typescript_enabled
    assert config.sandbox.shell_enabled
    assert config.sandbox.python_executable is None
    assert config.sandbox.deno_executable is None
    assert config.sandbox.shell_executable is None
    assert config.sandbox.shell_isolation == "auto"
    assert config.sandbox.network_enabled
    assert config.sandbox.default_timeout_seconds == 5
    assert config.sandbox.max_timeout_seconds == 10
    assert config.sandbox.max_output_bytes == 4096
    assert not config.interpreter.enabled
    assert config.interpreter.tool_name == "quick_eval"
    assert config.interpreter.timeout_seconds == 2.5
    assert config.interpreter.memory_limit_bytes == 1024
    assert config.interpreter.max_result_chars == 256
    assert config.interpreter.max_ptc_calls == 3
    assert not config.interpreter.capture_console
    assert not config.interpreter.snapshot_between_turns
    assert not config.documents.enabled
    assert config.documents.max_read_chars == 1234
    assert config.documents.max_table_rows == 12
    assert config.documents.max_pdf_pages == 3
    assert config.skills.paths == [
        Path(__file__).resolve().parents[1] / "skills-one",
        Path("/tmp/orange-skills-two").resolve(),
    ]
    assert config.embedding.api_key is None
    assert config.embedding.base_url is None
    assert config.embedding.model == "text-embedding-3-small"
    assert config.embedding.dimension == 1536
    assert config.milvus.enabled
    assert config.milvus.uri == "http://milvus.test:19530"
    assert config.milvus.token is None
    assert config.milvus.database == "orange_claw"
    assert config.milvus.collection == "agent_memory_vectors"
    assert config.web.enabled
    assert config.web.tavily_api_key is not None
    assert config.web.tavily_api_key.get_secret_value() == "tvly-test"
    assert config.web.search_max_results == 7
    assert config.web.search_topic == "news"
    assert config.web.extract_depth == "advanced"
    assert not config.web.tavily_crawl_enabled
    assert config.web.tavily_map_enabled
    assert config.web.tavily_crawl_max_depth == 2
    assert config.web.tavily_crawl_max_breadth == 11
    assert config.web.tavily_crawl_limit == 12
    assert config.web.tavily_map_max_depth == 3
    assert config.web.tavily_map_max_breadth == 13
    assert config.web.tavily_map_limit == 14
    assert config.web.exa_enabled
    assert config.web.exa_api_key is not None
    assert config.web.exa_api_key.get_secret_value() == "exa-test"
    assert config.web.exa_max_results == 9


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ("memory:\n    source_path: ''", "source_path"),
        ("memory:\n    mongodb:\n      port: 70000", "port"),
        ("memory:\n    mongodb:\n      database: ''", "database"),
        ("memory:\n    mongodb:\n      long_term_collection: ''", "long_term_collection"),
        ("memory:\n    mongodb:\n      compressed_collection: ''", "compressed_collection"),
        (
            "memory:\n    mongodb:\n      recent_profile_collection: ''",
            "recent_profile_collection",
        ),
        ("checkpoint:\n    redis:\n      key_prefix: ''", "key_prefix"),
        ("checkpoint:\n    redis:\n      ttl_seconds: 0", "ttl_seconds"),
        ("checkpoint:\n    max_model_messages: 0", "max_model_messages"),
        ("checkpoint:\n    max_checkpoints_per_thread: 0", "max_checkpoints_per_thread"),
        ("checkpoint:\n    redis:\n      port: 0", "port"),
        (
            "runtime:\n    first_token_timeout_seconds: 10\n    response_timeout_seconds: 5",
            "first_token_timeout_seconds",
        ),
        ("runtime:\n    first_token_timeout_seconds: 0", "first_token_timeout_seconds"),
        ("runtime:\n    response_timeout_seconds: 0", "response_timeout_seconds"),
        ("runtime:\n    recursion_limit: 0", "recursion_limit"),
        (
            "runtime:\n    deepagents_wait_debug_interval_seconds: 0",
            "deepagents_wait_debug_interval_seconds",
        ),
        (
            "runtime:\n    web_tool_final_answer_after_rounds: 0",
            "web_tool_final_answer_after_rounds",
        ),
        ("memory:\n    short_term:\n      recent_turn_limit: 0", "recent_turn_limit"),
        (
            "memory:\n    short_term:\n      pending_compression_limit: 0",
            "pending_compression_limit",
        ),
        ("memory:\n    short_term:\n      single_turn_token_limit: 0", "single_turn_token_limit"),
        ("memory:\n    short_term:\n      tool_output_line_limit: 0", "tool_output_line_limit"),
        ("memory:\n    short_term:\n      tool_output_char_limit: 0", "tool_output_char_limit"),
        ("memory:\n    short_term:\n      topic_compression_rate: 0", "topic_compression_rate"),
        ("memory:\n    short_term:\n      content_compression_rate: 2", "content_compression_rate"),
        ("memory:\n    short_term:\n      min_compression_tokens: 0", "min_compression_tokens"),
        ("memory:\n    short_term:\n      max_compressed_tokens: -1", "max_compressed_tokens"),
        ("memory:\n    short_term:\n      redis:\n        key_prefix: ''", "key_prefix"),
        ("memory:\n    short_term:\n      redis:\n        ttl_seconds: 0", "ttl_seconds"),
        ("memory:\n    experience:\n      collection: ''", "collection"),
        (
            "memory:\n    experience:\n      extraction_history_turns: 0",
            "extraction_history_turns",
        ),
        ("memory:\n    experience:\n      lookback_days: 0", "lookback_days"),
        ("memory:\n    experience:\n      similarity_top_k: 0", "similarity_top_k"),
        ("memory:\n    experience:\n      similarity_threshold: -0.1", "similarity_threshold"),
        ("memory:\n    experience:\n      similarity_threshold: 1.1", "similarity_threshold"),
        ("memory:\n    experience:\n      retry_max_lessons: 0", "retry_max_lessons"),
        (
            "memory:\n    experience:\n      retry_max_lesson_tokens: 0",
            "retry_max_lesson_tokens",
        ),
        ("memory:\n    prediction:\n      collection: ''", "collection"),
        (
            "memory:\n    prediction:\n      max_predictions_per_fact: 0",
            "max_predictions_per_fact",
        ),
        (
            "memory:\n    recent_profile:\n      max_items_per_session: 0",
            "max_items_per_session",
        ),
        ("memory:\n    search:\n      keyword_top_k: 0", "keyword_top_k"),
        ("memory:\n    search:\n      vector_top_k: 0", "vector_top_k"),
        ("memory:\n    search:\n      max_subqueries: 0", "max_subqueries"),
        ("memory:\n    search:\n      final_selection_limit: 0", "final_selection_limit"),
        ("memory:\n    search:\n      scope: 'session_only'", "scope"),
        ("embedding:\n    dimension: 0", "dimension"),
        ("embedding:\n    model: ''", "model"),
        ("milvus:\n    uri: ''", "uri"),
        ("milvus:\n    database: ''", "database"),
        ("milvus:\n    collection: ''", "collection"),
        ("web:\n    enabled: true\n    tavily_api_key: ''", "tavily_api_key"),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n    search_max_results: 0",
            "search_max_results",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n    search_topic: 'video'",
            "search_topic",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n    extract_depth: 'deep'",
            "extract_depth",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n"
            "    tavily_crawl_max_depth: 0",
            "tavily_crawl_max_depth",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n"
            "    tavily_crawl_max_breadth: 0",
            "tavily_crawl_max_breadth",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n"
            "    tavily_crawl_limit: 0",
            "tavily_crawl_limit",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n"
            "    tavily_map_max_depth: 0",
            "tavily_map_max_depth",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n"
            "    tavily_map_max_breadth: 0",
            "tavily_map_max_breadth",
        ),
        (
            "web:\n    enabled: true\n    tavily_api_key: 'tvly-test'\n"
            "    tavily_map_limit: 0",
            "tavily_map_limit",
        ),
        ("web:\n    exa_enabled: true\n    exa_api_key: ''", "exa_api_key"),
        (
            "web:\n    exa_enabled: true\n    exa_api_key: 'exa-test'\n"
            "    exa_max_results: 0",
            "exa_max_results",
        ),
        ("sandbox:\n    workspace_dir: ''", "workspace_dir"),
        ("sandbox:\n    default_timeout_seconds: 0", "default_timeout_seconds"),
        ("sandbox:\n    max_timeout_seconds: 0", "max_timeout_seconds"),
        (
            "sandbox:\n    default_timeout_seconds: 20\n    max_timeout_seconds: 10",
            "default_timeout_seconds",
        ),
        ("sandbox:\n    max_output_bytes: 0", "max_output_bytes"),
        ("sandbox:\n    shell_isolation: 'none'", "shell_isolation"),
        ("interpreter:\n    tool_name: ''", "tool_name"),
        ("interpreter:\n    timeout_seconds: 0", "timeout_seconds"),
        ("interpreter:\n    memory_limit_bytes: 0", "memory_limit_bytes"),
        ("interpreter:\n    max_result_chars: 0", "max_result_chars"),
        ("interpreter:\n    max_ptc_calls: -1", "max_ptc_calls"),
        ("documents:\n    max_read_chars: 0", "max_read_chars"),
        ("documents:\n    max_table_rows: 0", "max_table_rows"),
        ("documents:\n    max_pdf_pages: 0", "max_pdf_pages"),
        ("skills:\n    paths:\n      - ''", "paths"),
    ],
)
def test_load_agent_config_rejects_invalid_persistence_fields(
    tmp_path: Path,
    body: str,
    field: str,
) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        f"""
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  {body}
""",
    )

    with pytest.raises(AgentConfigError, match=field):
        load_agent_config(config_path)


def test_load_agent_config_allows_null_redis_ttls(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  memory:
    short_term:
      redis:
        ttl_seconds: null
  checkpoint:
    redis:
      ttl_seconds: null
""",
    )

    config = load_agent_config(config_path)

    assert config.memory.short_term.redis.ttl_seconds is None
    assert config.checkpoint.redis.ttl_seconds is None


def test_load_agent_config_allows_empty_web_key_when_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  web:
    enabled: false
    tavily_api_key: ""
""",
    )

    config = load_agent_config(config_path)

    assert not config.web.enabled
    assert config.web.tavily_api_key is None


def test_load_agent_config_allows_empty_exa_key_when_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  web:
    exa_enabled: false
    exa_api_key: ""
""",
    )

    config = load_agent_config(config_path)

    assert not config.web.exa_enabled
    assert config.web.exa_api_key is None


def test_load_agent_config_allows_empty_skill_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "config" / "orange-claw.yaml"
    config_path.parent.mkdir()
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  skills:
    paths: []
""",
    )

    config = load_agent_config(config_path)

    assert config.skills.paths == []


def test_load_agent_config_resolves_skill_paths_from_project_root(tmp_path: Path) -> None:
    config_path = tmp_path / "config" / "orange-claw.yaml"
    config_path.parent.mkdir()
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  skills:
    paths:
      - "./skill"
      - "/tmp/orange-extra-skills"
""",
    )

    config = load_agent_config(config_path)

    assert config.skills.paths == [
        Path(__file__).resolve().parents[1] / "skill",
        Path("/tmp/orange-extra-skills").resolve(),
    ]


def test_default_config_documents_expose_thinking() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "expose_thinking: true" in text
    assert "不会暴露模型原始思考过程" in text


def test_default_config_documents_deepagents_event_debug() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "deepagents_event_debug: false" in text
    assert "DeepAgents astream_events 的分类增强事件摘要" in text
    assert "false 只打印关键链路节点" in text
    assert "true 额外打印每个事件" in text
    assert "recursion_limit: 60" in text
    assert "默认 60" in text
    assert "LangGraph 单次运行递归步数上限" in text
    assert "deepagents_wait_debug_interval_seconds: 10.0" in text
    assert "只影响“仍在等待事件”诊断频率" in text
    assert "web_tool_loop_guard_enabled: true" in text
    assert "false 表示不干预工具循环" in text
    assert "web_tool_final_answer_after_rounds: 2" in text
    assert "必须 >= 1" in text


def test_default_config_documents_web_tools() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "web:" in text
    assert "Web 研究工具配置" in text
    assert "enabled: true" in text
    assert "tavily_api_key:" in text
    assert "空字符串表示未配置" in text
    assert "general、news、finance" in text
    assert "basic、advanced" in text
    assert "tavily_crawl_enabled: false" in text
    assert "tavily_map_enabled: false" in text
    assert "tavily_crawl_max_depth: 1" in text
    assert "tavily_crawl_max_breadth: 20" in text
    assert "tavily_crawl_limit: 50" in text
    assert "tavily_map_max_depth: 1" in text
    assert "tavily_map_max_breadth: 20" in text
    assert "tavily_map_limit: 50" in text
    assert "exa_enabled: false" in text
    assert "exa_api_key:" in text
    assert "exa_max_results: 5" in text
    assert "不能为空或 null" in text


def test_default_config_documents_document_tools() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "documents:" in text
    assert "read_document、write_document、edit_document" in text
    assert "max_read_chars: 100000" in text
    assert "max_table_rows: 500" in text
    assert "max_pdf_pages: 50" in text
    assert "不能为空或 null" in text


def test_default_config_documents_short_term_turn_limit() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "single_turn_token_limit: 5000" in text
    assert "单条对话轮次写入 Redis 前的近似 token 上限" in text
    assert "入队前超大 turn 的工具输出再压缩" in text


def test_default_config_documents_skills() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "skills:" in text
    assert "DeepAgents skill" in text
    assert "paths:" in text
    assert "./skill" in text
    assert "相对路径按项目根目录解析" in text
    assert "空列表 [] 表示禁用 skill 加载" in text
    assert "空字符串非法" in text


def test_default_config_documents_memory_search() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "search:" in text
    assert "memory_search" in text
    assert "keyword_top_k: 5" in text
    assert "vector_top_k: 5" in text
    assert "max_subqueries: 5" in text
    assert "final_selection_limit: 10" in text
    assert 'scope: "user_all_sessions"' in text
    assert "当前仅支持 user_all_sessions" in text


def test_default_config_documents_memory_inspect() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "inspect:" in text
    assert "long_term_memory_manager" in text
    assert "只读查看工具" in text
    assert "enabled: true" in text


def test_default_config_documents_interpreter() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-claw.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "interpreter:" in text
    assert "CodeInterpreterMiddleware" in text
    assert "tool_name: \"eval\"" in text
    assert "timeout_seconds: 5.0" in text
    assert "memory_limit_bytes: 67108864" in text
    assert "max_result_chars: 4000" in text
    assert "max_ptc_calls: 64" in text
    assert "不开放原生文件系统或 shell" in text


def test_load_agent_config_reads_explicit_reasoning_effort(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "gpt-5.5"
    reasoning_effort: "high"
""",
    )

    config = load_agent_config(config_path)

    assert config.model == "gpt-5.5"
    assert config.reasoning_effort == "high"


def test_load_agent_config_splits_legacy_model_reasoning_effort(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "gpt-5.5 high"
""",
    )

    config = load_agent_config(config_path)

    assert config.model == "gpt-5.5"
    assert config.reasoning_effort == "high"


def test_load_agent_config_rejects_invalid_reasoning_effort(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "gpt-5.5"
    reasoning_effort: "maximum"
""",
    )

    with pytest.raises(AgentConfigError, match="reasoning_effort"):
        load_agent_config(config_path)


def test_load_agent_config_rejects_missing_provider(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(config_path, "api_keys: {}\n")

    with pytest.raises(AgentConfigError, match="missing"):
        load_agent_config(config_path, provider_name="gpt1")


@pytest.mark.parametrize("field_name", ["api_key", "base_url", "model"])
def test_load_agent_config_rejects_empty_required_fields(
    tmp_path: Path,
    field_name: str,
) -> None:
    provider = {
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
    }
    provider[field_name] = ""
    config_path = tmp_path / "orange-claw.yaml"
    _write_config(
        config_path,
        "\n".join(
            [
                "api_keys:",
                "  bailian:",
                f"    api_key: {provider['api_key']!r}",
                f"    base_url: {provider['base_url']!r}",
                f"    model: {provider['model']!r}",
            ]
        ),
    )

    with pytest.raises(AgentConfigError, match=field_name):
        load_agent_config(config_path)
