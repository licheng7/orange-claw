from pathlib import Path

import pytest
from orange_agent.config import (
    DEFAULT_REDIS_TTL_SECONDS,
    AgentConfigError,
    GraphConfigError,
    default_config_path,
    default_graph_config_path,
    load_agent_config,
    load_graph_config,
)


def _write_config(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def test_default_agent_config_path_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify default agent config discovery works when only templates are published."""

    module_file = tmp_path / "orange-agent" / "src" / "orange_agent" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    template_path = tmp_path / "config" / "templates" / "orange-agent.yaml"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("api_keys: {}\n", encoding="utf-8")
    monkeypatch.setattr("orange_agent.config.__file__", str(module_file))

    assert default_config_path() == template_path


def test_default_graph_config_path_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify graph config discovery uses the agent template."""

    module_file = tmp_path / "orange-agent" / "src" / "orange_agent" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    template_path = tmp_path / "config" / "templates" / "orange-agent.yaml"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("nodes: {}\n", encoding="utf-8")
    monkeypatch.setattr("orange_agent.config.__file__", str(module_file))

    assert default_graph_config_path() == template_path


def test_default_graph_config_path_uses_agent_config_when_local_file_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify graph defaults read nodes from the service's agent config file."""

    module_file = tmp_path / "orange-agent" / "src" / "orange_agent" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    config_path = tmp_path / "config" / "orange-agent.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("nodes: {}\n", encoding="utf-8")
    monkeypatch.setattr("orange_agent.config.__file__", str(module_file))

    assert default_graph_config_path() == config_path


def test_load_agent_config_reads_provider(tmp_path: Path) -> None:
    """Verify the default provider fields are loaded and secrets stay redacted."""

    config_path = tmp_path / "orange-agent.yaml"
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
    assert config.expose_thinking
    assert config.expose_reasoning
    assert not config.memory.enabled
    assert not config.memory.experience.enabled
    assert config.memory.experience.extraction_history_turns == 5
    assert config.memory.experience.retry_max_lessons == 3
    assert config.memory.experience.retry_max_lesson_tokens == 20000
    assert config.memory.experience.llm_timeout_seconds == 45.0
    assert config.memory.long_term_update.llm_timeout_seconds == 45.0
    assert not config.memory.prediction.write_enabled
    assert not config.memory.prediction.search_enabled
    assert config.memory.prediction.collection == "agent_memory_predictions"
    assert config.memory.prediction.max_predictions_per_fact == 3
    assert config.memory.conflict_resolution.enabled
    assert config.memory.conflict_resolution.fact_top_k == 5
    assert config.memory.conflict_resolution.prediction_top_k == 5
    assert config.memory.conflict_resolution.llm_timeout_seconds == 8.0
    assert config.memory.conflict_resolution.delete_mode == "soft_then_physical"
    assert config.memory.source_path == "config/ORANGE-AGENT.md"
    assert config.memory.post_turn_jobs.enabled
    assert config.memory.post_turn_jobs.kafka.enabled is False
    assert config.memory.post_turn_jobs.kafka.partitions == 32
    assert config.memory.post_turn_jobs.kafka.topic == "orange-claw.agent.post-turn"
    assert config.memory.post_turn_jobs.kafka.dead_letter_topic == "orange-claw.agent.post-turn.dlq"
    assert config.memory.post_turn_jobs.kafka.consumer_group == "orange-agent-post-turn"
    assert config.memory.recent_profile.enabled
    assert config.memory.recent_profile.max_items_per_session == 30
    assert not config.memory.onboarding_normalization.enabled
    assert config.memory.onboarding_normalization.model is None
    assert config.memory.onboarding_normalization.url is None
    assert config.memory.onboarding_normalization.api_key is None
    assert config.memory.onboarding_normalization.context_window == 4096
    assert config.memory.onboarding_normalization.timeout_seconds == 5.0
    assert config.memory.mongodb.timeout_seconds == 5.0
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
    assert config.memory.short_term.llm_timeout_seconds == 8.0
    assert config.memory.mongodb.recent_profile_collection == "agent_recent_profile_memory"
    assert config.checkpoint.redis.ttl_seconds == DEFAULT_REDIS_TTL_SECONDS
    assert config.runtime.first_token_timeout_seconds == 120
    assert config.runtime.response_timeout_seconds == 900
    assert config.runtime.recursion_limit == 100
    assert not config.runtime.deepagents_event_debug
    assert config.runtime.deepagents_wait_debug_interval_seconds == 10.0
    assert config.runtime.web_tool_loop_guard_enabled
    assert config.runtime.web_tool_final_answer_after_rounds == 2
    assert config.hooks.enabled
    assert not config.hooks.hook_errors_fail_closed
    assert config.hooks.user_prompt_submit_enabled
    assert config.hooks.max_user_prompt_chars is None
    assert not config.hooks.sensitive_prompt_block_enabled
    assert config.hooks.pre_tool_use_enabled
    assert config.hooks.pre_tool_blocked_tool_names == []
    assert config.hooks.pre_tool_block_local_urls
    assert config.hooks.pre_tool_blocked_hosts == []
    assert config.hooks.post_tool_use_enabled
    assert config.hooks.post_tool_output_max_chars == 20_000
    assert config.hooks.before_final_answer_enabled
    assert config.hooks.post_turn_enabled
    assert not config.sandbox.enabled
    assert config.interpreter.enabled
    assert config.interpreter.tool_name == "eval"
    assert config.interpreter.timeout_seconds == 5.0
    assert config.interpreter.memory_limit_bytes == 67_108_864
    assert config.interpreter.max_result_chars == 4_000
    assert config.interpreter.max_ptc_calls == 64
    assert config.interpreter.capture_console
    assert config.interpreter.snapshot_between_turns
    assert config.embedding.timeout_seconds == 10.0
    assert config.milvus.timeout_seconds == 5.0
    assert config.documents.enabled
    assert config.documents.max_read_chars == 100_000
    assert config.documents.max_table_rows == 500
    assert config.documents.max_pdf_pages == 50
    assert config.heartbeat.enabled
    assert config.heartbeat.max_records == 50
    assert config.heartbeat.model is None
    assert config.heartbeat.base_url is None
    assert config.heartbeat.api_key is None
    assert config.heartbeat.timeout_seconds == 30.0
    assert not config.cancel_bus.enabled
    assert config.cancel_bus.host == "10.88.7.104"
    assert config.cancel_bus.port == 6379
    assert config.cancel_bus.channel == "orange-claw:agent:cancel"
    assert config.skills.paths == [Path(__file__).resolve().parents[1] / "skill"]
    assert config.subagents.enabled
    assert config.subagents.general_purpose_enabled
    assert config.subagents.branch_task_enabled
    assert config.subagents.branch_task_max_model_calls == 12
    assert config.subagents.task_timeout_seconds == 300.0
    assert config.subagents.task_retry_attempts == 1
    assert config.subagents.definitions == []
    assert not config.web.enabled
    assert config.web.provider == "bailian"
    assert config.web.tavily_api_key is None
    assert not config.web.tavily_map_enabled
    assert not config.web.tavily_crawl_enabled
    assert config.sandbox.workspace_dir == Path(__file__).resolve().parents[1] / "orange_workspace"
    assert config.sandbox.python_executable is None
    assert config.sandbox.deno_executable is None
    assert config.sandbox.shell_enabled
    assert config.sandbox.safe_script_fast_lane_enabled
    assert config.sandbox.safe_shell_allowlist_enabled
    assert config.sandbox.safe_shell_command_allowlist == [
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
    assert config.sandbox.shell_executable is None
    assert config.sandbox.shell_isolation == "process"
    assert not config.shell_audit.enabled
    assert config.shell_audit.model is None
    assert config.shell_audit.url is None
    assert config.shell_audit.api_key is None
    assert config.shell_audit.context_window == 4096
    assert config.shell_audit.timeout_seconds == 10.0
    assert config.memory.source_path == "config/ORANGE-AGENT.md"
    assert "secret-key" not in repr(config)


def test_load_agent_config_defaults_memory_source_path(tmp_path: Path) -> None:
    """Verify the agent memory default points to the local markdown source."""

    config_path = tmp_path / "orange-agent.yaml"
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

    assert config.memory.source_path == "config/ORANGE-AGENT.md"


def test_load_agent_config_rejects_foreign_top_level_keys(tmp_path: Path) -> None:
    """Verify agent config refuses repository-wide template leftovers."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
gateway:
  enabled: true
""",
    )

    with pytest.raises(AgentConfigError, match="gateway"):
        load_agent_config(config_path)


def test_load_agent_config_reads_named_multimodal_provider(tmp_path: Path) -> None:
    """Verify callers can explicitly load the Bailian multimodal provider."""

    config_path = tmp_path / "orange-agent.yaml"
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


def test_load_graph_config_uses_longer_non_deepagents_node_timeouts() -> None:
    """Verify non-DeepAgents graph nodes default to 120s while DeepAgents stays 900s."""

    config = load_graph_config()
    nodes = config.nodes

    assert nodes.compliance_review.timeout_seconds == 120
    assert nodes.attachment_parse.timeout_seconds == 120
    assert nodes.short_term_memory_load.timeout_seconds == 120
    assert nodes.long_term_memory_load.timeout_seconds == 120
    assert nodes.query_rewrite.timeout_seconds == 120
    assert nodes.intent_split.timeout_seconds == 120
    assert nodes.intent_memory_recall.timeout_seconds == 120
    assert nodes.current_task_contract.timeout_seconds == 120
    assert nodes.current_task_contract_gate.timeout_seconds == 120
    assert nodes.message_context_compose.timeout_seconds == 120
    assert nodes.deepagents.timeout_seconds == 900


def test_load_graph_config_rejects_foreign_top_level_keys(tmp_path: Path) -> None:
    """Verify graph config rejects top-level sections owned by other modules."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
logging:
  log_dir: "log"
nodes: {}
gateway:
  agent_url: "http://gateway.test"
""",
    )

    with pytest.raises(GraphConfigError, match="gateway"):
        load_graph_config(config_path)


def test_load_agent_config_rejects_legacy_default_user_id_field(tmp_path: Path) -> None:
    """Verify the removed agent.default_user_id field now fails fast."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  default_user_id: "legacy-user"
""",
    )

    with pytest.raises(AgentConfigError, match="default_user_id"):
        load_agent_config(config_path)


def test_load_graph_config_reads_bak_graph_config(tmp_path: Path) -> None:
    """Verify the archived graph config copy still loads for regression checks."""

    config_path = tmp_path / "graph-config.yaml.bak"
    _write_config(
        config_path,
        """
nodes:
  deepagents:
    timeout_seconds: 901
""",
    )

    config = load_graph_config(config_path)

    assert config.nodes.deepagents.timeout_seconds == 901


def test_load_agent_config_reads_persistence_settings(tmp_path: Path) -> None:
    """Verify persistence, runtime, sandbox, web, and tool settings load together."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  expose_thinking: false
  memory:
    enabled: true
    source_path: "config/ORANGE-AGENT.md"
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
      llm_timeout_seconds: 6.5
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
      llm_timeout_seconds: 17.5
    long_term_update:
      llm_timeout_seconds: 12.5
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
    onboarding_normalization:
      enabled: true
      model: "normalize-model"
      url: "https://normalize.example.test/v1"
      api_key: "normalize-key"
      context_window: 1024
      timeout_seconds: 1.5
    mongodb:
      host: "mongo.test"
      port: 27017
      timeout_seconds: 4.25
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
    safe_script_fast_lane_enabled: false
    safe_shell_allowlist_enabled: false
    safe_shell_command_allowlist:
      - "pwd"
      - "ls"
    python_executable: ""
    deno_executable: null
    shell_executable: ""
    shell_isolation: "process"
    network_enabled: true
    default_timeout_seconds: 5
    max_timeout_seconds: 10
    max_output_bytes: 4096
  shell_audit:
    enabled: true
    model: "audit-model"
    url: "https://audit.example.test/v1"
    api_key: "audit-key"
    context_window: 2048
    timeout_seconds: 3.5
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
  heartbeat:
    enabled: true
    max_records: 12
    model: ""
    base_url: null
    api_key: ""
    timeout_seconds: 4.5
  cancel_bus:
    enabled: true
    host: "redis-cancel.test"
    port: 6380
    username: ""
    password: ""
    db: 2
    channel: "agent-cancel-events"
  skills:
    paths:
      - "./skills-one"
      - "/tmp/orange-skills-two"
  embedding:
    api_key: ""
    base_url: ""
    model: "text-embedding-3-small"
    dimension: 1536
    timeout_seconds: 6.5
  milvus:
    enabled: true
    uri: "http://milvus.test:19530"
    timeout_seconds: 7.5
    token: ""
    database: "orange_claw"
    collection: "agent_memory_vectors"
    metric_type: "COSINE"
  web:
    enabled: true
    provider: "tavily"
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
    assert config.memory.short_term.llm_timeout_seconds == 6.5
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
    assert config.memory.experience.llm_timeout_seconds == 17.5
    assert config.memory.long_term_update.llm_timeout_seconds == 12.5
    assert config.memory.prediction.write_enabled
    assert config.memory.prediction.search_enabled
    assert config.memory.inspect.enabled
    assert config.memory.prediction.collection == "agent_memory_predictions_test"
    assert config.memory.prediction.max_predictions_per_fact == 2
    assert config.memory.conflict_resolution.enabled
    assert config.memory.conflict_resolution.fact_top_k == 5
    assert config.memory.conflict_resolution.prediction_top_k == 5
    assert config.memory.conflict_resolution.llm_timeout_seconds == 8.0
    assert config.memory.conflict_resolution.delete_mode == "soft_then_physical"
    assert not config.memory.recent_profile.enabled
    assert config.memory.recent_profile.max_items_per_session == 12
    assert config.memory.onboarding_normalization.enabled
    assert config.memory.onboarding_normalization.model == "normalize-model"
    assert config.memory.onboarding_normalization.url == "https://normalize.example.test/v1"
    assert config.memory.onboarding_normalization.api_key is not None
    assert config.memory.onboarding_normalization.api_key.get_secret_value() == "normalize-key"
    assert config.memory.onboarding_normalization.context_window == 1024
    assert config.memory.onboarding_normalization.timeout_seconds == 1.5
    assert config.memory.mongodb.timeout_seconds == 4.25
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
    assert not config.sandbox.safe_script_fast_lane_enabled
    assert not config.sandbox.safe_shell_allowlist_enabled
    assert config.sandbox.python_executable is None
    assert config.sandbox.deno_executable is None
    assert config.sandbox.shell_executable is None
    assert config.sandbox.shell_isolation == "process"
    assert config.sandbox.network_enabled
    assert config.sandbox.default_timeout_seconds == 5
    assert config.sandbox.max_timeout_seconds == 10
    assert config.sandbox.max_output_bytes == 4096
    assert config.sandbox.safe_shell_command_allowlist == ["pwd", "ls"]
    assert config.shell_audit.enabled
    assert config.shell_audit.model == "audit-model"
    assert config.shell_audit.url == "https://audit.example.test/v1"
    assert config.shell_audit.api_key is not None
    assert config.shell_audit.api_key.get_secret_value() == "audit-key"
    assert config.shell_audit.context_window == 2048
    assert config.shell_audit.timeout_seconds == 3.5
    assert not config.interpreter.enabled
    assert config.interpreter.tool_name == "quick_eval"
    assert config.interpreter.timeout_seconds == 2.5
    assert config.interpreter.memory_limit_bytes == 1024
    assert config.interpreter.max_result_chars == 256
    assert config.interpreter.max_ptc_calls == 3
    assert not config.interpreter.capture_console
    assert not config.interpreter.snapshot_between_turns
    assert config.embedding.timeout_seconds == 6.5
    assert config.milvus.timeout_seconds == 7.5
    assert not config.documents.enabled
    assert config.documents.max_read_chars == 1234
    assert config.documents.max_table_rows == 12
    assert config.documents.max_pdf_pages == 3
    assert config.heartbeat.enabled
    assert config.heartbeat.max_records == 12
    assert config.heartbeat.model is None
    assert config.heartbeat.base_url is None
    assert config.heartbeat.api_key is None
    assert config.heartbeat.timeout_seconds == 4.5
    assert config.cancel_bus.enabled
    assert config.cancel_bus.host == "redis-cancel.test"
    assert config.cancel_bus.port == 6380
    assert config.cancel_bus.username is None
    assert config.cancel_bus.password is None
    assert config.cancel_bus.db == 2
    assert config.cancel_bus.channel == "agent-cancel-events"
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
    assert config.web.provider == "tavily"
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
        ("memory:\n    mongodb:\n      timeout_seconds: 0", "timeout_seconds"),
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
        ("hooks:\n    max_user_prompt_chars: 0", "max_user_prompt_chars"),
        ("hooks:\n    pre_tool_blocked_tool_names:\n      - ''", "Value must not be empty"),
        ("hooks:\n    pre_tool_blocked_hosts:\n      - ''", "Value must not be empty"),
        ("hooks:\n    post_tool_output_max_chars: 0", "post_tool_output_max_chars"),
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
        ("memory:\n    short_term:\n      llm_timeout_seconds: 0", "llm_timeout_seconds"),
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
        ("memory:\n    experience:\n      llm_timeout_seconds: 0", "llm_timeout_seconds"),
        (
            "memory:\n    long_term_update:\n      llm_timeout_seconds: 0",
            "llm_timeout_seconds",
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
        (
            "memory:\n    onboarding_normalization:\n      context_window: 0",
            "context_window",
        ),
        (
            "memory:\n    onboarding_normalization:\n      timeout_seconds: 0",
            "timeout_seconds",
        ),
        ("memory:\n    search:\n      keyword_top_k: 0", "keyword_top_k"),
        ("memory:\n    search:\n      vector_top_k: 0", "vector_top_k"),
        ("memory:\n    search:\n      max_subqueries: 0", "max_subqueries"),
        ("memory:\n    search:\n      final_selection_limit: 0", "final_selection_limit"),
        ("memory:\n    search:\n      scope: 'session_only'", "scope"),
        ("embedding:\n    dimension: 0", "dimension"),
        ("embedding:\n    model: ''", "model"),
        ("embedding:\n    timeout_seconds: 0", "timeout_seconds"),
        ("milvus:\n    uri: ''", "uri"),
        ("milvus:\n    database: ''", "database"),
        ("milvus:\n    collection: ''", "collection"),
        ("milvus:\n    timeout_seconds: 0", "timeout_seconds"),
        ("subagents:\n    branch_task_max_model_calls: 0", "branch_task_max_model_calls"),
        ("subagents:\n    task_timeout_seconds: 0", "task_timeout_seconds"),
        ("subagents:\n    task_retry_attempts: -1", "task_retry_attempts"),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n    tavily_api_key: ''",
            "tavily_api_key",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n    search_max_results: 0",
            "search_max_results",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n    search_topic: 'video'",
            "search_topic",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n    extract_depth: 'deep'",
            "extract_depth",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n"
            "    tavily_crawl_max_depth: 0",
            "tavily_crawl_max_depth",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n"
            "    tavily_crawl_max_breadth: 0",
            "tavily_crawl_max_breadth",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n"
            "    tavily_crawl_limit: 0",
            "tavily_crawl_limit",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n"
            "    tavily_map_max_depth: 0",
            "tavily_map_max_depth",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n"
            "    tavily_map_max_breadth: 0",
            "tavily_map_max_breadth",
        ),
        (
            "web:\n    enabled: true\n    provider: 'tavily'\n"
            "    tavily_api_key: 'tvly-test'\n"
            "    tavily_map_limit: 0",
            "tavily_map_limit",
        ),
        ("web:\n    exa_enabled: true\n    exa_api_key: ''", "exa_enabled"),
        (
            "web:\n    provider: 'tavily'\n    exa_enabled: true\n    exa_api_key: 'exa-test'\n"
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
        ("sandbox:\n    shell_isolation: 'auto'", "shell_isolation"),
        (
            "shell_audit:\n    enabled: true\n    model: ''\n    url: 'https://audit.test'\n"
            "    api_key: 'audit-key'",
            "shell_audit",
        ),
        ("shell_audit:\n    context_window: 0", "context_window"),
        ("shell_audit:\n    timeout_seconds: 0", "timeout_seconds"),
        ("interpreter:\n    tool_name: ''", "tool_name"),
        ("interpreter:\n    timeout_seconds: 0", "timeout_seconds"),
        ("interpreter:\n    memory_limit_bytes: 0", "memory_limit_bytes"),
        ("interpreter:\n    max_result_chars: 0", "max_result_chars"),
        ("interpreter:\n    max_ptc_calls: -1", "max_ptc_calls"),
        ("documents:\n    max_read_chars: 0", "max_read_chars"),
        ("documents:\n    max_table_rows: 0", "max_table_rows"),
        ("documents:\n    max_pdf_pages: 0", "max_pdf_pages"),
        ("heartbeat:\n    max_records: 0", "max_records"),
        ("heartbeat:\n    timeout_seconds: 0", "timeout_seconds"),
        ("cancel_bus:\n    host: ''", "host"),
        ("cancel_bus:\n    port: 0", "port"),
        ("cancel_bus:\n    channel: ''", "channel"),
        ("skills:\n    paths:\n      - ''", "paths"),
    ],
)
def test_load_agent_config_rejects_invalid_persistence_fields(
    tmp_path: Path,
    body: str,
    field: str,
) -> None:
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "orange-agent.yaml"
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


def test_load_agent_config_allows_bailian_web_without_tavily_key(tmp_path: Path) -> None:
    """Verify Bailian web tools do not require a Tavily API key."""

    config_path = tmp_path / "orange-agent.yaml"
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
    enabled: true
    provider: "bailian"
    tavily_api_key: ""
""",
    )

    config = load_agent_config(config_path)

    assert config.web.enabled
    assert config.web.provider == "bailian"
    assert config.web.tavily_api_key is None


def test_load_agent_config_allows_empty_exa_key_when_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "config" / "orange-agent.yaml"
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
    config_path = tmp_path / "config" / "orange-agent.yaml"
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


def test_load_agent_config_reads_subagent_definitions(tmp_path: Path) -> None:
    """Verify YAML subagent definitions are parsed into config models."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  subagents:
    enabled: true
    general_purpose_enabled: true
    branch_task_enabled: true
    branch_task_max_model_calls: 8
    task_timeout_seconds: 45
    task_retry_attempts: 2
    definitions:
      - name: "document-reviewer"
        description: "Review documents."
        system_prompt: "Review the document and report concise findings."
        tools:
          - "documents"
          - "memory_search"
        model: null
        skills: []
        response_format:
          type: "json_object"
      - name: "scheduler"
        description: "Prepare scheduled task requests."
        system_prompt: "Create a scheduling plan."
        tools:
          - "scheduled_tasks"
        model: "openai:gpt-5.5"
""",
    )

    config = load_agent_config(config_path)

    assert config.subagents.enabled
    assert config.subagents.general_purpose_enabled
    assert config.subagents.branch_task_enabled
    assert config.subagents.branch_task_max_model_calls == 8
    assert config.subagents.task_timeout_seconds == 45.0
    assert config.subagents.task_retry_attempts == 2
    assert [definition.name for definition in config.subagents.definitions] == [
        "document-reviewer",
        "scheduler",
    ]
    document_reviewer = config.subagents.definitions[0]
    assert document_reviewer.tools == ["documents", "memory_search"]
    assert document_reviewer.model is None
    assert document_reviewer.skills == []
    assert document_reviewer.response_format == {"type": "json_object"}
    assert config.subagents.definitions[1].model == "openai:gpt-5.5"


def test_load_agent_config_reads_async_subagent_definitions(tmp_path: Path) -> None:
    """Verify YAML async subagent definitions are parsed into config models."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  async_subagents:
    enabled: true
    definitions:
      - name: "document-reviewer-async"
        description: "Review documents asynchronously."
        graph_id: "document-reviewer-graph"
        url: "https://async-agent.example.invalid"
        headers:
          authorization: "Bearer test-token"
        callback:
          enabled: true
          topic: "orange-claw.agent.async-subagent.completed"
""",
    )

    config = load_agent_config(config_path)

    assert config.async_subagents.enabled
    assert [definition.name for definition in config.async_subagents.definitions] == [
        "document-reviewer-async",
    ]
    async_definition = config.async_subagents.definitions[0]
    assert async_definition.graph_id == "document-reviewer-graph"
    assert async_definition.url == "https://async-agent.example.invalid"
    assert async_definition.headers == {"authorization": "Bearer test-token"}
    assert async_definition.callback.enabled is True
    assert async_definition.callback.topic == "orange-claw.agent.async-subagent.completed"


def test_load_agent_config_leaves_omitted_subagent_skills_unset(
    tmp_path: Path,
) -> None:
    """Verify omitted subagent skills stay unset for runtime inheritance."""

    config_path = tmp_path / "orange-agent.yaml"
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
      - "./skills"
  subagents:
    enabled: true
    definitions:
      - name: "inheriting-subagent"
        description: "Inherit the main skills."
        system_prompt: "Use the shared skills."
        tools:
          - "read_document"
""",
    )

    config = load_agent_config(config_path)

    assert config.subagents.definitions[0].skills is None


def test_load_agent_config_can_disable_default_general_purpose(tmp_path: Path) -> None:
    """Verify YAML can disable the default general-purpose SubAgent profile."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  subagents:
    general_purpose_enabled: false
""",
    )

    config = load_agent_config(config_path)

    assert config.subagents.general_purpose_enabled is False


def test_load_agent_config_can_disable_builtin_branch_task(tmp_path: Path) -> None:
    """Verify YAML can disable the built-in branch_task SubAgent."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  subagents:
    branch_task_enabled: false
""",
    )

    config = load_agent_config(config_path)

    assert config.subagents.branch_task_enabled is False


def test_load_agent_config_can_disable_default_subagent_registry(
    tmp_path: Path,
) -> None:
    """Verify YAML can disable the default custom SubAgent registry."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  subagents:
    enabled: false
""",
    )

    config = load_agent_config(config_path)

    assert config.subagents.enabled is False


@pytest.mark.parametrize(
    ("definitions_yaml", "message"),
    [
        (
            """
      - name: "duplicate"
        description: "One."
        system_prompt: "Prompt one."
        tools: ["read_document"]
      - name: "duplicate"
        description: "Two."
        system_prompt: "Prompt two."
        tools: ["write_document"]
""",
            "unique",
        ),
        (
            """
      - name: "empty-description"
        description: " "
        system_prompt: "Prompt."
        tools: ["read_document"]
""",
            "description",
        ),
        (
            """
      - name: "empty-system"
        description: "Description."
        system_prompt: " "
        tools: ["read_document"]
""",
            "system_prompt",
        ),
        (
            """
      - name: "unknown-tool"
        description: "Description."
        system_prompt: "Prompt."
        tools: ["not_a_tool"]
""",
            "not_a_tool",
        ),
        (
            """
      - name: "empty-tools"
        description: "Description."
        system_prompt: "Prompt."
        tools: []
""",
            "tools",
        ),
        (
            """
      - name: "branch_task"
        description: "Conflicts with the built-in branch task."
        system_prompt: "Prompt."
        tools: ["read_document"]
""",
            "branch_task",
        ),
    ],
)
def test_load_agent_config_rejects_invalid_subagents(
    tmp_path: Path,
    definitions_yaml: str,
    message: str,
) -> None:
    """Verify invalid subagent registry definitions fail config loading."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        f"""
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  subagents:
    enabled: true
    definitions:
{definitions_yaml}
""",
    )

    with pytest.raises(AgentConfigError, match=message):
        load_agent_config(config_path)


def test_load_agent_config_rejects_async_subagent_callback_without_topic(
    tmp_path: Path,
) -> None:
    """Verify async subagent callbacks require a Kafka topic when enabled."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  async_subagents:
    enabled: true
    definitions:
      - name: "document-reviewer-async"
        description: "Review documents asynchronously."
        graph_id: "document-reviewer-graph"
        url: "https://async-agent.example.invalid"
        callback:
          enabled: true
          topic: " "
""",
    )

    with pytest.raises(AgentConfigError, match="callback.topic"):
        load_agent_config(config_path)


def test_default_config_documents_expose_thinking() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "expose_thinking: true" in text
    assert "不会暴露模型原始思考过程" in text
    assert "expose_reasoning: true" in text


def test_default_config_documents_deepagents_event_debug() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "deepagents_event_debug:" in text
    assert "DeepAgents astream_events 的分类增强事件摘要" in text
    assert "false 只打印关键链路节点" in text
    assert "true 额外打印每个事件" in text
    assert "recursion_limit: 100" in text
    assert "默认 100" in text
    assert "LangGraph 单次运行递归步数上限" in text
    assert "deepagents_wait_debug_interval_seconds: 10.0" in text
    assert "只影响“仍在等待事件”诊断频率" in text
    assert "web_tool_loop_guard_enabled: true" in text
    assert "false 表示不干预工具循环" in text
    assert "web_tool_final_answer_after_rounds: 2" in text
    assert "必须 >= 1" in text


def test_default_config_documents_hooks() -> None:
    """Verify default config documents lifecycle hook controls."""

    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "hooks:" in text
    assert "Hook 生命周期" in text
    assert "不执行外部脚本" in text
    assert "hook_errors_fail_closed: false" in text
    assert "user_prompt_submit_enabled: true" in text
    assert "max_user_prompt_chars: null" in text
    assert "sensitive_prompt_block_enabled: false" in text
    assert "pre_tool_use_enabled: true" in text
    assert "pre_tool_blocked_tool_names: []" in text
    assert "pre_tool_block_local_urls: true" in text
    assert "pre_tool_blocked_hosts: []" in text
    assert "post_tool_output_max_chars: 20000" in text
    assert "before_final_answer_enabled: true" in text
    assert "post_turn_enabled: true" in text


def test_default_config_documents_web_tools() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "web:" in text
    assert "Web 研究工具配置" in text
    assert 'provider: "bailian"' in text
    assert "web_search/web_extractor" in text
    assert "仅 provider 为 tavily" in text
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
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "documents:" in text
    assert "read_document、write_document、edit_document" in text
    assert "max_read_chars: 100000" in text
    assert "max_table_rows: 500" in text
    assert "max_pdf_pages: 50" in text
    assert "不能为空或 null" in text


def test_default_config_documents_short_term_turn_limit() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "single_turn_token_limit: 5000" in text
    assert "llm_timeout_seconds: 8" in text
    assert "单条对话轮次写入 Redis 前的近似 token 上限" in text
    assert "入队前超大 turn 的工具输出再压缩" in text
    assert "避免后台压缩阻塞前台对话" in text


def test_default_config_documents_long_term_update_timeout() -> None:
    """Verify default config documents post-turn long-term memory update controls."""

    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "long_term_update:" in text
    assert "long_term_memory_update 单次 LLM 调用超时时间" in text
    assert "llm_timeout_seconds: 45" in text


def test_default_config_documents_experience_timeout() -> None:
    """Verify default config documents experience lesson extraction timeout controls."""

    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "experience:" in text
    assert "经验教训抽取与写入的单次 LLM 调用超时时间" in text
    assert "llm_timeout_seconds: 45" in text


def test_default_config_documents_skills() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "skills:" in text
    assert "DeepAgents skill" in text
    assert "paths:" in text
    assert "./skill" in text
    assert "相对路径按项目根目录解析" in text
    assert "空列表 [] 表示禁用 skill 加载" in text
    assert "空字符串非法" in text


def test_default_config_documents_subagents() -> None:
    """Verify default config documents built-in SubAgent delegation controls."""

    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "subagents:" in text
    assert "enabled: true" in text
    assert "向 create_deep_agent 传入内置 branch_task" in text
    assert "general_purpose_enabled: false" in text
    assert "内置 task 工具通用委派路径" in text
    assert "branch_task_enabled: true" in text
    assert "隔离上下文的通用分支 SubAgent" in text
    assert "branch_task_max_model_calls: 12" in text
    assert "最多允许的模型调用次数" in text
    assert "task_timeout_seconds: 300" in text
    assert "task_retry_attempts: 1" in text
    assert "工具调用失败或超时后的额外重试次数" in text
    assert "definitions: []" in text
    assert "document-reviewer" not in text


def test_default_config_documents_async_subagents() -> None:
    """Verify default config documents disabled async subagent delegation controls."""

    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "async_subagents:" in text
    assert "远程 AsyncSubAgent 注册表配置" in text
    assert "enabled: false" in text
    assert "definitions: []" in text
    assert "graph_id" not in text
    assert "orange-claw.agent.async-subagent.completed" not in text


def test_default_config_documents_memory_search() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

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
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "inspect:" in text
    assert "long_term_memory_manager" in text
    assert "只读查看工具" in text
    assert "enabled: true" in text


def test_default_config_documents_interpreter() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"

    text = config_path.read_text(encoding="utf-8")

    assert "interpreter:" in text
    assert "CodeInterpreterMiddleware" in text
    assert "tool_name: \"eval\"" in text
    assert "timeout_seconds: 5.0" in text
    assert "memory_limit_bytes: 67108864" in text
    assert "max_result_chars: 12000" in text
    assert "max_ptc_calls: 64" in text
    assert "不开放原生文件系统或 shell" in text


def test_load_agent_config_reads_explicit_reasoning_effort(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "orange-agent.yaml"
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
    config_path = tmp_path / "orange-agent.yaml"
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
