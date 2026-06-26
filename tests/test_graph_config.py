from pathlib import Path

import pytest
import yaml
from orange_agent.config import (
    DEFAULT_COMPLIANCE_BLOCKED_RESPONSE,
    GraphConfigError,
    load_graph_config,
)

GRAPH_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "orange-agent.yaml"
GRAPH_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "templates" / "orange-agent.yaml"
)


def _write_config(path: Path, body: str) -> None:
    """Write graph config YAML text for loader tests."""

    path.write_text(body, encoding="utf-8")


def _graph_config_context_window(node_name: str, default: int = 4096) -> int:
    """Read the configured context window for a graph node from the repo YAML."""

    raw_config = yaml.safe_load(GRAPH_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    nodes = raw_config.get("nodes", {})
    node_config = nodes.get(node_name, {})
    return node_config.get("context_window", default)


def _graph_config_node_value(node_name: str, key: str, default: object = None) -> object:
    """Read one configured graph node value from the repo YAML for default tests."""

    raw_config = yaml.safe_load(GRAPH_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    nodes = raw_config.get("nodes", {})
    node_config = nodes.get(node_name, {})
    return node_config.get(key, default)


def _graph_template_node_value(node_name: str, key: str, default: object = None) -> object:
    """Read one configured graph node value from the template YAML for default tests."""

    raw_config = yaml.safe_load(GRAPH_TEMPLATE_PATH.read_text(encoding="utf-8")) or {}
    nodes = raw_config.get("nodes", {})
    node_config = nodes.get(node_name, {})
    return node_config.get(key, default)


def test_load_graph_config_reads_compliance_review_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  compliance_review:
    enabled: true
    model: "review-model"
    address: "review-service"
    url: "https://review.example.test/v1"
    api_key: "review-key"
    context_window: 1234
    sensitive_words:
      - "blocked phrase"
    blocked_response: "  custom blocked response  "
    review_timeout_seconds: 7.5
    review_retry_attempts: 2
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.compliance_review
    assert node.enabled
    assert node.model == "review-model"
    assert node.address == "review-service"
    assert node.url == "https://review.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "review-key"
    assert node.context_window == 1234
    assert node.sensitive_words == ["blocked phrase"]
    assert node.blocked_response == "custom blocked response"
    assert node.timeout_seconds == 120
    assert node.retry_attempts == 1
    assert node.review_timeout_seconds == 7.5
    assert node.review_retry_attempts == 2
    assert "review-key" not in repr(config)


def test_load_graph_config_reads_long_term_memory_load_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  long_term_memory_load:
    enabled: true
    model: "memory-model"
    address: "memory-service"
    url: "https://memory.example.test/v1"
    api_key: "memory-key"
    context_window: 2048
    recent_profile_limit: 12
    compressed_memory_limit: 5
    experience_lesson_limit: 4
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.long_term_memory_load
    assert node.enabled
    assert node.model == "memory-model"
    assert node.address == "memory-service"
    assert node.url == "https://memory.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "memory-key"
    assert node.context_window == 2048
    assert node.recent_profile_limit == 12
    assert node.compressed_memory_limit == 5
    assert node.experience_lesson_limit == 4
    assert node.is_model_configured()
    assert "memory-key" not in repr(config)


def test_load_graph_config_reads_short_term_memory_load_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  short_term_memory_load:
    enabled: false
""",
    )

    config = load_graph_config(config_path)

    assert not config.nodes.short_term_memory_load.enabled


def test_load_graph_config_reads_attachment_parse_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  attachment_parse:
    enabled: true
    model: "vision-model"
    address: "vision-service"
    url: "https://vision.example.test/v1"
    api_key: "vision-key"
    text_edge_chars: 123
    max_document_pages: 7
    context_window: 2048
    model_timeout_seconds: 18.5
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.attachment_parse
    assert node.enabled
    assert node.model == "vision-model"
    assert node.address == "vision-service"
    assert node.url == "https://vision.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "vision-key"
    assert node.text_edge_chars == 123
    assert node.max_document_pages == 7
    assert node.context_window == 2048
    assert node.model_timeout_seconds == 18.5
    assert node.is_model_configured()
    assert node.timeout_seconds == 120
    assert node.retry_attempts == 1
    assert "vision-key" not in repr(config)


def test_load_graph_config_reads_message_context_compose_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  message_context_compose:
    enabled: false
    include_short_term_history: true
    short_term_summary_limit: 2
    context_char_limit: 999
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.message_context_compose
    assert not hasattr(node, "enabled")
    assert node.include_short_term_history
    assert node.short_term_summary_limit == 2
    assert node.context_char_limit == 999


def test_load_graph_config_reads_deepagents_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  deepagents:
    context_log_enabled: false
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.deepagents
    assert not node.context_log_enabled
    assert node.timeout_seconds == 900
    assert node.retry_attempts == 1


def test_load_graph_config_reads_node_guard_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  query_rewrite:
    timeout_seconds: 12.5
    retry_attempts: 2
  deepagents:
    timeout_seconds: 30
    retry_attempts: 0
""",
    )

    config = load_graph_config(config_path)

    assert config.nodes.query_rewrite.timeout_seconds == 12.5
    assert config.nodes.query_rewrite.retry_attempts == 2
    assert config.nodes.deepagents.timeout_seconds == 30
    assert config.nodes.deepagents.retry_attempts == 0


def test_load_graph_config_reads_intent_split_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  intent_split:
    enabled: true
    model: "split-model"
    address: "split-service"
    url: "https://split.example.test/v1"
    api_key: "split-key"
    context_window: 1024
    max_sub_intents: 3
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.intent_split
    assert node.enabled
    assert node.model == "split-model"
    assert node.address == "split-service"
    assert node.url == "https://split.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "split-key"
    assert node.context_window == 1024
    assert node.max_sub_intents == 3
    assert node.is_model_configured()
    assert "split-key" not in repr(config)


def test_load_graph_config_reads_intent_memory_recall_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  intent_memory_recall:
    enabled: true
    model: "recall-model"
    address: "recall-service"
    url: "https://recall.example.test/v1"
    api_key: "recall-key"
    context_window: 1024
    top_k: 3
    max_concurrency: 7
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.intent_memory_recall
    assert node.enabled
    assert node.model == "recall-model"
    assert node.address == "recall-service"
    assert node.url == "https://recall.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "recall-key"
    assert node.context_window == 1024
    assert node.top_k == 3
    assert node.max_concurrency == 7
    assert node.is_model_configured()
    assert "recall-key" not in repr(config)


def test_load_graph_config_reads_query_rewrite_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  query_rewrite:
    enabled: true
    model: "rewrite-model"
    address: "rewrite-service"
    url: "https://rewrite.example.test/v1"
    api_key: "rewrite-key"
    context_window: 1536
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.query_rewrite
    assert node.enabled
    assert node.model == "rewrite-model"
    assert node.address == "rewrite-service"
    assert node.url == "https://rewrite.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "rewrite-key"
    assert node.context_window == 1536
    assert node.is_model_configured()
    assert "rewrite-key" not in repr(config)


def test_load_graph_config_reads_memory_route_gate_node(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  memory_route_gate:
    deep_reasoning_mode: true
    model: "route-model"
    address: "route-service"
    url: "https://route.example.test/v1"
    api_key: "route-key"
    context_window: 777
    model_timeout_seconds: 6.5
    clarify_on_low_confidence: false
    min_route_confidence: 0.5
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.memory_route_gate
    assert node.deep_reasoning_mode is True
    assert node.model == "route-model"
    assert node.address == "route-service"
    assert node.url == "https://route.example.test/v1"
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == "route-key"
    assert node.context_window == 777
    assert node.model_timeout_seconds == 6.5
    assert node.clarify_on_low_confidence is False
    assert node.min_route_confidence == 0.5
    assert node.is_model_configured()
    assert "route-key" not in repr(config)


@pytest.mark.parametrize(
    ("yaml_value", "expected"),
    [
        ("true", True),
        ("false", False),
        ('"auto"', "auto"),
    ],
)
def test_load_graph_config_reads_memory_route_gate_deep_reasoning_mode(
    tmp_path: Path,
    yaml_value: str,
    expected: object,
) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        f"""
nodes:
  memory_route_gate:
    deep_reasoning_mode: {yaml_value}
""",
    )

    config = load_graph_config(config_path)

    assert config.nodes.memory_route_gate.deep_reasoning_mode == expected


def test_load_graph_config_ignores_legacy_memory_route_gate_enabled(
    tmp_path: Path,
) -> None:
    """Verify memory_route_gate can no longer be disabled by legacy YAML fields."""

    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  memory_route_gate:
    enabled: false
    deep_reasoning_mode: false
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.memory_route_gate
    assert not hasattr(node, "enabled")
    assert node.deep_reasoning_mode is False


def test_load_graph_config_defaults_long_term_memory_load_enabled() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    attachment_node = config.nodes.attachment_parse
    assert attachment_node.enabled
    assert attachment_node.text_edge_chars == _graph_config_node_value(
        "attachment_parse",
        "text_edge_chars",
    )
    assert attachment_node.max_document_pages == 10
    assert attachment_node.context_window == _graph_config_context_window("attachment_parse")
    assert attachment_node.api_key is not None
    assert attachment_node.api_key.get_secret_value() == _graph_template_node_value(
        "attachment_parse",
        "api_key",
    )
    assert attachment_node.is_model_configured()
    assert config.nodes.short_term_memory_load.enabled
    node = config.nodes.long_term_memory_load
    assert node.enabled
    assert node.model == "qwen3.7-max"
    assert node.address == "bailian"
    assert node.url == _graph_template_node_value("long_term_memory_load", "url")
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == _graph_template_node_value(
        "long_term_memory_load",
        "api_key",
    )
    assert node.context_window == _graph_config_context_window("long_term_memory_load")
    assert node.recent_profile_limit == 30
    assert node.compressed_memory_limit == 3
    assert node.experience_lesson_limit == 1
    assert node.is_model_configured()


def test_load_graph_config_allows_zero_experience_lesson_limit(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  long_term_memory_load:
    experience_lesson_limit: 0
""",
    )

    config = load_graph_config(config_path)

    assert config.nodes.long_term_memory_load.experience_lesson_limit == 0


def test_load_graph_config_defaults_query_rewrite_enabled() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    node = config.nodes.query_rewrite
    assert node.enabled
    assert node.model == "qwen3.7-max"
    assert node.address == "bailian"
    assert node.url == _graph_template_node_value("query_rewrite", "url")
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == _graph_template_node_value(
        "query_rewrite",
        "api_key",
    )
    assert node.context_window == _graph_config_context_window("query_rewrite")
    assert node.is_model_configured()


def test_load_graph_config_defaults_memory_route_gate_always_present() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    node = config.nodes.memory_route_gate
    assert node.deep_reasoning_mode == "auto"
    assert node.model == "qwen3.7-max"
    assert node.address == "bailian"
    assert node.url == _graph_template_node_value("memory_route_gate", "url")
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == _graph_template_node_value(
        "memory_route_gate",
        "api_key",
    )
    assert node.context_window == _graph_config_context_window("memory_route_gate")
    assert node.is_model_configured()


def test_load_graph_config_defaults_intent_split_enabled() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    node = config.nodes.intent_split
    assert node.enabled
    assert node.model == _graph_config_node_value("intent_split", "model")
    assert node.address == "bailian"
    assert node.url == _graph_template_node_value("intent_split", "url")
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == _graph_template_node_value(
        "intent_split",
        "api_key",
    )
    assert node.context_window == _graph_config_context_window("intent_split")
    assert node.max_sub_intents == _graph_config_node_value("intent_split", "max_sub_intents")
    assert node.is_model_configured()


def test_load_graph_config_defaults_intent_memory_recall_enabled() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    node = config.nodes.intent_memory_recall
    assert node.enabled
    assert node.model == "qwen3.7-max"
    assert node.address == "bailian"
    assert node.url == _graph_template_node_value("intent_memory_recall", "url")
    assert node.api_key is not None
    assert node.api_key.get_secret_value() == _graph_template_node_value(
        "intent_memory_recall",
        "api_key",
    )
    assert node.context_window == _graph_config_context_window("intent_memory_recall")
    assert node.top_k == _graph_config_node_value("intent_memory_recall", "top_k")
    assert node.max_concurrency == _graph_config_node_value(
        "intent_memory_recall",
        "max_concurrency",
    )
    assert node.is_model_configured()


def test_load_graph_config_defaults_message_context_compose_always_present() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    node = config.nodes.message_context_compose
    assert not hasattr(node, "enabled")
    assert node.include_short_term_history
    assert node.short_term_summary_limit == 3
    assert node.context_char_limit == 12000


def test_load_graph_config_defaults_deepagents_context_log_disabled() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))

    assert not config.nodes.deepagents.context_log_enabled


def test_load_graph_config_defaults_node_guard_fields() -> None:
    config = load_graph_config(Path("config/templates/orange-agent.yaml"))
    non_deepagents_nodes = [
        config.nodes.compliance_review,
        config.nodes.attachment_parse,
        config.nodes.short_term_memory_load,
        config.nodes.long_term_memory_load,
        config.nodes.memory_route_gate,
        config.nodes.query_rewrite,
        config.nodes.intent_split,
        config.nodes.intent_memory_recall,
        config.nodes.message_context_compose,
    ]

    assert all(node.timeout_seconds == 120 for node in non_deepagents_nodes)
    assert config.nodes.deepagents.timeout_seconds == 900
    assert all(node.retry_attempts == 1 for node in non_deepagents_nodes)
    assert config.nodes.deepagents.retry_attempts == 1


def test_load_graph_config_allows_empty_intent_memory_recall_model_fields(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  intent_memory_recall:
    enabled: true
    model: ""
    address: ""
    url: ""
    api_key: ""
    context_window: 4096
    top_k: 5
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.intent_memory_recall
    assert node.enabled
    assert node.model is None
    assert node.address is None
    assert node.url is None
    assert node.api_key is None
    assert not node.is_model_configured()


def test_load_graph_config_allows_empty_review_fields_when_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(
        config_path,
        """
nodes:
  compliance_review:
    enabled: false
    model: ""
    address: ""
    url: ""
    api_key: ""
    context_window: 10
    sensitive_words: []
""",
    )

    config = load_graph_config(config_path)

    node = config.nodes.compliance_review
    assert not node.enabled
    assert node.model is None
    assert node.address is None
    assert node.url is None
    assert node.api_key is None
    assert node.sensitive_words == []
    assert node.blocked_response == DEFAULT_COMPLIANCE_BLOCKED_RESPONSE


@pytest.mark.parametrize(
    "body, expected",
    [
        (
            """
nodes:
  compliance_review:
    enabled: true
    model: ""
    url: "https://review.example.test/v1"
    api_key: "review-key"
""",
            "model",
        ),
        (
            """
nodes:
  compliance_review:
    enabled: true
    model: "review-model"
    url: ""
    api_key: "review-key"
""",
            "url",
        ),
        (
            """
nodes:
  compliance_review:
    enabled: true
    model: "review-model"
    url: "https://review.example.test/v1"
    api_key: ""
""",
            "api_key",
        ),
        (
            """
nodes:
  compliance_review:
    enabled: false
    context_window: 0
""",
            "context_window",
        ),
        (
            """
nodes:
  compliance_review:
    enabled: false
    sensitive_words:
      - ""
""",
            "sensitive_words",
        ),
        (
            """
nodes:
  compliance_review:
    enabled: false
    blocked_response: ""
""",
            "blocked_response",
        ),
        (
            """
nodes:
  compliance_review:
    enabled: false
    blocked_response: "   "
""",
            "blocked_response",
        ),
        (
            """
nodes:
  long_term_memory_load:
    context_window: 0
""",
            "context_window",
        ),
        (
            """
nodes:
  long_term_memory_load:
    recent_profile_limit: 0
""",
            "recent_profile_limit",
        ),
        (
            """
nodes:
  long_term_memory_load:
    compressed_memory_limit: -1
""",
            "compressed_memory_limit",
        ),
        (
            """
nodes:
  long_term_memory_load:
    experience_lesson_limit: -1
""",
            "experience_lesson_limit",
        ),
        (
            """
nodes:
  memory_route_gate:
    context_window: 0
""",
            "context_window",
        ),
        (
            """
nodes:
  memory_route_gate:
    deep_reasoning_mode: maybe
""",
            "deep_reasoning_mode",
        ),
        (
            """
nodes:
  query_rewrite:
    enabled: false
    model: ""
    address: ""
    url: ""
    api_key: ""
    context_window: 0
""",
            "context_window",
        ),
        (
            """
nodes:
  intent_split:
    context_window: 0
""",
            "context_window",
        ),
        (
            """
nodes:
  intent_split:
    max_sub_intents: 0
""",
            "max_sub_intents",
        ),
        (
            """
nodes:
  intent_memory_recall:
    context_window: 0
""",
            "context_window",
        ),
        (
            """
nodes:
  intent_memory_recall:
    top_k: 0
""",
            "top_k",
        ),
        (
            """
nodes:
  intent_memory_recall:
    max_concurrency: 0
""",
            "max_concurrency",
        ),
        (
            """
nodes:
  query_rewrite:
    timeout_seconds: 0
""",
            "timeout_seconds",
        ),
        (
            """
nodes:
  deepagents:
    timeout_seconds: -1
""",
            "timeout_seconds",
        ),
        (
            """
nodes:
  intent_split:
    retry_attempts: -1
""",
            "retry_attempts",
        ),
    ],
)
def test_load_graph_config_rejects_invalid_review_fields(
    tmp_path: Path,
    body: str,
    expected: str,
) -> None:
    config_path = tmp_path / "orange-agent.yaml"
    _write_config(config_path, body)

    with pytest.raises(GraphConfigError, match=expected):
        load_graph_config(config_path)
