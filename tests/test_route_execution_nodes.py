"""Unit tests for outer-graph route node selection helpers."""

from types import SimpleNamespace

from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
)
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY
from orange_agent.graph.runtime import (
    _deepagents_runtime_metadata,
    _graph_config_with_defaults,
    _route_after_optional_node,
    _route_execution_nodes,
)


def _state(mode: str, *, attachment: bool = False) -> dict:
    """Build a minimal graph state carrying a route mode and optional attachment."""

    state: dict = {"memory_route_result": {"mode": mode}}
    if attachment:
        state["attachment_context"] = {"filename": "f.txt"}
    return state


def test_graph_config_defaults_preserve_user_resident_memory_guard_config() -> None:
    """Partial graph config keeps user_resident_memory timeout and retry settings."""

    config = _graph_config_with_defaults(
        SimpleNamespace(
            nodes=SimpleNamespace(
                user_resident_memory=SimpleNamespace(
                    timeout_seconds=7,
                    retry_attempts=0,
                )
            )
        )
    )

    assert config.nodes.user_resident_memory.timeout_seconds == 7
    assert config.nodes.user_resident_memory.retry_attempts == 0


def test_graph_config_defaults_keep_long_term_recall_enabled_for_partial_config() -> None:
    """Partial graph configs should not silently disable long-term recall defaults."""

    config = _graph_config_with_defaults(SimpleNamespace(nodes=SimpleNamespace()))

    assert config.nodes.long_term_memory_load.enabled


def test_graph_config_defaults_keep_query_rewrite_enabled_for_partial_config() -> None:
    """Partial graph configs should follow the query_rewrite config default."""

    config = _graph_config_with_defaults(SimpleNamespace(nodes=SimpleNamespace()))

    assert config.nodes.query_rewrite.enabled


def test_graph_config_defaults_keep_query_analysis_enabled_for_partial_config() -> None:
    """Partial graph configs should follow the query_analysis config default."""

    config = _graph_config_with_defaults(SimpleNamespace(nodes=SimpleNamespace()))

    assert config.nodes.query_analysis.enabled


def test_route_execution_nodes_fast_path_still_loads_short_term_memory() -> None:
    """fast_path refreshes short-term state while compose later gates injection."""

    assert _route_execution_nodes(_state("fast_path")) == ["short_term_memory_load"]


def test_deepagents_runtime_metadata_includes_route_for_middleware() -> None:
    """DeepAgents config/context carry route metadata consumed by middleware."""

    config, context = _deepagents_runtime_metadata(
        {
            "configurable": {"trace_id": "trace-1"},
            "metadata": {"session_id": "session-1"},
        },
        {"user_id": "user-1"},
        _state("rewrite_only", attachment=True),
    )

    assert config is not None
    assert config["configurable"]["graph_route_mode"] == "rewrite_only"
    assert config["metadata"]["memory_route_mode"] == "rewrite_only"
    assert config["metadata"]["has_attachment"] is True
    assert context["graph_route_mode"] == "rewrite_only"
    assert context["user_id"] == "user-1"


def test_route_execution_nodes_fast_path_parses_attachment_before_short_term() -> None:
    """fast_path with an attachment runs attachment_parse then short-term load only."""

    assert _route_execution_nodes(_state("fast_path", attachment=True)) == [
        "attachment_parse",
        "short_term_memory_load",
    ]


def test_route_execution_nodes_rewrite_only_runs_short_term_and_rewrite() -> None:
    """rewrite_only runs short-term load and lightweight query understanding."""

    assert _route_execution_nodes(_state("rewrite_only")) == [
        "short_term_memory_load",
        "query_understanding",
    ]


def test_route_execution_nodes_full_recall_runs_everything() -> None:
    """full_recall runs analysis once instead of separate rewrite and split nodes."""

    assert _route_execution_nodes(_state("full_recall")) == [
        "attachment_parse",
        "short_term_memory_load",
        "long_term_memory_load",
        "query_understanding",
        "intent_memory_recall",
    ]


def test_route_execution_nodes_clarify_runs_nothing_even_with_attachment() -> None:
    """clarify short-circuits to no nodes so the graph can branch to the interrupt."""

    assert _route_execution_nodes(_state("clarify", attachment=True)) == []


def test_route_execution_nodes_unknown_mode_defaults_to_full_recall() -> None:
    """An invalid/missing route mode conservatively falls back to full recall."""

    assert _route_execution_nodes(_state("bogus_mode")) == [
        "attachment_parse",
        "short_term_memory_load",
        "long_term_memory_load",
        "query_understanding",
        "intent_memory_recall",
    ]


def test_route_after_query_understanding_upgrades_profile_dependency() -> None:
    """A rewrite-only profile/memory dependency should continue into full recall."""

    state = {
        **_state("rewrite_only"),
        "messages": [{"role": "user", "content": "所以你该叫我什么？"}],
        QUERY_REWRITE_STATE_KEY: "用户询问助手应该如何称呼自己",
    }

    assert _route_after_optional_node("query_understanding", state) == "long_term_memory_load"
    assert state["memory_route_result"]["mode"] == "full_recall"
    assert state["_graph_route_mode"] == "full_recall"
    assert state[INTENT_SPLIT_STATE_KEY] == [
        {
            "sub_intent": "用户询问助手应该如何称呼自己",
            "keywords": [],
            "intent_type": "read",
            "source": "context_requirement_after_query_understanding",
        }
    ]


def test_route_after_query_understanding_keeps_local_reference_rewrite_only() -> None:
    """A local previous-turn reference should not be upgraded to long-term recall."""

    state = {
        **_state("rewrite_only"),
        "messages": [{"role": "user", "content": "继续"}],
        QUERY_REWRITE_STATE_KEY: "查询上一轮任务",
    }

    assert _route_after_optional_node("query_understanding", state) == (
        "message_context_compose"
    )
    assert state["memory_route_result"]["mode"] == "rewrite_only"
    assert INTENT_SPLIT_STATE_KEY not in state


def test_route_after_upgraded_long_term_skips_second_query_understanding() -> None:
    """An upgraded route loads long-term memory, then goes directly to recall."""

    state = {
        **_state("full_recall"),
        "_route_upgraded_after_query_understanding": True,
    }

    assert _route_after_optional_node("long_term_memory_load", state) == (
        "intent_memory_recall"
    )


def test_route_after_attachment_parse_blocks_when_attachment_is_unusable() -> None:
    """Unsupported attachment parse results stop before memory or core-agent work."""

    state = {
        **_state("full_recall", attachment=True),
        ATTACHMENT_PARSE_COMPLETE_STATE_KEY: False,
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [
            {
                "filename": "report.pdf",
                "parse_mode": "unsupported",
                "parsed_text": "附件解析失败：模型调用失败（Request timed out.）。",
            }
        ],
    }

    assert _route_after_optional_node("attachment_parse", state) == "blocked_response"
    assert "附件已收到，但内容解析失败" in state["blocked_response"]
    assert "Request timed out" in state["blocked_response"]


def test_route_after_attachment_parse_continues_when_extracted_text_is_truncated() -> None:
    """Valid but incomplete extraction still continues through normal route nodes."""

    state = {
        **_state("full_recall", attachment=True),
        ATTACHMENT_PARSE_COMPLETE_STATE_KEY: False,
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [
            {
                "filename": "report.pdf",
                "parse_mode": "pdf_text",
                "parsed_text": "可用正文片段",
            }
        ],
    }

    assert _route_after_optional_node("attachment_parse", state) == "short_term_memory_load"
    assert "blocked_response" not in state
