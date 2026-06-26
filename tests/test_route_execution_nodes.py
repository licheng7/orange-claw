"""Unit tests for outer-graph route node selection (_route_execution_nodes)."""

from orange_agent.graph.runtime import _route_execution_nodes


def _state(mode: str, *, attachment: bool = False) -> dict:
    """Build a minimal graph state carrying a route mode and optional attachment."""

    state: dict = {"memory_route_result": {"mode": mode}}
    if attachment:
        state["attachment_context"] = {"filename": "f.txt"}
    return state


def test_route_execution_nodes_fast_path_skips_all_memory_nodes() -> None:
    """fast_path runs no memory-flow nodes when there is no attachment."""

    assert _route_execution_nodes(_state("fast_path")) == []


def test_route_execution_nodes_fast_path_only_parses_attachment() -> None:
    """fast_path with an attachment runs attachment_parse and nothing else."""

    assert _route_execution_nodes(_state("fast_path", attachment=True)) == ["attachment_parse"]


def test_route_execution_nodes_rewrite_only_runs_short_term_and_rewrite() -> None:
    """rewrite_only runs short-term load and query rewrite, skipping recall work."""

    assert _route_execution_nodes(_state("rewrite_only")) == [
        "short_term_memory_load",
        "query_rewrite",
    ]


def test_route_execution_nodes_full_recall_runs_everything() -> None:
    """full_recall runs the entire memory flow including attachment_parse."""

    assert _route_execution_nodes(_state("full_recall")) == [
        "attachment_parse",
        "short_term_memory_load",
        "long_term_memory_load",
        "query_rewrite",
        "intent_split",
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
        "query_rewrite",
        "intent_split",
        "intent_memory_recall",
    ]
