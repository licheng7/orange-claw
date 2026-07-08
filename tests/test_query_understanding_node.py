"""Unit tests for the unified query-understanding dispatcher node."""

from typing import Any

import pytest
from orange_agent.graph.nodes.query_understanding import QueryUnderstandingNode


class RecordingNode:
    """Async callable test double that records graph states it receives."""

    def __init__(self, update: dict[str, Any]) -> None:
        """Store the fixed update returned by the test double."""

        self.update = update
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Record the input state and return the configured update."""

        self.calls.append(state)
        return self.update


@pytest.mark.asyncio
async def test_query_understanding_rewrite_only_uses_rewrite_node() -> None:
    """rewrite_only mode should execute the lightweight rewrite strategy."""

    rewrite_node = RecordingNode({"query_rewrite_result": "rewritten"})
    analysis_node = RecordingNode({"intent_split_result": []})
    node = QueryUnderstandingNode(
        rewrite_node=rewrite_node,  # type: ignore[arg-type]
        analysis_node=analysis_node,  # type: ignore[arg-type]
    )

    result = await node({"memory_route_result": {"mode": "rewrite_only"}})

    assert result == {"query_rewrite_result": "rewritten"}
    assert len(rewrite_node.calls) == 1
    assert analysis_node.calls == []


@pytest.mark.asyncio
async def test_query_understanding_full_recall_uses_analysis_node() -> None:
    """full_recall mode should execute the combined analysis strategy."""

    rewrite_node = RecordingNode({"query_rewrite_result": "rewritten"})
    analysis_node = RecordingNode({"intent_split_result": [{"id": "i1"}]})
    node = QueryUnderstandingNode(
        rewrite_node=rewrite_node,  # type: ignore[arg-type]
        analysis_node=analysis_node,  # type: ignore[arg-type]
    )

    result = await node({"memory_route_result": {"mode": "full_recall"}})

    assert result == {"intent_split_result": [{"id": "i1"}]}
    assert rewrite_node.calls == []
    assert len(analysis_node.calls) == 1


@pytest.mark.asyncio
async def test_query_understanding_missing_route_defaults_to_analysis_node() -> None:
    """Missing route metadata should conservatively use full-recall analysis."""

    rewrite_node = RecordingNode({"query_rewrite_result": "rewritten"})
    analysis_node = RecordingNode({"intent_split_result": [{"id": "i1"}]})
    node = QueryUnderstandingNode(
        rewrite_node=rewrite_node,  # type: ignore[arg-type]
        analysis_node=analysis_node,  # type: ignore[arg-type]
    )

    result = await node({})

    assert result == {"intent_split_result": [{"id": "i1"}]}
    assert rewrite_node.calls == []
    assert len(analysis_node.calls) == 1


@pytest.mark.asyncio
async def test_query_understanding_invalid_route_defaults_to_analysis_node() -> None:
    """Unknown route modes should conservatively use full-recall analysis."""

    rewrite_node = RecordingNode({"query_rewrite_result": "rewritten"})
    analysis_node = RecordingNode({"intent_split_result": [{"id": "i1"}]})
    node = QueryUnderstandingNode(
        rewrite_node=rewrite_node,  # type: ignore[arg-type]
        analysis_node=analysis_node,  # type: ignore[arg-type]
    )

    result = await node({"memory_route_result": {"mode": "bogus_mode"}})

    assert result == {"intent_split_result": [{"id": "i1"}]}
    assert rewrite_node.calls == []
    assert len(analysis_node.calls) == 1


@pytest.mark.asyncio
async def test_query_understanding_fast_path_direct_call_noops() -> None:
    """fast_path mode should not call either strategy if invoked directly."""

    rewrite_node = RecordingNode({"query_rewrite_result": "rewritten"})
    analysis_node = RecordingNode({"query_rewrite_fallback_reason": "not_full_recall"})
    node = QueryUnderstandingNode(
        rewrite_node=rewrite_node,  # type: ignore[arg-type]
        analysis_node=analysis_node,  # type: ignore[arg-type]
    )

    result = await node({"memory_route_result": {"mode": "fast_path"}})

    assert result == {}
    assert rewrite_node.calls == []
    assert analysis_node.calls == []


@pytest.mark.asyncio
async def test_query_understanding_clarify_route_direct_call_noops() -> None:
    """clarify mode should not call either strategy if invoked directly."""

    rewrite_node = RecordingNode({"query_rewrite_result": "rewritten"})
    analysis_node = RecordingNode({"query_rewrite_fallback_reason": "not_full_recall"})
    node = QueryUnderstandingNode(
        rewrite_node=rewrite_node,  # type: ignore[arg-type]
        analysis_node=analysis_node,  # type: ignore[arg-type]
    )

    result = await node({"memory_route_result": {"mode": "clarify"}})

    assert result == {}
    assert rewrite_node.calls == []
    assert analysis_node.calls == []
