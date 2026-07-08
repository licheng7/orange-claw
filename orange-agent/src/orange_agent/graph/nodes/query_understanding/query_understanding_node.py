"""Mode-dispatching query understanding graph node."""

from __future__ import annotations

from typing import Any

from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_analysis import QueryAnalysisNode
from orange_agent.graph.nodes.query_rewrite import QueryRewriteNode

QUERY_UNDERSTANDING_ROUTE_MODES = {"fast_path", "rewrite_only", "full_recall", "clarify"}
QUERY_UNDERSTANDING_NOOP_ROUTE_MODES = {"fast_path", "clarify"}


class QueryUnderstandingNode:
    """Dispatch query understanding to the lightweight or full-recall strategy."""

    def __init__(
        self,
        *,
        rewrite_node: QueryRewriteNode,
        analysis_node: QueryAnalysisNode,
    ) -> None:
        """Store mode-specific strategy nodes used by the unified graph step."""

        self._rewrite_node = rewrite_node
        self._analysis_node = analysis_node

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Run the selected strategy or no-op for routes that skip understanding."""

        mode = self._memory_route_mode(state)
        if mode in QUERY_UNDERSTANDING_NOOP_ROUTE_MODES:
            return {}
        if mode == "rewrite_only":
            return await self._rewrite_node(state)
        return await self._analysis_node(state)

    def _memory_route_mode(self, state: dict[str, Any]) -> str:
        """Return the selected route mode, defaulting to full recall for safety."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return "full_recall"
        mode = str(route.get("mode", "")).strip()
        if mode in QUERY_UNDERSTANDING_ROUTE_MODES:
            return mode
        return "full_recall"
