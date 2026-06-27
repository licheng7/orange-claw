"""User resident memory graph node.

Runs unconditionally after compliance review and before the memory route gate, so the
mandatory system constraints (``config/ORANGE-AGENT.md``) reach the model on every turn
regardless of the chosen route mode. The node only loads the constraint text into graph
state; the always-run message-context composer injects it as the highest-priority system
message. The "resident memory" name leaves room to host other always-on user memory here
later.
"""

from __future__ import annotations

import logging
from typing import Any

from orange_agent.graph.nodes.user_resident_memory.system_constraint import (
    load_system_constraint_text,
)

logger = logging.getLogger("orange_agent")

SYSTEM_CONSTRAINTS_STATE_KEY = "system_constraints"


class UserResidentMemoryNode:
    """Load always-resident user memory (mandatory constraints) into graph state."""

    def __init__(self, source_path: str = "") -> None:
        """Store the constraint source path read from ``agent.memory.source_path``."""

        self._source_path = source_path or ""

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a state update carrying the mandatory system-constraint text.

        Reads ``config/ORANGE-AGENT.md`` (cached, so per-turn cost is negligible). A
        missing/empty source yields "" without raising, keeping the turn unblocked.
        """

        _ = state
        return {
            SYSTEM_CONSTRAINTS_STATE_KEY: load_system_constraint_text(self._source_path)
        }
