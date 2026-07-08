"""User resident memory graph node.

Runs unconditionally after compliance review and before the memory route gate, so
always-resident user memory reaches the model on every turn regardless of the chosen
route mode. It loads two kinds of resident memory into graph state:

* the mandatory system constraints (``config/ORANGE-AGENT.md``), injected by the
  always-run message-context composer as the highest-priority system message; and
* the five persistent long-term documents (user identity, preferences, recent interests,
  explicit memories, and long-term rules), each kept in its own state field so the composer
  can fuse them with route-gated recall memory at assembly time.

Document loading is deterministic (no LLM) and degrades to empty fields when the store or
identifiers are unavailable, so the turn is never blocked.
"""

from __future__ import annotations

import logging
from typing import Any

from orange_agent.graph.nodes.user_resident_memory.system_constraint import (
    load_system_constraint_text,
)
from orange_agent.long_term_documents import (
    assemble_resident_sections,
    load_long_term_documents,
)

logger = logging.getLogger("orange_agent")

SYSTEM_CONSTRAINTS_STATE_KEY = "system_constraints"
RESIDENT_USER_IDENTITY_STATE_KEY = "resident_user_identity"
RESIDENT_USER_PREFERENCES_STATE_KEY = "resident_user_preferences"
RESIDENT_RECENT_INTERESTS_STATE_KEY = "resident_recent_interests"
RESIDENT_EXPLICIT_MEMORIES_STATE_KEY = "resident_explicit_memories"
RESIDENT_LONG_TERM_RULES_STATE_KEY = "resident_long_term_rules"

_RESIDENT_LONG_TERM_SECTION_TO_STATE_KEY = {
    "user_identity": RESIDENT_USER_IDENTITY_STATE_KEY,
    "user_preferences": RESIDENT_USER_PREFERENCES_STATE_KEY,
    "recent_interested_topics": RESIDENT_RECENT_INTERESTS_STATE_KEY,
    "explicit_memories": RESIDENT_EXPLICIT_MEMORIES_STATE_KEY,
    "long_term_rules": RESIDENT_LONG_TERM_RULES_STATE_KEY,
}
_RESIDENT_LONG_TERM_STABLE_SECTIONS = (
    "user_identity",
    "user_preferences",
    "explicit_memories",
    "long_term_rules",
)

# Maps the assemble_resident_sections section name to its distinct graph-state field.
_SECTION_TO_STATE_KEY = {
    "user_identity": RESIDENT_USER_IDENTITY_STATE_KEY,
    "user_preferences": RESIDENT_USER_PREFERENCES_STATE_KEY,
    "recent_interests": RESIDENT_RECENT_INTERESTS_STATE_KEY,
    "explicit_memories": RESIDENT_EXPLICIT_MEMORIES_STATE_KEY,
    "long_term_rules": RESIDENT_LONG_TERM_RULES_STATE_KEY,
}
RESIDENT_DOCUMENT_STATE_KEYS: tuple[str, ...] = tuple(_SECTION_TO_STATE_KEY.values())


class UserResidentMemoryNode:
    """Load always-resident user memory (constraints + persistent documents) into state."""

    def __init__(
        self,
        source_path: str = "",
        *,
        memory_store: Any | None = None,
        namespace_prefix: str = "orange-agent",
    ) -> None:
        """Store the constraint source path and the memory store used for documents."""

        self._source_path = source_path or ""
        self._memory_store = memory_store
        self._namespace_prefix = namespace_prefix

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a state update with the mandatory constraints and resident documents.

        Constraints come from ``config/ORANGE-AGENT.md`` (cached, negligible per-turn
        cost). The five persistent documents are read deterministically from the memory
        store into distinct fields; a missing store/user yields empty fields without
        raising, keeping the turn unblocked.
        """

        update: dict[str, Any] = {
            SYSTEM_CONSTRAINTS_STATE_KEY: load_system_constraint_text(self._source_path)
        }
        update.update(await self._load_resident_documents(state))
        return update

    async def _load_resident_documents(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return the five resident document fields, empty when unavailable."""

        empty = {state_key: [] for state_key in RESIDENT_DOCUMENT_STATE_KEYS}
        user_id = self._state_text(state, "user_id")
        if self._memory_store is None or not user_id:
            return empty
        try:
            documents = await load_long_term_documents(
                self._memory_store, self._namespace_prefix, user_id
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.user_resident_memory.documents_load_failed user_id=%s",
                user_id,
            )
            return empty
        sections = assemble_resident_sections(documents)
        return {
            _SECTION_TO_STATE_KEY[section]: entries
            for section, entries in sections.items()
        }

    def _state_text(self, state: dict[str, Any], key: str) -> str:
        """Return a stripped string field from graph state."""

        value = state.get(key)
        if not isinstance(value, str):
            return ""
        return value.strip()


def merge_resident_long_term_memory(
    memory: dict[str, Any] | None,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Return recall-time long-term memory with resident sections merged in.

    Stable resident sections overwrite missing or stale recall sections, and resident
    recent interests are prepended to any recalled recent interests so durable background
    facts stay ahead of route-gated recall.
    """

    merged = dict(memory) if isinstance(memory, dict) else {}
    resident_sections = _resident_long_term_sections(state)
    for section in _RESIDENT_LONG_TERM_STABLE_SECTIONS:
        resident_value = resident_sections[section]
        if resident_value:
            merged[section] = resident_value
    resident_recent_interests = resident_sections["recent_interested_topics"]
    if resident_recent_interests:
        merged["recent_interested_topics"] = [
            *resident_recent_interests,
            *_state_list(merged.get("recent_interested_topics")),
        ]
    return merged


def _resident_long_term_sections(state: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return canonical resident long-term sections normalized from graph state."""

    return {
        section: _state_list(state.get(state_key))
        for section, state_key in _RESIDENT_LONG_TERM_SECTION_TO_STATE_KEY.items()
    }


def _state_list(value: Any) -> list[dict[str, Any]]:
    """Return a list of resident memory entries, filtering out invalid values."""

    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]
