"""LLM-assisted user-level long-term memory updates."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.memory_compression import _build_chat_model, _invoke_json
from orange_agent.memory_store import user_memory_namespace

logger = logging.getLogger("orange_agent")

USER_PREFERENCES_KEY = "/memories/user_preferences.json"
RECENT_INTERESTS_KEY = "/memories/recent_interests.json"
EXPLICIT_MEMORIES_KEY = "/memories/explicit_memories.json"

USER_PREFERENCES_LIMIT = 50
RECENT_INTERESTS_LIMIT = 20
EXPLICIT_MEMORIES_LIMIT = 50

LONG_TERM_MEMORY_KEYS = (
    USER_PREFERENCES_KEY,
    RECENT_INTERESTS_KEY,
    EXPLICIT_MEMORIES_KEY,
)

_SECTION_BY_KEY = {
    USER_PREFERENCES_KEY: "user_preferences",
    RECENT_INTERESTS_KEY: "recent_interests",
    EXPLICIT_MEMORIES_KEY: "explicit_memories",
}

_KEY_BY_SECTION = {value: key for key, value in _SECTION_BY_KEY.items()}

_LIMIT_BY_KEY = {
    USER_PREFERENCES_KEY: USER_PREFERENCES_LIMIT,
    RECENT_INTERESTS_KEY: RECENT_INTERESTS_LIMIT,
    EXPLICIT_MEMORIES_KEY: EXPLICIT_MEMORIES_LIMIT,
}


@dataclass(frozen=True)
class LongTermMemoryTurn:
    """A completed user turn used for long-term memory extraction."""

    user_id: str
    session_id: str
    user_message: str
    mentioned_at: str


class LongTermMemoryUpdater:
    """Extract and merge durable user memories into filesystem memory keys."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        chat_model: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        self._config = config
        self._memory_store = memory_store
        self._chat_model = chat_model
        self._lazy_dependencies = lazy_dependencies

    @classmethod
    def from_agent(cls, agent: Any) -> LongTermMemoryUpdater | None:
        """Build an updater when the agent has an enabled long-term memory store."""

        if not agent.config.memory.enabled or agent.memory_store is None:
            return None
        return cls(
            config=agent.config,
            memory_store=agent.memory_store,
            lazy_dependencies=True,
        )

    async def update_from_turn(self, turn: LongTermMemoryTurn) -> None:
        """Analyze one user input and update any changed long-term memory keys."""

        if self._memory_store is None:
            return
        namespace = user_memory_namespace(self._config.memory.namespace_prefix, turn.user_id)
        current = await self._read_documents(namespace)
        parsed = self._invoke_update(turn, current)
        for key in LONG_TERM_MEMORY_KEYS:
            section = _SECTION_BY_KEY[key]
            decision = parsed.get(section)
            if not isinstance(decision, dict):
                continue
            action = str(decision.get("action", "no_op")).strip().lower()
            if action == "no_op":
                continue
            entries = _entries_for_update_decision(
                action=action,
                current_entries=current[key].get("entries", []),
                proposed_entries=decision.get("entries"),
                mentioned_at=turn.mentioned_at,
                limit=_LIMIT_BY_KEY[key],
            )
            if entries == current[key].get("entries", []):
                continue
            document = _memory_document(section, entries)
            await asyncio.to_thread(self._memory_store.put, namespace, key, _store_value(document))

    async def _read_documents(
        self,
        namespace: tuple[str, str, str],
    ) -> dict[str, dict[str, Any]]:
        """Read all managed memory keys, returning empty documents for missing keys."""

        documents: dict[str, dict[str, Any]] = {}
        for key in LONG_TERM_MEMORY_KEYS:
            item = await asyncio.to_thread(self._memory_store.get, namespace, key)
            documents[key] = _document_from_store_item(item, _SECTION_BY_KEY[key])
        return documents

    def _invoke_update(
        self,
        turn: LongTermMemoryTurn,
        current: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Ask the chat model to decide whether each managed key should change."""

        chat_model = self._chat_model
        if chat_model is None and self._lazy_dependencies:
            chat_model = _build_chat_model(self._config)
            self._chat_model = chat_model
        try:
            parsed = _invoke_json(chat_model, _update_prompt(turn, current))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.memory.long_term.no_op user_id=%s session_id=%s "
                "error_type=%s error=%s",
                turn.user_id,
                turn.session_id,
                type(exc).__name__,
                str(exc),
            )
            return _no_op_update()
        memories = parsed.get("memories", parsed)
        if not isinstance(memories, dict):
            logger.warning(
                "agent.memory.long_term.no_op user_id=%s session_id=%s "
                "error_type=%s error=%s",
                turn.user_id,
                turn.session_id,
                "ValueError",
                "Long-term memory response must contain a memories object.",
            )
            return _no_op_update()
        return memories


async def load_long_term_memory_documents(
    *,
    config: AgentConfig,
    memory_store: Any,
    user_id: str,
) -> dict[str, dict[str, Any]]:
    """Load managed long-term memory keys for runtime context rendering."""

    namespace = user_memory_namespace(config.memory.namespace_prefix, user_id)
    documents: dict[str, dict[str, Any]] = {}
    for key in LONG_TERM_MEMORY_KEYS:
        item = await asyncio.to_thread(memory_store.get, namespace, key)
        documents[key] = _document_from_store_item(item, _SECTION_BY_KEY[key])
    return documents


def render_long_term_memory_context(documents: dict[str, dict[str, Any]]) -> list[str]:
    """Render managed long-term memory documents into system-context lines."""

    sections = [
        ("User preferences and decisions:", USER_PREFERENCES_KEY),
        ("Recent user interests:", RECENT_INTERESTS_KEY),
        ("Explicitly saved user memories:", EXPLICIT_MEMORIES_KEY),
    ]
    lines: list[str] = []
    for title, key in sections:
        entries = documents.get(key, {}).get("entries", [])
        if not isinstance(entries, list) or not entries:
            continue
        if not lines:
            lines.append("Long-term user memories:")
        lines.append("")
        lines.append(title)
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                continue
            lines.append(f"{index}. {entry.get('text', '')}")
            lines.append(f"   mentioned_at: {entry.get('mentioned_at', '')}")
            text_dates = entry.get("text_dates", [])
            if isinstance(text_dates, list) and text_dates:
                lines.append(f"   text_dates: {', '.join(str(item) for item in text_dates)}")
            evidence = str(entry.get("evidence", "")).strip()
            if evidence:
                lines.append(f"   evidence: {evidence}")
    return lines


def _memory_document(section: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Create the canonical JSON document stored under a managed key."""

    return {
        "version": 1,
        "type": section,
        "updated_at": _utc_now(),
        "entries": entries,
    }


def _no_op_update() -> dict[str, dict[str, Any]]:
    """Return an update decision that leaves every managed memory key unchanged."""

    return {
        section: {"action": "no_op", "entries": []}
        for section in _SECTION_BY_KEY.values()
    }


def _store_value(document: dict[str, Any]) -> dict[str, str]:
    """Wrap a memory document in DeepAgents filesystem-compatible store value."""

    return {
        "content": json.dumps(document, ensure_ascii=False, separators=(",", ":")),
        "encoding": "utf-8",
        "kind": "long_term_memory",
    }


def _document_from_store_item(item: Any, section: str) -> dict[str, Any]:
    """Parse one filesystem memory item, tolerating missing or legacy content."""

    if item is None:
        return _memory_document(section, [])
    value = getattr(item, "value", item)
    if not isinstance(value, dict):
        return _memory_document(section, [])
    content = value.get("content")
    if isinstance(content, list):
        content = "\n".join(str(line) for line in content)
    if not isinstance(content, str) or not content.strip():
        return _memory_document(section, [])
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return _memory_document(section, [])
    if not isinstance(parsed, dict):
        return _memory_document(section, [])
    entries = _normalize_entries(
        parsed.get("entries"),
        mentioned_at=str(parsed.get("updated_at") or _utc_now()),
        limit=_LIMIT_BY_KEY[_KEY_BY_SECTION[section]],
    )
    return {
        "version": 1,
        "type": section,
        "updated_at": str(parsed.get("updated_at") or _utc_now()),
        "entries": entries,
    }


def _normalize_entries(
    value: Any,
    *,
    mentioned_at: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Normalize LLM or stored entries and apply the retention limit."""

    if not isinstance(value, list):
        return []
    entries: list[dict[str, Any]] = []
    now = _utc_now()
    for item in value:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        text_dates = item.get("text_dates", [])
        if not isinstance(text_dates, list):
            text_dates = []
        entry_id = str(item.get("id", "")).strip() or str(uuid.uuid4())
        entries.append(
            {
                "id": entry_id,
                "text": text,
                "category": str(item.get("category", "")).strip() or "general",
                "mentioned_at": str(item.get("mentioned_at", "")).strip() or mentioned_at,
                "text_dates": [str(date).strip() for date in text_dates if str(date).strip()],
                "evidence": str(item.get("evidence", "")).strip(),
                "updated_at": str(item.get("updated_at", "")).strip() or now,
            }
        )
    return entries[-limit:]


def _entries_for_update_decision(
    *,
    action: str,
    current_entries: Any,
    proposed_entries: Any,
    mentioned_at: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Resolve one LLM memory action into the entries that should be stored."""

    if action == "append":
        existing = _normalize_entries(current_entries, mentioned_at=mentioned_at, limit=limit)
        additions = _normalize_entries(proposed_entries, mentioned_at=mentioned_at, limit=limit)
        return [*existing, *additions][-limit:]
    if action in {"update", "merge"}:
        return _normalize_entries(proposed_entries, mentioned_at=mentioned_at, limit=limit)
    return _normalize_entries(current_entries, mentioned_at=mentioned_at, limit=limit)


def _update_prompt(
    turn: LongTermMemoryTurn,
    current: dict[str, dict[str, Any]],
) -> str:
    """Build the strict JSON prompt for one long-term memory update."""

    current_payload = {
        _SECTION_BY_KEY[key]: document.get("entries", [])
        for key, document in current.items()
        if key in _SECTION_BY_KEY
    }
    payload = {
        "mentioned_at": turn.mentioned_at,
        "user_input": turn.user_message,
        "current_memories": current_payload,
        "memory_types": {
            "user_preferences": "User preferences and user decisions.",
            "recent_interests": "Topics the user is recently interested in.",
            "explicit_memories": "Information the user explicitly asked to save or remember.",
        },
    }
    return (
        "Return strict JSON only. Analyze only user_input; do not infer from assistant "
        "messages. Update three user-level memory lists. For each memory type, first "
        "decide whether existing memories need no_op, append, update, or merge. Use append "
        "only for new independent preferences, facts, or interests; for append, return only "
        "the new entries to add. Use update or merge when user_input corrects, negates, "
        "replaces, or consolidates an existing memory, including phrases such as 'not A, "
        "B', 'change it to B', 'from now on B', or 'that was wrong'. For update and merge, "
        "return the complete canonical final entries list for that memory type. When "
        "correcting an existing entry, reuse that entry id and update its text instead of "
        "adding a conflicting entry. Keep only the current valid version of any one topic "
        "or preference in the final entries; do not keep obsolete conflicting entries. "
        "Preserve useful existing entry ids when updating or merging. Extract text_dates "
        "only from dates explicitly present in user_input; normalize recognizable dates to "
        "ISO 8601 strings and use [] when none are present. Never exceed these limits: "
        "user_preferences 50, recent_interests 20, explicit_memories 50. Response shape: "
        '{"memories":{"user_preferences":{"action":"no_op|append|update|merge",'
        '"entries":[]},"recent_interests":{"action":"no_op|append|update|merge",'
        '"entries":[]},"explicit_memories":{"action":"no_op|append|update|merge",'
        '"entries":[]}}}. Payload:\n'
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _utc_now() -> str:
    """Return the current UTC timestamp as ISO text."""

    return datetime.now(UTC).isoformat()
