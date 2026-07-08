"""LLM-assisted user-level long-term memory updates."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from orange_common.onboarding import identity_field_keys

from orange_agent.config import AgentConfig
from orange_agent.llm_tasks import LlmTaskContext, LlmTaskOptions, LlmTaskRunner
from orange_agent.memory_compression import _build_chat_model
from orange_agent.memory_intents import rule_fallback_memory_update
from orange_agent.memory_store import user_memory_namespace
from orange_agent.prompts.memory import render_long_term_memory_update_prompt

logger = logging.getLogger("orange_agent")

USER_PREFERENCES_KEY = "/memories/user_preferences.json"
USER_IDENTITY_KEY = "/memories/user_identity.json"
RECENT_INTERESTS_KEY = "/memories/recent_interests.json"
EXPLICIT_MEMORIES_KEY = "/memories/explicit_memories.json"
LONG_TERM_RULES_KEY = "/memories/long_term_rules.json"

USER_PREFERENCES_LIMIT = 50
RECENT_INTERESTS_LIMIT = 20
EXPLICIT_MEMORIES_LIMIT = 50
USER_IDENTITY_FIELD_KEYS = identity_field_keys()

LONG_TERM_MEMORY_KEYS = (
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
    RECENT_INTERESTS_KEY,
    EXPLICIT_MEMORIES_KEY,
)

LONG_TERM_DOCUMENT_KEYS = (
    *LONG_TERM_MEMORY_KEYS,
    LONG_TERM_RULES_KEY,
)

_SECTION_BY_KEY = {
    USER_IDENTITY_KEY: "user_identity",
    USER_PREFERENCES_KEY: "user_preferences",
    RECENT_INTERESTS_KEY: "recent_interests",
    EXPLICIT_MEMORIES_KEY: "explicit_memories",
    LONG_TERM_RULES_KEY: "long_term_rules",
}

_KEY_BY_SECTION = {value: key for key, value in _SECTION_BY_KEY.items()}

_LIMIT_BY_KEY = {
    USER_PREFERENCES_KEY: USER_PREFERENCES_LIMIT,
    RECENT_INTERESTS_KEY: RECENT_INTERESTS_LIMIT,
    EXPLICIT_MEMORIES_KEY: EXPLICIT_MEMORIES_LIMIT,
    LONG_TERM_RULES_KEY: EXPLICIT_MEMORIES_LIMIT,
}

_ENTRY_MEMORY_KEYS = (
    USER_PREFERENCES_KEY,
    RECENT_INTERESTS_KEY,
    EXPLICIT_MEMORIES_KEY,
)


@dataclass(frozen=True)
class LongTermMemoryTurn:
    """A completed user turn used for long-term memory extraction."""

    user_id: str
    session_id: str
    user_message: str
    mentioned_at: str
    source_turn_id: str = ""
    suppress_explicit_memories: bool = False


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
        if turn.source_turn_id and self._turn_already_applied(current, turn.source_turn_id):
            return
        parsed = await self._invoke_update(turn, current)
        identity = _identity_fields_for_update_decision(
            current_fields=current[USER_IDENTITY_KEY].get("fields"),
            decision=parsed.get("user_identity"),
        )
        if identity != _fixed_identity_fields(current[USER_IDENTITY_KEY].get("fields")):
            document = _identity_document(
                identity,
                session_id=turn.session_id,
                source="long_term_memory",
                onboarding_id=str(current[USER_IDENTITY_KEY].get("onboarding_id") or ""),
            )
            await asyncio.to_thread(
                self._memory_store.put,
                namespace,
                USER_IDENTITY_KEY,
                _store_value(document),
            )
        for key in _ENTRY_MEMORY_KEYS:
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

    def _turn_already_applied(
        self,
        current: dict[str, dict[str, Any]],
        source_turn_id: str,
    ) -> bool:
        """Return whether this source turn has already been merged into current memory."""

        if not source_turn_id:
            return False
        for document in current.values():
            if source_turn_id in _normalize_source_turn_ids(document.get("source_turn_ids")):
                return True
            if str(document.get("source_turn_id", "")).strip() == source_turn_id:
                return True
            if _entries_contain_source_turn_id(document.get("entries"), source_turn_id):
                return True
        return False

    async def _read_documents(
        self,
        namespace: tuple[str, str, str],
    ) -> dict[str, dict[str, Any]]:
        """Read all managed memory keys, returning empty documents for missing keys."""

        documents: dict[str, dict[str, Any]] = {}
        for key in LONG_TERM_DOCUMENT_KEYS:
            item = await asyncio.to_thread(self._memory_store.get, namespace, key)
            documents[key] = _document_from_store_item(item, _SECTION_BY_KEY[key])
        return documents

    async def _invoke_update(
        self,
        turn: LongTermMemoryTurn,
        current: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Ask the chat model to decide whether each managed key should change.

        When explicit memories are suppressed for a future-intent creation turn,
        force that section back to no_op after parsing so model drift cannot
        write reminder or heartbeat instructions into durable explicit memory.
        """

        chat_model = self._chat_model
        if chat_model is None and self._lazy_dependencies:
            chat_model = _build_chat_model(
                self._config,
                timeout_seconds=self._config.memory.long_term_update.llm_timeout_seconds,
            )
            self._chat_model = chat_model
        fallback_update = rule_fallback_memory_update(
            turn.user_message,
            mentioned_at=turn.mentioned_at,
            source_turn_id=turn.source_turn_id,
        )
        result = await LlmTaskRunner(chat_model).ainvoke_json(
            prompt=_update_prompt(turn, current),
            options=LlmTaskOptions(
                name="long_term_memory_update",
                timeout_seconds=self._config.memory.long_term_update.llm_timeout_seconds,
                retry_attempts=1,
                repair_json=True,
            ),
            context=LlmTaskContext(user_id=turn.user_id, session_id=turn.session_id),
            validator=lambda parsed: parsed,
            fallback=lambda exc: fallback_update,
        )
        parsed = result.value
        if result.used_fallback:
            if _has_update_action(fallback_update):
                logger.warning(
                    "agent.memory.long_term.rule_fallback user_id=%s session_id=%s "
                    "error_type=%s",
                    turn.user_id,
                    turn.session_id,
                    result.error_type or "",
                )
            else:
                logger.warning(
                    "agent.memory.long_term.no_op user_id=%s session_id=%s "
                    "error_type=%s",
                    turn.user_id,
                    turn.session_id,
                    result.error_type or "",
                )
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
        if turn.suppress_explicit_memories:
            memories["explicit_memories"] = {"action": "no_op", "entries": []}
        _attach_source_turn_id(memories, turn.source_turn_id)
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
    for key in LONG_TERM_DOCUMENT_KEYS:
        item = await asyncio.to_thread(memory_store.get, namespace, key)
        documents[key] = _document_from_store_item(item, _SECTION_BY_KEY[key])
    return documents


def render_long_term_memory_context(documents: dict[str, dict[str, Any]]) -> list[str]:
    """Render managed long-term memory documents into system-context lines."""

    sections = [
        ("User identity from onboarding:", USER_IDENTITY_KEY),
        ("User preferences and decisions:", USER_PREFERENCES_KEY),
        ("Recent user interests:", RECENT_INTERESTS_KEY),
        ("Explicitly saved user memories:", EXPLICIT_MEMORIES_KEY),
        ("Long-term rules:", LONG_TERM_RULES_KEY),
    ]
    lines: list[str] = []
    for title, key in sections:
        document = documents.get(key, {})
        if key == USER_IDENTITY_KEY:
            rendered_identity = _render_identity_fields(document)
            if not rendered_identity:
                continue
            if not lines:
                lines.append("Long-term user memories:")
            lines.append("")
            lines.append(title)
            lines.extend(rendered_identity)
            continue
        entries = document.get("entries", [])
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


def _identity_document(
    fields: dict[str, str] | None = None,
    *,
    session_id: str = "",
    source: str = "",
    onboarding_id: str = "",
) -> dict[str, Any]:
    """Create the canonical user identity document with fixed field keys and metadata."""

    document = {
        "version": 1,
        "type": "user_identity",
        "updated_at": _utc_now(),
        "fields": _fixed_identity_fields(fields),
    }
    if session_id:
        document["session_id"] = session_id
    if source:
        document["source"] = source
    if onboarding_id:
        document["onboarding_id"] = onboarding_id
    return document


def _no_op_update() -> dict[str, dict[str, Any]]:
    """Return an update decision that leaves every managed memory key unchanged."""

    return {
        "user_identity": {"action": "no_op", "fields": {}},
        "user_preferences": {"action": "no_op", "entries": []},
        "recent_interests": {"action": "no_op", "entries": []},
        "explicit_memories": {"action": "no_op", "entries": []},
    }


def _has_update_action(update: dict[str, Any]) -> bool:
    """Return whether a parsed memory update contains any non-no-op action."""

    for decision in update.values():
        if not isinstance(decision, dict):
            continue
        if str(decision.get("action", "no_op")).strip().lower() != "no_op":
            return True
    return False


def _attach_source_turn_id(memories: dict[str, Any], source_turn_id: str) -> None:
    """Attach a source-turn ID to parsed list entries when the model omitted it."""

    normalized = source_turn_id.strip()
    if not normalized:
        return
    for section in ("user_preferences", "recent_interests", "explicit_memories"):
        decision = memories.get(section)
        if not isinstance(decision, dict):
            continue
        entries = decision.get("entries")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            entry.setdefault("source_turn_id", normalized)
            source_turn_ids = entry.get("source_turn_ids")
            if not isinstance(source_turn_ids, list):
                entry["source_turn_ids"] = [normalized]
            elif normalized not in [str(item).strip() for item in source_turn_ids]:
                source_turn_ids.append(normalized)


def _entries_contain_source_turn_id(entries: Any, source_turn_id: str) -> bool:
    """Return whether any stored list entry already cites a source turn."""

    if not isinstance(entries, list):
        return False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if source_turn_id in _normalize_source_turn_ids(entry.get("source_turn_ids")):
            return True
        if str(entry.get("source_turn_id", "")).strip() == source_turn_id:
            return True
    return False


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
        if section == "user_identity":
            return _identity_document()
        return _memory_document(section, [])
    value = getattr(item, "value", item)
    if not isinstance(value, dict):
        if section == "user_identity":
            return _identity_document()
        return _memory_document(section, [])
    content = value.get("content")
    if isinstance(content, list):
        content = "\n".join(str(line) for line in content)
    if not isinstance(content, str) or not content.strip():
        if section == "user_identity":
            return _identity_document()
        return _memory_document(section, [])
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        if section == "user_identity":
            return _identity_document()
        return _memory_document(section, [])
    if not isinstance(parsed, dict):
        if section == "user_identity":
            return _identity_document()
        return _memory_document(section, [])
    if section == "user_identity":
        fields = _fixed_identity_fields(parsed.get("fields"))
        return {
            "version": 1,
            "type": "user_identity",
            "updated_at": str(parsed.get("updated_at") or _utc_now()),
            "fields": fields,
            "onboarding_id": str(parsed.get("onboarding_id") or "").strip(),
            "session_id": str(parsed.get("session_id") or "").strip(),
            "source": str(parsed.get("source") or "").strip(),
        }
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
        source_turn_ids = _normalize_source_turn_ids(item.get("source_turn_ids"))
        source_turn_id = str(item.get("source_turn_id", "")).strip()
        if source_turn_id:
            source_turn_ids = _merge_source_turn_ids(source_turn_ids, source_turn_id)
        support_count = _safe_int(item.get("support_count"), default=1)
        text_value = text
        entries.append(
            {
                "id": entry_id,
                "text": text_value,
                "category": str(item.get("category", "")).strip() or "general",
                "semantic_key": _entry_semantic_key(item),
                "mentioned_at": str(item.get("mentioned_at", "")).strip() or mentioned_at,
                "text_dates": [str(date).strip() for date in text_dates if str(date).strip()],
                "evidence": str(item.get("evidence", "")).strip(),
                "updated_at": str(item.get("updated_at", "")).strip() or now,
                "first_seen_at": str(item.get("first_seen_at", "")).strip()
                or str(item.get("mentioned_at", "")).strip()
                or mentioned_at,
                "last_seen_at": str(item.get("last_seen_at", "")).strip()
                or str(item.get("mentioned_at", "")).strip()
                or mentioned_at,
                "support_count": support_count,
                "source_turn_ids": source_turn_ids,
                "source_turn_id": source_turn_id,
                "status": str(item.get("status", "")).strip()
                or _entry_status(text_value, support_count=support_count),
            }
        )
    return entries[-limit:]


def _normalize_identity_fields(value: Any) -> dict[str, str]:
    """Normalize known non-empty onboarding identity fields into trimmed strings."""

    if not isinstance(value, dict):
        return {}
    fields: dict[str, str] = {}
    for field_name in USER_IDENTITY_FIELD_KEYS:
        field_value = str(value.get(field_name) or "").strip()
        if field_name and field_value:
            fields[field_name] = field_value
    return fields


def _fixed_identity_fields(value: Any) -> dict[str, str]:
    """Return all fixed identity keys, ignoring unknown keys and preserving empty strings."""

    if not isinstance(value, dict):
        value = {}
    return {
        field_name: str(value.get(field_name) or "").strip()
        for field_name in USER_IDENTITY_FIELD_KEYS
    }


def _render_identity_fields(document: dict[str, Any]) -> list[str]:
    """Render user identity fields as stable numbered context lines."""

    fields = _normalize_identity_fields(document.get("fields"))
    lines: list[str] = []
    for index, field_name in enumerate(sorted(fields), start=1):
        lines.append(f"{index}. {field_name}: {fields[field_name]}")
    updated_at = str(document.get("updated_at") or "").strip()
    if updated_at:
        lines.append(f"   updated_at: {updated_at}")
    onboarding_id = str(document.get("onboarding_id") or "").strip()
    if onboarding_id:
        lines.append(f"   onboarding_id: {onboarding_id}")
    session_id = str(document.get("session_id") or "").strip()
    if session_id:
        lines.append(f"   session_id: {session_id}")
    return lines


def _entries_for_update_decision(
    *,
    action: str,
    current_entries: Any,
    proposed_entries: Any,
    mentioned_at: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Resolve one LLM memory action into the entries that should be stored."""

    existing = _normalize_entries(current_entries, mentioned_at=mentioned_at, limit=limit)
    additions = _normalize_entries(proposed_entries, mentioned_at=mentioned_at, limit=limit)
    if action == "append":
        return _merge_entries(existing, additions, mentioned_at=mentioned_at, limit=limit)
    if action in {"update", "merge"}:
        return _merge_proposed_entries(
            existing,
            additions,
            mentioned_at=mentioned_at,
            limit=limit,
        )
    return existing


def _identity_fields_for_update_decision(
    *,
    current_fields: Any,
    decision: Any,
) -> dict[str, str]:
    """Apply a user_identity LLM field update while preserving the fixed key set."""

    fields = _fixed_identity_fields(current_fields)
    if not isinstance(decision, dict):
        return fields
    action = str(decision.get("action", "no_op")).strip().lower()
    if action != "update":
        return fields
    proposed = decision.get("fields")
    if not isinstance(proposed, dict):
        return fields
    for field_name in USER_IDENTITY_FIELD_KEYS:
        if field_name in proposed:
            fields[field_name] = str(proposed.get(field_name) or "").strip()
    return fields


def _merge_entries(
    current_entries: list[dict[str, Any]],
    proposed_entries: list[dict[str, Any]],
    *,
    mentioned_at: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Merge entries by stable semantic key and preserve recent ordering."""

    merged = [dict(entry) for entry in current_entries]
    index_by_id = {
        str(entry.get("id", "")).strip(): index
        for index, entry in enumerate(merged)
        if str(entry.get("id", "")).strip()
    }
    index_by_key = {
        _entry_semantic_key(entry): index
        for index, entry in enumerate(merged)
        if _entry_semantic_key(entry)
    }
    for entry in proposed_entries:
        entry_id = str(entry.get("id", "")).strip()
        if entry_id and entry_id in index_by_id:
            current_index = index_by_id[entry_id]
            merged[current_index] = _finalize_entry(
                entry,
                current=merged[current_index],
                mentioned_at=mentioned_at,
            )
            index_by_key[_entry_semantic_key(entry)] = current_index
            continue
        key = _entry_semantic_key(entry)
        if not key:
            continue
        current_index = index_by_key.get(key)
        if current_index is None:
            merged.append(_finalize_entry(entry, current=None, mentioned_at=mentioned_at))
            if entry_id:
                index_by_id[entry_id] = len(merged) - 1
            index_by_key[key] = len(merged) - 1
            continue
        merged[current_index] = _finalize_entry(
            entry,
            current=merged[current_index],
            mentioned_at=mentioned_at,
        )
    return merged[-limit:]


def _merge_proposed_entries(
    current_entries: list[dict[str, Any]],
    proposed_entries: list[dict[str, Any]],
    *,
    mentioned_at: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Return only the proposed entries, enriched with existing metadata when ids match."""

    current_by_id = {
        str(entry.get("id", "")).strip(): entry
        for entry in current_entries
        if str(entry.get("id", "")).strip()
    }
    merged: list[dict[str, Any]] = []
    for entry in proposed_entries:
        entry_id = str(entry.get("id", "")).strip()
        current = current_by_id.get(entry_id) if entry_id else None
        merged.append(_finalize_entry(entry, current=current, mentioned_at=mentioned_at))
    return merged[-limit:]


def _finalize_entry(
    entry: dict[str, Any],
    *,
    current: dict[str, Any] | None,
    mentioned_at: str,
) -> dict[str, Any]:
    """Return one merged entry with stable lifecycle metadata."""

    now = _utc_now()
    support_count = max(
        _safe_int((current or {}).get("support_count"), default=0),
        _safe_int(entry.get("support_count"), default=1),
        _safe_int((current or {}).get("support_count"), default=0) + 1 if current else 1,
    )
    source_turn_ids = _merge_source_turn_ids(
        (current or {}).get("source_turn_ids"),
        entry.get("source_turn_id"),
    )
    if current is not None:
        source_turn_ids = _merge_source_turn_ids(source_turn_ids, current.get("source_turn_id"))
    text = str(entry.get("text", "")).strip() or str((current or {}).get("text", "")).strip()
    category = (
        str(entry.get("category", "")).strip()
        or str((current or {}).get("category", "")).strip()
        or "general"
    )
    semantic_key = _entry_semantic_key(entry) or _entry_semantic_key(current or {})
    first_seen_at = str(
        (current or {}).get("first_seen_at")
        or entry.get("first_seen_at")
        or entry.get("mentioned_at")
        or mentioned_at
    ).strip()
    last_seen_at = str(
        entry.get("last_seen_at") or entry.get("mentioned_at") or mentioned_at
    ).strip()
    return {
        "id": (
            str(entry.get("id", "")).strip()
            or str((current or {}).get("id", "")).strip()
            or str(uuid.uuid4())
        ),
        "text": text,
        "category": category,
        "semantic_key": semantic_key,
        "mentioned_at": str(entry.get("mentioned_at", "")).strip() or mentioned_at,
        "text_dates": _normalize_text_dates(entry.get("text_dates")),
        "evidence": (
            str(entry.get("evidence", "")).strip()
            or str((current or {}).get("evidence", "")).strip()
        ),
        "updated_at": str(entry.get("updated_at", "")).strip() or now,
        "first_seen_at": first_seen_at,
        "last_seen_at": last_seen_at,
        "support_count": support_count,
        "source_turn_ids": source_turn_ids,
        "source_turn_id": str(entry.get("source_turn_id", "")).strip()
        or str((current or {}).get("source_turn_id", "")).strip(),
        "status": str(entry.get("status", "")).strip()
        or str((current or {}).get("status", "")).strip()
        or _entry_status(text, support_count=support_count),
    }


def _entry_semantic_key(entry: dict[str, Any]) -> str:
    """Return a stable semantic key for one memory entry."""

    if not isinstance(entry, dict):
        return ""
    key = str(entry.get("semantic_key", "")).strip()
    if key:
        return key
    text = str(entry.get("text", "")).strip()
    if not text:
        return ""
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.casefold())
    return " ".join(token for token in tokens if token).strip()


def _normalize_source_turn_ids(value: Any) -> list[str]:
    """Normalize source-turn metadata to a de-duplicated list."""

    if not isinstance(value, list):
        return []
    turn_ids: list[str] = []
    for item in value:
        text = str(item).strip()
        if text and text not in turn_ids:
            turn_ids.append(text)
    return turn_ids


def _merge_source_turn_ids(existing: Any, source_turn_id: Any) -> list[str]:
    """Merge source-turn IDs while preserving order."""

    merged = _normalize_source_turn_ids(existing)
    value = str(source_turn_id or "").strip()
    if value and value not in merged:
        merged.append(value)
    return merged[-20:]


def _normalize_text_dates(value: Any) -> list[str]:
    """Normalize text date metadata into a compact list."""

    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _entry_status(text: str, *, support_count: int) -> str:
    """Return a lifecycle status for one long-term memory entry."""

    if support_count >= 2:
        return "stable"
    stable_markers = ("从现在起", "一直", "默认", "记住", "always", "default", "going forward")
    if any(marker in text for marker in stable_markers):
        return "stable"
    return "candidate"


def _safe_int(value: Any, *, default: int) -> int:
    """Return a non-negative integer from loosely typed metadata."""

    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _update_prompt(
    turn: LongTermMemoryTurn,
    current: dict[str, dict[str, Any]],
) -> str:
    """Return centralized long-term memory update prompt text for legacy callers."""

    current_payload = {
        "user_identity": _fixed_identity_fields(
            current.get(USER_IDENTITY_KEY, {}).get("fields")
        ),
        "user_preferences": current.get(USER_PREFERENCES_KEY, {}).get("entries", []),
        "recent_interests": current.get(RECENT_INTERESTS_KEY, {}).get("entries", []),
        "explicit_memories": current.get(EXPLICIT_MEMORIES_KEY, {}).get("entries", []),
    }
    return render_long_term_memory_update_prompt(
        turn=turn,
        current_payload=current_payload,
        memory_types={
            "user_identity": (
                "Fixed identity/persona fields such as user name, occupation, gender "
                "preference, assistant name, assistant identity, thinking style, and "
                "speaking style."
            ),
            "user_preferences": "User preferences and user decisions.",
            "recent_interests": "Topics the user is recently interested in.",
            "explicit_memories": "Information the user explicitly asked to save or remember.",
        },
        user_identity_allowed_fields=list(USER_IDENTITY_FIELD_KEYS),
    ).text


def _utc_now() -> str:
    """Return the current UTC timestamp as ISO text."""

    return datetime.now(UTC).isoformat()
