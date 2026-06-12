"""LLM-assisted session-scoped recent profile memory extraction."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.memory_compression import _build_chat_model, _invoke_json

logger = logging.getLogger("orange_agent")

RECENT_PROFILE_CATEGORIES = ("interests", "hobbies", "recent_activities", "goals")
_CATEGORY_TITLES = {
    "interests": "Interests",
    "hobbies": "Hobbies",
    "recent_activities": "Recent activities",
    "goals": "Goals",
}


@dataclass(frozen=True)
class RecentProfileTurn:
    """A completed user turn used for recent profile extraction."""

    user_id: str
    session_id: str
    user_message: str
    agent_output: str
    source_turn_id: str


class RecentProfileMemoryUpdater:
    """Extract and persist structured recent profile facts for one user session."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        chat_model: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Initialize the updater with optional lazy chat-model construction."""

        self._config = config
        self._memory_store = memory_store
        self._chat_model = chat_model
        self._lazy_dependencies = lazy_dependencies

    @classmethod
    def from_agent(cls, agent: Any) -> RecentProfileMemoryUpdater | None:
        """Build an updater when recent profile memory and Mongo memory are enabled."""

        if (
            not agent.config.memory.enabled
            or not agent.config.memory.recent_profile.enabled
            or agent.memory_store is None
        ):
            return None
        return cls(
            config=agent.config,
            memory_store=agent.memory_store,
            lazy_dependencies=True,
        )

    async def update_from_turn(self, turn: RecentProfileTurn) -> None:
        """Extract recent profile items from one completed turn and persist them."""

        if self._memory_store is None:
            return
        items = self._extract_items(turn)
        if not items:
            return
        writer = getattr(self._memory_store, "aupsert_recent_profile_items", None)
        if writer is not None:
            await writer(
                user_id=turn.user_id,
                session_id=turn.session_id,
                items=items,
                max_items=self._config.memory.recent_profile.max_items_per_session,
            )
            return
        await asyncio.to_thread(
            self._memory_store.upsert_recent_profile_items,
            user_id=turn.user_id,
            session_id=turn.session_id,
            items=items,
            max_items=self._config.memory.recent_profile.max_items_per_session,
        )

    def _extract_items(self, turn: RecentProfileTurn) -> list[dict[str, Any]]:
        """Ask the chat model for profile JSON and normalize the result safely."""

        chat_model = self._chat_model
        if chat_model is None and self._lazy_dependencies:
            chat_model = _build_chat_model(self._config)
            self._chat_model = chat_model
        try:
            parsed = _invoke_json(chat_model, _profile_prompt(turn))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.memory.recent_profile.extract_failed user_id=%s session_id=%s "
                "error_type=%s error=%s",
                turn.user_id,
                turn.session_id,
                type(exc).__name__,
                str(exc),
            )
            return []
        return normalize_recent_profile_items(parsed, source_turn_id=turn.source_turn_id)


async def load_recent_profile_items(
    *,
    config: AgentConfig,
    memory_store: Any,
    user_id: str,
    session_id: str,
) -> list[dict[str, Any]]:
    """Load session-scoped recent profile items for runtime context rendering."""

    if not config.memory.enabled or not config.memory.recent_profile.enabled:
        return []
    limit = config.memory.recent_profile.max_items_per_session
    loader = getattr(memory_store, "arecent_profile_items", None)
    if loader is not None:
        return await loader(user_id=user_id, session_id=session_id, limit=limit)
    return await asyncio.to_thread(
        memory_store.recent_profile_items,
        user_id=user_id,
        session_id=session_id,
        limit=limit,
    )


def render_recent_profile_context(items: list[dict[str, Any]]) -> list[str]:
    """Render recent profile items into system-context lines."""

    grouped: dict[str, list[dict[str, Any]]] = {
        category: [] for category in RECENT_PROFILE_CATEGORIES
    }
    for item in items:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category", "")).strip()
        label = str(item.get("label", "")).strip()
        if category in grouped and label:
            grouped[category].append(item)

    lines: list[str] = []
    for category in RECENT_PROFILE_CATEGORIES:
        entries = grouped[category]
        if not entries:
            continue
        if not lines:
            lines.append("Recent profile memory:")
        lines.append("")
        lines.append(f"{_CATEGORY_TITLES[category]}:")
        for index, item in enumerate(entries, start=1):
            line = f"{index}. {item.get('label', '')}"
            details = item.get("details")
            if isinstance(details, str) and details.strip():
                line += f" - {details.strip()}"
            lines.append(line)
            lines.append(f"   first_seen_at: {item.get('first_seen_at', '')}")
            lines.append(f"   last_seen_at: {item.get('last_seen_at', '')}")
    return lines


def normalize_recent_profile_items(
    parsed: dict[str, Any],
    *,
    source_turn_id: str,
) -> list[dict[str, Any]]:
    """Normalize strict JSON extraction output into store-ready profile items."""

    if not isinstance(parsed, dict):
        return []
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for category in RECENT_PROFILE_CATEGORIES:
        raw_items = parsed.get(category)
        if not isinstance(raw_items, list):
            continue
        for raw_item in raw_items:
            normalized = _normalize_profile_item(
                category,
                raw_item,
                source_turn_id=source_turn_id,
            )
            if normalized is None:
                continue
            identity = (normalized["category"], normalized["normalized_label"])
            if identity in seen:
                continue
            seen.add(identity)
            items.append(normalized)
    return items


def _normalize_profile_item(
    category: str,
    raw_item: Any,
    *,
    source_turn_id: str,
) -> dict[str, Any] | None:
    """Normalize one category item from a string or mapping."""

    if isinstance(raw_item, str):
        label = raw_item.strip()
        details = None
    elif isinstance(raw_item, dict):
        label = str(raw_item.get("label", "")).strip()
        details_value = raw_item.get("details")
        details = None if details_value is None else str(details_value).strip() or None
    else:
        return None
    if not label:
        return None
    normalized_label = normalize_profile_label(label)
    if not normalized_label:
        return None
    return {
        "category": category,
        "label": label,
        "normalized_label": normalized_label,
        "details": details,
        "source_turn_id": source_turn_id,
    }


def normalize_profile_label(label: str) -> str:
    """Return a stable normalized label for profile upsert identity."""

    return " ".join(re.findall(r"[\w\u4e00-\u9fff]+", label.casefold())).strip()


def _profile_prompt(turn: RecentProfileTurn) -> str:
    """Build the extraction prompt for strict structured recent profile JSON."""

    payload = {
        "user_message": turn.user_message,
        "agent_output": turn.agent_output,
    }
    return (
        "Return strict JSON only with exactly these top-level arrays: "
        "interests, hobbies, recent_activities, goals. Extract only recent, "
        "session-relevant facts explicitly supported by the user message or assistant "
        "response. Each array item must be an object with a non-empty label string and "
        "optional details string. Use [] when there are no supported items. Payload:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )
