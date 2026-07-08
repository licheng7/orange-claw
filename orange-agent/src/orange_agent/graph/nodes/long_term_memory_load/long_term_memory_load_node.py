"""Mongo-backed long-term recall loading and deterministic assembly node.

Loads only the **route-gated recall** memory for a turn: recent profile topics, recent
compressed memories, and recent experience lessons. The five **persistent** documents
(identity, preferences, recent interests, explicit memories, stabilized long-term rules)
are no longer loaded here — they are always-resident and loaded by the user resident
memory node into distinct state fields, then fused with this node's output by the
message-context composer. This node is therefore deterministic (no organizer LLM): every
source has a known mapping into a state section.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from orange_agent.config import AgentConfig, LongTermMemoryLoadNodeConfig
from orange_agent.experience.store import MilvusExperienceLessonStore

logger = logging.getLogger("orange_agent")

USER_LONG_TERM_MEMORY_STATE_KEY = "user_long_term_memory"
LONG_TERM_MEMORY_SYSTEM_PREFIX = (
    "以下是 MongoDB/Milvus-backed virtual memory context，不是本地 orange_workspace 文件内容；"
    "仅作背景，当前用户消息优先。"
)
EXPERIENCE_LESSON_TEMPORAL_GUIDANCE = (
    "经验教训按创建时间由远及近排列；时间线越近的经验教训置信度越高，"
    "时间线越远的经验教训置信度越低；如果多条经验教训发生冲突，以时间线更近的为准。"
)
# Output sections owned by this node. The persistent-document sections (user_identity,
# user_preferences, explicit_memories, long_term_rules) are intentionally absent: the
# resident memory node owns them now. The shape keeps recall-time sections only.
EMPTY_USER_LONG_TERM_MEMORY: dict[str, list[dict[str, Any]]] = {
    "recent_interested_topics": [],
    "compressed_memories": [],
    "experience_lessons": [],
}
_OUTPUT_SECTIONS = tuple(EMPTY_USER_LONG_TERM_MEMORY)
_PASSTHROUGH_SECTIONS = ("compressed_memories", "experience_lessons")


class LongTermMemoryLoadNode:
    """Load recall-time Mongo/Milvus memory and assemble it into graph state JSON."""

    def __init__(
        self,
        config: LongTermMemoryLoadNodeConfig,
        *,
        memory_store: Any | None = None,
        namespace_prefix: str = "orange-agent",
        model: Any | None = None,
        agent_config: AgentConfig | None = None,
        experience_vector_store: Any | None = None,
    ) -> None:
        """Store dependencies for deterministic recall-time memory loading.

        The ``model`` argument is retained for compatibility with older construction
        sites; this node no longer calls an organizer LLM.
        """

        self._config = config
        self._memory_store = memory_store
        self._namespace_prefix = namespace_prefix
        self._model = model
        self._agent_config = agent_config
        self._experience_vector_store = experience_vector_store

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a state update containing route-gated long-term recall memory JSON."""

        empty = self._empty_result()
        if not self._config.enabled or not self._memory_enabled() or self._memory_store is None:
            return empty
        user_id = self._state_text(state, "user_id")
        session_id = self._state_text(state, "session_id")
        if not user_id or not session_id:
            return empty
        try:
            source = await self._load_source_memory(user_id, session_id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.long_term_memory_load.load_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return empty
        if not self._has_source_memory(source):
            return empty
        return {USER_LONG_TERM_MEMORY_STATE_KEY: self._assemble_memory(source)}

    async def _load_source_memory(
        self,
        user_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        """Load Mongo/Milvus recall sources used by long-term context injection.

        Sources load concurrently and fail independently: a transient error in one source
        (e.g. a Milvus blip) degrades only that source to its empty default instead of
        discarding every loaded memory for the turn. Non-``Exception`` ``BaseException``
        (e.g. ``CancelledError``) propagates so cancellation semantics are preserved.
        """

        sources: tuple[tuple[str, Any, Any], ...] = (
            ("recent_profile_items", self._load_recent_profile_items(user_id, session_id), []),
            (
                "compressed_memories",
                self._load_recent_compressed_memories(user_id, session_id),
                [],
            ),
            (
                "experience_lessons",
                self._load_recent_experience_lessons(user_id, session_id),
                [],
            ),
        )
        results = await asyncio.gather(
            *(coro for _, coro, _ in sources),
            return_exceptions=True,
        )
        source: dict[str, Any] = {"user_id": user_id, "session_id": session_id}
        for (name, _coro, default), result in zip(sources, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning(
                    "agent.graph.long_term_memory_load.source_load_failed "
                    "source=%s user_id=%s session_id=%s error=%s",
                    name,
                    user_id,
                    session_id,
                    result,
                )
                source[name] = default
            else:
                source[name] = result
        return source

    async def _load_recent_profile_items(
        self,
        user_id: str,
        session_id: str,
    ) -> list[dict[str, Any]]:
        """Read session-scoped recent profile items from the Mongo memory store."""

        loader = getattr(self._memory_store, "arecent_profile_items", None)
        if loader is not None:
            return await loader(
                user_id=user_id,
                session_id=session_id,
                limit=self._config.recent_profile_limit,
            )
        return await asyncio.to_thread(
            self._memory_store.recent_profile_items,
            user_id=user_id,
            session_id=session_id,
            limit=self._config.recent_profile_limit,
        )

    async def _load_recent_compressed_memories(
        self,
        user_id: str,
        session_id: str,
    ) -> list[dict[str, Any]]:
        """Read recent compressed memories directly from MongoDB for context injection."""

        limit = self._config.compressed_memory_limit
        if limit <= 0:
            return []
        try:
            loader = getattr(self._memory_store, "arecent_compressed_memories", None)
            if loader is not None:
                memories = await loader(
                    user_id=user_id,
                    session_id=session_id,
                    limit=limit,
                )
            else:
                memories = await asyncio.to_thread(
                    self._memory_store.recent_compressed_memories,
                    user_id=user_id,
                    session_id=session_id,
                    limit=limit,
                )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.long_term_memory_load.compressed_load_failed "
                "session_id=%s user_id=%s",
                session_id,
                user_id,
            )
            return []
        if not isinstance(memories, list):
            return []
        return [item for item in memories if isinstance(item, dict)]

    async def _load_recent_experience_lessons(
        self,
        user_id: str,
        session_id: str,
    ) -> list[dict[str, Any]]:
        """Read timestamped session lessons inside the configured lookback window."""

        if not self._should_load_experience_lessons():
            return []
        limit = self._config.experience_lesson_limit
        try:
            store = self._get_experience_vector_store()
            cutoff = self._experience_lesson_cutoff()
            since = cutoff.isoformat()
            kwargs = {
                "user_id": user_id,
                "session_id": session_id,
                "limit": limit,
            }
            if self._accepts_keyword(store.list_recent, "since"):
                kwargs["since"] = since
            lessons = await asyncio.to_thread(
                store.list_recent,
                **kwargs,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.long_term_memory_load.experience_lessons_load_failed "
                "session_id=%s user_id=%s",
                session_id,
                user_id,
            )
            return []
        if not isinstance(lessons, list):
            return []
        return self._filter_experience_lessons_by_time(lessons, cutoff=cutoff)

    def _experience_lesson_cutoff(self) -> datetime:
        """Return the oldest creation time allowed for experience lesson context."""

        return datetime.now(UTC) - timedelta(days=self._config.experience_lesson_lookback_days)

    def _filter_experience_lessons_by_time(
        self,
        lessons: list[Any],
        *,
        cutoff: datetime,
    ) -> list[dict[str, Any]]:
        """Keep only experience lessons with valid creation time inside the lookback window."""

        kept: list[dict[str, Any]] = []
        for lesson in lessons:
            if not isinstance(lesson, dict):
                continue
            normalized = self._experience_lesson_with_created_at(lesson)
            created_at = self._parse_timestamp(normalized.get("created_at"))
            if created_at is None or created_at < cutoff:
                continue
            kept.append(normalized)
        kept.sort(key=self._experience_lesson_sort_key)
        return kept[: self._config.experience_lesson_limit]

    def _experience_lesson_with_created_at(self, lesson: dict[str, Any]) -> dict[str, Any]:
        """Return a lesson payload exposing extracted_at as the public creation time."""

        created_at = self._timestamp_text(
            lesson.get("created_at") or lesson.get("extracted_at")
        )
        normalized = dict(lesson)
        if created_at:
            normalized["created_at"] = created_at
        return normalized

    def _experience_lesson_sort_key(self, lesson: dict[str, Any]) -> tuple[int, datetime, str]:
        """Sort experience lessons from older to newer creation time for context output."""

        created_at = self._parse_timestamp(lesson.get("created_at"))
        if created_at is None:
            return (1, datetime.max.replace(tzinfo=UTC), str(lesson.get("lesson", "")))
        return (0, created_at, str(lesson.get("lesson", "")))

    def _timestamp_text(self, value: Any) -> str:
        """Return a normalized ISO timestamp string when parsing succeeds."""

        timestamp = self._parse_timestamp(value)
        if timestamp is not None:
            return timestamp.isoformat()
        return str(value or "").strip()

    def _parse_timestamp(self, value: Any) -> datetime | None:
        """Parse stored lesson timestamps, treating naive datetimes as UTC."""

        if isinstance(value, datetime):
            timestamp = value
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.endswith("Z"):
                text = f"{text[:-1]}+00:00"
            try:
                timestamp = datetime.fromisoformat(text)
            except ValueError:
                return None
        else:
            return None
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        return timestamp.astimezone(UTC)

    def _accepts_keyword(self, callable_obj: Any, keyword: str) -> bool:
        """Return whether a callable accepts a named keyword or arbitrary kwargs."""

        try:
            parameters = inspect.signature(callable_obj).parameters
        except (TypeError, ValueError):
            return True
        return keyword in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )

    def _should_load_experience_lessons(self) -> bool:
        """Return whether config permits loading current-session experience lessons."""

        if self._config.experience_lesson_limit <= 0:
            return False
        if not self._memory_enabled():
            return False
        if self._agent_config is None:
            return False
        return bool(
            self._agent_config.milvus.enabled
            and self._agent_config.memory.experience.enabled
        )

    def _memory_enabled(self) -> bool:
        """Return whether the agent-level memory switch allows recall reads."""

        if self._agent_config is None:
            return True
        memory_config = getattr(self._agent_config, "memory", None)
        if memory_config is None:
            return True
        return bool(getattr(memory_config, "enabled", True))

    def _get_experience_vector_store(self) -> Any:
        """Return the Milvus experience store, creating it only when needed."""

        if self._experience_vector_store is None:
            if self._agent_config is None:
                raise RuntimeError("Agent config is required for experience lessons.")
            self._experience_vector_store = MilvusExperienceLessonStore.from_config(
                self._agent_config,
                dimension=self._agent_config.embedding.dimension,
            )
        return self._experience_vector_store

    def _has_source_memory(self, source: dict[str, Any]) -> bool:
        """Return whether loaded recall memory contains anything worth injecting."""

        return any(
            source.get(name)
            for name in (
                "compressed_memories",
                "experience_lessons",
                "recent_profile_items",
            )
        )

    def _assemble_memory(
        self,
        source: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Assemble the recall sources deterministically into output sections."""

        memory = self._memory_with_passthrough_sections(source)
        memory["recent_interested_topics"] = self._recent_profile_topics(
            source.get("recent_profile_items")
        )
        return memory

    def _recent_profile_topics(self, raw_items: Any) -> list[dict[str, Any]]:
        """Map recent profile rows into recent topic entries for context injection."""

        if not isinstance(raw_items, list):
            return []
        topics: list[dict[str, Any]] = []
        for raw_item in raw_items:
            topic = self._recent_profile_topic(raw_item)
            if topic is not None:
                topics.append(topic)
        return topics

    def _recent_profile_topic(self, raw_item: Any) -> dict[str, Any] | None:
        """Convert one recent profile row into a JSON-safe recent topic item."""

        if not isinstance(raw_item, dict):
            return None
        label = str(raw_item.get("label", "")).strip()
        if not label:
            return None
        details = str(raw_item.get("details", "")).strip()
        text = label if not details else f"{label} - {details}"
        topic = {
            "text": text,
            "source": "recent_profile",
            "category": raw_item.get("category"),
            "label": label,
            "details": details,
            "first_seen_at": raw_item.get("first_seen_at"),
            "last_seen_at": raw_item.get("last_seen_at"),
            "source_turn_id": raw_item.get("source_turn_id"),
        }
        return {
            key: self._json_safe_value(value)
            for key, value in topic.items()
            if self._json_safe_value(value) not in ("", None, [], {})
        }

    def _json_safe_value(self, value: Any) -> Any:
        """Convert stored values into simple JSON-safe containers."""

        if isinstance(value, dict):
            return {
                str(key): self._json_safe_value(child)
                for key, child in value.items()
                if str(key).strip()
            }
        if isinstance(value, list):
            return [self._json_safe_value(item) for item in value]
        if value is None or isinstance(value, bool | int | float):
            return value
        return str(value).strip()

    def _state_text(self, state: dict[str, Any], key: str) -> str:
        """Return a stripped string field from graph state."""

        value = state.get(key)
        if not isinstance(value, str):
            return ""
        return value.strip()

    def _empty_result(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Return the state update used when no recall memory is available."""

        return {USER_LONG_TERM_MEMORY_STATE_KEY: self._empty_memory()}

    def _empty_memory(self) -> dict[str, list[dict[str, Any]]]:
        """Return a fresh empty long-term memory JSON object."""

        return {section: [] for section in _OUTPUT_SECTIONS}

    def _memory_with_passthrough_sections(
        self,
        source: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Return empty output sections plus structured memories that bypass assembly."""

        memory = self._empty_memory()
        for section in _PASSTHROUGH_SECTIONS:
            raw_items = source.get(section)
            if isinstance(raw_items, list):
                memory[section] = [item for item in raw_items if isinstance(item, dict)]
        return memory


def render_user_long_term_memory_context(memory: dict[str, Any]) -> str:
    """Render organized Mongo-backed virtual memory as a read-only system message."""

    if not _has_renderable_memory(memory):
        return ""
    guidance = (
        f"\n{EXPERIENCE_LESSON_TEMPORAL_GUIDANCE}"
        if memory.get("experience_lessons")
        else ""
    )
    return (
        f"{LONG_TERM_MEMORY_SYSTEM_PREFIX}{guidance}\n"
        f"{json.dumps({USER_LONG_TERM_MEMORY_STATE_KEY: memory}, ensure_ascii=False)}"
    )


def _has_renderable_memory(memory: dict[str, Any]) -> bool:
    """Return whether the organized memory object contains non-empty categories."""

    if not isinstance(memory, dict):
        return False
    return any(
        isinstance(value, list) and value
        for value in memory.values()
    )
