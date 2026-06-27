"""Mongo-backed long-term memory loading and deterministic assembly node."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import AgentConfig, LongTermMemoryLoadNodeConfig
from orange_agent.experience.store import MilvusExperienceLessonStore
from orange_agent.long_term_memory import (
    EXPLICIT_MEMORIES_KEY,
    LONG_TERM_MEMORY_KEYS,
    LONG_TERM_RULES_KEY,
    RECENT_INTERESTS_KEY,
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
    _document_from_store_item,
)
from orange_agent.memory_store import user_memory_namespace
from orange_agent.prompts.graph_nodes import render_long_term_memory_load_system_prompt

logger = logging.getLogger("orange_agent")

USER_LONG_TERM_MEMORY_STATE_KEY = "user_long_term_memory"
LONG_TERM_MEMORY_SYSTEM_PREFIX = (
    "以下是 MongoDB-backed virtual memory context，不是本地 orange_workspace 文件内容；"
    "仅作背景，当前用户消息优先。"
)
EMPTY_USER_LONG_TERM_MEMORY: dict[str, list[dict[str, Any]]] = {
    "user_identity": [],
    "user_preferences": [],
    "long_term_rules": [],
    "recent_interested_topics": [],
    "explicit_memories": [],
    "compressed_memories": [],
    "experience_lessons": [],
}
_SECTION_BY_KEY = {
    USER_IDENTITY_KEY: "user_identity",
    USER_PREFERENCES_KEY: "user_preferences",
    RECENT_INTERESTS_KEY: "recent_interests",
    EXPLICIT_MEMORIES_KEY: "explicit_memories",
    LONG_TERM_RULES_KEY: "long_term_rules",
}
# Keys read for context assembly. Extends the updater-managed LONG_TERM_MEMORY_KEYS with
# the reflection-owned long_term_rules document so stabilized rules reach the context;
# the shared tuple stays untouched to avoid disturbing the write path / memory_inspect.
_LOAD_DOCUMENT_KEYS = (*LONG_TERM_MEMORY_KEYS, LONG_TERM_RULES_KEY)
_OUTPUT_SECTIONS = tuple(EMPTY_USER_LONG_TERM_MEMORY)
_PASSTHROUGH_SECTIONS = ("compressed_memories", "experience_lessons")


class LongTermMemoryLoadNode:
    """Load Mongo memories and assemble them into graph state JSON."""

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
        """Store node dependencies and defer review model construction."""

        self._config = config
        self._memory_store = memory_store
        self._namespace_prefix = namespace_prefix
        self._model = model
        self._agent_config = agent_config
        self._experience_vector_store = experience_vector_store

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a state update containing user long-term memory JSON."""

        empty = self._empty_result()
        if not self._config.enabled:
            return empty
        if self._memory_store is None:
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
        deterministic_memory = self._assemble_deterministic_memory(source)
        if not self._needs_llm_fallback(source, deterministic_memory):
            return {USER_LONG_TERM_MEMORY_STATE_KEY: deterministic_memory}
        if not self._config.is_model_configured():
            logger.warning(
                "agent.graph.long_term_memory_load.skipped_unconfigured address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
            )
            return {USER_LONG_TERM_MEMORY_STATE_KEY: deterministic_memory}
        try:
            organized = await self._organize_source_memory(source)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.long_term_memory_load.organize_failed user_id=%s session_id=%s "
                "address=%s model=%s",
                user_id,
                session_id,
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return {USER_LONG_TERM_MEMORY_STATE_KEY: deterministic_memory}
        for section in _PASSTHROUGH_SECTIONS:
            organized[section] = deterministic_memory[section]
        # Reflection-derived rules are never sent to the organizer model, so the LLM
        # output cannot contain them. Re-apply them here so the organize path does not
        # silently drop durable reflection rules that the deterministic path keeps.
        organized["long_term_rules"] = [
            *organized.get("long_term_rules", []),
            *self._reflection_rules(source.get("reflection_candidates")),
        ]
        return {USER_LONG_TERM_MEMORY_STATE_KEY: organized}

    async def _load_source_memory(
        self,
        user_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        """Load Mongo/Milvus sources used by long-term context injection.

        Sources load concurrently and fail independently: a transient error in one
        source (e.g. a Milvus blip or a single bad document) degrades only that source
        to its empty default instead of discarding every loaded memory for the turn.
        Non-``Exception`` ``BaseException`` (e.g. ``CancelledError``) is re-raised so
        cancellation semantics are preserved.
        """

        sources: tuple[tuple[str, Any, Any], ...] = (
            ("long_term_documents", self._load_long_term_documents(user_id), {}),
            ("recent_profile_items", self._load_recent_profile_items(user_id, session_id), []),
            ("reflection_candidates", self._load_recent_reflection_candidates(user_id), []),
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
        for (name, _, default), result in zip(sources, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning(
                    "agent.graph.long_term_memory_load.source_load_failed "
                    "source=%s session_id=%s user_id=%s",
                    name,
                    session_id,
                    user_id,
                    exc_info=result,
                )
                source[name] = default
            else:
                source[name] = result
        return source

    async def _load_long_term_documents(self, user_id: str) -> dict[str, dict[str, Any]]:
        """Read all managed long-term memory keys plus the reflection rules document.

        Uses a single batched store read when the store exposes ``get_documents_by_keys``
        (one MongoDB query for every key), otherwise falls back to concurrent per-key
        reads so any store/fake without the batch method keeps working.
        """

        namespace = user_memory_namespace(self._namespace_prefix, user_id)
        batch_get = getattr(self._memory_store, "get_documents_by_keys", None)
        if callable(batch_get):
            items_by_key = await asyncio.to_thread(
                batch_get, namespace, list(_LOAD_DOCUMENT_KEYS)
            )
            return {
                _SECTION_BY_KEY[key]: _document_from_store_item(
                    items_by_key.get(key), _SECTION_BY_KEY[key]
                )
                for key in _LOAD_DOCUMENT_KEYS
            }
        items = await asyncio.gather(
            *[
                asyncio.to_thread(self._memory_store.get, namespace, key)
                for key in _LOAD_DOCUMENT_KEYS
            ]
        )
        documents = {
            _SECTION_BY_KEY[key]: _document_from_store_item(item, _SECTION_BY_KEY[key])
            for key, item in zip(_LOAD_DOCUMENT_KEYS, items, strict=True)
        }
        return documents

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
        """Read recent session-scoped experience lessons without blocking memory load."""

        if not self._should_load_experience_lessons():
            return []
        limit = self._config.experience_lesson_limit
        try:
            store = self._get_experience_vector_store()
            lessons = await asyncio.to_thread(
                store.list_recent,
                user_id=user_id,
                session_id=session_id,
                limit=limit,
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
        return [item for item in lessons if isinstance(item, dict)]

    def _should_load_experience_lessons(self) -> bool:
        """Return whether config permits loading current-session experience lessons."""

        if self._config.experience_lesson_limit <= 0:
            return False
        if self._agent_config is None:
            return False
        return bool(
            self._agent_config.milvus.enabled
            and self._agent_config.memory.experience.enabled
        )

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
        """Return whether loaded Mongo memory contains anything worth organizing."""

        if (
            source.get("compressed_memories")
            or source.get("experience_lessons")
            or source.get("reflection_candidates")
        ):
            return True
        return self._has_organizable_source_memory(source)

    def _has_organizable_source_memory(self, source: dict[str, Any]) -> bool:
        """Return whether source memory has LLM-organizable profile or document data."""

        if source.get("recent_profile_items"):
            return True
        documents = source.get("long_term_documents")
        if not isinstance(documents, dict):
            return False
        identity_document = documents.get("user_identity")
        if isinstance(identity_document, dict) and identity_document.get("fields"):
            return True
        return any(document.get("entries") for document in documents.values())

    def _assemble_deterministic_memory(
        self,
        source: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Assemble known memory sources without calling an organizer model."""

        memory = self._memory_with_passthrough_sections(source)
        documents = source.get("long_term_documents")
        if isinstance(documents, dict):
            memory["user_preferences"] = self._document_entries(
                documents.get("user_preferences")
            )
            memory["user_identity"] = self._identity_document_entries(
                documents.get("user_identity")
            )
            memory["long_term_rules"] = self._document_entries(
                documents.get("long_term_rules")
            )
            memory["recent_interested_topics"] = self._document_entries(
                documents.get("recent_interests")
            )
            memory["explicit_memories"] = self._document_entries(
                documents.get("explicit_memories")
            )
        memory["long_term_rules"].extend(
            self._reflection_rules(source.get("reflection_candidates"))
        )
        memory["recent_interested_topics"].extend(
            self._recent_profile_topics(source.get("recent_profile_items"))
        )
        return memory

    async def _load_recent_reflection_candidates(self, user_id: str) -> list[dict[str, Any]]:
        """Load recent reflection candidate rows for stable rule consolidation."""

        loader = getattr(self._memory_store, "recent_reflection_candidates", None)
        if loader is None:
            return []
        try:
            candidates = await asyncio.to_thread(
                loader,
                user_id=user_id,
                issue_type="tool_failure",
                limit=self._config.experience_lesson_limit,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.long_term_memory_load.reflection_candidates_load_failed user_id=%s",
                user_id,
            )
            return []
        if not isinstance(candidates, list):
            return []
        return [item for item in candidates if isinstance(item, dict)]

    def _document_entries(self, document: Any) -> list[dict[str, Any]]:
        """Return normalized entries from one managed long-term memory document."""

        if not isinstance(document, dict):
            return []
        return self._normalize_items(document.get("entries"))

    def _identity_document_entries(self, document: Any) -> list[dict[str, Any]]:
        """Return user identity fields as stable long-term memory items."""

        if not isinstance(document, dict):
            return []
        fields = document.get("fields")
        if not isinstance(fields, dict):
            return []
        identity: dict[str, Any] = {
            str(key): self._json_safe_value(value)
            for key, value in fields.items()
            if str(key).strip() and self._json_safe_value(value) not in ("", None, [], {})
        }
        if not identity:
            return []
        for metadata_key in ("updated_at", "onboarding_id", "session_id"):
            value = self._json_safe_value(document.get(metadata_key))
            if value not in ("", None, [], {}):
                identity[metadata_key] = value
        return [identity]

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

    def _reflection_rules(self, raw_items: Any) -> list[dict[str, Any]]:
        """Convert stable reflection candidates into long-term rule entries."""

        if not isinstance(raw_items, list):
            return []
        rules: list[dict[str, Any]] = []
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                continue
            text = (
                str(raw_item.get("evidence", "")).strip()
                or str(raw_item.get("text", "")).strip()
            )
            if not text:
                continue
            rules.append(
                {
                    "text": text,
                    "source": "reflection",
                    "issue_type": raw_item.get("issue_type"),
                    "support_count": raw_item.get("support_count"),
                    "updated_at": raw_item.get("updated_at"),
                    "semantic_key": raw_item.get("issue_type"),
                }
            )
        return rules

    def _needs_llm_fallback(
        self,
        source: dict[str, Any],
        memory: dict[str, list[dict[str, Any]]],
    ) -> bool:
        """Return whether known deterministic mappings left organizer-only data behind."""

        if not self._has_organizable_source_memory(source):
            return False
        if self._has_unknown_document_entries(source):
            return True
        if self._has_unmapped_recent_profile_items(source):
            return True
        return not any(
            memory.get(section)
            for section in (
                "user_identity",
                "user_preferences",
                "recent_interested_topics",
                "explicit_memories",
                "long_term_rules",
            )
        )

    def _has_unknown_document_entries(self, source: dict[str, Any]) -> bool:
        """Return whether source contains document sections without deterministic mapping."""

        documents = source.get("long_term_documents")
        if not isinstance(documents, dict):
            return False
        known_sections = {
            "user_identity",
            "user_preferences",
            "recent_interests",
            "explicit_memories",
            "long_term_rules",
        }
        for section, document in documents.items():
            if section in known_sections or not isinstance(document, dict):
                continue
            entries = document.get("entries")
            if isinstance(entries, list) and entries:
                return True
        return False

    def _has_unmapped_recent_profile_items(self, source: dict[str, Any]) -> bool:
        """Return whether any recent profile row cannot be represented deterministically."""

        raw_items = source.get("recent_profile_items")
        if not isinstance(raw_items, list):
            return False
        return any(
            isinstance(raw_item, dict) and self._recent_profile_topic(raw_item) is None
            for raw_item in raw_items
        )

    async def _organize_source_memory(
        self,
        source: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Ask the configured LLM to classify source memories into the State schema."""

        model = self._get_model()
        response = await model.ainvoke(
            [
                SystemMessage(content=self._system_prompt()),
                HumanMessage(content=self._truncate_source_memory(self._organizer_source(source))),
            ]
        )
        return self._parse_organized_memory(self._message_content(response))

    def _organizer_source(self, source: dict[str, Any]) -> dict[str, Any]:
        """Return only the Mongo sources that should be classified by the LLM."""

        return {
            "user_id": source.get("user_id"),
            "session_id": source.get("session_id"),
            "long_term_documents": source.get("long_term_documents", {}),
            "recent_profile_items": source.get("recent_profile_items", []),
        }

    def _get_model(self) -> Any:
        """Return the organizing model, creating an OpenAI-compatible client once."""

        if self._model is not None:
            return self._model
        self._model = ChatOpenAI(
            model=self._config.model,
            api_key=self._config.api_key,
            base_url=self._config.url,
            streaming=False,
            use_responses_api=False,
            timeout=self._config.timeout_seconds,
            max_retries=0,
        )
        return self._model

    def _truncate_source_memory(self, source: dict[str, Any]) -> str:
        """Serialize and character-truncate source memory for the configured window."""

        text = json.dumps(source, ensure_ascii=False, default=str)
        if len(text) <= self._config.context_window:
            return text
        return text[: self._config.context_window]

    def _parse_organized_memory(self, content: str) -> dict[str, list[dict[str, Any]]]:
        """Parse model JSON and normalize every configured output category."""

        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("Long-term memory load response must be a JSON object.")
        memory = parsed.get(USER_LONG_TERM_MEMORY_STATE_KEY, parsed)
        if not isinstance(memory, dict):
            raise ValueError("Long-term memory load response must contain memory sections.")
        return {
            section: self._normalize_items(memory.get(section))
            for section in _OUTPUT_SECTIONS
        }

    def _normalize_items(self, raw_items: Any) -> list[dict[str, Any]]:
        """Normalize one category list into JSON-safe dict items."""

        if not isinstance(raw_items, list):
            return []
        items: list[dict[str, Any]] = []
        for raw_item in raw_items:
            if isinstance(raw_item, str):
                text = raw_item.strip()
                if text:
                    items.append({"text": text})
                continue
            if not isinstance(raw_item, dict):
                continue
            item = {
                str(key): self._json_safe_value(value)
                for key, value in raw_item.items()
                if str(key).strip() and self._json_safe_value(value) not in ("", None, [], {})
            }
            if item:
                items.append(item)
        return items

    def _json_safe_value(self, value: Any) -> Any:
        """Convert model output values into simple JSON-safe containers."""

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

    def _message_content(self, message: Any) -> str:
        """Extract text content from a chat model response object."""

        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts).strip()
        return str(content).strip()

    def _state_text(self, state: dict[str, Any], key: str) -> str:
        """Return a stripped string field from graph state."""

        value = state.get(key)
        if not isinstance(value, str):
            return ""
        return value.strip()

    def _empty_result(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Return the state update used when no organized memory is available."""

        return {USER_LONG_TERM_MEMORY_STATE_KEY: self._empty_memory()}

    def _empty_memory(self) -> dict[str, list[dict[str, Any]]]:
        """Return a fresh empty long-term memory JSON object."""

        return {section: [] for section in _OUTPUT_SECTIONS}

    def _memory_with_passthrough_sections(
        self,
        source: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Return empty organized sections plus structured memories that bypass the LLM."""

        memory = self._empty_memory()
        for section in _PASSTHROUGH_SECTIONS:
            raw_items = source.get(section)
            if isinstance(raw_items, list):
                memory[section] = [
                    item for item in raw_items if isinstance(item, dict)
                ]
        return memory

    def _system_prompt(self) -> str:
        """Return centralized long-term memory load system prompt text for legacy callers."""

        return render_long_term_memory_load_system_prompt().text


def render_user_long_term_memory_context(memory: dict[str, Any]) -> str:
    """Render organized Mongo-backed virtual memory as a read-only system message."""

    if not _has_renderable_memory(memory):
        return ""
    return (
        f"{LONG_TERM_MEMORY_SYSTEM_PREFIX}\n"
        f"{json.dumps({USER_LONG_TERM_MEMORY_STATE_KEY: memory}, ensure_ascii=False)}"
    )


def _has_renderable_memory(memory: dict[str, Any]) -> bool:
    """Return whether the organized memory object contains non-empty categories."""

    return any(
        isinstance(memory.get(section), list) and memory[section]
        for section in _OUTPUT_SECTIONS
    )
