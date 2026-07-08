"""DeepAgents-visible read-only long-term memory inspection tool."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from orange_agent.config import AgentConfig
from orange_agent.milvus_normalization import (
    _escape_filter_value,
    _normalize_search_results,
)
from orange_agent.long_term_memory import (
    EXPLICIT_MEMORIES_KEY,
    LONG_TERM_DOCUMENT_KEYS,
    LONG_TERM_RULES_KEY,
    RECENT_INTERESTS_KEY,
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
)
from orange_agent.memory_compression import _build_embeddings
from orange_agent.memory_search import _search_context
from orange_agent.memory_store import user_memory_namespace

logger = logging.getLogger("orange_agent")

LONG_TERM_MEMORY_MANAGER_TOOL_NAME = "long_term_memory_manager"
MAX_INSPECT_LIMIT = 50

LONG_TERM_PROFILE = "long_term_profile"
COMPRESSED_FACTS = "compressed_facts"
RECENT_PROFILE = "recent_profile"
FACT_VECTORS = "fact_vectors"
PREDICTIONS = "predictions"
EXPERIENCE_LESSONS = "experience_lessons"

VALID_DIMENSIONS = {
    LONG_TERM_PROFILE,
    COMPRESSED_FACTS,
    RECENT_PROFILE,
    FACT_VECTORS,
    PREDICTIONS,
    EXPERIENCE_LESSONS,
}

STORED_IN_LABELS = {
    LONG_TERM_PROFILE: "MongoDB - 用户长期 profile 记忆",
    COMPRESSED_FACTS: "MongoDB - 压缩主题事实记忆",
    RECENT_PROFILE: "MongoDB - session 近期 profile 记忆",
    FACT_VECTORS: "Milvus - 压缩事实向量索引",
    PREDICTIONS: "Milvus - 事实派生预测向量索引",
    EXPERIENCE_LESSONS: "Milvus - 执行经验教训向量索引",
}

_PROFILE_CATEGORY_BY_KEY = {
    USER_IDENTITY_KEY: "user_identity",
    USER_PREFERENCES_KEY: "user_preferences",
    RECENT_INTERESTS_KEY: "recent_interests",
    EXPLICIT_MEMORIES_KEY: "explicit_memories",
    LONG_TERM_RULES_KEY: "long_term_rules",
}
USER_IDENTITY_MEMORY_KEY = "/memories/user_identity.json"


@dataclass(frozen=True)
class InspectRequest:
    """Normalized inspection input shared by all storage readers."""

    query: str
    dimensions: list[str]
    limit: int
    scope: Literal["current_session", "all_sessions"]


class LongTermMemoryManagerTool:
    """Inspect current user's long-term memories across MongoDB and Milvus."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        embeddings: Any | None = None,
        fact_vector_store: Any | None = None,
        prediction_vector_store: Any | None = None,
        experience_vector_store: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Create a read-only manager with optional injected vector stores for tests."""

        self._config = config
        self._memory_store = memory_store
        self._embeddings = embeddings
        self._fact_vector_store = fact_vector_store
        self._prediction_vector_store = prediction_vector_store
        self._experience_vector_store = experience_vector_store
        self._lazy_dependencies = lazy_dependencies

    def as_tool(self) -> Any:
        """Return the LangChain structured tool exposed to DeepAgents."""

        manager = self

        @tool(
            LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
            description=(
                "Read-only tool for viewing only the current user's MongoDB/Milvus-backed "
                "long-term memory records by storage-backed dimension. It does not access "
                "orange_workspace or local workspace files. Use when the user asks to view, "
                "list, inspect, audit, or check long-term memories. It can list recent "
                "memories or search them by keyword and semantic query. Supported dimensions: "
                "long_term_profile for stable user profile entries; compressed_facts for "
                "MongoDB compressed conversation facts; recent_profile for recent "
                "session-scoped profile observations; fact_vectors for Milvus semantic "
                "fact records; predictions for derived future-interest predictions; "
                "experience_lessons for reusable execution lessons. Invoke when tool "
                "calls error out or repeated ReAct turns fail to solve the problem."
            ),
        )
        async def long_term_memory_manager(
            config: RunnableConfig,
            query: str = "",
            dimensions: list[str] | None = None,
            limit: int = MAX_INSPECT_LIMIT,
            scope: Literal["current_session", "all_sessions"] = "all_sessions",
        ) -> str:
            """Inspect long-term memories for the current runtime user."""

            return await manager.inspect(
                query=query,
                dimensions=dimensions,
                limit=limit,
                scope=scope,
                runtime=config,
            )

        return long_term_memory_manager

    async def inspect(
        self,
        *,
        query: str = "",
        dimensions: list[str] | None = None,
        limit: int = MAX_INSPECT_LIMIT,
        scope: Literal["current_session", "all_sessions"] = "all_sessions",
        runtime: Any | None = None,
    ) -> str:
        """Return grouped memory records, isolating failures to individual dimensions."""

        context = _search_context(runtime)
        request, warnings = _inspect_request(
            query=query,
            dimensions=dimensions,
            limit=limit,
            scope=scope,
        )
        groups: list[dict[str, Any]] = []
        for dimension in request.dimensions:
            try:
                items = await self._items_for_dimension(dimension, request, context)
                groups.append(
                    {
                        "dimension": dimension,
                        "category": _dimension_category(dimension),
                        "stored_in": STORED_IN_LABELS[dimension],
                        "items": items[: request.limit],
                    }
                )
            except Exception:  # noqa: BLE001
                logger.exception(
                    "agent.memory.inspect.dimension_failed user_id=%s session_id=%s dimension=%s",
                    context.user_id,
                    context.session_id,
                    dimension,
                )
                warnings.append(f"{dimension}_failed")
        total_items = sum(len(group["items"]) for group in groups)
        return _json_result(
            {
                "groups": groups,
                "warnings": warnings,
                "total_items": total_items,
            }
        )

    async def _items_for_dimension(
        self,
        dimension: str,
        request: InspectRequest,
        context: Any,
    ) -> list[dict[str, Any]]:
        """Dispatch one dimension read to its backing store."""

        if dimension == LONG_TERM_PROFILE:
            return await asyncio.to_thread(
                self._long_term_profile_items,
                user_id=context.user_id,
                query=request.query,
                limit=request.limit,
            )
        if dimension == COMPRESSED_FACTS:
            return await self._compressed_fact_items(request, context)
        if dimension == RECENT_PROFILE:
            return await asyncio.to_thread(
                self._recent_profile_items,
                user_id=context.user_id,
                session_id=context.session_id,
                query=request.query,
                limit=request.limit,
                scope=request.scope,
            )
        if dimension == FACT_VECTORS:
            return await self._fact_vector_items(request, context)
        if dimension == PREDICTIONS:
            return await self._prediction_items(request, context)
        if dimension == EXPERIENCE_LESSONS:
            return await self._experience_lesson_items(request, context)
        raise ValueError(f"Unsupported memory inspect dimension: {dimension}")

    def _long_term_profile_items(
        self,
        *,
        user_id: str,
        query: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Read filesystem-backed profile memory keys and expand their entries."""

        namespace = user_memory_namespace(self._config.memory.namespace_prefix, user_id)
        items: list[dict[str, Any]] = []
        for key in LONG_TERM_DOCUMENT_KEYS:
            store_item = self._memory_store.get(namespace, key)
            document = _profile_document(store_item)
            category = _PROFILE_CATEGORY_BY_KEY.get(key, "profile")
            if key == USER_IDENTITY_MEMORY_KEY:
                identity_item = _identity_profile_item(document)
                if identity_item is not None and _matches_query(identity_item, query):
                    items.append(identity_item)
                continue
            for entry in document.get("entries", []):
                if not isinstance(entry, dict):
                    continue
                item = {
                    "dimension": LONG_TERM_PROFILE,
                    "category": category,
                    "stored_in": STORED_IN_LABELS[LONG_TERM_PROFILE],
                    "text": str(entry.get("text", "")),
                    "evidence": str(entry.get("evidence", "")),
                    "text_dates": _string_list(entry.get("text_dates")),
                    "mentioned_at": _safe_value(entry.get("mentioned_at", "")),
                    "updated_at": _safe_value(document.get("updated_at", "")),
                }
                if _matches_query(item, query):
                    items.append(item)
        return _sort_items(items, "mentioned_at", "updated_at")[:limit]

    async def _compressed_fact_items(
        self,
        request: InspectRequest,
        context: Any,
    ) -> list[dict[str, Any]]:
        """Read compressed facts from MongoDB by recent order or keyword query."""

        if request.query:
            reader = getattr(self._memory_store, "akeyword_search_compressed_memories", None)
            if reader is not None:
                hits = await reader(
                    user_id=context.user_id,
                    query=request.query,
                    top_k=request.limit,
                )
            else:
                hits = await asyncio.to_thread(
                    self._memory_store.keyword_search_compressed_memories,
                    user_id=context.user_id,
                    query=request.query,
                    top_k=request.limit,
                )
            return [_compressed_fact_item(hit) for hit in hits][: request.limit]
        return await asyncio.to_thread(
            self._recent_compressed_fact_items,
            user_id=context.user_id,
            session_id=context.session_id,
            limit=request.limit,
            scope=request.scope,
        )

    def _recent_compressed_fact_items(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
        scope: str,
    ) -> list[dict[str, Any]]:
        """List recent compressed fact documents from the configured Mongo collection."""

        collection = self._memory_store._compressed_collection
        query: dict[str, Any] = {"kind": "compressed_topic_memory", "user_id": user_id}
        if scope == "current_session":
            query["session_id"] = session_id
        cursor = collection.find(query).sort([("compressed_at", -1)]).limit(limit)
        return [
            _compressed_fact_item(document)
            for document in cursor
            if _compressed_fact_is_active(document)
        ]

    def _recent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        limit: int,
        scope: str,
    ) -> list[dict[str, Any]]:
        """List recent profile records from MongoDB, optionally session-scoped."""

        collection = self._memory_store._recent_profile_collection
        filters: dict[str, Any] = {"kind": "recent_profile_memory", "user_id": user_id}
        if scope == "current_session":
            filters["session_id"] = session_id
        cursor = collection.find(filters).sort([("last_seen_at", -1), ("first_seen_at", -1)])
        items = [_recent_profile_item(document) for document in cursor]
        if query:
            items = [item for item in items if _matches_query(item, query)]
        return items[:limit]

    async def _fact_vector_items(
        self,
        request: InspectRequest,
        context: Any,
    ) -> list[dict[str, Any]]:
        """Read compressed fact vector metadata from Milvus."""

        if not self._config.milvus.enabled:
            return []
        store = self._get_fact_vector_store()
        if request.query:
            vector = await self._query_vector(request.query)
            hits = await asyncio.to_thread(
                store.search,
                vector=vector,
                user_id=context.user_id,
                top_k=request.limit,
            )
        else:
            hits = await asyncio.to_thread(
                store.list_recent,
                user_id=context.user_id,
                session_id=context.session_id,
                limit=request.limit,
                scope=request.scope,
            )
        return [
            _fact_vector_item(hit)
            for hit in hits
            if isinstance(hit, dict) and _milvus_row_is_active(hit)
        ][: request.limit]

    async def _prediction_items(
        self,
        request: InspectRequest,
        context: Any,
    ) -> list[dict[str, Any]]:
        """Read fact-derived prediction vector metadata from Milvus."""

        if not self._config.milvus.enabled:
            return []
        store = self._get_prediction_vector_store()
        if request.query:
            vector = await self._query_vector(request.query)
            hits = await asyncio.to_thread(
                store.search,
                vector=vector,
                user_id=context.user_id,
                session_id=context.session_id,
                top_k=request.limit,
            )
        else:
            hits = await asyncio.to_thread(
                store.list_recent,
                user_id=context.user_id,
                session_id=context.session_id,
                limit=request.limit,
                scope=request.scope,
            )
        return [
            _prediction_item(hit)
            for hit in hits
            if isinstance(hit, dict) and _milvus_row_is_active(hit)
        ][: request.limit]

    async def _experience_lesson_items(
        self,
        request: InspectRequest,
        context: Any,
    ) -> list[dict[str, Any]]:
        """Read execution lesson vector metadata from Milvus."""

        if not self._config.milvus.enabled or not self._config.memory.experience.enabled:
            return []
        store = self._get_experience_vector_store()
        if request.query:
            vector = await self._query_vector(request.query)
            hits = await asyncio.to_thread(
                store.search,
                vector=vector,
                user_id=context.user_id,
                session_id=context.session_id,
                top_k=request.limit,
            )
        else:
            hits = await asyncio.to_thread(
                store.list_recent,
                user_id=context.user_id,
                session_id=context.session_id,
                limit=request.limit,
                scope=request.scope,
            )
        return [_experience_lesson_item(hit) for hit in hits][: request.limit]

    async def _query_vector(self, query: str) -> list[float]:
        """Embed one query and validate it matches the configured Milvus dimension."""

        embeddings = self._get_embeddings()
        vectors = await asyncio.to_thread(embeddings.embed_documents, [query])
        vector = vectors[0] if vectors else []
        if len(vector) != self._config.embedding.dimension:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"expected {self._config.embedding.dimension}, got {len(vector)}"
            )
        return vector

    def _get_embeddings(self) -> Any:
        """Return embeddings, creating them lazily for semantic inspection."""

        if self._embeddings is None and self._lazy_dependencies:
            self._embeddings = _build_embeddings(self._config)
        if self._embeddings is None:
            raise RuntimeError("Embeddings are required for semantic memory inspection.")
        return self._embeddings

    def _get_fact_vector_store(self) -> MilvusFactInspectStore:
        """Return the fact vector inspect store."""

        if self._fact_vector_store is None and self._lazy_dependencies:
            self._fact_vector_store = MilvusFactInspectStore.from_config(self._config)
        if self._fact_vector_store is None:
            raise RuntimeError("Milvus fact vector store is required for inspection.")
        return self._fact_vector_store

    def _get_prediction_vector_store(self) -> MilvusPredictionInspectStore:
        """Return the prediction vector inspect store."""

        if self._prediction_vector_store is None and self._lazy_dependencies:
            self._prediction_vector_store = MilvusPredictionInspectStore.from_config(self._config)
        if self._prediction_vector_store is None:
            raise RuntimeError("Milvus prediction vector store is required for inspection.")
        return self._prediction_vector_store

    def _get_experience_vector_store(self) -> MilvusExperienceInspectStore:
        """Return the experience lesson vector inspect store."""

        if self._experience_vector_store is None and self._lazy_dependencies:
            self._experience_vector_store = MilvusExperienceInspectStore.from_config(self._config)
        if self._experience_vector_store is None:
            raise RuntimeError("Milvus experience vector store is required for inspection.")
        return self._experience_vector_store


class _MilvusInspectStore:
    """Read-only Milvus metadata query wrapper shared by inspect dimensions."""

    def __init__(self, client: Any, *, collection_name: str) -> None:
        """Store the Milvus client and collection name used internally."""

        self._client = client
        self._collection_name = collection_name

    def list_recent(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
        scope: str,
    ) -> list[dict[str, Any]]:
        """Query metadata rows and sort locally by the dimension timestamp field."""

        filter_expr = f'user_id == "{_escape_filter_value(user_id)}"'
        if scope == "current_session":
            filter_expr += f' && session_id == "{_escape_filter_value(session_id)}"'
        rows = self._client.query(
            collection_name=self._collection_name,
            filter=filter_expr,
            output_fields=self.output_fields,
            limit=limit,
        )
        if not isinstance(rows, list):
            return []
        return _sort_items(
            [
                _without_vector(row)
                for row in rows
                if isinstance(row, dict) and _milvus_row_is_active(row)
            ],
            *self.timestamp_fields,
        )[:limit]

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        top_k: int,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Search metadata rows for one user and return normalized result objects."""

        filter_expr = self._search_filter(user_id=user_id, **kwargs)
        results = self._client.search(
            collection_name=self._collection_name,
            data=[vector],
            limit=top_k,
            filter=filter_expr,
            output_fields=self.output_fields,
        )
        return [
            _without_vector(row)
            for row in _normalize_search_results(results)
            if _milvus_row_is_active(row)
        ]

    def _search_filter(self, *, user_id: str, **kwargs: Any) -> str:
        """Return the Milvus filter expression used by semantic search."""

        return f'user_id == "{_escape_filter_value(user_id)}"'

    @property
    def output_fields(self) -> list[str]:
        """Return metadata fields to fetch from Milvus, excluding vector payloads."""

        raise NotImplementedError

    @property
    def timestamp_fields(self) -> tuple[str, ...]:
        """Return timestamp fields used for local recency sorting."""

        raise NotImplementedError


class MilvusFactInspectStore(_MilvusInspectStore):
    """Read-only Milvus wrapper for compressed fact vector metadata."""

    @classmethod
    def from_config(cls, config: AgentConfig) -> MilvusFactInspectStore:
        """Build a fact vector inspector from agent configuration."""

        return cls(_milvus_client(config), collection_name=config.milvus.collection)

    @property
    def output_fields(self) -> list[str]:
        """Return compressed fact metadata fields."""

        return [
            "id",
            "document_id",
            "user_id",
            "session_id",
            "topic",
            "title",
            "keywords",
            "summary",
            "compressed_at",
            "status",
        ]

    @property
    def timestamp_fields(self) -> tuple[str, ...]:
        """Sort fact vectors by compression time."""

        return ("compressed_at",)


class MilvusPredictionInspectStore(_MilvusInspectStore):
    """Read-only Milvus wrapper for prediction vector metadata."""

    @classmethod
    def from_config(cls, config: AgentConfig) -> MilvusPredictionInspectStore:
        """Build a prediction inspector from agent configuration."""

        return cls(_milvus_client(config), collection_name=config.memory.prediction.collection)

    def _search_filter(self, *, user_id: str, **kwargs: Any) -> str:
        """Limit prediction semantic search to the current user/session."""

        session_id = str(kwargs.get("session_id", ""))
        return (
            f'user_id == "{_escape_filter_value(user_id)}" '
            f'&& session_id == "{_escape_filter_value(session_id)}"'
        )

    @property
    def output_fields(self) -> list[str]:
        """Return prediction metadata fields."""

        return [
            "id",
            "user_id",
            "session_id",
            "prediction",
            "rationale",
            "source_fact_vector_id",
            "source_fact_document_id",
            "source_fact_summary",
            "source_fact_topic",
            "generated_at",
            "status",
        ]

    @property
    def timestamp_fields(self) -> tuple[str, ...]:
        """Sort predictions by generation time."""

        return ("generated_at",)


class MilvusExperienceInspectStore(_MilvusInspectStore):
    """Read-only Milvus wrapper for experience lesson metadata."""

    @classmethod
    def from_config(cls, config: AgentConfig) -> MilvusExperienceInspectStore:
        """Build an experience lesson inspector from agent configuration."""

        return cls(_milvus_client(config), collection_name=config.memory.experience.collection)

    def _search_filter(self, *, user_id: str, **kwargs: Any) -> str:
        """Limit experience semantic search to the current user/session."""

        session_id = str(kwargs.get("session_id", ""))
        return (
            f'user_id == "{_escape_filter_value(user_id)}" '
            f'&& session_id == "{_escape_filter_value(session_id)}"'
        )

    @property
    def output_fields(self) -> list[str]:
        """Return experience lesson metadata fields."""

        return [
            "id",
            "user_id",
            "session_id",
            "scenario",
            "guidance",
            "lesson",
            "trigger_reasons",
            "extracted_at",
            "updated_at",
            "source_turn_id",
        ]

    @property
    def timestamp_fields(self) -> tuple[str, ...]:
        """Sort lessons by update or extraction time."""

        return ("updated_at", "extracted_at")


def _milvus_client(config: AgentConfig) -> Any:
    """Create a pymilvus client for read-only inspection."""

    try:
        from pymilvus import MilvusClient
    except ImportError as exc:
        raise RuntimeError("pymilvus is required for long-term memory inspection.") from exc
    kwargs: dict[str, Any] = {
        "uri": config.milvus.uri,
        "db_name": config.milvus.database,
    }
    if config.milvus.token is not None:
        kwargs["token"] = config.milvus.token.get_secret_value()
    return MilvusClient(**kwargs)


def _inspect_request(
    *,
    query: str,
    dimensions: list[str] | None,
    limit: int,
    scope: str,
) -> tuple[InspectRequest, list[str]]:
    """Normalize tool input and return any public warnings."""

    warnings: list[str] = []
    normalized_limit = limit
    if normalized_limit > MAX_INSPECT_LIMIT:
        normalized_limit = MAX_INSPECT_LIMIT
        warnings.append("limit_clamped_to_50")
    if normalized_limit < 1:
        normalized_limit = 1
        warnings.append("limit_raised_to_1")
    normalized_scope: Literal["current_session", "all_sessions"]
    if scope == "current_session":
        normalized_scope = "current_session"
    elif scope == "all_sessions":
        normalized_scope = "all_sessions"
    else:
        normalized_scope = "all_sessions"
        warnings.append("invalid_scope_defaulted_to_all_sessions")
    selected = _selected_dimensions(dimensions)
    if dimensions is not None and len(selected) != len(dimensions):
        warnings.append("invalid_dimensions_ignored")
    return (
        InspectRequest(
            query=query.strip(),
            dimensions=selected,
            limit=normalized_limit,
            scope=normalized_scope,
        ),
        warnings,
    )


def _selected_dimensions(dimensions: list[str] | None) -> list[str]:
    """Return valid dimensions in the configured display order."""

    order = [
        LONG_TERM_PROFILE,
        COMPRESSED_FACTS,
        RECENT_PROFILE,
        FACT_VECTORS,
        PREDICTIONS,
        EXPERIENCE_LESSONS,
    ]
    if dimensions is None:
        return order
    requested = {
        str(dimension).strip()
        for dimension in dimensions
        if str(dimension).strip() in VALID_DIMENSIONS
    }
    return [dimension for dimension in order if dimension in requested]


def _dimension_category(dimension: str) -> str:
    """Return the category shown for a dimension-level group."""

    if dimension in {LONG_TERM_PROFILE, RECENT_PROFILE}:
        return "profile"
    if dimension in {COMPRESSED_FACTS, FACT_VECTORS}:
        return "facts"
    if dimension == PREDICTIONS:
        return "predictions"
    return "experience"


def _profile_document(store_item: Any) -> dict[str, Any]:
    """Parse a filesystem memory item into a JSON profile document."""

    if store_item is None:
        return {"entries": []}
    value = getattr(store_item, "value", store_item)
    if not isinstance(value, dict):
        return {"entries": []}
    content = value.get("content")
    if isinstance(content, list):
        content = "\n".join(str(line) for line in content)
    if not isinstance(content, str) or not content.strip():
        return {"entries": []}
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"entries": []}
    return parsed if isinstance(parsed, dict) else {"entries": []}


def _identity_profile_item(document: dict[str, Any]) -> dict[str, Any] | None:
    """Return one inspect item representing onboarding identity key-value fields."""

    fields = document.get("fields")
    if not isinstance(fields, dict):
        return None
    normalized_fields = {
        str(key).strip(): str(value).strip()
        for key, value in fields.items()
        if str(key).strip()
    }
    if not normalized_fields:
        return None
    return {
        "dimension": LONG_TERM_PROFILE,
        "category": "user_identity",
        "stored_in": STORED_IN_LABELS[LONG_TERM_PROFILE],
        "text": json.dumps(normalized_fields, ensure_ascii=False, sort_keys=True),
        "fields": normalized_fields,
        "evidence": str(document.get("source") or "onboarding"),
        "text_dates": [],
        "mentioned_at": _safe_value(document.get("updated_at", "")),
        "updated_at": _safe_value(document.get("updated_at", "")),
        "onboarding_id": str(document.get("onboarding_id") or ""),
        "session_id": str(document.get("session_id") or ""),
    }


def _compressed_fact_item(document: dict[str, Any]) -> dict[str, Any]:
    """Return public compressed fact inspection fields."""

    return {
        "dimension": COMPRESSED_FACTS,
        "category": "facts",
        "stored_in": STORED_IN_LABELS[COMPRESSED_FACTS],
        "document_id": str(document.get("document_id") or document.get("_id") or ""),
        "user_id": str(document.get("user_id", "")),
        "session_id": str(document.get("session_id", "")),
        "topic": str(document.get("topic", "")),
        "title": str(document.get("title", "")),
        "keywords": _string_list(document.get("keywords")),
        "summary": str(document.get("summary", "")),
        "raw_turn_ids": _string_list(document.get("raw_turn_ids")),
        "compressed_at": _safe_value(document.get("compressed_at", "")),
        "vector_status": str(document.get("vector_status", "")),
    }


def _recent_profile_item(document: dict[str, Any]) -> dict[str, Any]:
    """Return public recent profile inspection fields."""

    return {
        "dimension": RECENT_PROFILE,
        "category": str(document.get("category", "")),
        "stored_in": STORED_IN_LABELS[RECENT_PROFILE],
        "user_id": str(document.get("user_id", "")),
        "session_id": str(document.get("session_id", "")),
        "label": str(document.get("label", "")),
        "details": _optional_text(document.get("details")),
        "first_seen_at": _safe_value(document.get("first_seen_at", "")),
        "last_seen_at": _safe_value(document.get("last_seen_at", "")),
        "source_turn_id": str(document.get("source_turn_id", "")),
    }


def _fact_vector_item(hit: dict[str, Any]) -> dict[str, Any]:
    """Return public fact vector inspection fields."""

    return {
        "dimension": FACT_VECTORS,
        "category": "facts",
        "stored_in": STORED_IN_LABELS[FACT_VECTORS],
        "id": str(hit.get("id", "")),
        "document_id": str(hit.get("document_id", "")),
        "user_id": str(hit.get("user_id", "")),
        "session_id": str(hit.get("session_id", "")),
        "topic": str(hit.get("topic", "")),
        "title": str(hit.get("title", "")),
        "keywords": _string_list(hit.get("keywords")),
        "summary": str(hit.get("summary", "")),
        "compressed_at": _safe_value(hit.get("compressed_at", "")),
        "score": _optional_float(hit.get("score")),
    }


def _prediction_item(hit: dict[str, Any]) -> dict[str, Any]:
    """Return public prediction inspection fields."""

    return {
        "dimension": PREDICTIONS,
        "category": "predictions",
        "stored_in": STORED_IN_LABELS[PREDICTIONS],
        "id": str(hit.get("id", "")),
        "user_id": str(hit.get("user_id", "")),
        "session_id": str(hit.get("session_id", "")),
        "prediction": str(hit.get("prediction", "")),
        "rationale": str(hit.get("rationale", "")),
        "source_fact_document_id": str(hit.get("source_fact_document_id", "")),
        "source_fact_vector_id": str(hit.get("source_fact_vector_id", "")),
        "source_fact_topic": str(hit.get("source_fact_topic", "")),
        "source_fact_summary": str(hit.get("source_fact_summary", "")),
        "generated_at": _safe_value(hit.get("generated_at", "")),
        "score": _optional_float(hit.get("score")),
    }


def _experience_lesson_item(hit: dict[str, Any]) -> dict[str, Any]:
    """Return public experience lesson inspection fields."""

    return {
        "dimension": EXPERIENCE_LESSONS,
        "category": "experience",
        "stored_in": STORED_IN_LABELS[EXPERIENCE_LESSONS],
        "id": str(hit.get("id", "")),
        "user_id": str(hit.get("user_id", "")),
        "session_id": str(hit.get("session_id", "")),
        "scenario": str(hit.get("scenario", "")),
        "guidance": str(hit.get("guidance", "")),
        "lesson": str(hit.get("lesson", "")),
        "trigger_reasons": _string_list(hit.get("trigger_reasons")),
        "extracted_at": _safe_value(hit.get("extracted_at", "")),
        "updated_at": _safe_value(hit.get("updated_at", "")),
        "source_turn_id": str(hit.get("source_turn_id", "")),
        "score": _optional_float(hit.get("score")),
    }


def _matches_query(item: dict[str, Any], query: str) -> bool:
    """Return whether a simple keyword query is present in an item payload."""

    normalized = query.casefold().strip()
    if not normalized:
        return True
    return normalized in json.dumps(item, ensure_ascii=False).casefold()


def _sort_items(items: list[dict[str, Any]], *fields: str) -> list[dict[str, Any]]:
    """Return items sorted newest first by the first populated timestamp field."""

    return sorted(items, key=lambda item: _sort_timestamp(item, fields), reverse=True)


def _sort_timestamp(item: dict[str, Any], fields: tuple[str, ...]) -> str:
    """Return an ISO-ish timestamp string for recency sorting."""

    for field in fields:
        value = item.get(field)
        if isinstance(value, datetime):
            return value.isoformat()
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _without_vector(row: dict[str, Any]) -> dict[str, Any]:
    """Remove vector payloads from Milvus rows defensively."""

    return {key: value for key, value in row.items() if key != "vector"}


def _milvus_row_is_active(row: dict[str, Any]) -> bool:
    """Return whether a Milvus metadata row should remain visible."""

    status = str(row.get("status", "")).strip().lower()
    return status in {"", "active", "stored", "pending", "failed"}


def _compressed_fact_is_active(document: dict[str, Any]) -> bool:
    """Return whether a compressed Mongo fact should remain visible."""

    status = str(document.get("status", "")).strip().lower()
    return status in {"", "active", "stored", "pending", "failed"}


def _string_list(value: Any) -> list[str]:
    """Normalize list-like values into strings, supporting stored JSON text."""

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            value = parsed
        else:
            return [value] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _optional_text(value: Any) -> str | None:
    """Return stripped optional text for public JSON payloads."""

    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_float(value: Any) -> float | None:
    """Return a float score when present and parseable."""

    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_value(value: Any) -> Any:
    """Convert datetimes to ISO text while leaving scalar values intact."""

    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _json_result(payload: dict[str, Any]) -> str:
    """Serialize inspect output as compact JSON."""

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
