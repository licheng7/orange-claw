"""MongoDB-backed LangGraph store for Orange Agent long-term memory."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

from orange_agent.short_term_memory import (
    ShortTermTurn,
    normalize_tool_call_summary,
    serialize_tool_call_input,
)


def user_memory_namespace(namespace_prefix: str, user_id: str) -> tuple[str, str, str]:
    """Return the DeepAgents filesystem namespace for a user."""

    return (namespace_prefix, user_id, "filesystem")


class MongoMemoryStore(BaseStore):
    """Persist LangGraph store items in MongoDB."""

    def __init__(
        self,
        long_term_collection: Any,
        compressed_collection: Any | None = None,
        recent_profile_collection: Any | None = None,
        short_term_turn_collection: Any | None = None,
        reflection_candidate_collection: Any | None = None,
        reflection_evaluation_collection: Any | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        """Initialize indexes for long-term, compressed, profile, and turn collections."""

        self._long_term_collection = long_term_collection
        self._compressed_collection = (
            compressed_collection if compressed_collection is not None else long_term_collection
        )
        self._recent_profile_collection = (
            recent_profile_collection
            if recent_profile_collection is not None
            else long_term_collection
        )
        self._short_term_turn_collection = (
            short_term_turn_collection
            if short_term_turn_collection is not None
            else long_term_collection
        )
        self._reflection_candidate_collection = (
            reflection_candidate_collection
            if reflection_candidate_collection is not None
            else long_term_collection
        )
        self._reflection_evaluation_collection = (
            reflection_evaluation_collection
            if reflection_evaluation_collection is not None
            else long_term_collection
        )
        self._timeout_seconds = timeout_seconds
        _ensure_namespace_key_unique_index(self._long_term_collection)
        self._long_term_collection.create_index(
            [("namespace", 1)],
            name="namespace_lookup",
        )
        self._compressed_collection.create_index(
            [("user_id", 1), ("session_id", 1), ("compressed_at", -1)],
            name="compressed_memory_recent_lookup",
        )
        self._recent_profile_collection.create_index(
            [("user_id", 1), ("session_id", 1), ("first_seen_at", 1)],
            name="recent_profile_session_oldest_lookup",
        )
        self._recent_profile_collection.create_index(
            [("user_id", 1), ("session_id", 1), ("category", 1), ("normalized_label", 1)],
            unique=True,
            name="recent_profile_identity_unique",
        )
        self._short_term_turn_collection.create_index(
            [("user_id", 1), ("session_id", 1), ("created_at", -1)],
            name="short_term_turn_recent_lookup",
        )
        self._short_term_turn_collection.create_index(
            [("turn_id", 1)],
            name="short_term_turn_id_lookup",
        )
        self._reflection_candidate_collection.create_index(
            [("user_id", 1), ("issue_type", 1)],
            unique=True,
            name="reflection_candidate_unique",
        )
        self._reflection_candidate_collection.create_index(
            [("user_id", 1), ("session_id", 1), ("updated_at", -1)],
            name="reflection_candidate_recent_lookup",
        )
        self._reflection_evaluation_collection.create_index(
            [("trace_id", 1), ("turn_id", 1)],
            unique=True,
            name="reflection_evaluation_unique",
        )
        self._reflection_evaluation_collection.create_index(
            [("user_id", 1), ("session_id", 1), ("created_at", -1)],
            name="reflection_evaluation_recent_lookup",
        )

    @classmethod
    def from_config(cls, config: Any) -> MongoMemoryStore:
        """Build a store from an AgentConfig memory.mongodb object."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for MongoDB agent memory.") from exc

        kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "authSource": config.auth_source,
        }
        if config.username is not None:
            kwargs["username"] = config.username
        if config.password is not None:
            kwargs["password"] = config.password.get_secret_value()
        timeout_ms = max(1, int(config.timeout_seconds * 1000))
        client = MongoClient(
            **kwargs,
            serverSelectionTimeoutMS=timeout_ms,
            connectTimeoutMS=timeout_ms,
            socketTimeoutMS=timeout_ms,
        )
        database = client[config.database]
        return cls(
            database[config.long_term_collection],
            database[config.compressed_collection],
            database[config.recent_profile_collection],
            database["agent_short_term_turns"],
            database[config.reflection_candidate_collection],
            database[config.reflection_evaluation_collection],
            timeout_seconds=config.timeout_seconds,
        )

    def batch(self, ops: Any) -> list[Result]:
        return [self._execute_op(op) for op in ops]

    async def abatch(self, ops: Any) -> list[Result]:
        return await asyncio.to_thread(self.batch, list(ops))

    def _execute_op(self, op: Op) -> Result:
        if isinstance(op, GetOp):
            return self._get(op)
        if isinstance(op, PutOp):
            return self._put(op)
        if isinstance(op, SearchOp):
            return self._search(op)
        if isinstance(op, ListNamespacesOp):
            return self._list_namespaces(op)
        raise TypeError(f"Unsupported store operation: {type(op).__name__}")

    def _get(self, op: GetOp) -> Item | None:
        document = self._long_term_collection.find_one(
            {"namespace_text": _namespace_text(op.namespace), "key": op.key},
            max_time_ms=self._max_time_ms(),
        )
        return _document_to_item(document) if document else None

    def get_documents_by_keys(
        self,
        namespace: tuple[str, ...],
        keys: list[str],
    ) -> dict[str, Item | None]:
        """Return managed long-term documents for many keys in a single query.

        Issues one ``$in`` MongoDB read instead of one ``find_one`` per key, used by the
        long-term memory load node to avoid a fan-out of round trips. Missing keys map to
        ``None``. An empty ``keys`` list short-circuits without touching MongoDB.
        """

        unique_keys = list(dict.fromkeys(keys))
        if not unique_keys:
            return {}
        cursor = self._long_term_collection.find(
            {"namespace_text": _namespace_text(namespace), "key": {"$in": unique_keys}},
            max_time_ms=self._max_time_ms(),
        )
        items_by_key = {
            document["key"]: _document_to_item(document)
            for document in cursor
            if isinstance(document, dict) and document.get("key") in set(unique_keys)
        }
        return {key: items_by_key.get(key) for key in unique_keys}

    def _put(self, op: PutOp) -> None:
        namespace_text = _namespace_text(op.namespace)
        if op.value is None:
            self._long_term_collection.delete_one({"namespace_text": namespace_text, "key": op.key})
            return None

        now = _utc_now()
        existing = self._long_term_collection.find_one(
            {"namespace_text": namespace_text, "key": op.key},
            {"created_at": 1},
            max_time_ms=self._max_time_ms(),
        )
        created_at = existing.get("created_at") if existing else now
        self._long_term_collection.update_one(
            {"namespace_text": namespace_text, "key": op.key},
            {
                "$set": {
                    "namespace": list(op.namespace),
                    "namespace_text": namespace_text,
                    "key": op.key,
                    "value": op.value,
                    "created_at": created_at,
                    "updated_at": now,
                }
            },
            upsert=True,
        )
        return None

    def _search(self, op: SearchOp) -> list[SearchItem]:
        query: dict[str, Any] = {
            "namespace_text": {"$regex": _namespace_prefix_regex(op.namespace_prefix)}
        }
        if op.filter:
            query.update(_filter_query(op.filter))
        cursor = (
            self._long_term_collection.find(query, max_time_ms=self._max_time_ms())
            .sort([("namespace_text", 1), ("key", 1)])
            .skip(op.offset)
            .limit(op.limit)
        )
        return [_document_to_search_item(document) for document in cursor]

    def _list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        namespaces: set[tuple[str, ...]] = set()
        for namespace in self._long_term_collection.distinct("namespace"):
            if not isinstance(namespace, list):
                continue
            namespace_tuple = tuple(str(part) for part in namespace)
            if _matches_namespace_conditions(namespace_tuple, op.match_conditions):
                if op.max_depth is not None:
                    namespace_tuple = namespace_tuple[: op.max_depth]
                namespaces.add(namespace_tuple)
        return sorted(namespaces)[op.offset : op.offset + op.limit]

    def insert_compressed_memory(
        self,
        *,
        user_id: str,
        session_id: str,
        topic: str,
        title: str,
        keywords: list[str],
        summary: str,
        raw_turn_ids: list[str],
        token_estimate: int,
        vector_status: str,
        status: str = "active",
        document_id: str | None = None,
    ) -> str:
        """Save a compressed topical memory document."""

        now = _utc_now()
        document = {
            "_id": document_id or None,
            "kind": "compressed_topic_memory",
            "user_id": user_id,
            "session_id": session_id,
            "topic": topic,
            "title": title,
            "keywords": keywords,
            "summary": summary,
            "raw_turn_ids": raw_turn_ids,
            "token_estimate": token_estimate,
            "compressed_at": now,
            "vector_status": vector_status,
            "status": status,
        }
        if document["_id"] is None:
            document.pop("_id")
        result = self._compressed_collection.insert_one(document)
        return str(result.inserted_id)

    def update_compressed_memory_vector_status(
        self,
        document_id: str,
        vector_status: str,
        vector_id: str | None = None,
    ) -> None:
        """Update vector write metadata for one compressed memory document."""

        update: dict[str, Any] = {
            "vector_status": vector_status,
            "vector_updated_at": _utc_now(),
        }
        cleaned_vector_id = str(vector_id or "").strip()
        if cleaned_vector_id:
            update["vector_id"] = cleaned_vector_id

        self._compressed_collection.update_one(
            {"_id": _object_id(document_id)},
            {"$set": update},
            upsert=False,
        )

    def recent_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return recent compressed memories for a user session in chronological order."""

        if limit <= 0:
            return []
        cursor = (
            self._compressed_collection.find(
                {
                    "kind": "compressed_topic_memory",
                    "user_id": user_id,
                    "session_id": session_id,
                },
                max_time_ms=self._max_time_ms(),
            )
            .sort([("compressed_at", -1)])
            .limit(limit)
        )
        documents = [
            _compressed_memory_payload(document)
            for document in cursor
            if _compressed_memory_is_active(document)
        ]
        documents.reverse()
        return documents

    def get_compressed_memory_by_id(self, document_id: str) -> dict[str, Any] | None:
        """Return one compressed memory document by its Mongo document id."""

        normalized_id = str(document_id).strip()
        if not normalized_id:
            return None
        document = self._compressed_collection.find_one(
            {"_id": _object_id(normalized_id)},
            max_time_ms=self._max_time_ms(),
        )
        if document is None:
            return None
        payload = _compressed_memory_payload(document)
        payload["document_id"] = str(document.get("_id", ""))
        return payload

    async def arecent_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return recent compressed memories without blocking the event loop."""

        return await asyncio.to_thread(
            self.recent_compressed_memories,
            user_id=user_id,
            session_id=session_id,
            limit=limit,
        )

    def insert_short_term_turn(self, turn: ShortTermTurn) -> str:
        """Save one compacted short-term turn for Redis outage fallback reads."""

        self._short_term_turn_collection.insert_one(_short_term_turn_document(turn))
        return turn.turn_id

    async def ainsert_short_term_turn(self, turn: ShortTermTurn) -> str:
        """Save one compacted short-term turn without blocking the event loop."""

        return await asyncio.to_thread(self.insert_short_term_turn, turn)

    def recent_short_term_turns(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return recent compacted short-term turns in chronological order."""

        if limit <= 0:
            return []
        cursor = (
            self._short_term_turn_collection.find(
                {
                    "kind": "agent_short_term_turn",
                    "user_id": user_id,
                    "session_id": session_id,
                },
                max_time_ms=self._max_time_ms(),
            )
            .sort([("created_at", -1)])
            .limit(limit)
        )
        turns = [_short_term_turn_payload(document) for document in cursor]
        turns.reverse()
        return turns

    def get_short_term_turn_by_id(self, turn_id: str) -> dict[str, Any] | None:
        """Return one stored short-term turn by its canonical turn ID."""

        if not turn_id.strip():
            return None
        document = self._short_term_turn_collection.find_one(
            {"kind": "agent_short_term_turn", "turn_id": turn_id},
            max_time_ms=self._max_time_ms(),
        )
        return _short_term_turn_payload(document) if document else None

    async def aget_short_term_turn_by_id(self, turn_id: str) -> dict[str, Any] | None:
        """Return one stored short-term turn without blocking the event loop."""

        return await asyncio.to_thread(self.get_short_term_turn_by_id, turn_id)

    async def arecent_short_term_turns(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return recent compacted short-term turns without blocking the event loop."""

        return await asyncio.to_thread(
            self.recent_short_term_turns,
            user_id=user_id,
            session_id=session_id,
            limit=limit,
        )

    def keyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int,
        session_id: str | None = None,
        since: str | datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Search compressed topic memories, optionally scoped by session and time."""

        if top_k <= 0:
            return []
        terms = _query_terms(query)
        if not terms:
            return []
        field_clauses = []
        for term in terms:
            pattern = re.escape(term)
            field_clauses.extend(
                [
                    {"topic": {"$regex": pattern, "$options": "i"}},
                    {"title": {"$regex": pattern, "$options": "i"}},
                    {"keywords": {"$regex": pattern, "$options": "i"}},
                    {"summary": {"$regex": pattern, "$options": "i"}},
                ]
            )
        query_filter = {
            "kind": "compressed_topic_memory",
            "user_id": user_id,
            "$or": field_clauses,
        }
        if session_id is not None:
            query_filter["session_id"] = session_id
        if since is not None:
            query_filter["compressed_at"] = {"$gte": _json_safe_value(since)}
        cursor = self._compressed_collection.find(
            query_filter,
            max_time_ms=self._max_time_ms(),
        )
        scored: list[dict[str, Any]] = []
        for document in cursor:
            if not _compressed_memory_is_active(document):
                continue
            score = _compressed_keyword_score(document, terms)
            if score <= 0:
                continue
            payload = _compressed_memory_payload(document)
            payload.update(
                {
                    "document_id": str(document.get("_id", "")),
                    "user_id": str(document.get("user_id", "")),
                    "session_id": str(document.get("session_id", "")),
                    "score": score,
                }
            )
            scored.append(payload)
        scored.sort(
            key=lambda item: (
                float(item.get("score", 0)),
                str(item.get("compressed_at", "")),
            ),
            reverse=True,
        )
        return scored[:top_k]

    def evict_compressed_memories(
        self,
        document_ids: list[str],
        replaced_by_document_id: str,
        reason: str,
    ) -> list[dict[str, Any]]:
        """Soft-evict compressed memories and record the replacement metadata."""

        unique_ids = [
            str(document_id).strip()
            for document_id in document_ids
            if str(document_id).strip()
        ]
        if not unique_ids:
            return []
        now = _utc_now()
        evicted: list[dict[str, Any]] = []
        for document_id in unique_ids:
            document = self._compressed_collection.find_one(
                {"_id": _object_id(document_id)},
                max_time_ms=self._max_time_ms(),
            )
            if document is None:
                continue
            self._compressed_collection.update_one(
                {"_id": _object_id(document_id)},
                {
                    "$set": {
                        "status": "evicted",
                        "evicted_at": now,
                        "eviction_reason": reason,
                        "replaced_by_document_id": replaced_by_document_id,
                    }
                },
                upsert=False,
            )
            evicted.append(document)
        return evicted

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int,
        session_id: str | None = None,
        since: str | datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Search compressed topic memories with optional time filtering off-thread."""

        return await asyncio.to_thread(
            self.keyword_search_compressed_memories,
            user_id=user_id,
            query=query,
            top_k=top_k,
            session_id=session_id,
            since=since,
        )

    def upsert_recent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        items: list[dict[str, Any]],
        max_items: int,
    ) -> None:
        """Upsert session-scoped recent profile items and prune oldest overflow."""

        if max_items <= 0:
            raise ValueError("max_items must be greater than 0.")
        if not items:
            return
        now = _utc_now()
        for item in items:
            category = str(item.get("category", "")).strip()
            label = str(item.get("label", "")).strip()
            normalized_label = str(item.get("normalized_label", "")).strip()
            semantic_key = str(item.get("semantic_key", "")).strip() or normalized_label
            if not category or not label or not normalized_label:
                continue
            query = {
                "user_id": user_id,
                "session_id": session_id,
                "category": category,
                "normalized_label": normalized_label,
            }
            existing = self._recent_profile_collection.find_one(
                query,
                {
                    "first_seen_at": 1,
                    "support_count": 1,
                    "source_turn_ids": 1,
                    "status": 1,
                },
            )
            first_seen_at = existing.get("first_seen_at") if existing else now
            source_turn_id = str(item.get("source_turn_id", "")).strip()
            existing_turn_ids = _merge_recent_profile_source_turn_ids(
                existing.get("source_turn_ids") if existing else [],
                source_turn_id,
            )
            support_count = int(existing.get("support_count") or 0) if existing else 0
            if not existing or source_turn_id not in existing_turn_ids:
                support_count += 1
            source_turn_ids = _merge_recent_profile_source_turn_ids(
                existing_turn_ids,
                source_turn_id,
            )
            document = {
                "kind": "recent_profile_memory",
                "user_id": user_id,
                "session_id": session_id,
                "category": category,
                "normalized_label": normalized_label,
                "semantic_key": semantic_key,
                "label": label,
                "details": _optional_text(item.get("details")),
                "first_seen_at": first_seen_at,
                "last_seen_at": now,
                "source_turn_id": source_turn_id,
                "source_turn_ids": source_turn_ids,
                "support_count": support_count,
                "status": str(item.get("status", "")).strip()
                or _recent_profile_status(support_count),
            }
            self._recent_profile_collection.update_one(query, {"$set": document}, upsert=True)
        self._prune_recent_profile_items(user_id, session_id, max_items)

    async def aupsert_recent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        items: list[dict[str, Any]],
        max_items: int,
    ) -> None:
        """Upsert recent profile items without blocking the event loop."""

        await asyncio.to_thread(
            self.upsert_recent_profile_items,
            user_id=user_id,
            session_id=session_id,
            items=items,
            max_items=max_items,
        )

    def recent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return current session recent profile items in first-seen order."""

        if limit <= 0:
            return []
        cursor = (
            self._recent_profile_collection.find(
                {
                    "kind": "recent_profile_memory",
                    "user_id": user_id,
                    "session_id": session_id,
                },
                max_time_ms=self._max_time_ms(),
            )
            .sort([("first_seen_at", 1), ("category", 1), ("label", 1)])
            .limit(limit)
        )
        return [_recent_profile_payload(document) for document in cursor]

    def upsert_reflection_candidate(
        self,
        *,
        user_id: str,
        session_id: str,
        issue_type: str,
        evidence: str,
        user_correction: str,
        assistant_miss: str,
        trace_id: str,
        source_turn_ids: list[str],
        confidence: float,
        memory_target: str,
        expiry_at: str,
        support_count: int = 1,
    ) -> None:
        """Upsert one reflection candidate and increment its support count."""

        now = _utc_now()
        query = {"user_id": user_id, "issue_type": issue_type}
        existing = self._reflection_candidate_collection.find_one(
            query,
            {"support_count": 1, "source_turn_ids": 1},
        )
        existing_support = int(existing.get("support_count") or 0) if existing else 0
        merged_turn_ids = _merge_recent_profile_source_turn_ids(
            existing.get("source_turn_ids") if existing else [],
            source_turn_ids[0] if source_turn_ids else "",
        )
        merged_turn_ids = _merge_recent_profile_source_turn_ids(merged_turn_ids, trace_id)
        document = {
            "kind": "reflection_candidate",
            "user_id": user_id,
            "session_id": session_id,
            "issue_type": issue_type,
            "evidence": evidence,
            "user_correction": user_correction,
            "assistant_miss": assistant_miss,
            "trace_id": trace_id,
            "source_turn_ids": merged_turn_ids,
            "confidence": confidence,
            "memory_target": memory_target,
            "expiry_at": expiry_at,
            "support_count": existing_support + max(1, support_count),
            "updated_at": now,
        }
        self._reflection_candidate_collection.update_one(query, {"$set": document}, upsert=True)

    def recent_reflection_candidates(
        self,
        *,
        user_id: str,
        issue_type: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return recent reflection candidates for one user and issue type."""

        if limit <= 0:
            return []
        cursor = (
            self._reflection_candidate_collection.find(
                {
                    "kind": "reflection_candidate",
                    "user_id": user_id,
                    "issue_type": issue_type,
                },
                max_time_ms=self._max_time_ms(),
            )
            .sort([("updated_at", -1)])
            .limit(limit)
        )
        return [dict(document) for document in cursor]

    def record_reflection_evaluation(self, evaluation: dict[str, Any]) -> None:
        """Persist one reflection evaluation row while preserving insert-only metadata."""

        now = _utc_now()
        update_document = {
            **{
                key: value
                for key, value in evaluation.items()
                if key not in {"created_at", "kind", "updated_at"}
            },
            "updated_at": now,
        }
        self._reflection_evaluation_collection.update_one(
            {"trace_id": evaluation["trace_id"], "turn_id": evaluation["turn_id"]},
            {
                "$set": update_document,
                "$setOnInsert": {
                    "kind": "reflection_evaluation",
                    "created_at": evaluation.get("created_at", now),
                },
            },
            upsert=True,
        )

    async def arecent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return recent profile items without blocking the event loop."""

        return await asyncio.to_thread(
            self.recent_profile_items,
            user_id=user_id,
            session_id=session_id,
            limit=limit,
        )

    def _prune_recent_profile_items(
        self,
        user_id: str,
        session_id: str,
        max_items: int,
    ) -> None:
        """Delete oldest recent profile records beyond the configured session limit."""

        cursor = self._recent_profile_collection.find(
            {
                "kind": "recent_profile_memory",
                "user_id": user_id,
                "session_id": session_id,
            },
            max_time_ms=self._max_time_ms(),
        ).sort([("first_seen_at", 1)])
        documents = list(cursor)
        overflow = len(documents) - max_items
        if overflow <= 0:
            return
        for document in documents[:overflow]:
            document_id = document.get("_id")
            if document_id is not None:
                self._recent_profile_collection.delete_one({"_id": document_id})
                continue
            self._recent_profile_collection.delete_one(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "category": document.get("category"),
                    "normalized_label": document.get("normalized_label"),
                }
            )

    def _max_time_ms(self) -> int:
        """Return the query max_time_ms derived from the configured timeout."""

        return max(1, int(self._timeout_seconds * 1000))


def _ensure_namespace_key_unique_index(collection: Any) -> None:
    """Create a partial unique namespace/key index and migrate older full indexes."""

    try:
        _create_namespace_key_unique_index(collection)
    except Exception as exc:
        if not _is_index_options_conflict(exc):
            raise
        collection.drop_index("namespace_key_unique")
        _create_namespace_key_unique_index(collection)


def _create_namespace_key_unique_index(collection: Any) -> None:
    """Create the namespace/key unique index only for LangGraph store documents."""

    collection.create_index(
        [("namespace_text", 1), ("key", 1)],
        unique=True,
        name="namespace_key_unique",
        partialFilterExpression={
            "namespace_text": {"$exists": True},
            "key": {"$exists": True},
        },
    )


def _is_index_options_conflict(exc: Exception) -> bool:
    """Return whether Mongo rejected index creation because options differ."""

    code = getattr(exc, "code", None)
    if code in {85, 86}:
        return True
    message = str(exc)
    return "IndexOptionsConflict" in message or "already exists with different options" in message


def _document_to_item(document: dict[str, Any]) -> Item:
    return Item(
        namespace=tuple(document["namespace"]),
        key=document["key"],
        value=document["value"],
        created_at=document["created_at"],
        updated_at=document["updated_at"],
    )


def _document_to_search_item(document: dict[str, Any]) -> SearchItem:
    return SearchItem(
        namespace=tuple(document["namespace"]),
        key=document["key"],
        value=document["value"],
        created_at=document["created_at"],
        updated_at=document["updated_at"],
    )


def _compressed_memory_payload(document: dict[str, Any]) -> dict[str, Any]:
    """Extract the compressed-memory fields used for runtime context injection."""

    return {
        "compressed_at": _json_safe_value(document.get("compressed_at", "")),
        "topic": str(document.get("topic", "")),
        "title": str(document.get("title", "")),
        "keywords": [
            str(keyword) for keyword in document.get("keywords", []) if str(keyword).strip()
        ],
        "summary": str(document.get("summary", "")),
        "raw_turn_ids": [
            str(turn_id) for turn_id in document.get("raw_turn_ids", []) if str(turn_id).strip()
        ],
    }


def _compressed_memory_is_active(document: dict[str, Any]) -> bool:
    """Return whether a compressed memory document should remain readable."""

    status = str(document.get("status", "")).strip().lower()
    return status in {"", "active", "stored", "pending", "failed"}


def _short_term_turn_document(turn: ShortTermTurn) -> dict[str, Any]:
    """Convert a compacted short-term turn to its persistent Mongo document shape."""

    return {
        "kind": "agent_short_term_turn",
        "turn_id": turn.turn_id,
        "memory_id": turn.memory_id or turn.turn_id,
        "user_id": turn.user_id,
        "session_id": turn.session_id,
        "created_at": turn.created_at,
        "source": turn.source,
        "user_message": turn.user_message,
        "agent_message": turn.agent_message,
        "tool_calls": [normalize_tool_call_summary(tool_call) for tool_call in turn.tool_calls],
        "raw_tool_calls": [
            _raw_tool_call_summary(tool_call)
            for tool_call in (turn.raw_tool_calls or turn.tool_calls)
            if isinstance(tool_call, dict)
        ],
    }


def _short_term_turn_payload(document: dict[str, Any]) -> dict[str, Any]:
    """Extract persisted short-term turn fields for runtime fallback context."""

    return {
        "turn_id": str(document.get("turn_id", "")),
        "memory_id": str(document.get("memory_id", document.get("turn_id", ""))),
        "session_id": str(document.get("session_id", "")),
        "user_id": str(document.get("user_id", "")),
        "created_at": _json_safe_value(document.get("created_at", "")),
        "source": str(document.get("source", "")),
        "user_message": str(document.get("user_message", "")),
        "agent_message": str(document.get("agent_message", "")),
        "tool_calls": [
            normalize_tool_call_summary(tool_call)
            for tool_call in document.get("tool_calls", [])
            if isinstance(tool_call, dict)
        ],
        "raw_tool_calls": [
            _raw_tool_call_summary(tool_call)
            for tool_call in document.get("raw_tool_calls", document.get("tool_calls", []))
            if isinstance(tool_call, dict)
        ],
    }


def _raw_tool_call_summary(tool_call: dict[str, Any]) -> dict[str, str]:
    """Normalize one raw tool-call record for MongoDB recall output."""

    return {
        "name": str(tool_call.get("name", "")),
        "input": serialize_tool_call_input(tool_call.get("input", tool_call.get("args", ""))),
        "output": str(tool_call.get("output", "")),
    }


def _recent_profile_payload(document: dict[str, Any]) -> dict[str, Any]:
    """Extract recent profile fields used for runtime context injection."""

    return {
        "category": str(document.get("category", "")),
        "label": str(document.get("label", "")),
        "details": _optional_text(document.get("details")),
        "semantic_key": str(document.get("semantic_key", "")).strip() or str(
            document.get("normalized_label", "")
        ).strip(),
        "first_seen_at": _json_safe_value(document.get("first_seen_at", "")),
        "last_seen_at": _json_safe_value(document.get("last_seen_at", "")),
        "source_turn_id": str(document.get("source_turn_id", "")),
        "source_turn_ids": [
            str(turn_id)
            for turn_id in document.get("source_turn_ids", [])
            if str(turn_id).strip()
        ],
        "support_count": int(document.get("support_count") or 0),
        "status": str(document.get("status", "")),
    }


def _optional_text(value: Any) -> str | None:
    """Return stripped optional text, using None for blank values."""

    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _merge_recent_profile_source_turn_ids(
    existing: Any,
    source_turn_id: Any,
) -> list[str]:
    """Merge recent profile source turn IDs while preserving insertion order."""

    merged: list[str] = []
    if isinstance(existing, list):
        for item in existing:
            value = str(item).strip()
            if value and value not in merged:
                merged.append(value)
    value = str(source_turn_id or "").strip()
    if value and value not in merged:
        merged.append(value)
    return merged[-20:]


def _recent_profile_status(support_count: int) -> str:
    """Return the current lifecycle status for a recent profile row."""

    return "stable" if support_count >= 2 else "candidate"


def _query_terms(query: str) -> list[str]:
    """Return deduplicated regex-safe keyword terms for compressed-memory search."""

    terms: list[str] = []
    for term in re.findall(r"[\w\u4e00-\u9fff]+", query.lower()):
        if len(term) < 2 and not ("\u4e00" <= term <= "\u9fff"):
            continue
        if term not in terms:
            terms.append(term)
    return terms[:12]


def _compressed_keyword_score(document: dict[str, Any], terms: list[str]) -> float:
    """Score term hits across compressed-memory searchable fields."""

    topic = str(document.get("topic", "")).lower()
    title = str(document.get("title", "")).lower()
    keywords = " ".join(str(keyword) for keyword in document.get("keywords", [])).lower()
    summary = str(document.get("summary", "")).lower()
    score = 0.0
    for term in terms:
        if term in topic:
            score += 4
        if term in title:
            score += 3
        if term in keywords:
            score += 2
        if term in summary:
            score += 1
    return score


def _json_safe_value(value: Any) -> Any:
    """Convert datetime values to ISO text while leaving scalar values intact."""

    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _namespace_prefix_regex(namespace_prefix: tuple[str, ...]) -> str:
    import re

    if not namespace_prefix:
        return "^"
    prefix = re.escape(_namespace_text(namespace_prefix))
    separator = re.escape("\x1f")
    return f"^{prefix}($|{separator})"


def _filter_query(filters: dict[str, Any]) -> dict[str, Any]:
    query: dict[str, Any] = {}
    for key, value in filters.items():
        query[f"value.{key}"] = value
    return query


def _matches_namespace_conditions(
    namespace: tuple[str, ...],
    conditions: tuple[MatchCondition, ...] | None,
) -> bool:
    if not conditions:
        return True
    return all(_matches_namespace_condition(namespace, condition) for condition in conditions)


def _matches_namespace_condition(namespace: tuple[str, ...], condition: MatchCondition) -> bool:
    path = tuple(condition.path)
    if condition.match_type == "prefix":
        return _matches_parts(namespace[: len(path)], path)
    if condition.match_type == "suffix":
        return _matches_parts(namespace[-len(path) :], path)
    return False


def _matches_parts(values: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    if len(values) != len(pattern):
        return False
    return all(
        expected == "*" or expected == actual
        for actual, expected in zip(values, pattern, strict=True)
    )


def _namespace_text(namespace: tuple[str, ...]) -> str:
    return "\x1f".join(namespace)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _object_id(document_id: str) -> Any:
    try:
        from bson import ObjectId
    except ImportError:
        return document_id
    try:
        return ObjectId(document_id)
    except Exception:  # noqa: BLE001
        return document_id
