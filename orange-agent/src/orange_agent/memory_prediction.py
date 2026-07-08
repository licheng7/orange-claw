"""LLM-generated predictions derived from compressed factual memories."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.long_term_memory import (
    RECENT_INTERESTS_KEY,
    USER_PREFERENCES_KEY,
    load_long_term_memory_documents,
)
from orange_agent.memory_compression import (
    _build_chat_model,
    _build_embeddings,
    _invoke_json,
    _new_milvus_int64_id,
)
from orange_agent.milvus_normalization import (
    _escape_filter_value,
    _normalize_search_results,
)
from orange_agent.prompts.memory import render_memory_prediction_prompt

logger = logging.getLogger("orange_agent")

PREDICTION_NOTICE = (
    "当前信息非事实内容，是基于某条事实的预测。请结合 source_fact_summary "
    "作为证据辅助判断，不要把 prediction 当成已确认事实。"
)


class MemoryPredictionWriter:
    """Generate and store cautious predictions after compressed fact vector writes."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        chat_model: Any | None = None,
        embeddings: Any | None = None,
        vector_store: Any | None = None,
        conflict_resolver: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Create a prediction writer with optional lazy model and vector dependencies."""

        self._config = config
        self._memory_store = memory_store
        self._chat_model = chat_model
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._conflict_resolver = conflict_resolver
        self._lazy_dependencies = lazy_dependencies

    async def generate_and_store(self, fact: dict[str, Any]) -> None:
        """Generate 0-N predictions for one fact and log failures without raising."""

        if (
            not self._config.memory.prediction.write_enabled
            or not self._config.milvus.enabled
            or self._memory_store is None
        ):
            return
        try:
            user_id = str(fact.get("user_id", "")).strip()
            session_id = str(fact.get("session_id", "")).strip()
            if not user_id or not session_id:
                return
            long_term = await load_long_term_memory_documents(
                config=self._config,
                memory_store=self._memory_store,
                user_id=user_id,
            )
            predictions = await asyncio.to_thread(
                _generate_predictions,
                self._get_chat_model(),
                fact,
                _prediction_context(long_term),
                self._config.memory.prediction.max_predictions_per_fact,
            )
            if not predictions:
                return
            prediction_items = [
                {
                    "id": _new_milvus_int64_id(),
                    "prediction": prediction["prediction"],
                    "rationale": prediction["rationale"],
                }
                for prediction in predictions
            ]
            resolver = self._get_conflict_resolver()
            if resolver is not None:
                try:
                    resolution = await resolver.resolve_prediction_conflicts(
                        fact,
                        prediction_items,
                    )
                    to_delete = [
                        decision.historical_id
                        for decision in resolution.decisions
                        if decision.should_delete
                    ]
                    if to_delete:
                        await resolver.delete_prediction_history(to_delete)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        (
                            "agent.memory.prediction.conflict_resolution_failed "
                            "user_id=%s session_id=%s document_id=%s"
                        ),
                        user_id,
                        session_id,
                        fact.get("document_id", ""),
                    )
            embeddings = self._get_embeddings()
            vector_store = self._get_vector_store()
            records = []
            generated_at = datetime.now(UTC).isoformat()
            for prediction in prediction_items:
                text = _prediction_vector_text(prediction, fact)
                vectors = await asyncio.to_thread(embeddings.embed_documents, [text])
                vector = vectors[0] if vectors else []
                if len(vector) != self._config.embedding.dimension:
                    raise ValueError(
                        "Embedding dimension mismatch: "
                        f"expected {self._config.embedding.dimension}, got {len(vector)}"
                    )
                records.append(
                    {
                        "id": prediction["id"],
                        "vector": vector,
                        "user_id": user_id,
                        "session_id": session_id,
                        "prediction": prediction["prediction"],
                        "rationale": prediction["rationale"],
                        "source_fact_vector_id": str(fact.get("vector_id", "")),
                        "source_fact_document_id": str(fact.get("document_id", "")),
                        "source_fact_summary": str(fact.get("summary", "")),
                        "source_fact_topic": str(fact.get("topic", "")),
                        "generated_at": generated_at,
                        "status": "active",
                    }
                )
            if records:
                await asyncio.to_thread(vector_store.insert_many, records)
                logger.info(
                    "agent.memory.prediction.stored user_id=%s session_id=%s document_id=%s "
                    "predictions=%s",
                    user_id,
                    session_id,
                    fact.get("document_id", ""),
                    len(records),
                )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.prediction.failed user_id=%s session_id=%s document_id=%s",
                fact.get("user_id", ""),
                fact.get("session_id", ""),
                fact.get("document_id", ""),
            )

    def _get_chat_model(self) -> Any:
        """Return the chat model used to generate predictions."""

        if self._chat_model is None and self._lazy_dependencies:
            self._chat_model = _build_chat_model(self._config)
        if self._chat_model is None:
            raise RuntimeError("Chat model is required for memory prediction.")
        return self._chat_model

    def _get_embeddings(self) -> Any:
        """Return embeddings used to vectorize prediction records."""

        if self._embeddings is None and self._lazy_dependencies:
            self._embeddings = _build_embeddings(self._config)
        if self._embeddings is None:
            raise RuntimeError("Embeddings are required for memory prediction.")
        return self._embeddings

    def _get_vector_store(self) -> MilvusMemoryPredictionStore:
        """Return the Milvus prediction store, creating it lazily if requested."""

        if self._vector_store is None and self._lazy_dependencies:
            self._vector_store = MilvusMemoryPredictionStore.from_config(
                self._config,
                dimension=self._config.embedding.dimension,
            )
        if self._vector_store is None:
            raise RuntimeError("Milvus vector store is required for memory prediction.")
        return self._vector_store

    def _get_conflict_resolver(self) -> Any | None:
        """Return the optional write-side conflict resolver for predictions."""

        if self._conflict_resolver is not None:
            return self._conflict_resolver
        if not self._lazy_dependencies:
            return None
        try:
            from orange_agent.memory_conflict_resolution import MemoryConflictResolver
        except ImportError:
            return None
        self._conflict_resolver = MemoryConflictResolver(
            config=self._config,
            memory_store=self._memory_store,
            lazy_dependencies=True,
        )
        return self._conflict_resolver


class MilvusMemoryPredictionStore:
    """Milvus client wrapper for fact-derived prediction vectors."""

    def __init__(
        self,
        client: Any,
        *,
        collection_name: str,
        dimension: int,
        metric_type: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        """Create a prediction vector wrapper and keep its Milvus timeout."""

        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension
        self._metric_type = metric_type
        self._timeout_seconds = timeout_seconds
        self._ensure_collection()

    @classmethod
    def from_config(cls, config: AgentConfig, *, dimension: int) -> MilvusMemoryPredictionStore:
        """Build a prediction vector store from agent configuration and timeout."""

        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError("pymilvus is required for memory prediction vectors.") from exc
        kwargs: dict[str, Any] = {
            "uri": config.milvus.uri,
            "db_name": config.milvus.database,
        }
        if config.milvus.token is not None:
            kwargs["token"] = config.milvus.token.get_secret_value()
        client = MilvusClient(**kwargs, timeout=config.milvus.timeout_seconds)
        return cls(
            client,
            collection_name=config.memory.prediction.collection,
            dimension=dimension,
            metric_type=config.milvus.metric_type,
            timeout_seconds=config.milvus.timeout_seconds,
        )

    def insert_many(self, records: list[dict[str, Any]]) -> None:
        """Insert prediction records into the configured collection with a timeout."""

        if records:
            normalized_records = [
                {**record, "status": str(record.get("status", "")).strip() or "active"}
                for record in records
            ]
            self._client.insert(
                collection_name=self._collection_name,
                data=normalized_records,
                timeout=self._timeout_seconds,
            )

    def delete_by_ids(self, ids: list[Any]) -> None:
        """Delete prediction vectors by primary key."""

        unique_ids = _normalize_delete_ids(ids)
        if not unique_ids:
            return
        self._client.delete(
            collection_name=self._collection_name,
            ids=unique_ids,
            timeout=self._timeout_seconds,
        )

    def delete_by_source_fact(self, document_ids: list[Any], vector_ids: list[Any]) -> None:
        """Delete predictions derived from one or more historical fact records."""

        unique_document_ids = _normalize_delete_ids(document_ids)
        unique_vector_ids = _normalize_delete_ids(vector_ids)
        clauses: list[str] = []
        if unique_document_ids:
            clauses.append(
                "source_fact_document_id in "
                f"{json.dumps(unique_document_ids, ensure_ascii=False)}"
            )
        if unique_vector_ids:
            clauses.append(
                "source_fact_vector_id in "
                f"{json.dumps(unique_vector_ids, ensure_ascii=False)}"
            )
        if not clauses:
            return
        filter_expr = " || ".join(f"({clause})" for clause in clauses)
        self._client.delete(
            collection_name=self._collection_name,
            filter=filter_expr,
            timeout=self._timeout_seconds,
        )

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Search prediction vectors for the current user and session only."""

        filter_expr = (
            f'user_id == "{_escape_filter_value(user_id)}" '
            f'&& session_id == "{_escape_filter_value(session_id)}"'
        )
        results = self._client.search(
            collection_name=self._collection_name,
            data=[vector],
            limit=top_k,
            filter=filter_expr,
            timeout=self._timeout_seconds,
            output_fields=[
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
            ],
        )
        return [
            _without_status(row)
            for row in _normalize_search_results(results)
            if _is_active_row(row)
        ]

    def list_recent(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
        scope: str,
    ) -> list[dict[str, Any]]:
        """List recent predictions for one user and session, optionally across sessions."""

        filter_expr = (
            f'user_id == "{_escape_filter_value(user_id)}" '
            f'&& session_id == "{_escape_filter_value(session_id)}"'
        )
        if scope == "all_sessions":
            filter_expr = f'user_id == "{_escape_filter_value(user_id)}"'
        rows = self._client.query(
            collection_name=self._collection_name,
            filter=filter_expr,
            output_fields=[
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
            ],
            limit=limit,
            timeout=self._timeout_seconds,
        )
        if not isinstance(rows, list):
            return []
        return [
            _without_status(row)
            for row in rows
            if isinstance(row, dict) and _is_active_row(row)
        ]

    def _ensure_collection(self) -> None:
        """Create the configured prediction collection when absent."""

        if hasattr(self._client, "has_collection") and self._client.has_collection(
            self._collection_name
        ):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            dimension=self._dimension,
            metric_type=self._metric_type,
        )


def _generate_predictions(
    chat_model: Any,
    fact: dict[str, Any],
    context: dict[str, Any],
    limit: int,
) -> list[dict[str, str]]:
    """Invoke the LLM and normalize bounded prediction objects, returning none on parse failure."""

    try:
        parsed = _invoke_json(chat_model, _prediction_prompt(fact, context, limit))
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "agent.memory.prediction.generate_failed predictions=0 error_type=%s error=%s",
            type(exc).__name__,
            str(exc),
        )
        return []
    raw_predictions = parsed.get("predictions")
    if not isinstance(raw_predictions, list):
        return []
    predictions: list[dict[str, str]] = []
    for item in raw_predictions:
        if not isinstance(item, dict):
            continue
        prediction = str(item.get("prediction", "")).strip()
        rationale = str(item.get("rationale", "")).strip()
        if not prediction or not rationale:
            continue
        predictions.append({"prediction": prediction, "rationale": rationale})
        if len(predictions) >= limit:
            break
    return predictions


def _prediction_context(long_term: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Extract the long-term sections useful for cautious prediction generation."""

    return {
        "user_preferences": long_term.get(USER_PREFERENCES_KEY, {}).get("entries", []),
        "recent_interests": long_term.get(RECENT_INTERESTS_KEY, {}).get("entries", []),
    }


def _prediction_prompt(fact: dict[str, Any], context: dict[str, Any], limit: int) -> str:
    """Return centralized cautious prediction prompt text for legacy callers."""

    return render_memory_prediction_prompt(fact=fact, context=context, limit=limit).text


def _normalize_delete_ids(ids: list[Any]) -> list[Any]:
    """Return non-empty unique primary keys while preserving their original type."""

    normalized: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for item in ids:
        if isinstance(item, str):
            value: Any = item.strip()
            if not value:
                continue
        elif item is None:
            continue
        else:
            value = item
        dedupe_key = (type(value).__name__, str(value))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        normalized.append(value)
    return normalized


def _prediction_vector_text(prediction: dict[str, str], fact: dict[str, Any]) -> str:
    """Render prediction fields into embedding text for semantic recall."""

    return "\n".join(
        [
            f"Prediction: {prediction['prediction']}",
            f"Rationale: {prediction['rationale']}",
            f"Source fact summary: {fact.get('summary', '')}",
        ]
    )


def _is_active_row(row: dict[str, Any]) -> bool:
    """Return whether a Milvus prediction row should remain visible."""

    status = str(row.get("status", "")).strip().lower()
    return status in {"", "active", "stored", "pending", "failed"}


def _without_status(row: dict[str, Any]) -> dict[str, Any]:
    """Strip internal lifecycle metadata from a returned prediction row."""

    return {key: value for key, value in row.items() if key != "status"}
