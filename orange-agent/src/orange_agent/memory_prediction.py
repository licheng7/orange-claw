"""LLM-generated predictions derived from compressed factual memories."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.experience_memory import _escape_filter_value, _normalize_search_results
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
        lazy_dependencies: bool = False,
    ) -> None:
        """Create a prediction writer with optional lazy model and vector dependencies."""

        self._config = config
        self._memory_store = memory_store
        self._chat_model = chat_model
        self._embeddings = embeddings
        self._vector_store = vector_store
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
            embeddings = self._get_embeddings()
            vector_store = self._get_vector_store()
            records = []
            generated_at = datetime.now(UTC).isoformat()
            for prediction in predictions:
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
                        "id": _new_milvus_int64_id(),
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


class MilvusMemoryPredictionStore:
    """Milvus client wrapper for fact-derived prediction vectors."""

    def __init__(
        self,
        client: Any,
        *,
        collection_name: str,
        dimension: int,
        metric_type: str,
    ) -> None:
        """Create a prediction vector wrapper and ensure its collection exists."""

        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension
        self._metric_type = metric_type
        self._ensure_collection()

    @classmethod
    def from_config(cls, config: AgentConfig, *, dimension: int) -> MilvusMemoryPredictionStore:
        """Build a prediction vector store from agent configuration."""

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
        client = MilvusClient(**kwargs)
        return cls(
            client,
            collection_name=config.memory.prediction.collection,
            dimension=dimension,
            metric_type=config.milvus.metric_type,
        )

    def insert_many(self, records: list[dict[str, Any]]) -> None:
        """Insert prediction records into the configured collection."""

        if records:
            self._client.insert(collection_name=self._collection_name, data=records)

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
            ],
        )
        return _normalize_search_results(results)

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
    """Build the strict JSON prompt for cautious fact-derived predictions."""

    payload = {
        "max_predictions": limit,
        "fact": {
            "document_id": fact.get("document_id", ""),
            "topic": fact.get("topic", ""),
            "title": fact.get("title", ""),
            "keywords": fact.get("keywords", []),
            "summary": fact.get("summary", ""),
            "session_id": fact.get("session_id", ""),
            "user_id": fact.get("user_id", ""),
        },
        "long_term_memory": context,
    }
    return (
        "Return strict JSON only. Generate 0 to "
        f"{limit} cautious predictions that may help future retrieval. 宁缺毋滥: return an "
        "empty predictions list unless a prediction is low-risk, reasonable, and directly "
        "supported by the provided factual memory plus user_preferences or recent_interests. "
        "Predictions are not facts; never phrase a prediction as confirmed truth, never invent "
        "private or sensitive attributes, and do not make medical, legal, financial, safety, "
        "or identity inferences. Each item must include prediction and rationale. Response "
        'shape: {"predictions":[{"prediction":"...","rationale":"..."}]}. Payload:\n'
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _prediction_vector_text(prediction: dict[str, str], fact: dict[str, Any]) -> str:
    """Render prediction fields into embedding text for semantic recall."""

    return "\n".join(
        [
            f"Prediction: {prediction['prediction']}",
            f"Rationale: {prediction['rationale']}",
            f"Source fact summary: {fact.get('summary', '')}",
        ]
    )
