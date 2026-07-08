"""Compress pending short-term memory turns into topical long-term memories."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from orange_common import get_background_task_manager
from pydantic import BaseModel

from orange_agent.config import AgentConfig
from orange_agent.llm_tasks.runner import (
    LlmTaskContext,
    LlmTaskInvocationError,
    LlmTaskOptions,
    LlmTaskRunner,
)
from orange_agent.milvus_normalization import (
    _escape_filter_value,
    _normalize_search_results,
)
from orange_agent.prompts.memory import (
    render_memory_compression_summary_prompt,
    render_memory_compression_summary_repair_prompt,
    render_memory_compression_topic_prompt,
)
from orange_agent.prompts.repair import render_json_repair_prompt
from orange_agent.pseudo_tool_text import strip_pseudo_tool_calls_from_text

logger = logging.getLogger("orange_agent")

_JSON_REPAIR_RESPONSE_LIMIT = 4000
_SUMMARY_REPAIR_RESPONSE_LIMIT = 4000
_FALLBACK_SUMMARY_MIN_CHARS = 2000
_MILVUS_INT64_MAX = (2**63) - 1
T = TypeVar("T")


@dataclass(frozen=True)
class TopicDraft:
    """LLM-produced topic grouping."""

    topic: str
    title: str
    keywords: list[str]
    turn_ids: list[str]


class CompressionSummaryOutput(BaseModel):
    """Structured model output for one compressed memory summary."""

    summary: str


class JSONInvocationError(ValueError):
    """Raised when a chat response cannot be converted into the expected JSON object."""

    def __init__(self, message: str, *, diagnostics: dict[str, Any]) -> None:
        self.base_message = message
        self.diagnostics = diagnostics
        rendered = json.dumps(diagnostics, sort_keys=True)
        super().__init__(f"{message} response_diagnostics={rendered}")


class StructuredOutputInvocationError(ValueError):
    """Raised when structured chat output cannot be parsed or validated."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: dict[str, Any],
        raw_content: str | None = None,
    ) -> None:
        self.base_message = message
        self.diagnostics = diagnostics
        self.raw_content = raw_content
        rendered = json.dumps(diagnostics, sort_keys=True)
        super().__init__(f"{message} response_diagnostics={rendered}")


def _new_milvus_int64_id() -> int:
    """Return a positive int64-compatible primary key for default Milvus collections."""

    return (uuid.uuid4().int % _MILVUS_INT64_MAX) + 1


def _is_active_row(row: dict[str, Any]) -> bool:
    """Return whether a Milvus fact row should remain visible."""

    status = str(row.get("status", "")).strip().lower()
    return status in {"", "active", "stored", "pending", "failed"}


def _without_status(row: dict[str, Any]) -> dict[str, Any]:
    """Strip internal lifecycle metadata from a returned fact row."""

    return {key: value for key, value in row.items() if key != "status"}


class MemoryCompressor:
    """Run topic extraction, optional compression, and Mongo/Milvus persistence."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        chat_model: Any | None = None,
        embeddings: Any | None = None,
        vector_store: Any | None = None,
        prediction_writer: Any | None = None,
        conflict_resolver: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        self._config = config
        self._memory_store = memory_store
        self._chat_model = chat_model
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._prediction_writer = prediction_writer
        self._conflict_resolver = conflict_resolver
        self._lazy_dependencies = lazy_dependencies

    @classmethod
    def from_agent(cls, agent: Any) -> MemoryCompressor:
        """Build a compressor from an AgentHandle."""

        return cls(
            config=agent.config,
            memory_store=agent.memory_store,
            conflict_resolver=getattr(agent, "memory_conflict_resolver", None),
            lazy_dependencies=True,
        )

    async def compress_and_store(self, turns: list[dict[str, Any]]) -> None:
        """Compress a pending snapshot and persist every produced topic."""

        if not turns:
            return
        if self._memory_store is None:
            raise RuntimeError("Mongo memory store is required for memory compression.")

        max_topics = max(
            1,
            math.floor(len(turns) * self._config.memory.short_term.topic_compression_rate),
        )
        topic_drafts = await self._topic_drafts(turns, max_topics)
        turn_by_id = {turn["turn_id"]: turn for turn in turns}
        for draft in topic_drafts:
            selected_turns = [
                turn_by_id[turn_id] for turn_id in draft.turn_ids if turn_id in turn_by_id
            ]
            if not selected_turns:
                continue
            source_text = _turns_text(selected_turns)
            token_estimate = estimate_tokens(source_text)
            summary = await self._summary_for_topic(
                draft,
                source_text,
                token_estimate,
                selected_turns,
            )
            document_id = str(uuid.uuid4())
            conflict_resolution = None
            try:
                conflict_resolution = await self._resolve_conflicts(
                    user_id=selected_turns[0]["user_id"],
                    session_id=selected_turns[0]["session_id"],
                    topic=draft.topic,
                    title=draft.title,
                    keywords=draft.keywords,
                    summary=summary,
                    document_id=document_id,
                )
            except Exception:  # noqa: BLE001
                logger.exception(
                    (
                        "agent.memory.conflict.fact_resolution_failed "
                        "user_id=%s session_id=%s document_id=%s"
                    ),
                    selected_turns[0]["user_id"],
                    selected_turns[0]["session_id"],
                    document_id,
                )
            document_id = self._memory_store.insert_compressed_memory(
                user_id=selected_turns[0]["user_id"],
                session_id=selected_turns[0]["session_id"],
                topic=draft.topic,
                title=draft.title,
                keywords=draft.keywords,
                summary=summary,
                raw_turn_ids=[turn["turn_id"] for turn in selected_turns],
                token_estimate=estimate_tokens(summary),
                vector_status="pending",
                status="active",
                document_id=document_id,
            )
            if conflict_resolution is not None and conflict_resolution.decisions:
                resolver = self._get_conflict_resolver()
                if resolver is not None:
                    try:
                        await resolver.delete_fact_history(
                            conflict_resolution.decisions,
                            replaced_by_document_id=document_id,
                        )
                    except Exception:  # noqa: BLE001
                        logger.exception(
                            (
                                "agent.memory.conflict.fact_delete_failed "
                                "user_id=%s session_id=%s document_id=%s"
                            ),
                            selected_turns[0]["user_id"],
                            selected_turns[0]["session_id"],
                            document_id,
                        )
            vector_status, vector_id = await self._store_vector(
                document_id,
                draft,
                selected_turns,
                summary,
            )
            self._memory_store.update_compressed_memory_vector_status(
                document_id,
                vector_status,
                vector_id=vector_id,
            )
            self._schedule_prediction(
                document_id=document_id,
                vector_id=vector_id,
                draft=draft,
                turns=selected_turns,
                summary=summary,
                vector_status=vector_status,
            )

    async def _topic_drafts(self, turns: list[dict[str, Any]], max_topics: int) -> list[TopicDraft]:
        """Ask for topic groupings, falling back to one conversation topic on JSON failure."""

        short_term_config = self._config.memory.short_term
        chat_model = self._chat_model
        if chat_model is None and self._lazy_dependencies:
            chat_model = _build_chat_model(self._config)
            self._chat_model = chat_model
        payload = {
            "max_topics": max_topics,
            "turns": [_topic_turn_payload(turn) for turn in turns],
        }
        result = await LlmTaskRunner(chat_model).ainvoke_json(
            prompt=_topic_prompt(max_topics, payload),
            options=LlmTaskOptions(
                name="memory_compression_topics",
                timeout_seconds=short_term_config.llm_timeout_seconds,
                retry_attempts=1,
                repair_json=True,
            ),
            context=LlmTaskContext(
                user_id=turns[0]["user_id"] if turns else "",
                session_id=turns[0]["session_id"] if turns else "",
            ),
            validator=_validate_topic_response,
            fallback=lambda exc: {"topics": []},
        )
        raw_topics = result.value.get("topics")
        if result.used_fallback or not isinstance(raw_topics, list):
            logger.warning(
                "agent.memory.compression.topic_fallback user_id=%s session_id=%s "
                "turn_count=%s error_type=%s",
                turns[0]["user_id"] if turns else "",
                turns[0]["session_id"] if turns else "",
                len(turns),
                result.error_type or "",
            )
            return _fallback_topic_drafts(turns)

        valid_turn_ids = {turn["turn_id"] for turn in turns}
        drafts: list[TopicDraft] = []
        for index, raw_topic in enumerate(raw_topics[:max_topics]):
            if not isinstance(raw_topic, dict):
                continue
            turn_ids = [
                str(turn_id)
                for turn_id in raw_topic.get("turn_ids", [])
                if str(turn_id) in valid_turn_ids
            ]
            if not turn_ids:
                continue
            topic = _non_empty_text(raw_topic.get("topic"), f"topic-{index + 1}")
            title = _non_empty_text(raw_topic.get("title"), topic)
            keywords = [
                str(keyword).strip()
                for keyword in raw_topic.get("keywords", [])
                if str(keyword).strip()
            ][:12]
            drafts.append(
                TopicDraft(topic=topic, title=title, keywords=keywords, turn_ids=turn_ids)
            )
        if drafts:
            return drafts
        return _fallback_topic_drafts(turns)

    async def _summary_for_topic(
        self,
        draft: TopicDraft,
        source_text: str,
        token_estimate: int,
        turns: list[dict[str, Any]],
    ) -> str:
        """Return a bounded LLM topic summary, falling back to readable turn text."""

        short_term_config = self._config.memory.short_term
        if token_estimate < short_term_config.min_compression_tokens:
            return source_text
        chat_model = self._chat_model
        target_tokens = min(
            math.floor(token_estimate * short_term_config.content_compression_rate),
            short_term_config.max_compressed_tokens,
        )
        if chat_model is None and self._lazy_dependencies:
            chat_model = _build_chat_model(self._config)
            self._chat_model = chat_model
        error: Exception | None = None
        raw_content: str | None = None
        try:
            summary = await _ainvoke_compression_summary(
                chat_model,
                _compression_prompt(draft, target_tokens, source_text),
                timeout_seconds=short_term_config.llm_timeout_seconds,
            )
            if summary.strip():
                return summary.strip()
            raise ValueError("Compression response must contain a non-empty summary.")
        except Exception as exc:  # noqa: BLE001
            error = exc
            raw_content = _structured_error_raw_content(exc)

        repaired = await self._repair_summary(
            chat_model=chat_model,
            draft=draft,
            turns=turns,
            raw_content=raw_content,
            error=error,
        )
        if repaired:
            return repaired

        self._log_summary_fallback(draft, turns, error)
        max_chars = max(
            _FALLBACK_SUMMARY_MIN_CHARS,
            short_term_config.max_compressed_tokens * 4,
        )
        return _fallback_summary(draft, source_text, turns, max_chars=max_chars)

    async def _repair_summary(
        self,
        *,
        chat_model: Any,
        draft: TopicDraft,
        turns: list[dict[str, Any]],
        raw_content: str | None,
        error: Exception | None,
    ) -> str:
        """Repair invalid structured summary output without blocking the event loop."""

        if not raw_content or not raw_content.strip():
            return ""
        short_term_config = self._config.memory.short_term
        try:
            response = await _ainvoke_plain(
                chat_model,
                _summary_repair_prompt(draft, raw_content),
                timeout_seconds=short_term_config.llm_timeout_seconds,
            )
            content = _response_content(response).strip()
            if content:
                logger.warning(
                    "agent.memory.compression.summary_repair "
                    "user_id=%s session_id=%s topic=%s turn_count=%s error_type=%s",
                    turns[0]["user_id"] if turns else "",
                    turns[0]["session_id"] if turns else "",
                    draft.topic,
                    len(turns),
                    type(error).__name__ if error is not None else "",
                )
                return content
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.memory.compression.summary_repair "
                "user_id=%s session_id=%s topic=%s turn_count=%s error_type=%s",
                turns[0]["user_id"] if turns else "",
                turns[0]["session_id"] if turns else "",
                draft.topic,
                len(turns),
                type(error).__name__ if error is not None else "",
                exc_info=True,
            )
        return ""

    def _log_summary_fallback(
        self,
        draft: TopicDraft,
        turns: list[dict[str, Any]],
        error: Exception | None,
    ) -> None:
        """Log safe diagnostics before using deterministic summary fallback."""

        logger.warning(
            "agent.memory.compression.summary_fallback "
            "user_id=%s session_id=%s topic=%s turn_count=%s error_type=%s",
            turns[0]["user_id"] if turns else "",
            turns[0]["session_id"] if turns else "",
            draft.topic,
            len(turns),
            type(error).__name__ if error is not None else "",
        )

    async def _store_vector(
        self,
        document_id: str,
        draft: TopicDraft,
        turns: list[dict[str, Any]],
        summary: str,
    ) -> tuple[str, str]:
        """Store the memory vector and return status plus stringified row id when available."""

        if not self._config.milvus.enabled:
            return "disabled", ""
        try:
            embeddings = self._embeddings
            if embeddings is None and self._lazy_dependencies:
                embeddings = _build_embeddings(self._config)
                self._embeddings = embeddings
            vector_store = self._vector_store
            if vector_store is None and self._lazy_dependencies:
                vector_store = MilvusMemoryVectorStore.from_config(
                    self._config.milvus,
                    dimension=self._config.embedding.dimension,
                )
                self._vector_store = vector_store
            if embeddings is None or vector_store is None:
                return "failed", ""
            vectors = embeddings.embed_documents([summary])
            vector = vectors[0] if vectors else []
            if len(vector) != self._config.embedding.dimension:
                raise ValueError(
                    "Embedding dimension mismatch: "
                    f"expected {self._config.embedding.dimension}, got {len(vector)}"
                )
            vector_id = _new_milvus_int64_id()
            vector_store.insert(
                {
                    "id": vector_id,
                    "vector": vector,
                    "document_id": document_id,
                    "user_id": turns[0]["user_id"],
                    "session_id": turns[0]["session_id"],
                    "topic": draft.topic,
                    "title": draft.title,
                    "keywords": draft.keywords,
                    "summary": summary,
                    "compressed_at": datetime.now(UTC).isoformat(),
                    "status": "active",
                }
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.vector.failed user_id=%s session_id=%s document_id=%s",
                turns[0]["user_id"],
                turns[0]["session_id"],
                document_id,
            )
            return "failed", ""
        return "stored", str(vector_id)

    def _schedule_prediction(
        self,
        *,
        document_id: str,
        vector_id: str,
        draft: TopicDraft,
        turns: list[dict[str, Any]],
        summary: str,
        vector_status: str,
    ) -> None:
        """Schedule best-effort prediction generation after fact vector persistence."""

        if (
            vector_status != "stored"
            or not self._config.memory.prediction.write_enabled
            or not self._config.milvus.enabled
        ):
            return
        prediction_writer = self._prediction_writer
        if prediction_writer is None:
            from orange_agent.memory_prediction import MemoryPredictionWriter

            prediction_writer = MemoryPredictionWriter(
                config=self._config,
                memory_store=self._memory_store,
                chat_model=self._chat_model,
                embeddings=self._embeddings,
                conflict_resolver=self._get_conflict_resolver(),
                lazy_dependencies=self._lazy_dependencies,
            )
            self._prediction_writer = prediction_writer
        fact = {
            "document_id": document_id,
            "vector_id": vector_id,
            "user_id": turns[0]["user_id"],
            "session_id": turns[0]["session_id"],
            "topic": draft.topic,
            "title": draft.title,
            "keywords": draft.keywords,
            "summary": summary,
        }
        get_background_task_manager(
            "orange-agent.successful-turn-background",
            max_concurrency=2,
            logger_name="orange_agent",
        ).spawn(
            lambda: prediction_writer.generate_and_store(fact),
            name="memory-prediction-write",
        )

    async def _resolve_conflicts(
        self,
        *,
        user_id: str,
        session_id: str,
        topic: str,
        title: str,
        keywords: list[str],
        summary: str,
        document_id: str,
    ) -> Any | None:
        """Run write-side fact conflict resolution best effort before vector storage."""

        resolver = self._conflict_resolver
        if resolver is None:
            resolver = self._get_conflict_resolver()
        if resolver is None:
            return None
        fact = {
            "document_id": document_id,
            "user_id": user_id,
            "session_id": session_id,
            "topic": topic,
            "title": title,
            "keywords": keywords,
            "summary": summary,
        }
        return await resolver.resolve_fact_conflicts(fact)

    def _get_conflict_resolver(self) -> Any | None:
        """Return the optional memory conflict resolver, creating it lazily when needed."""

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


class MilvusMemoryVectorStore:
    """Milvus client wrapper for compressed memory vectors."""

    def __init__(
        self,
        client: Any,
        *,
        collection_name: str,
        dimension: int,
        metric_type: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension
        self._metric_type = metric_type
        self._timeout_seconds = timeout_seconds
        self._ensure_collection()

    @classmethod
    def from_config(cls, config: Any, *, dimension: int) -> MilvusMemoryVectorStore | None:
        if not config.enabled:
            return None
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError("pymilvus is required for Milvus memory vectors.") from exc
        kwargs: dict[str, Any] = {"uri": config.uri, "db_name": config.database}
        if config.token is not None:
            kwargs["token"] = config.token.get_secret_value()
        client = MilvusClient(**kwargs, timeout=config.timeout_seconds)
        return cls(
            client,
            collection_name=config.collection,
            dimension=dimension,
            metric_type=config.metric_type,
            timeout_seconds=config.timeout_seconds,
        )

    def insert(self, data: dict[str, Any]) -> None:
        """Insert one compressed-memory vector with the configured timeout."""

        data = {**data, "status": str(data.get("status", "")).strip() or "active"}
        self._client.insert(
            collection_name=self._collection_name,
            data=[data],
            timeout=self._timeout_seconds,
        )

    def delete_by_document_ids(self, document_ids: list[str]) -> None:
        """Delete compressed fact vectors by source document ID."""

        unique_ids = [
            str(document_id).strip()
            for document_id in document_ids
            if str(document_id).strip()
        ]
        if not unique_ids:
            return
        self._client.delete(
            collection_name=self._collection_name,
            filter=f'document_id in {json.dumps(unique_ids, ensure_ascii=False)}',
            timeout=self._timeout_seconds,
        )

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        top_k: int,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search compressed memory vectors for one user, optionally scoped to a session."""

        filter_expr = f'user_id == "{_escape_filter_value(user_id)}"'
        if session_id is not None:
            filter_expr = (
                f'{filter_expr} && session_id == "{_escape_filter_value(session_id)}"'
            )
        kwargs = {
            "collection_name": self._collection_name,
            "data": [vector],
            "limit": top_k,
            "filter": filter_expr,
            "timeout": self._timeout_seconds,
            "output_fields": [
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
            ],
        }
        results = self._client.search(**kwargs)
        return [
            _without_status(row)
            for row in _normalize_search_results(results)
            if _is_active_row(row)
        ]

    def _ensure_collection(self) -> None:
        if hasattr(self._client, "has_collection") and self._client.has_collection(
            self._collection_name
        ):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            dimension=self._dimension,
            metric_type=self._metric_type,
        )


class DashScopeEmbeddings:
    """Adapter exposing DashScope native embeddings through LangChain-like methods."""

    def __init__(
        self,
        *,
        model: str,
        dimension: int,
        api_key: Any,
        timeout_seconds: float,
    ) -> None:
        """Store DashScope embedding settings and unwrap pydantic secret values."""

        self._model = model
        self._dimension = dimension
        self._api_key = _secret_value(api_key)
        self._timeout_seconds = timeout_seconds

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with DashScope and validate response count and dimensions."""

        if not texts:
            return []
        try:
            import dashscope
        except ImportError as exc:
            raise RuntimeError("dashscope is required for DashScope memory embeddings.") from exc

        response = dashscope.TextEmbedding.call(
            model=self._model,
            input=texts,
            dimension=self._dimension,
            api_key=self._api_key,
            timeout=self._timeout_seconds,
        )
        status_code = getattr(response, "status_code", None)
        if status_code != 200:
            code = getattr(response, "code", "")
            message = getattr(response, "message", "")
            raise RuntimeError(f"DashScope embedding failed: code={code} message={message}")

        output = getattr(response, "output", None)
        if not isinstance(output, dict):
            raise RuntimeError("DashScope embedding response must contain an output object.")
        embeddings = output.get("embeddings")
        if not isinstance(embeddings, list):
            raise RuntimeError("DashScope embedding response must contain an embeddings list.")
        if len(embeddings) != len(texts):
            raise RuntimeError(
                "DashScope embedding count mismatch: "
                f"expected {len(texts)}, got {len(embeddings)}"
            )

        vectors: list[list[float]] = []
        for index, item in enumerate(_order_dashscope_embeddings(embeddings)):
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise RuntimeError(f"DashScope embedding {index} must contain an embedding list.")
            vector = item["embedding"]
            if len(vector) != self._dimension:
                raise RuntimeError(
                    "DashScope embedding dimension mismatch: "
                    f"expected {self._dimension}, got {len(vector)}"
                )
            vectors.append(vector)
        return vectors


class OpenAICompatibleJSONChatModel:
    """Minimal OpenAI-compatible chat adapter for memory JSON prompts."""

    def __init__(
        self,
        *,
        model: str,
        api_key: Any,
        base_url: str,
        reasoning_effort: str | None,
        timeout_seconds: float | None = None,
    ) -> None:
        """Create an OpenAI SDK client with optional request timeout settings."""

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai is required for memory JSON chat calls.") from exc
        client_kwargs: dict[str, Any] = {
            "api_key": _secret_value(api_key),
            "base_url": base_url,
        }
        if timeout_seconds is not None:
            client_kwargs["timeout"] = timeout_seconds
        self._client = OpenAI(**client_kwargs)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._json_mode_supported = True

    def invoke(self, prompt: str) -> Any:
        """Call chat completions once, requesting JSON mode when the provider supports it."""

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        if self._json_mode_supported:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            return self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            if not self._json_mode_supported or not _is_unsupported_response_format_error(exc):
                raise
            self._json_mode_supported = False
            kwargs.pop("response_format", None)
            return self._client.chat.completions.create(**kwargs)

    def invoke_plain(self, prompt: str) -> Any:
        """Call chat completions without JSON mode for plain text repair prompts."""

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        return self._client.chat.completions.create(**kwargs)

    def with_structured_output(self, schema: Any) -> OpenAICompatibleStructuredChatModel:
        """Return an adapter that requests OpenAI-compatible JSON schema output."""

        return OpenAICompatibleStructuredChatModel(
            client=self._client,
            model=self._model,
            reasoning_effort=self._reasoning_effort,
            schema=schema,
        )


class OpenAICompatibleStructuredChatModel:
    """Structured-output adapter for OpenAI-compatible chat completions."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        reasoning_effort: str | None,
        schema: Any,
    ) -> None:
        """Store request settings and the Pydantic schema used for validation."""

        self._client = client
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._schema = schema
        self._response_format = _structured_response_format(schema)

    def invoke(self, prompt: str) -> Any:
        """Call chat completions with JSON schema mode and validate the parsed object."""

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": self._response_format,
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort

        response = self._client.chat.completions.create(**kwargs)
        diagnostics = _response_diagnostics(response)
        try:
            content = _response_content(response)
        except ValueError as exc:
            raise StructuredOutputInvocationError(
                str(exc),
                diagnostics={**diagnostics, "schema": _schema_name(self._schema)},
            ) from exc
        diagnostics["content_chars"] = len(content) if isinstance(content, str) else None
        if not isinstance(content, str) or not content.strip():
            raise StructuredOutputInvocationError(
                "Structured output response content must be non-empty text.",
                diagnostics={**diagnostics, "schema": _schema_name(self._schema)},
                raw_content=content if isinstance(content, str) else None,
            )
        try:
            parsed = _parse_json_object(content)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise StructuredOutputInvocationError(
                str(exc),
                diagnostics={**diagnostics, "schema": _schema_name(self._schema)},
                raw_content=content,
            ) from exc
        return _validate_structured_output(self._schema, parsed, diagnostics)


def _structured_response_format(schema: Any) -> dict[str, Any]:
    """Build an OpenAI-compatible JSON schema response_format payload."""

    model_json_schema = getattr(schema, "model_json_schema", None)
    if not callable(model_json_schema):
        raise TypeError("Structured output schema must provide model_json_schema().")
    raw_schema = model_json_schema()
    if not isinstance(raw_schema, dict):
        raise TypeError("Structured output schema must produce a JSON schema object.")
    strict_schema = _make_strict_json_schema(raw_schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": _schema_name(schema),
            "strict": True,
            "schema": strict_schema,
        },
    }


def _make_strict_json_schema(value: Any) -> Any:
    """Return a copy of a JSON schema with object fields required and closed."""

    if isinstance(value, list):
        return [_make_strict_json_schema(item) for item in value]
    if not isinstance(value, dict):
        return value

    schema = {key: _make_strict_json_schema(item) for key, item in value.items()}
    schema.pop("default", None)
    properties = schema.get("properties")
    schema_type = schema.get("type")
    is_object_schema = schema_type == "object" or isinstance(properties, dict)
    if is_object_schema:
        schema["additionalProperties"] = False
        if isinstance(properties, dict):
            schema["required"] = list(properties.keys())
    return schema


def _schema_name(schema: Any) -> str:
    """Return a stable OpenAI JSON schema name for a Pydantic model class."""

    return str(getattr(schema, "__name__", "structured_output"))


def _validate_structured_output(
    schema: Any,
    parsed: dict[str, Any],
    diagnostics: dict[str, Any],
) -> Any:
    """Validate a parsed structured-output object with the supplied Pydantic model."""

    model_validate = getattr(schema, "model_validate", None)
    if callable(model_validate):
        try:
            return model_validate(parsed)
        except Exception as exc:
            raise StructuredOutputInvocationError(
                f"Structured output failed schema validation: {exc}",
                diagnostics={**diagnostics, "schema": _schema_name(schema)},
                raw_content=json.dumps(parsed, ensure_ascii=False),
            ) from exc

    parse_obj = getattr(schema, "parse_obj", None)
    if callable(parse_obj):
        try:
            return parse_obj(parsed)
        except Exception as exc:
            raise StructuredOutputInvocationError(
                f"Structured output failed schema validation: {exc}",
                diagnostics={**diagnostics, "schema": _schema_name(schema)},
                raw_content=json.dumps(parsed, ensure_ascii=False),
            ) from exc

    raise TypeError("Structured output schema must provide model_validate() or parse_obj().")


def _order_dashscope_embeddings(embeddings: list[Any]) -> list[Any]:
    """Return DashScope embeddings in input order when text indexes are present."""

    has_text_indexes = all(
        isinstance(item, dict) and isinstance(item.get("text_index"), int) for item in embeddings
    )
    if not has_text_indexes:
        return embeddings
    return sorted(embeddings, key=lambda item: item["text_index"])


def _build_chat_model(config: AgentConfig, *, timeout_seconds: float | None = None) -> Any:
    """Build the memory chat adapter with an optional caller-specific timeout."""

    effective_timeout = (
        config.memory.short_term.llm_timeout_seconds
        if timeout_seconds is None
        else timeout_seconds
    )

    return OpenAICompatibleJSONChatModel(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        reasoning_effort=config.reasoning_effort,
        timeout_seconds=effective_timeout,
    )


def _build_embeddings(config: AgentConfig) -> Any:
    """Build the configured embedding client for compressed memory vectors."""

    api_key = config.embedding.api_key or config.api_key
    base_url = config.embedding.base_url or config.base_url
    if "dashscope.aliyuncs.com" in base_url:
        return DashScopeEmbeddings(
            model=config.embedding.model,
            dimension=config.embedding.dimension,
            api_key=api_key,
            timeout_seconds=config.embedding.timeout_seconds,
        )

    try:
        from langchain_openai import OpenAIEmbeddings
    except ImportError as exc:
        raise RuntimeError("langchain-openai is required for memory embeddings.") from exc
    kwargs: dict[str, Any] = {
        "model": config.embedding.model,
        "dimensions": config.embedding.dimension,
        "request_timeout": config.embedding.timeout_seconds,
    }
    kwargs["api_key"] = api_key
    kwargs["base_url"] = base_url
    return OpenAIEmbeddings(**kwargs)


def _secret_value(value: Any) -> Any:
    """Return raw secret text for pydantic SecretStr-like values."""

    if hasattr(value, "get_secret_value"):
        return value.get_secret_value()
    return value


def _invoke_json(chat_model: Any, prompt: str) -> dict[str, Any]:
    """Invoke a chat model through the shared runner and return a parsed JSON object."""

    if chat_model is None:
        raise RuntimeError("Chat model is required for memory compression.")
    try:
        return LlmTaskRunner(chat_model).invoke_json(
            prompt=prompt,
            options=LlmTaskOptions(name="memory_json", repair_json=True),
            context=LlmTaskContext(),
            validator=lambda parsed: parsed,
        ).value
    except LlmTaskInvocationError as exc:
        raise JSONInvocationError(
            exc.base_message,
            diagnostics=exc.diagnostics,
        ) from exc


def _invoke_compression_summary(chat_model: Any, prompt: str) -> str:
    """Invoke structured summary compression and return its non-empty summary text."""

    if chat_model is None:
        raise RuntimeError("Chat model is required for memory compression.")
    with_structured_output = getattr(chat_model, "with_structured_output", None)
    if not callable(with_structured_output):
        raise RuntimeError("Chat model does not support structured output.")
    structured_model = with_structured_output(CompressionSummaryOutput)
    response = structured_model.invoke(prompt)
    if isinstance(response, dict):
        summary = response.get("summary")
    else:
        summary = getattr(response, "summary", None)
        if summary is None and hasattr(response, "model_dump") and callable(response.model_dump):
            dumped = response.model_dump()
            summary = dumped.get("summary") if isinstance(dumped, dict) else None
        if summary is None and hasattr(response, "dict") and callable(response.dict):
            dumped = response.dict()
            summary = dumped.get("summary") if isinstance(dumped, dict) else None
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Compression response must contain a non-empty summary.")
    return summary.strip()


async def _ainvoke_compression_summary(
    chat_model: Any,
    prompt: str,
    *,
    timeout_seconds: float,
) -> str:
    """Run blocking structured summary compression in a bounded worker thread."""

    return await _run_blocking_with_timeout(
        lambda: _invoke_compression_summary(chat_model, prompt),
        timeout_seconds=timeout_seconds,
    )


def _invoke_plain(chat_model: Any, prompt: str) -> Any:
    """Invoke a chat model without structured or JSON-mode requirements."""

    invoke_plain = getattr(chat_model, "invoke_plain", None)
    if callable(invoke_plain):
        return invoke_plain(prompt)
    return chat_model.invoke(prompt)


async def _ainvoke_plain(chat_model: Any, prompt: str, *, timeout_seconds: float) -> Any:
    """Run a blocking plain chat call in a bounded worker thread."""

    return await _run_blocking_with_timeout(
        lambda: _invoke_plain(chat_model, prompt),
        timeout_seconds=timeout_seconds,
    )


async def _run_blocking_with_timeout(
    operation: Callable[[], T],
    *,
    timeout_seconds: float,
) -> T:
    """Await a blocking operation from a worker thread with a coroutine timeout."""

    return await asyncio.wait_for(asyncio.to_thread(operation), timeout=timeout_seconds)


def _is_unsupported_response_format_error(error: Exception) -> bool:
    """Return whether an API error indicates JSON response_format is unsupported."""

    text_parts = [str(error).lower()]
    for attribute in ("message", "body", "response"):
        value = getattr(error, attribute, None)
        if value is not None:
            text_parts.append(str(value).lower())
    text = " ".join(text_parts)
    if "response_format" not in text:
        return False
    unsupported_markers = (
        "unsupported",
        "does not support",
        "not support",
        "not supported",
        "unrecognized",
        "unknown parameter",
        "invalid parameter",
        "extra inputs are not permitted",
    )
    return any(marker in text for marker in unsupported_markers)


def _json_repair_prompt(original_prompt: str, invalid_response: str) -> str:
    """Return centralized JSON repair prompt text for legacy callers."""

    return render_json_repair_prompt(
        original_prompt=original_prompt,
        messages=None,
        invalid_response=invalid_response,
        response_limit=_JSON_REPAIR_RESPONSE_LIMIT,
    ).text


def _summary_repair_prompt(draft: TopicDraft, previous_output: str) -> str:
    """Return centralized summary repair prompt text for legacy callers."""

    return render_memory_compression_summary_repair_prompt(
        topic=draft.topic,
        title=draft.title,
        previous_output=previous_output,
        response_limit=_SUMMARY_REPAIR_RESPONSE_LIMIT,
    ).text


def _structured_error_raw_content(error: Exception) -> str | None:
    """Return raw structured output captured on an invocation error, when available."""

    raw_content = getattr(error, "raw_content", None)
    if isinstance(raw_content, str) and raw_content.strip():
        return raw_content
    return None


def _response_diagnostics(response: Any) -> dict[str, Any]:
    """Return safe response-shape diagnostics without logging full model payloads."""

    diagnostics: dict[str, Any] = {
        "response_type": type(response).__name__,
        "has_model_dump": False,
        "top_level_keys": [],
        "choices_count": None,
        "finish_reason": None,
        "message_keys": [],
        "content_chars": None,
    }

    dumped: dict[str, Any] | None = None
    raw_response = response
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        diagnostics["has_model_dump"] = True
        maybe_dumped = model_dump()
        if isinstance(maybe_dumped, dict):
            dumped = maybe_dumped
            raw_response = maybe_dumped

    if isinstance(raw_response, str):
        diagnostics["content_chars"] = len(_response_content(raw_response))
        return diagnostics

    if isinstance(raw_response, dict):
        diagnostics["top_level_keys"] = list(raw_response.keys())
        _populate_choice_diagnostics(diagnostics, raw_response.get("choices"))
        return diagnostics

    choices = getattr(raw_response, "choices", None)
    if choices is not None:
        if dumped is not None:
            diagnostics["top_level_keys"] = list(dumped.keys())
        _populate_choice_diagnostics(diagnostics, choices)
        return diagnostics

    content = getattr(raw_response, "content", None)
    if content is not None:
        diagnostics["content_chars"] = len(_content_to_text(content))
    return diagnostics


def _populate_choice_diagnostics(diagnostics: dict[str, Any], choices: Any) -> None:
    """Record first-choice summary fields from an OpenAI-compatible response shape."""

    if not isinstance(choices, list):
        return
    diagnostics["choices_count"] = len(choices)
    if not choices:
        return
    first_choice = choices[0]
    if isinstance(first_choice, dict):
        diagnostics["finish_reason"] = first_choice.get("finish_reason")
        message = first_choice.get("message")
    else:
        diagnostics["finish_reason"] = getattr(first_choice, "finish_reason", None)
        message = getattr(first_choice, "message", None)
    if isinstance(message, dict):
        diagnostics["message_keys"] = list(message.keys())
    elif message is not None:
        diagnostics["message_keys"] = []
    else:
        diagnostics["message_keys"] = []
    content = _content_from_choice(first_choice)
    if content is not None:
        diagnostics["content_chars"] = len(_content_to_text(content))


def _response_content(response: Any) -> str:
    """Extract assistant text from LangChain, OpenAI SDK, dict, or raw string responses."""

    if isinstance(response, str):
        return _content_from_sse_text(response)
    if isinstance(response, dict):
        return _content_from_openai_dict(response)

    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return _content_from_openai_dict(dumped)

    choices = getattr(response, "choices", None)
    if choices is not None:
        return _content_from_choices(choices)

    content = getattr(response, "content", response)
    return _content_to_text(content)


def _content_from_openai_dict(response: dict[str, Any]) -> str:
    """Extract message content from an OpenAI-compatible response dictionary."""

    choices = response.get("choices")
    if choices is None:
        raise ValueError("LLM response dictionary must contain choices.")
    return _content_from_choices(choices)


def _content_from_choices(choices: Any) -> str:
    """Extract first-choice message content from OpenAI-compatible choices."""

    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM response choices must be a non-empty list.")
    first_choice = choices[0]
    content = _content_from_choice(first_choice)
    if content is None:
        raise ValueError("LLM response first choice must contain a message.")
    return _content_to_text(content)


def _content_from_choice(choice: Any) -> Any:
    """Return content-like text from a chat completion choice or stream chunk."""

    if isinstance(choice, dict):
        message = choice.get("message")
        delta = choice.get("delta")
        text = choice.get("text")
    else:
        message = getattr(choice, "message", None)
        delta = getattr(choice, "delta", None)
        text = getattr(choice, "text", None)
    for container in (message, delta):
        if isinstance(container, dict) and "content" in container:
            return container["content"]
        if container is not None and hasattr(container, "content"):
            return container.content
    if text is not None:
        return text
    return None


def _content_from_sse_text(text: str) -> str:
    """Collapse OpenAI-compatible SSE data chunks into assistant text when present."""

    payloads = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload = stripped[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        payloads.append(payload)
    if not payloads:
        return text

    parts: list[str] = []
    for payload in payloads:
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        for choice in choices:
            content = _content_from_choice(choice)
            if content is not None:
                parts.append(_content_to_text(content))
    return "".join(parts)


def _content_to_text(content: Any) -> str:
    """Normalize string or multimodal content parts into plain text."""

    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return str(content)


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object.")
    return parsed


def _topic_prompt(max_topics: int, payload: dict[str, Any]) -> str:
    """Return centralized memory topic grouping prompt text for legacy callers."""

    return render_memory_compression_topic_prompt(max_topics, payload).text


def _fallback_topic_drafts(turns: list[dict[str, Any]]) -> list[TopicDraft]:
    """Return one generic topic that preserves all pending turns after topic failure."""

    return [
        TopicDraft(
            topic="conversation",
            title="Conversation",
            keywords=[],
            turn_ids=[turn["turn_id"] for turn in turns],
        )
    ]


def _validate_topic_response(parsed: dict[str, Any]) -> dict[str, Any]:
    """Validate topic extraction JSON before normalizing individual topic drafts."""

    if not isinstance(parsed.get("topics"), list):
        raise ValueError("Topic extraction response must contain a topics list.")
    return parsed


def _compression_prompt(draft: TopicDraft, target_tokens: int, source_text: str) -> str:
    """Return centralized topic summary compression prompt text for legacy callers."""

    return render_memory_compression_summary_prompt(
        topic=draft.topic,
        title=draft.title,
        target_tokens=target_tokens,
        source_text=source_text,
    ).text


def _fallback_summary(
    draft: TopicDraft,
    source_text: str,
    turns: list[dict[str, Any]],
    *,
    max_chars: int,
) -> str:
    """Build deterministic readable memory text when model compression is unusable."""

    keywords = ", ".join(draft.keywords) if draft.keywords else "(none)"
    raw_turn_ids = ", ".join(str(turn.get("turn_id", "")) for turn in turns)
    header = (
        f"Conversation memory: {draft.title}\n"
        f"Topic: {draft.topic}\n"
        f"Keywords: {keywords}\n"
        f"Raw turn ids: {raw_turn_ids}\n"
        "Content:\n"
    )
    remaining_chars = max(0, max_chars - len(header))
    body = _truncate_text(source_text, remaining_chars)
    return f"{header}{body}".strip()


def _truncate_text(text: str, max_chars: int) -> str:
    """Limit fallback summary text while making truncation explicit."""

    if max_chars <= 0:
        return "[truncated]"
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated]"
    if max_chars <= len(marker):
        return marker[-max_chars:]
    return f"{text[: max_chars - len(marker)].rstrip()}{marker}"


def _topic_turn_payload(turn: dict[str, Any]) -> dict[str, Any]:
    """Build topic-extraction payload for one turn, including tool summaries when present."""

    payload = {
        "turn_id": turn["turn_id"],
        "user_message": turn["user_message"],
        "agent_message": strip_pseudo_tool_calls_from_text(str(turn["agent_message"])),
    }
    tool_calls = turn.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        payload["tool_calls"] = tool_calls
    return payload


def _turns_text(turns: list[dict[str, Any]]) -> str:
    """Render turns into the source text used for token estimation and compression."""

    parts: list[str] = []
    for turn in turns:
        turn_lines = [
            f"Turn {turn['turn_id']}",
            f"User: {turn['user_message']}",
            f"Agent: {strip_pseudo_tool_calls_from_text(str(turn['agent_message']))}",
        ]
        tool_calls = turn.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            turn_lines.extend(_tool_call_lines(tool_calls))
        parts.append("\n".join(turn_lines))
    return "\n\n".join(parts)


def _tool_call_lines(tool_calls: list[Any]) -> list[str]:
    """Render tool call summaries beneath a turn in compression source text."""

    lines = ["Tool calls:"]
    for index, tool_call in enumerate(tool_calls, start=1):
        if not isinstance(tool_call, dict):
            continue
        lines.extend(
            [
                f"{index}. Name: {tool_call.get('name', '')}",
                f"   Input: {tool_call.get('input', '')}",
                "   Output:",
                str(tool_call.get("output", "")),
            ]
        )
    return lines


def estimate_tokens(text: str) -> int:
    """Approximate token count without adding a tokenizer dependency."""

    if not text:
        return 0
    cjk_chars = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    non_cjk_chars = len(text) - cjk_chars
    return max(1, cjk_chars + math.ceil(non_cjk_chars / 4))


def _non_empty_text(value: Any, fallback: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback
