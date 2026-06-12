"""Milvus-backed experience lesson memory for completed agent turns."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field, field_validator

from orange_agent.config import AgentConfig
from orange_agent.memory_compression import (
    _build_chat_model,
    _build_embeddings,
    estimate_tokens,
)

logger = logging.getLogger("orange_agent")
_LOG_PREVIEW_CHARS = 160
_RUNTIME_EVENT_PREVIEW_COUNT = 5
_EXTRACT_PROMPT_MAX_CHARS = 50_000
_EXTRACT_TEXT_PREVIEW_CHARS = 12_000
_EXTRACT_COMPACT_TEXT_PREVIEW_CHARS = 4_000
_EXTRACT_TOOL_PREVIEW_CHARS = 600
_EXTRACT_RUNTIME_EVENT_LIMIT = 50
_EXTRACT_COMPACT_RUNTIME_EVENT_LIMIT = 20
_LESSON_FIELD_MAX_CHARS = 4096
_LESSON_OUTPUT_FIELDS = [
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


@dataclass(frozen=True)
class ExperienceLessonTurn:
    """A completed agent turn used for experience lesson extraction."""

    user_id: str
    session_id: str
    user_message: str
    agent_output: str
    tool_calls: list[dict[str, str]]
    runtime_events: list[dict[str, Any]]
    extracted_at: str
    source_turn_id: str
    recent_history: list[dict[str, Any]] = field(default_factory=list)


class StructuredExperienceLesson(BaseModel):
    """Structured model output for one reusable experience lesson."""

    scenario: str = ""
    guidance: str = ""
    lesson: str = ""
    trigger_reasons: list[str] = Field(default_factory=list)
    solved: bool = False


class LessonExtractionOutput(BaseModel):
    """Structured model output for gated lesson extraction."""

    should_store: bool = False
    trigger_type: str = "none"
    target_turn_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    lesson: StructuredExperienceLesson | str | None = Field(
        default_factory=StructuredExperienceLesson
    )

    @field_validator("lesson", mode="before")
    @classmethod
    def _normalize_lesson_field(cls, value: Any) -> Any:
        """Treat missing or text-only lesson payloads as an empty structured lesson."""

        if value is None or isinstance(value, str):
            return StructuredExperienceLesson()
        return value


class LessonDedupeDecision(BaseModel):
    """Structured model output for insert-vs-update lesson deduplication."""

    action: str = "insert"
    id: str = ""
    merged_lesson: StructuredExperienceLesson | None = None


class LessonDedupeOutput(BaseModel):
    """Structured model output wrapper for lesson deduplication."""

    decision: LessonDedupeDecision = Field(default_factory=LessonDedupeDecision)


class ErrorLessonFilterDecision(BaseModel):
    """Structured model output for filtering error-recovery lessons."""

    retain_ids: list[str] = Field(default_factory=list)


class ErrorLessonFilterOutput(BaseModel):
    """Structured model output wrapper for error-recovery filtering."""

    decision: ErrorLessonFilterDecision = Field(default_factory=ErrorLessonFilterDecision)


class CompressedErrorLesson(BaseModel):
    """Structured model output for one bounded retry lesson."""

    id: str = ""
    scenario: str = ""
    guidance: str = ""
    lesson: str = ""
    trigger_reasons: list[str] = Field(default_factory=list)


class ErrorLessonCompressionDecision(BaseModel):
    """Structured model output for retry lesson relevance and compression."""

    lessons: list[CompressedErrorLesson] = Field(default_factory=list)


class ErrorLessonCompressionOutput(BaseModel):
    """Structured model output wrapper for retry lesson compression."""

    decision: ErrorLessonCompressionDecision = Field(
        default_factory=ErrorLessonCompressionDecision
    )


class ExperienceLessonMemory:
    """Extract useful execution lessons from completed turns and store them in Milvus."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        chat_model: Any | None = None,
        embeddings: Any | None = None,
        vector_store: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        self._config = config
        self._chat_model = chat_model
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._lazy_dependencies = lazy_dependencies

    @classmethod
    def from_agent(cls, agent: Any) -> ExperienceLessonMemory | None:
        """Build experience memory when it is enabled and Milvus is available."""

        if not agent.config.memory.experience.enabled or not agent.config.milvus.enabled:
            return None
        return cls(config=agent.config, lazy_dependencies=True)

    async def store_from_turn(self, turn: ExperienceLessonTurn) -> None:
        """Extract, deduplicate, and persist an experience lesson for one turn.

        Lesson extraction is intentionally gated by the model: ordinary successful
        turns are skipped unless the output identifies one of the configured
        correction, satisfaction-after-iteration, or self-recovery signals.
        """

        lesson = self._extract_lesson(turn)
        if not _should_store_lesson(lesson):
            return
        embeddings = self._get_embeddings()
        vector_store = self._get_vector_store()
        scenario = str(lesson["scenario"])
        scenario_vector = await asyncio.to_thread(embeddings.embed_documents, [scenario])
        vector = _first_vector(scenario_vector, self._config.embedding.dimension)
        candidates = await asyncio.to_thread(
            vector_store.search,
            vector=vector,
            user_id=turn.user_id,
            session_id=turn.session_id,
            since=_lookback_start(self._config.memory.experience.lookback_days),
            top_k=self._config.memory.experience.similarity_top_k,
        )
        action = "insert"
        selected_candidate: dict[str, Any] | None = None
        stored_lesson = lesson
        if _best_score(candidates) >= self._config.memory.experience.similarity_threshold:
            action, selected_candidate, stored_lesson = self._dedupe_lesson(lesson, candidates)
            if action == "update" and selected_candidate is None:
                action = "insert"
        if action == "update":
            if selected_candidate is not None:
                action = "update"
            else:
                action = "insert"
        metadata = _lesson_metadata(
            lesson=stored_lesson,
            turn=turn,
            existing=selected_candidate if action == "update" else None,
        )
        embedding_text = _lesson_embedding_text(metadata)
        full_vector = await asyncio.to_thread(embeddings.embed_documents, [embedding_text])
        metadata["vector"] = _first_vector(full_vector, self._config.embedding.dimension)
        if action == "update":
            await asyncio.to_thread(vector_store.upsert, metadata)
        else:
            await asyncio.to_thread(vector_store.insert, metadata)

    async def retrieve(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        lookback_days: int | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve recent experience lessons for a user/session query."""

        embeddings = self._get_embeddings()
        vector_store = self._get_vector_store()
        query_vector = await asyncio.to_thread(embeddings.embed_documents, [query])
        vector = _first_vector(query_vector, self._config.embedding.dimension)
        return await asyncio.to_thread(
            vector_store.search,
            vector=vector,
            user_id=user_id,
            session_id=session_id,
            since=_lookback_start(lookback_days or self._config.memory.experience.lookback_days),
            top_k=top_k or self._config.memory.experience.similarity_top_k,
        )

    async def retrieve_for_error(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: str,
        error_message: str,
        runtime_events: list[dict[str, Any]],
        lookback_days: int | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve and structured-filter lessons that may help recover from a runtime error."""

        try:
            candidates = await self.retrieve(
                user_id=user_id,
                session_id=session_id,
                query=_error_retrieval_query(user_message, error_message, runtime_events),
                lookback_days=lookback_days,
                top_k=top_k or self._config.memory.experience.similarity_top_k,
            )
            if not candidates:
                return []
            filtered = self._filter_error_lessons(
                user_message=user_message,
                error_message=error_message,
                runtime_events=runtime_events,
                candidates=candidates[: top_k or self._config.memory.experience.similarity_top_k],
            )
            return self._limit_retry_lessons(
                user_message=user_message,
                error_message=error_message,
                runtime_events=runtime_events,
                lessons=filtered,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.experience.retrieve_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return []

    def _extract_lesson(self, turn: ExperienceLessonTurn) -> dict[str, Any]:
        """Ask for a gated structured lesson and skip storage on any uncertainty."""

        prompt, prompt_truncated = _extract_prompt_with_truncation(turn)
        try:
            parsed = self._invoke_structured(LessonExtractionOutput, prompt)
            lesson = _lesson_from_extraction_decision(turn, parsed)
        except Exception as exc:  # noqa: BLE001
            self._log_lesson_extraction_failure(
                turn=turn,
                prompt=prompt,
                prompt_truncated=prompt_truncated,
                error=exc,
            )
            return _empty_lesson()
        if _should_store_lesson(lesson):
            return lesson
        diagnostics = _lesson_skip_diagnostics(parsed)
        logger.warning(
            (
                "agent.memory.experience.extract_skipped user_id=%s session_id=%s "
                "source_turn_id=%s should_store=%s trigger_type=%s reason=%r "
                "lesson_is_object=%s scenario_chars=%s guidance_chars=%s lesson_chars=%s "
                "missing_fields=%s"
            ),
            turn.user_id,
            turn.session_id,
            turn.source_turn_id,
            parsed.get("should_store"),
            parsed.get("trigger_type"),
            _preview_text(str(parsed.get("reason", ""))),
            diagnostics["lesson_is_object"],
            diagnostics["scenario_chars"],
            diagnostics["guidance_chars"],
            diagnostics["lesson_chars"],
            diagnostics["missing_fields"],
        )
        return _empty_lesson()

    def _log_lesson_extraction_failure(
        self,
        *,
        turn: ExperienceLessonTurn,
        prompt: str,
        prompt_truncated: bool,
        error: Exception,
    ) -> None:
        """Log a safe diagnostic summary when lesson extraction fails."""

        logger.warning(
            (
                "agent.memory.experience.extract_failed user_id=%s session_id=%s "
                "source_turn_id=%s prompt_chars=%s prompt_truncated=%s user_message_chars=%s "
                "user_message_preview=%r agent_output_chars=%s agent_output_preview=%r "
                "tool_call_count=%s tool_names=%s runtime_event_count=%s runtime_event_names=%s "
                "error_type=%s error=%s"
            ),
            turn.user_id,
            turn.session_id,
            turn.source_turn_id,
            len(prompt),
            prompt_truncated,
            len(turn.user_message),
            _preview_text(turn.user_message),
            len(turn.agent_output),
            _preview_text(turn.agent_output),
            len(turn.tool_calls),
            _tool_names(turn.tool_calls),
            len(turn.runtime_events),
            _runtime_event_names(turn.runtime_events),
            type(error).__name__,
            str(error),
            exc_info=True,
        )

    def _dedupe_lesson(
        self,
        lesson: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
        """Ask the chat model for a structured dedupe decision, defaulting to insert on failure."""

        if not candidates:
            return "insert", None, lesson
        try:
            parsed = self._invoke_structured(LessonDedupeOutput, _dedupe_prompt(lesson, candidates))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.memory.experience.dedupe_failed action=insert error_type=%s error=%s",
                type(exc).__name__,
                _exception_message(exc),
            )
            return "insert", None, lesson
        decision = parsed.get("decision", parsed)
        if not isinstance(decision, dict):
            return "insert", None, lesson
        action = str(decision.get("action", "insert")).strip().lower()
        if action != "update":
            return "insert", None, lesson
        candidate_id = str(decision.get("id", "")).strip()
        if not candidate_id:
            return "insert", None, lesson
        selected = None
        for candidate in candidates:
            if str(candidate.get("id", "")).strip() == candidate_id:
                selected = candidate
                break
        if selected is None:
            return "insert", None, lesson
        merged = decision.get("merged_lesson", decision.get("lesson"))
        if not isinstance(merged, dict):
            return "insert", None, lesson
        merged_lesson = _normalize_lesson({**lesson, **merged, "solved": True})
        if not _should_store_lesson(merged_lesson):
            return "insert", None, lesson
        lesson = merged_lesson
        return "update", selected, lesson

    def _filter_error_lessons(
        self,
        *,
        user_message: str,
        error_message: str,
        runtime_events: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Ask the chat model for structured relevant IDs, returning none on failure."""

        try:
            parsed = self._invoke_structured(
                ErrorLessonFilterOutput,
                _error_filter_prompt(user_message, error_message, runtime_events, candidates),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.memory.experience.error_filter_failed retained=0 error_type=%s error=%s",
                type(exc).__name__,
                _exception_message(exc),
            )
            return []
        decision = parsed.get("decision", parsed)
        if not isinstance(decision, dict):
            return []
        retained_ids = {
            str(item).strip()
            for item in decision.get("retain_ids", [])
            if str(item).strip()
        }
        if not retained_ids:
            return []
        return [
            candidate
            for candidate in candidates
            if str(candidate.get("id", "")).strip() in retained_ids
        ]

    def _limit_retry_lessons(
        self,
        *,
        user_message: str,
        error_message: str,
        runtime_events: list[dict[str, Any]],
        lessons: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Apply retry-specific count and per-lesson token limits."""

        if not lessons:
            return []
        max_lessons = self._config.memory.experience.retry_max_lessons
        max_tokens = self._config.memory.experience.retry_max_lesson_tokens
        if all(_retry_lesson_token_count(lesson) <= max_tokens for lesson in lessons):
            return lessons[:max_lessons]
        return self._compress_retry_lessons(
            user_message=user_message,
            error_message=error_message,
            runtime_events=runtime_events,
            lessons=lessons,
            max_lessons=max_lessons,
            max_tokens=max_tokens,
        )

    def _compress_retry_lessons(
        self,
        *,
        user_message: str,
        error_message: str,
        runtime_events: list[dict[str, Any]],
        lessons: list[dict[str, Any]],
        max_lessons: int,
        max_tokens: int,
    ) -> list[dict[str, Any]]:
        """Use structured output to keep strongly relevant bounded retry lessons."""

        try:
            parsed = self._invoke_structured(
                ErrorLessonCompressionOutput,
                _error_lesson_compression_prompt(
                    user_message=user_message,
                    error_message=error_message,
                    runtime_events=runtime_events,
                    lessons=lessons,
                    max_lessons=max_lessons,
                    max_tokens=max_tokens,
                ),
            )
            compressed = _compressed_retry_lessons(parsed, lessons, max_lessons, max_tokens)
            if compressed:
                return compressed
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.memory.experience.retry_compress_failed fallback=drop_oversize "
                "error_type=%s error=%s",
                type(exc).__name__,
                _exception_message(exc),
            )
        return _drop_oversize_retry_lessons(lessons, max_lessons, max_tokens)

    def _invoke_structured(self, schema: type[BaseModel], prompt: str) -> dict[str, Any]:
        """Invoke the chat model with a structured-output schema and return a plain dict."""

        chat_model = self._get_chat_model()
        with_structured_output = getattr(chat_model, "with_structured_output", None)
        if not callable(with_structured_output):
            raise RuntimeError("Chat model does not support structured output.")
        structured_model = with_structured_output(schema)
        response = structured_model.invoke(prompt)
        parsed = _structured_output_to_dict(response)
        if not isinstance(parsed, dict):
            raise ValueError("Structured output response must be object-like.")
        return parsed

    def _get_chat_model(self) -> Any:
        """Return a chat model, creating it lazily when configured to do so."""

        if self._chat_model is None and self._lazy_dependencies:
            self._chat_model = _build_chat_model(self._config)
        return self._chat_model

    def _get_embeddings(self) -> Any:
        """Return embeddings, creating them lazily when configured to do so."""

        if self._embeddings is None and self._lazy_dependencies:
            self._embeddings = _build_embeddings(self._config)
        if self._embeddings is None:
            raise RuntimeError("Embeddings are required for experience lesson memory.")
        return self._embeddings

    def _get_vector_store(self) -> MilvusExperienceLessonStore:
        """Return a vector store, creating it lazily when configured to do so."""

        if self._vector_store is None and self._lazy_dependencies:
            self._vector_store = MilvusExperienceLessonStore.from_config(
                self._config,
                dimension=self._config.embedding.dimension,
            )
        if self._vector_store is None:
            raise RuntimeError("Milvus vector store is required for experience lesson memory.")
        return self._vector_store


class MilvusExperienceLessonStore:
    """Milvus client wrapper for experience lesson vectors."""

    def __init__(
        self,
        client: Any,
        *,
        collection_name: str,
        dimension: int,
        metric_type: str,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension
        self._metric_type = metric_type
        self._ensure_collection()

    @classmethod
    def from_config(cls, config: AgentConfig, *, dimension: int) -> MilvusExperienceLessonStore:
        """Build a Milvus experience store from agent configuration."""

        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError("pymilvus is required for experience lesson memory.") from exc
        kwargs: dict[str, Any] = {
            "uri": config.milvus.uri,
            "db_name": config.milvus.database,
        }
        if config.milvus.token is not None:
            kwargs["token"] = config.milvus.token.get_secret_value()
        client = MilvusClient(**kwargs)
        return cls(
            client,
            collection_name=config.memory.experience.collection,
            dimension=dimension,
            metric_type=config.milvus.metric_type,
        )

    def insert(self, data: dict[str, Any]) -> None:
        """Insert one experience lesson record."""

        self._client.insert(collection_name=self._collection_name, data=[_milvus_lesson_row(data)])

    def upsert(self, data: dict[str, Any]) -> None:
        """Upsert one experience lesson record, falling back to delete plus insert."""

        row = _milvus_lesson_row(data)
        if hasattr(self._client, "upsert"):
            self._client.upsert(collection_name=self._collection_name, data=[row])
            return
        self._client.delete(collection_name=self._collection_name, ids=[data["id"]])
        self._client.insert(collection_name=self._collection_name, data=[row])

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str,
        since: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Search similar recent lessons for one user/session."""

        filter_expr = (
            f'user_id == "{_escape_filter_value(user_id)}" and '
            f'session_id == "{_escape_filter_value(session_id)}" and '
            f'extracted_at >= "{_escape_filter_value(since)}"'
        )
        kwargs = {
            "collection_name": self._collection_name,
            "data": [vector],
            "limit": top_k,
            "filter": filter_expr,
            "output_fields": _LESSON_OUTPUT_FIELDS,
        }
        try:
            results = self._client.search(**kwargs)
        except TypeError:
            kwargs["filter"] = filter_expr
            results = self._client.search(**kwargs)
        return _normalize_search_results(results)

    def list_recent(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """List recent lessons for one user/session without returning vector data."""

        if limit <= 0:
            return []
        filter_expr = (
            f'user_id == "{_escape_filter_value(user_id)}" and '
            f'session_id == "{_escape_filter_value(session_id)}"'
        )
        results = self._client.query(
            collection_name=self._collection_name,
            filter=filter_expr,
            output_fields=_LESSON_OUTPUT_FIELDS,
            limit=max(limit, 1),
        )
        lessons = _normalize_query_results(results)
        lessons.sort(key=_lesson_recency_key, reverse=True)
        return lessons[:limit]

    def _ensure_collection(self) -> None:
        """Create the collection when it does not already exist."""

        if hasattr(self._client, "has_collection") and self._client.has_collection(
            self._collection_name
        ):
            return
        from pymilvus import CollectionSchema, DataType, FieldSchema

        schema = CollectionSchema(
            [
                FieldSchema("id", DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=self._dimension),
                FieldSchema("user_id", DataType.VARCHAR, max_length=256),
                FieldSchema("session_id", DataType.VARCHAR, max_length=256),
                FieldSchema("scenario", DataType.VARCHAR, max_length=4096),
                FieldSchema("guidance", DataType.VARCHAR, max_length=4096),
                FieldSchema("lesson", DataType.VARCHAR, max_length=4096),
                FieldSchema("trigger_reasons", DataType.VARCHAR, max_length=1024),
                FieldSchema("extracted_at", DataType.VARCHAR, max_length=64),
                FieldSchema("updated_at", DataType.VARCHAR, max_length=64),
                FieldSchema("source_turn_id", DataType.VARCHAR, max_length=256),
            ],
            description="Reusable execution lessons learned from completed agent turns.",
            enable_dynamic_field=False,
        )
        kwargs: dict[str, Any] = {"collection_name": self._collection_name, "schema": schema}
        if hasattr(self._client, "prepare_index_params"):
            kwargs["index_params"] = self._client.prepare_index_params(
                field_name="vector",
                index_type="AUTOINDEX",
                metric_type=self._metric_type,
            )
        self._client.create_collection(**kwargs)


def _normalize_lesson(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a structured lesson object with tolerant defaults for missing fields."""

    trigger_reasons = [
        str(reason).strip()
        for reason in raw.get("trigger_reasons", [])
        if str(reason).strip()
    ]
    solved = bool(raw.get("solved", False))
    return {
        "scenario": _varchar_text(_optional_text(raw.get("scenario")), _LESSON_FIELD_MAX_CHARS),
        "guidance": _varchar_text(_optional_text(raw.get("guidance")), _LESSON_FIELD_MAX_CHARS),
        "lesson": _varchar_text(_optional_text(raw.get("lesson")), _LESSON_FIELD_MAX_CHARS),
        "trigger_reasons": trigger_reasons,
        "solved": solved,
    }


def _empty_lesson() -> dict[str, Any]:
    """Return a normalized lesson shape that intentionally fails the storage gate."""

    return {
        "scenario": "",
        "guidance": "",
        "lesson": "",
        "trigger_reasons": [],
        "solved": False,
    }


def _lesson_from_extraction_decision(
    turn: ExperienceLessonTurn,
    decision: dict[str, Any],
) -> dict[str, Any]:
    """Normalize a gated extraction decision into a persistable lesson or empty result."""

    if not _valid_extraction_decision(decision):
        return _empty_lesson()
    raw_lesson = decision.get("lesson")
    if not isinstance(raw_lesson, dict):
        return _empty_lesson()
    lesson = _lesson_with_optional_defaults(turn, _normalize_lesson(raw_lesson))
    if not _should_store_lesson(lesson):
        return _empty_lesson()
    trigger_type = str(decision.get("trigger_type", "")).strip()
    target_turn_ids = [
        str(turn_id).strip()
        for turn_id in decision.get("target_turn_ids", [])
        if str(turn_id).strip()
    ]
    reason = str(decision.get("reason", "")).strip()
    trigger_reasons = [trigger_type, *lesson.get("trigger_reasons", [])]
    if target_turn_ids:
        trigger_reasons.append(f"target_turn_ids={','.join(target_turn_ids[:5])}")
    if reason:
        trigger_reasons.append(_varchar_text(f"reason={reason}", 512))
    lesson["trigger_reasons"] = list(dict.fromkeys(trigger_reasons))
    lesson["solved"] = True
    return _normalize_lesson(lesson)


def _valid_extraction_decision(decision: dict[str, Any]) -> bool:
    """Return whether the structured extraction decision permits storage."""

    if not bool(decision.get("should_store", False)):
        return False
    trigger_type = str(decision.get("trigger_type", "")).strip()
    return trigger_type in {
        "user_correction",
        "user_satisfaction_after_iterations",
        "self_recovery",
    }


def _lesson_with_optional_defaults(
    turn: ExperienceLessonTurn,
    lesson: dict[str, Any],
) -> dict[str, Any]:
    """Fill optional lesson fields without inventing required scenario or lesson text."""

    normalized = dict(lesson)
    lesson_text = normalized.get("lesson", "") or normalized.get("guidance", "")
    if not lesson_text:
        return _empty_lesson()
    if not str(normalized.get("guidance", "")).strip():
        normalized["guidance"] = lesson_text
    if not normalized.get("trigger_reasons"):
        normalized["trigger_reasons"] = _infer_trigger_reasons(turn)
    if _turn_has_memory_signal(turn):
        normalized["solved"] = bool(normalized.get("solved", True))
    return _normalize_lesson(normalized)


def _scenario_from_turn(turn: ExperienceLessonTurn) -> str:
    """Summarize the user request and execution signals for the scenario field."""

    parts = []
    user_preview = _preview_text(turn.user_message)
    if user_preview:
        parts.append(f"User request: {user_preview}")
    tool_names = _tool_names(turn.tool_calls)
    if tool_names:
        parts.append(f"Tools: {', '.join(tool_names)}")
    runtime_names = _runtime_event_names(turn.runtime_events)
    if runtime_names:
        parts.append(f"Runtime events: {', '.join(runtime_names)}")
    if not turn.agent_output.strip():
        parts.append("Agent output was empty")
    if not parts:
        parts.append(f"Conversation turn: {turn.source_turn_id}")
    return _varchar_text("; ".join(parts), _LESSON_FIELD_MAX_CHARS)


def _infer_trigger_reasons(turn: ExperienceLessonTurn) -> list[str]:
    """Infer non-empty trigger reasons from tools and runtime events."""

    reasons: list[str] = []
    names = " ".join(_tool_names(turn.tool_calls) + _runtime_event_names(turn.runtime_events))
    lower_names = names.lower()
    if turn.tool_calls or "tool" in lower_names:
        reasons.append("tool")
    if "skill" in lower_names:
        reasons.append("skill")
    if "subagent" in lower_names or "sub_agent" in lower_names:
        reasons.append("subagent")
    adjustment_markers = (
        "error",
        "exception",
        "retry",
        "failed",
        "failure",
        "adjust",
        "interrupt",
        "empty",
    )
    if any(marker in lower_names for marker in adjustment_markers):
        reasons.append("execution_adjustment")
    if not reasons:
        reasons.append("conversation")
    return list(dict.fromkeys(reasons))


def _turn_has_memory_signal(turn: ExperienceLessonTurn) -> bool:
    """Return whether a turn has any local content worth preserving."""

    return bool(
        turn.user_message.strip()
        or turn.agent_output.strip()
        or turn.tool_calls
        or turn.runtime_events
    )


def _structured_output_to_dict(value: Any) -> Any:
    """Convert structured chat model output into plain Python containers."""

    if isinstance(value, dict):
        return {key: _structured_output_to_dict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_structured_output_to_dict(item) for item in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _structured_output_to_dict(value.model_dump())
    if hasattr(value, "dict") and callable(value.dict):
        return _structured_output_to_dict(value.dict())
    return value


def _exception_message(error: Exception) -> str:
    """Return a compact single-line exception message for non-blocking memory logs."""

    return " ".join(str(error).split())


def _optional_text(value: Any) -> str:
    """Return stripped text for skipped lessons, or empty text for non-string values."""

    if not isinstance(value, str):
        return ""
    return value.strip()


def _varchar_text(value: str, limit: int) -> str:
    """Return text clipped to a Milvus VARCHAR limit without exceeding it."""

    text = value.strip()
    if len(text) <= limit:
        return text
    suffix = "... [truncated]"
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


def _should_store_lesson(lesson: dict[str, Any]) -> bool:
    """Return whether a normalized lesson has the required persisted text fields."""

    return bool(
        str(lesson.get("scenario", "")).strip()
        and str(lesson.get("lesson", "")).strip()
    )


def _lesson_skip_diagnostics(decision: dict[str, Any]) -> dict[str, Any]:
    """Return compact field diagnostics for a skipped extraction decision."""

    raw_lesson = decision.get("lesson")
    lesson_is_object = isinstance(raw_lesson, dict)
    lesson = raw_lesson if lesson_is_object else {}
    scenario_chars = len(_optional_text(lesson.get("scenario")))
    guidance_chars = len(_optional_text(lesson.get("guidance")))
    lesson_chars = len(_optional_text(lesson.get("lesson")))
    missing_fields = []
    if not lesson_is_object:
        missing_fields.append("lesson_object")
    if not scenario_chars:
        missing_fields.append("scenario")
    if not lesson_chars:
        missing_fields.append("lesson")
    return {
        "lesson_is_object": lesson_is_object,
        "scenario_chars": scenario_chars,
        "guidance_chars": guidance_chars,
        "lesson_chars": lesson_chars,
        "missing_fields": missing_fields,
    }


def _lesson_metadata(
    *,
    lesson: dict[str, Any],
    turn: ExperienceLessonTurn,
    existing: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a Milvus metadata record for a new or updated lesson."""

    now = _utc_now()
    record_id = str(existing.get("id")) if existing else str(uuid.uuid4())
    extracted_at = str(existing.get("extracted_at")) if existing else turn.extracted_at
    return {
        "id": record_id,
        "user_id": turn.user_id,
        "session_id": turn.session_id,
        "scenario": str(lesson["scenario"]),
        "guidance": str(lesson["guidance"]),
        "lesson": str(lesson["lesson"]),
        "trigger_reasons": list(lesson["trigger_reasons"]),
        "extracted_at": extracted_at,
        "updated_at": now,
        "source_turn_id": turn.source_turn_id,
    }


def _milvus_lesson_row(data: dict[str, Any]) -> dict[str, Any]:
    """Convert app-level lesson metadata into the scalar fields Milvus stores."""

    row = dict(data)
    row["id"] = str(row["id"])
    if "trigger_reasons" in row:
        trigger_reasons = row["trigger_reasons"]
        if isinstance(trigger_reasons, str):
            row["trigger_reasons"] = trigger_reasons
        else:
            row["trigger_reasons"] = json.dumps(
                [str(reason) for reason in trigger_reasons],
                ensure_ascii=False,
            )
    return row


def _lesson_embedding_text(lesson: dict[str, Any]) -> str:
    """Render a lesson into the text embedded for vector search."""

    return "\n".join(
        [
            f"Scenario: {lesson.get('scenario', '')}",
            f"Guidance: {lesson.get('guidance', '')}",
            f"Lesson: {lesson.get('lesson', '')}",
        ]
    )


def _extract_prompt(turn: ExperienceLessonTurn) -> str:
    """Build a capped plain-language prompt for experience lesson extraction."""

    prompt, _ = _extract_prompt_with_truncation(turn)
    return prompt


def _extract_prompt_with_truncation(turn: ExperienceLessonTurn) -> tuple[str, bool]:
    """Build the extraction prompt from safe turn summaries and report clipping."""

    prompt = _render_extract_prompt(
        _extract_payload(
            turn,
            text_limit=_EXTRACT_TEXT_PREVIEW_CHARS,
            tool_preview_limit=_EXTRACT_TOOL_PREVIEW_CHARS,
            runtime_event_limit=_EXTRACT_RUNTIME_EVENT_LIMIT,
            include_runtime_previews=True,
        )
    )
    if len(prompt) <= _EXTRACT_PROMPT_MAX_CHARS:
        return prompt, False
    compact_prompt = _render_extract_prompt(
        _extract_payload(
            turn,
            text_limit=_EXTRACT_COMPACT_TEXT_PREVIEW_CHARS,
            tool_preview_limit=0,
            runtime_event_limit=_EXTRACT_COMPACT_RUNTIME_EVENT_LIMIT,
            include_runtime_previews=False,
        )
    )
    if len(compact_prompt) <= _EXTRACT_PROMPT_MAX_CHARS:
        return compact_prompt, True
    return compact_prompt[: _EXTRACT_PROMPT_MAX_CHARS - 3].rstrip() + "...", True


def _extract_payload(
    turn: ExperienceLessonTurn,
    *,
    text_limit: int,
    tool_preview_limit: int,
    runtime_event_limit: int,
    include_runtime_previews: bool,
) -> dict[str, Any]:
    """Return a safe extraction payload without raw runtime event bodies."""

    payload = {
        "user_id": turn.user_id,
        "session_id": turn.session_id,
        "source_turn_id": turn.source_turn_id,
        "extracted_at": turn.extracted_at,
        "recent_history": _safe_recent_history(turn.recent_history, text_limit),
        "user_message": _bounded_text(turn.user_message, text_limit),
        "agent_output": _bounded_text(turn.agent_output, text_limit),
        "tool_names": _tool_names(turn.tool_calls),
        "tool_calls": _safe_tool_calls(turn.tool_calls, tool_preview_limit),
        "runtime_events": _safe_runtime_events(
            turn.runtime_events,
            limit=runtime_event_limit,
            include_previews=include_runtime_previews,
        ),
        "runtime_event_count": len(turn.runtime_events),
    }
    return payload


def _render_extract_prompt(payload: dict[str, Any]) -> str:
    """Render the boundary-scoped lesson extraction instruction plus a safe payload."""

    return (
        "判断这个已成功完成的 agent 轮次是否包含必要且可复用的经验教训。"
        "只返回一个符合结构化 schema 字段的有效 JSON/json 对象。\n"
        "经验抽取必须严格围绕当前轮次及其直接相关的前序对话展开。"
        "经验必须与当前轮次强相关：只能基于本轮 user_message、本轮 agent_output、"
        "本轮 runtime_events，以及 recent_history 中与本轮同一问题链条直接相关的内容。"
        "recent_history 只用于判断本轮纠错链或多轮调整链，不能拿来拼接无关背景。"
        "严禁从无关的长期记忆、跨会话历史、跨主题历史或其他主题上下文中抽取、拼接或推断经验。"
        "若无法证明经验与当前轮次强相关，一律设置 should_store=false。\n"
        "只有以下信号清晰存在时才保存经验：\n"
        "1. user_correction: 当前用户明确指出先前回答或更早轮次有错误、遗漏、不满意、"
        "方向不对，且本轮最终回答已经处理了该纠正。只能使用 recent_history 识别同一问题链条中"
        "被纠正的轮次，并总结下次要避免什么。\n"
        "2. user_satisfaction_after_iterations: 当前用户表示这个版本正确、可接受、终于修好或满意，"
        "且 recent_history 显示同一问题链条中经历过多轮调整。总结绕路点、先前不满意之处，"
        "以及最终方案为什么有效。\n"
        "3. self_recovery: runtime_events 显示工具、skill、subagent、retriever、model 或 graph "
        "出现 failure/error/empty result，且本轮随后通过调整工具选择、参数、流程或最终回答"
        "成功完成。总结失败模式和恢复策略。\n"
        "不要保存普通问答、单轮成功、含糊反馈，或没有后续成功的失败轮次。"
        "如有不确定，设置 should_store=false、trigger_type=none，并在 lesson 内使用空字符串。"
        "必需响应骨架：\n"
        '{"should_store":false,"trigger_type":"none","target_turn_ids":[],"reason":"",'
        '"lesson":{"scenario":"","guidance":"","lesson":"","trigger_reasons":[],"solved":false}}'
        "\n当 payload 使用中文时，优先用中文生成 lesson。Payload:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _safe_recent_history(
    recent_history: list[dict[str, Any]],
    text_limit: int,
) -> list[dict[str, Any]]:
    """Return bounded history turns for extraction without adding current-turn content."""

    safe_history: list[dict[str, Any]] = []
    per_field_limit = max(500, min(text_limit, 4_000))
    for turn in recent_history:
        if not isinstance(turn, dict):
            continue
        safe_history.append(
            {
                "turn_id": str(turn.get("turn_id", "")),
                "created_at": str(turn.get("created_at", "")),
                "source": str(turn.get("source", "")),
                "user_message": _bounded_text(
                    str(turn.get("user_message", "")),
                    per_field_limit,
                ),
                "agent_message": _bounded_text(
                    str(turn.get("agent_message", "")),
                    per_field_limit,
                ),
                "tool_names": _tool_names(_history_tool_calls(turn)),
            }
        )
    return safe_history


def _history_tool_calls(turn: dict[str, Any]) -> list[dict[str, str]]:
    """Return history tool calls in the summary shape expected by name helpers."""

    raw_tool_calls = turn.get("tool_calls", [])
    if not isinstance(raw_tool_calls, list):
        return []
    return [item for item in raw_tool_calls if isinstance(item, dict)]


def _bounded_text(value: str, limit: int) -> str:
    """Return text capped to a prompt-safe size with truncation marked."""

    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit].rstrip() + f"... [truncated {len(value) - limit} chars]"


def _safe_tool_calls(tool_calls: list[dict[str, str]], preview_limit: int) -> list[dict[str, Any]]:
    """Return tool call summaries with optional bounded input and output previews."""

    safe_calls: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        input_text = str(tool_call.get("input", ""))
        output_text = str(tool_call.get("output", ""))
        safe_call: dict[str, Any] = {
            "name": str(tool_call.get("name", "")),
            "input_chars": len(input_text),
            "output_chars": len(output_text),
        }
        if preview_limit > 0:
            safe_call["input_preview"] = _bounded_text(input_text, preview_limit)
            safe_call["output_preview"] = _bounded_text(output_text, preview_limit)
        safe_calls.append(safe_call)
    return safe_calls


def _safe_runtime_events(
    runtime_events: list[dict[str, Any]],
    *,
    limit: int,
    include_previews: bool,
) -> list[dict[str, Any]]:
    """Return event/name summaries and bounded preview fields from runtime events."""

    safe_events: list[dict[str, Any]] = []
    for event in runtime_events[:limit]:
        safe_event: dict[str, Any] = {
            "event": str(event.get("event", "")),
            "name": str(event.get("name", "")),
            "run_id": str(event.get("run_id", ""))[:8],
        }
        for key in (
            "has_input",
            "has_output",
            "has_error",
            "input_chars",
            "output_chars",
            "error_chars",
        ):
            if key in event:
                safe_event[key] = event[key]
        if include_previews:
            for key in ("input_preview", "output_preview", "error_preview"):
                if key in event:
                    safe_event[key] = _bounded_text(str(event[key]), _LOG_PREVIEW_CHARS)
        safe_events.append(safe_event)
    return safe_events


def _preview_text(text: str, limit: int = _LOG_PREVIEW_CHARS) -> str:
    """Return a single-line preview for logging without dumping full content."""

    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[:limit]}..."


def _tool_names(tool_calls: list[dict[str, str]]) -> list[str]:
    """Return the called tool names without logging tool input or output."""

    names: list[str] = []
    for tool_call in tool_calls:
        name = str(tool_call.get("name", "")).strip()
        if name:
            names.append(name)
    return names


def _runtime_event_names(
    runtime_events: list[dict[str, Any]],
    limit: int = _RUNTIME_EVENT_PREVIEW_COUNT,
) -> list[str]:
    """Return a short runtime-event summary without logging event payload bodies."""

    names: list[str] = []
    for event in runtime_events[:limit]:
        event_name = str(event.get("event", "")).strip()
        name = str(event.get("name", "")).strip()
        if event_name and name:
            names.append(f"{event_name}:{name}")
        elif event_name:
            names.append(event_name)
        elif name:
            names.append(name)
    return names


def _dedupe_prompt(lesson: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
    """Build the strict JSON prompt for insert-vs-update deduplication."""

    payload = {
        "new_lesson": lesson,
        "candidates": [
            {
                "id": candidate.get("id", ""),
                "score": candidate.get("score", 0),
                "scenario": candidate.get("scenario", ""),
                "guidance": candidate.get("guidance", ""),
                "lesson": candidate.get("lesson", ""),
                "trigger_reasons": candidate.get("trigger_reasons", []),
            }
            for candidate in candidates
        ],
    }
    return (
        "Return strict JSON only. Decide whether the new experience lesson should update one "
        "existing candidate or be inserted as a separate lesson. Choose update only when the "
        "same user scenario and guidance are materially the same; otherwise choose insert. "
        "When updating, merge the old and new experience into a complete improved lesson. "
        "For update, include merged_lesson with scenario, guidance, lesson, and trigger_reasons. "
        'Response shape: {"decision":{"action":"update|insert","id":"candidate-id-or-empty",'
        '"merged_lesson":{"scenario":"...","guidance":"...","lesson":"...",'
        '"trigger_reasons":[]}}}. '
        "Payload:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _error_retrieval_query(
    user_message: str,
    error_message: str,
    runtime_events: list[dict[str, Any]],
) -> str:
    """Render the current failure into a retrieval query."""

    return "\n".join(
        [
            f"User request: {user_message}",
            f"Runtime error: {error_message}",
            "Runtime events:",
            json.dumps(runtime_events, ensure_ascii=False),
        ]
    )


def _error_filter_prompt(
    user_message: str,
    error_message: str,
    runtime_events: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> str:
    """Build the strict JSON prompt for runtime-error lesson filtering."""

    payload = {
        "user_message": user_message,
        "error_message": error_message,
        "runtime_events": runtime_events,
        "candidates": [
            {
                "id": candidate.get("id", ""),
                "score": candidate.get("score", 0),
                "scenario": candidate.get("scenario", ""),
                "guidance": candidate.get("guidance", ""),
                "lesson": candidate.get("lesson", ""),
                "trigger_reasons": candidate.get("trigger_reasons", []),
            }
            for candidate in candidates
        ],
    }
    return (
        "Return strict JSON only. Decide which retrieved experience lessons are relevant "
        "and likely useful for recovering from the current agent runtime error. Keep only "
        "lessons that directly address the error or failed execution pattern. If none are "
        "clearly useful, return an empty retain_ids list because irrelevant guidance can be "
        'harmful. Response shape: {"decision":{"retain_ids":["lesson-id"]}}. Payload:\n'
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _error_lesson_compression_prompt(
    *,
    user_message: str,
    error_message: str,
    runtime_events: list[dict[str, Any]],
    lessons: list[dict[str, Any]],
    max_lessons: int,
    max_tokens: int,
) -> str:
    """Build the strict JSON prompt for retry lesson relevance compression."""

    payload = {
        "user_message": user_message,
        "error_message": error_message,
        "runtime_events": runtime_events,
        "max_lessons": max_lessons,
        "max_tokens_per_rendered_lesson": max_tokens,
        "lessons": [
            {
                "id": lesson.get("id", ""),
                "score": lesson.get("score", 0),
                "scenario": lesson.get("scenario", ""),
                "guidance": lesson.get("guidance", ""),
                "lesson": lesson.get("lesson", ""),
                "trigger_reasons": lesson.get("trigger_reasons", []),
            }
            for lesson in lessons
        ],
    }
    return (
        "Return strict JSON only. Keep at most max_lessons experience lessons that are "
        "strongly relevant to the current user request and runtime error. Drop weakly "
        "related lessons. For every kept lesson, compress scenario, guidance, lesson, "
        "and trigger_reasons so the rendered lesson stays below max_tokens_per_rendered_lesson "
        "by a rough token estimate. Preserve the original id for each kept lesson. "
        'Response shape: {"decision":{"lessons":[{"id":"lesson-id","scenario":"...",'
        '"guidance":"...","lesson":"...","trigger_reasons":["..."]}]}}. Payload:\n'
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _retry_lesson_token_count(lesson: dict[str, Any]) -> int:
    """Estimate the tokens used when one lesson is rendered into retry context."""

    return estimate_tokens(_retry_lesson_render_text(lesson))


def _retry_lesson_render_text(lesson: dict[str, Any]) -> str:
    """Render one lesson in the same field shape used by retry context."""

    trigger_reasons = lesson.get("trigger_reasons", [])
    if isinstance(trigger_reasons, list):
        trigger_text = ", ".join(str(reason) for reason in trigger_reasons)
    else:
        trigger_text = str(trigger_reasons)
    return "\n".join(
        [
            f"scenario: {lesson.get('scenario', '')}",
            f"guidance: {lesson.get('guidance', '')}",
            f"lesson: {lesson.get('lesson', '')}",
            f"trigger_reasons: {trigger_text}",
            f"score: {lesson.get('score', '')}",
        ]
    )


def _compressed_retry_lessons(
    parsed: dict[str, Any],
    original_lessons: list[dict[str, Any]],
    max_lessons: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Merge structured compression output with original metadata and token-check it."""

    decision = parsed.get("decision", parsed)
    if not isinstance(decision, dict):
        return []
    raw_lessons = decision.get("lessons", [])
    if not isinstance(raw_lessons, list):
        return []
    originals_by_id = {
        str(lesson.get("id", "")).strip(): lesson
        for lesson in original_lessons
        if str(lesson.get("id", "")).strip()
    }
    compressed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_lesson in raw_lessons:
        if not isinstance(raw_lesson, dict):
            continue
        lesson_id = str(raw_lesson.get("id", "")).strip()
        if not lesson_id or lesson_id in seen_ids or lesson_id not in originals_by_id:
            continue
        normalized = _normalize_lesson(raw_lesson)
        if not _should_store_lesson(normalized):
            continue
        merged = {**originals_by_id[lesson_id], **normalized, "id": lesson_id}
        if _retry_lesson_token_count(merged) > max_tokens:
            continue
        compressed.append(merged)
        seen_ids.add(lesson_id)
        if len(compressed) >= max_lessons:
            break
    return compressed


def _drop_oversize_retry_lessons(
    lessons: list[dict[str, Any]],
    max_lessons: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Return bounded non-oversize lessons when compression cannot be trusted."""

    retained: list[dict[str, Any]] = []
    for lesson in lessons:
        if _retry_lesson_token_count(lesson) > max_tokens:
            continue
        retained.append(lesson)
        if len(retained) >= max_lessons:
            break
    return retained


def _first_vector(vectors: list[list[float]], dimension: int) -> list[float]:
    """Validate and return the first embedding vector."""

    vector = vectors[0] if vectors else []
    if len(vector) != dimension:
        raise ValueError(f"Embedding dimension mismatch: expected {dimension}, got {len(vector)}")
    return vector


def _normalize_search_results(results: Any) -> list[dict[str, Any]]:
    """Normalize common Milvus search result shapes into metadata dictionaries."""

    rows = results[0] if isinstance(results, list) and results else results
    if rows is None:
        return []
    normalized: list[dict[str, Any]] = []
    for row in rows:
        entity = row.get("entity", row) if isinstance(row, dict) else getattr(row, "entity", {})
        if not isinstance(entity, dict):
            entity = {}
        record = dict(entity)
        if isinstance(row, dict):
            score = row.get("score", row.get("distance"))
        else:
            score = getattr(row, "score", getattr(row, "distance", None))
        if score is not None:
            record["score"] = float(score)
        if "id" not in record:
            row_id = row.get("id") if isinstance(row, dict) else getattr(row, "id", None)
            if row_id is not None:
                record["id"] = str(row_id)
        if "id" in record:
            record["id"] = str(record["id"])
        record["trigger_reasons"] = _normalize_trigger_reasons(record.get("trigger_reasons", []))
        normalized.append(record)
    return normalized


def _normalize_query_results(results: Any) -> list[dict[str, Any]]:
    """Normalize Milvus query rows into metadata dictionaries without scores."""

    if results is None:
        return []
    rows = (
        results[0]
        if isinstance(results, list) and results and isinstance(results[0], list)
        else results
    )
    if not isinstance(rows, list):
        return []
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        record = dict(row.get("entity", row))
        if not isinstance(record, dict):
            continue
        if "id" in record:
            record["id"] = str(record["id"])
        record["trigger_reasons"] = _normalize_trigger_reasons(record.get("trigger_reasons", []))
        normalized.append(record)
    return normalized


def _lesson_recency_key(lesson: dict[str, Any]) -> tuple[str, str]:
    """Return a comparable key using updated_at first, then extracted_at."""

    extracted_at = str(lesson.get("extracted_at", ""))
    updated_at = str(lesson.get("updated_at", "")) or extracted_at
    return (updated_at, extracted_at)


def _normalize_trigger_reasons(raw: Any) -> list[str]:
    """Normalize stored trigger reasons from JSON text or iterable values."""

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = [raw]
    else:
        parsed = raw
    if not isinstance(parsed, list):
        return []
    return [str(reason).strip() for reason in parsed if str(reason).strip()]


def _best_score(candidates: list[dict[str, Any]]) -> float:
    """Return the best similarity score from normalized candidates."""

    scores = [float(candidate.get("score", 0)) for candidate in candidates]
    return max(scores, default=0)


def _lookback_start(lookback_days: int) -> str:
    """Return the UTC lower bound timestamp for a lookback window."""

    return (datetime.now(UTC) - timedelta(days=lookback_days)).isoformat()


def _utc_now() -> str:
    """Return the current UTC timestamp as ISO text."""

    return datetime.now(UTC).isoformat()


def _escape_filter_value(value: str) -> str:
    """Escape quotes in Milvus filter string values."""

    return value.replace("\\", "\\\\").replace('"', '\\"')
