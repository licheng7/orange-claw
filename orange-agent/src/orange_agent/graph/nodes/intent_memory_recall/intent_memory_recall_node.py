"""Recall and rerank user memories for each structured sub-intent."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import AgentConfig, IntentMemoryRecallNodeConfig
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY
from orange_agent.memory_compression import _build_embeddings
from orange_agent.memory_prediction import PREDICTION_NOTICE, MilvusMemoryPredictionStore
from orange_agent.memory_search import MilvusMemorySearchStore
from orange_agent.prompts.graph_nodes import (
    render_intent_memory_recall_batch_rank_prompt,
    render_intent_memory_recall_rank_prompt,
    render_intent_memory_recall_system_prompt,
)

logger = logging.getLogger("orange_agent")

INTENT_MEMORY_RECALL_STATE_KEY = "intent_memory_recall_result"
INTENT_MEMORY_RECALL_ROUTE_MODES = {"fast_path", "rewrite_only", "full_recall", "clarify"}
_QUERY_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


@dataclass(frozen=True)
class _IntentRecallCandidates:
    """Hold one normalized intent and its deduped recall candidates before rerank."""

    intent: dict[str, Any]
    candidates: list[dict[str, Any]]


class IntentMemoryRecallNode:
    """Recall memory candidates for each sub-intent and store compact results in state."""

    def __init__(
        self,
        config: IntentMemoryRecallNodeConfig,
        *,
        memory_store: Any | None = None,
        agent_config: AgentConfig | None = None,
        model: Any | None = None,
        embeddings: Any | None = None,
        vector_store: Any | None = None,
        prediction_vector_store: Any | None = None,
    ) -> None:
        """Store recall dependencies, creating network clients lazily only when needed."""

        self._config = config
        self._memory_store = memory_store
        self._agent_config = agent_config
        self._model = model
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._prediction_vector_store = prediction_vector_store

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Recall memories for node 6 intents without modifying DeepAgents input."""

        if self._memory_route_mode(state) != "full_recall":
            return {INTENT_MEMORY_RECALL_STATE_KEY: []}
        if not self._config.enabled:
            return {INTENT_MEMORY_RECALL_STATE_KEY: []}
        user_id = str(state.get("user_id", "")).strip()
        session_id = str(state.get("session_id", "")).strip()
        trace_id = str(state.get("trace_id", "")).strip()
        intents = self._normalize_intents(state.get(INTENT_SPLIT_STATE_KEY))
        intents = self._include_rewritten_query_intent(
            intents,
            rewritten_query=state.get(QUERY_REWRITE_STATE_KEY),
        )
        if not user_id or not session_id or not intents:
            return {INTENT_MEMORY_RECALL_STATE_KEY: []}

        semaphore = asyncio.Semaphore(self._config.max_concurrency)
        groups = await asyncio.gather(
            *[
                self._recall_candidates_for_intent(
                    intent=intent,
                    user_id=user_id,
                    session_id=session_id,
                    trace_id=trace_id,
                    semaphore=semaphore,
                )
                for intent in intents
            ]
        )
        ranked_groups = await self._rank_and_compress_groups(
            list(groups),
            current_user_input=self._latest_user_input(state),
            rewritten_query=state.get(QUERY_REWRITE_STATE_KEY),
        )
        return {
            INTENT_MEMORY_RECALL_STATE_KEY: [
                self._recall_result_payload(group.intent, candidates)
                for group, candidates in zip(groups, ranked_groups, strict=True)
            ]
        }

    async def _recall_candidates_for_intent(
        self,
        *,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        trace_id: str,
        semaphore: asyncio.Semaphore,
    ) -> _IntentRecallCandidates:
        """Recall and dedupe candidates for one normalized sub-intent."""

        async with semaphore:
            candidates = await self._recall_candidates(
                intent=intent,
                user_id=user_id,
                session_id=session_id,
                trace_id=trace_id,
            )
            deduped = self._dedupe_fact_candidates(candidates)
            return _IntentRecallCandidates(intent=intent, candidates=deduped)

    def _recall_result_payload(
        self,
        intent: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return the public recall payload for one intent after ranking."""

        return {
            "sub_intent": intent["sub_intent"],
            "intent_type": intent["intent_type"],
            "results": [self._result_payload(candidate) for candidate in candidates],
        }

    def _normalize_intents(self, raw_intents: Any) -> list[dict[str, Any]]:
        """Normalize, dedupe, and bound node 5 output before recall fan-out."""

        if not isinstance(raw_intents, list):
            return []
        intents: list[dict[str, Any]] = []
        seen: set[tuple[str, tuple[str, ...], str]] = set()
        for raw_intent in raw_intents:
            intent = self._normalize_intent(raw_intent)
            if not intent:
                continue
            key = (
                intent["sub_intent"],
                tuple(intent["keywords"]),
                intent["intent_type"],
            )
            if key in seen:
                continue
            seen.add(key)
            intents.append(intent)
            if len(intents) >= self._config.max_intents:
                break
        return intents

    def _include_rewritten_query_intent(
        self,
        intents: list[dict[str, Any]],
        *,
        rewritten_query: Any,
    ) -> list[dict[str, Any]]:
        """Add the full rewritten query as an extra recall target for split queries."""

        if len(intents) <= 1:
            return intents
        query = str(rewritten_query or "").strip()
        if not query:
            return intents
        if any(str(intent.get("sub_intent", "")).strip() == query for intent in intents):
            return intents
        return [*intents, self._intent_payload(query, [], "read")]

    def _memory_route_mode(self, state: dict[str, Any]) -> str:
        """Return full_recall by default so legacy state keeps existing recall behavior."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return "full_recall"
        mode = str(route.get("mode", "")).strip()
        if mode in INTENT_MEMORY_RECALL_ROUTE_MODES:
            return mode
        return "full_recall"

    def _normalize_intent(self, raw_intent: Any) -> dict[str, Any]:
        """Normalize one sub-intent into sub_intent, keywords, and intent_type fields."""

        if isinstance(raw_intent, str):
            sub_intent = raw_intent.strip()
            return self._intent_payload(sub_intent, [], "read") if sub_intent else {}
        if not isinstance(raw_intent, dict):
            return {}
        if "sub_intent" in raw_intent or "keywords" in raw_intent:
            sub_intent = str(raw_intent.get("sub_intent", "")).strip()
            keywords = self._normalize_keywords(raw_intent.get("keywords", []))
            intent_type = self._normalize_intent_type(raw_intent.get("intent_type"))
            return self._intent_payload(sub_intent, keywords, intent_type) if sub_intent else {}
        for key, value in raw_intent.items():
            sub_intent = str(key).strip()
            if sub_intent:
                return self._intent_payload(sub_intent, self._normalize_keywords(value), "read")
        return {}

    def _intent_payload(
        self,
        sub_intent: str,
        keywords: list[str],
        intent_type: str,
    ) -> dict[str, Any]:
        """Return one normalized intent payload."""

        return {
            "sub_intent": sub_intent,
            "keywords": keywords,
            "intent_type": intent_type,
        }

    def _normalize_keywords(self, raw_keywords: Any) -> list[str]:
        """Return non-empty unique keyword strings in model order."""

        candidates = raw_keywords if isinstance(raw_keywords, list) else [raw_keywords]
        keywords: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            keyword = str(candidate or "").strip()
            if not keyword or keyword in seen:
                continue
            seen.add(keyword)
            keywords.append(keyword)
        return keywords

    def _normalize_intent_type(self, raw_intent_type: Any) -> str:
        """Normalize intent_type to read or write, defaulting unknown values to read."""

        intent_type = str(raw_intent_type or "").strip().lower()
        return intent_type if intent_type in {"read", "write"} else "read"

    def _keyword_query(self, intent: dict[str, Any]) -> str:
        """Return a keyword-search query that preserves sub-intent object context."""

        parts = [str(intent.get("sub_intent", "")).strip()]
        keywords = intent.get("keywords")
        if isinstance(keywords, list):
            parts.extend(str(keyword or "").strip() for keyword in keywords)
        elif keywords is not None:
            parts.append(str(keywords).strip())
        query_parts: list[str] = []
        seen: set[str] = set()
        for part in parts:
            if not part or part in seen:
                continue
            seen.add(part)
            query_parts.append(part)
        return " ".join(query_parts)

    async def _recall_candidates(
        self,
        *,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        trace_id: str,
    ) -> list[dict[str, Any]]:
        """Run recall paths and keep only timestamped candidates inside the time window."""

        vector = await self._shared_vector_for_intent(intent)
        cutoff = self._recall_cutoff()
        cutoff_iso = cutoff.isoformat()
        keyword_results, vector_results, prediction_results = await asyncio.gather(
            self._mongo_keyword_candidates(
                intent,
                user_id,
                session_id,
                trace_id=trace_id,
                since=cutoff_iso,
            ),
            self._milvus_fact_candidates(
                intent,
                user_id,
                session_id,
                trace_id=trace_id,
                vector=vector,
            ),
            self._milvus_prediction_candidates(
                intent,
                user_id,
                session_id,
                trace_id=trace_id,
                vector=vector,
            ),
        )
        candidates = self._filter_candidates_by_recall_window(
            [*keyword_results, *vector_results, *prediction_results],
            cutoff=cutoff,
        )
        return candidates

    async def _shared_vector_for_intent(self, intent: dict[str, Any]) -> list[float] | None:
        """Embed a sub-intent once when fact or prediction vector recall needs it."""

        if not (self._can_vector_search() or self._can_prediction_search()):
            return None
        try:
            return await self._embed_query(intent["sub_intent"])
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.intent_memory_recall.embedding_failed sub_intent=%s",
                intent.get("sub_intent", ""),
            )
            return None

    async def _mongo_keyword_candidates(
        self,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        *,
        trace_id: str,
        since: str,
    ) -> list[dict[str, Any]]:
        """Recall compressed fact memories from MongoDB using query and time filters."""

        started_at = time.perf_counter()
        if self._memory_store is None:
            self._log_recall_path(
                path="mongo",
                trace_id=trace_id,
                intent=intent,
                user_id=user_id,
                session_id=session_id,
                started_at=started_at,
                candidates=[],
                failed=False,
                disabled=True,
            )
            return []
        query = self._keyword_query(intent)
        try:
            reader = getattr(self._memory_store, "akeyword_search_compressed_memories", None)
            kwargs = {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": self._config.top_k,
            }
            if self._accepts_keyword(reader, "since"):
                kwargs["since"] = since
            if reader is not None:
                hits = await reader(**kwargs)
            else:
                sync_reader = self._memory_store.keyword_search_compressed_memories
                if self._accepts_keyword(sync_reader, "since"):
                    kwargs["since"] = since
                else:
                    kwargs.pop("since", None)
                hits = await asyncio.to_thread(
                    sync_reader,
                    **kwargs,
                )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.intent_memory_recall.mongo_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            hits = []
            failed = True
        else:
            failed = False
        results = [
            self._fact_candidate(hit, source="mongo_keyword", sub_intent=intent["sub_intent"])
            for hit in hits
        ]
        self._log_recall_path(
            path="mongo",
            trace_id=trace_id,
            intent=intent,
            user_id=user_id,
            session_id=session_id,
            started_at=started_at,
            candidates=results,
            failed=failed,
        )
        return results

    async def _milvus_fact_candidates(
        self,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        *,
        trace_id: str,
        vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Recall compressed fact memories from Milvus with the sub-intent embedding."""

        if not self._can_vector_search() or vector is None:
            self._log_recall_path(
                path="vector",
                trace_id=trace_id,
                intent=intent,
                user_id=user_id,
                session_id=session_id,
                started_at=time.perf_counter(),
                candidates=[],
                failed=False,
                disabled=True,
            )
            return []
        started_at = time.perf_counter()
        try:
            hits = await asyncio.to_thread(
                self._get_vector_store().search,
                vector=vector,
                user_id=user_id,
                session_id=session_id,
                top_k=self._config.top_k,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.intent_memory_recall.vector_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            hits = []
            failed = True
        else:
            failed = False
        results = [
            self._fact_candidate(hit, source="milvus_fact", sub_intent=intent["sub_intent"])
            for hit in hits
        ]
        self._log_recall_path(
            path="vector",
            trace_id=trace_id,
            intent=intent,
            user_id=user_id,
            session_id=session_id,
            started_at=started_at,
            candidates=results,
            failed=failed,
        )
        return results

    async def _milvus_prediction_candidates(
        self,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        *,
        trace_id: str,
        vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Recall fact-derived predictions from Milvus with the sub-intent embedding."""

        if not self._can_prediction_search() or vector is None:
            self._log_recall_path(
                path="prediction",
                trace_id=trace_id,
                intent=intent,
                user_id=user_id,
                session_id=session_id,
                started_at=time.perf_counter(),
                candidates=[],
                failed=False,
                disabled=True,
            )
            return []
        started_at = time.perf_counter()
        try:
            hits = await asyncio.to_thread(
                self._get_prediction_vector_store().search,
                vector=vector,
                user_id=user_id,
                session_id=session_id,
                top_k=self._config.top_k,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.intent_memory_recall.prediction_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            hits = []
            failed = True
        else:
            failed = False
        results = [
            self._prediction_candidate(
                hit,
                source="milvus_prediction",
                sub_intent=intent["sub_intent"],
            )
            for hit in hits
        ]
        self._log_recall_path(
            path="prediction",
            trace_id=trace_id,
            intent=intent,
            user_id=user_id,
            session_id=session_id,
            started_at=started_at,
            candidates=results,
            failed=failed,
        )
        return results

    def _log_recall_path(
        self,
        *,
        path: str,
        trace_id: str,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        started_at: float,
        candidates: list[dict[str, Any]],
        failed: bool,
        disabled: bool = False,
    ) -> None:
        """Emit one compact path-level recall diagnostics line when logging is enabled."""

        logger.info(
            (
                "agent.graph.intent_memory_recall.%s trace_id=%s session_id=%s "
                "user_id=%s sub_intent=%s elapsed_ms=%s candidates=%s failed=%s disabled=%s"
            ),
            path,
            trace_id,
            session_id,
            user_id,
            intent.get("sub_intent", ""),
            _elapsed_ms(started_at),
            len(candidates),
            failed,
            disabled,
        )

    def _can_vector_search(self) -> bool:
        """Return whether compressed fact vector recall has enough dependencies."""

        if self._vector_store is not None and self._embeddings is not None:
            return True
        return bool(self._agent_config is not None and self._agent_config.milvus.enabled)

    def _can_prediction_search(self) -> bool:
        """Return whether prediction vector recall has enough dependencies."""

        if self._prediction_vector_store is not None and self._embeddings is not None:
            return True
        if self._agent_config is None:
            return False
        return bool(
            self._agent_config.milvus.enabled
            and self._agent_config.memory.prediction.search_enabled
        )

    async def _embed_query(self, query: str) -> list[float]:
        """Embed one recall query and validate it against configured dimension."""

        embeddings = self._get_embeddings()
        vectors = await asyncio.to_thread(embeddings.embed_documents, [query])
        vector = vectors[0] if vectors else []
        dimension = self._embedding_dimension()
        if dimension is not None and len(vector) != dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {dimension}, got {len(vector)}"
            )
        return vector

    def _embedding_dimension(self) -> int | None:
        """Return the configured embedding dimension when available."""

        if self._agent_config is None:
            return None
        return self._agent_config.embedding.dimension

    def _get_embeddings(self) -> Any:
        """Return embeddings, building the configured client lazily."""

        if self._embeddings is None:
            if self._agent_config is None:
                raise RuntimeError("Agent config is required to build embeddings.")
            self._embeddings = _build_embeddings(self._agent_config)
        return self._embeddings

    def _get_vector_store(self) -> Any:
        """Return the Milvus compressed-memory store, building it lazily."""

        if self._vector_store is None:
            if self._agent_config is None:
                raise RuntimeError("Agent config is required to build Milvus memory search.")
            self._vector_store = MilvusMemorySearchStore.from_config(
                self._agent_config,
                dimension=self._agent_config.embedding.dimension,
            )
        return self._vector_store

    def _get_prediction_vector_store(self) -> Any:
        """Return the Milvus prediction store, building it lazily."""

        if self._prediction_vector_store is None:
            if self._agent_config is None:
                raise RuntimeError("Agent config is required to build Milvus prediction search.")
            self._prediction_vector_store = MilvusMemoryPredictionStore.from_config(
                self._agent_config,
                dimension=self._agent_config.embedding.dimension,
            )
        return self._prediction_vector_store

    def _fact_candidate(
        self,
        hit: dict[str, Any],
        *,
        source: str,
        sub_intent: str,
    ) -> dict[str, Any]:
        """Normalize one compressed fact hit and expose its generation timestamp."""

        summary = str(hit.get("summary", "")).strip()
        text = summary or str(hit.get("text", "")).strip()
        document_id = str(hit.get("document_id") or hit.get("_id") or hit.get("id") or "")
        candidate_id = document_id or f"fact:{self._normalized_text(text)}"
        generated_at = self._timestamp_text(
            hit.get("compressed_at") or hit.get("generated_at") or hit.get("created_at")
        )
        return {
            "id": candidate_id,
            "text": text,
            "kind": "fact",
            "source": source,
            "document_id": document_id,
            "source_fact_summary": "",
            "sub_intent": sub_intent,
            "generated_at": generated_at,
        }

    def _prediction_candidate(
        self,
        hit: dict[str, Any],
        *,
        source: str,
        sub_intent: str,
    ) -> dict[str, Any]:
        """Normalize one prediction hit with its generation timestamp and factual basis."""

        prediction = str(hit.get("prediction", "")).strip()
        rationale = str(hit.get("rationale", "")).strip()
        source_fact_summary = str(hit.get("source_fact_summary", "")).strip()
        prediction_id = str(hit.get("id") or hit.get("document_id") or "")
        generated_at = self._timestamp_text(hit.get("generated_at") or hit.get("compressed_at"))
        text = (
            f"{PREDICTION_NOTICE}\n"
            f"prediction: {prediction}\n"
            f"rationale: {rationale}\n"
            f"source_fact_summary: {source_fact_summary}"
        ).strip()
        return {
            "id": prediction_id or f"prediction:{self._normalized_text(text)}",
            "text": text,
            "kind": "prediction",
            "source": source,
            "document_id": prediction_id,
            "prediction": prediction,
            "rationale": rationale,
            "source_fact_summary": source_fact_summary,
            "sub_intent": sub_intent,
            "generated_at": generated_at,
        }

    def _recall_cutoff(self) -> datetime:
        """Return the oldest allowed generation time for fact and prediction recall."""

        return datetime.now(UTC) - timedelta(days=self._config.recall_lookback_days)

    def _filter_candidates_by_recall_window(
        self,
        candidates: list[dict[str, Any]],
        *,
        cutoff: datetime,
    ) -> list[dict[str, Any]]:
        """Drop recall candidates without valid timestamps or outside the lookback window."""

        kept: list[dict[str, Any]] = []
        for candidate in candidates:
            generated_at = self._parse_timestamp(candidate.get("generated_at"))
            if generated_at is None or generated_at < cutoff:
                continue
            kept.append(candidate)
        return kept

    def _timestamp_text(self, value: Any) -> str:
        """Return a normalized ISO timestamp string when the value is parseable."""

        timestamp = self._parse_timestamp(value)
        if timestamp is not None:
            return timestamp.isoformat()
        return str(value or "").strip()

    def _parse_timestamp(self, value: Any) -> datetime | None:
        """Parse stored generation timestamps, treating naive datetimes as UTC."""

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

        if callable_obj is None:
            return False
        try:
            parameters = inspect.signature(callable_obj).parameters
        except (TypeError, ValueError):
            return True
        return keyword in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )

    def _dedupe_fact_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate fact candidates while keeping prediction candidates separate."""

        deduped: list[dict[str, Any]] = []
        fact_keys: dict[str, dict[str, Any]] = {}
        for candidate in candidates:
            if candidate.get("kind") != "fact":
                deduped.append(candidate)
                continue
            key = self._fact_dedupe_key(candidate)
            existing = fact_keys.get(key)
            if existing is None:
                fact_keys[key] = candidate
                deduped.append(candidate)
                continue
            self._merge_fact_sources(existing, candidate)
        return deduped

    def _fact_dedupe_key(self, candidate: dict[str, Any]) -> str:
        """Return the document-id or normalized-text key for fact dedupe."""

        document_id = str(candidate.get("document_id", "")).strip()
        if document_id:
            return f"document:{document_id}"
        return f"text:{self._normalized_text(candidate.get('text', ''))}"

    def _merge_fact_sources(
        self,
        existing: dict[str, Any],
        candidate: dict[str, Any],
    ) -> None:
        """Merge a duplicate fact candidate's source label into the first candidate."""

        source = str(candidate.get("source", "")).strip()
        existing_source = str(existing.get("source", "")).strip()
        if source and source not in {item.strip() for item in existing_source.split(",")}:
            existing["source"] = f"{existing_source},{source}" if existing_source else source

    def _normalized_text(self, value: Any) -> str:
        """Return lowercase whitespace-normalized text for fallback identity keys."""

        return " ".join(str(value or "").lower().split())

    async def _rank_and_compress_groups(
        self,
        groups: list[_IntentRecallCandidates],
        *,
        current_user_input: str = "",
        rewritten_query: Any = "",
    ) -> list[list[dict[str, Any]]]:
        """Batch filter, rank, and compress groups, falling back when rerank is unsafe."""

        if not groups:
            return []
        total_candidates = sum(len(group.candidates) for group in groups)
        if total_candidates == 0:
            return [[] for _ in groups]
        if (
            not self._config.rerank_enabled
            or not self._config.is_model_configured()
        ):
            return self._fallback_ranked_groups(
                groups,
                current_user_input=current_user_input,
                rewritten_query=str(rewritten_query or "").strip(),
            )
        prompt = self._batch_rank_prompt(
            groups,
            current_user_input=current_user_input,
            rewritten_query=str(rewritten_query or "").strip(),
        )
        if len(prompt) > self._config.context_window:
            logger.warning(
                "agent.graph.intent_memory_recall.rank_prompt_too_large "
                "prompt_chars=%s context_window=%s",
                len(prompt),
                self._config.context_window,
            )
            return self._fallback_ranked_groups(
                groups,
                current_user_input=current_user_input,
                rewritten_query=str(rewritten_query or "").strip(),
            )
        try:
            response = await self._get_model().ainvoke(
                [
                    SystemMessage(content=self._system_prompt()),
                    HumanMessage(content=prompt),
                ]
            )
            selected = self._parse_batch_rank_response(self._message_content(response), groups)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.intent_memory_recall.rank_failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._fallback_ranked_groups(
                groups,
                current_user_input=current_user_input,
                rewritten_query=str(rewritten_query or "").strip(),
            )
        return [items[: self._config.top_k] for items in selected]

    def _fallback_ranked_groups(
        self,
        groups: list[_IntentRecallCandidates],
        *,
        current_user_input: str = "",
        rewritten_query: str = "",
    ) -> list[list[dict[str, Any]]]:
        """Return only lexically relevant candidates when LLM rerank is unavailable."""

        query_tokens = self._query_tokens(f"{current_user_input} {rewritten_query}")
        ranked_groups: list[list[dict[str, Any]]] = []
        for group in groups:
            intent_tokens = self._query_tokens(self._keyword_query(group.intent))
            relevant = [
                candidate
                for candidate in group.candidates
                if self._candidate_has_overlap(candidate, query_tokens | intent_tokens)
            ]
            ranked_groups.append(relevant[: self._config.top_k])
        return ranked_groups

    def _candidate_has_overlap(
        self,
        candidate: dict[str, Any],
        query_tokens: set[str],
    ) -> bool:
        """Return whether a candidate directly overlaps current-turn query tokens."""

        if not query_tokens:
            return False
        candidate_text = " ".join(
            str(candidate.get(field_name, "")).strip()
            for field_name in (
                "text",
                "prediction",
                "rationale",
                "source_fact_summary",
            )
        )
        return bool(self._query_tokens(candidate_text).intersection(query_tokens))

    def _query_tokens(self, text: str) -> set[str]:
        """Extract coarse Chinese, English, and numeric tokens for fallback filtering."""

        tokens: set[str] = set()
        for token in _QUERY_TOKEN_PATTERN.findall(str(text or "")):
            normalized = token.lower()
            if re.fullmatch(r"[\u4e00-\u9fff]+", normalized):
                tokens.update(self._chinese_overlap_tokens(normalized))
            else:
                tokens.add(normalized)
        return tokens

    def _chinese_overlap_tokens(self, text: str) -> set[str]:
        """Return Chinese bigrams so common single characters do not dominate matching."""

        if len(text) <= 2:
            return {text}
        return {text[index : index + 2] for index in range(len(text) - 1)}

    def _get_model(self) -> Any:
        """Return the rerank model, creating the default OpenAI-compatible client once."""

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

    def _truncate_prompt(self, prompt: str) -> str:
        """Limit rerank input by the configured character-based context window."""

        if len(prompt) <= self._config.context_window:
            return prompt
        return prompt[: self._config.context_window]

    def _rank_prompt(
        self,
        intent: dict[str, Any],
        candidates: list[dict[str, Any]],
        *,
        current_user_input: str = "",
        rewritten_query: str = "",
    ) -> str:
        """Return centralized memory recall rank prompt text for legacy callers."""

        return render_intent_memory_recall_rank_prompt(
            intent=intent,
            candidates=candidates,
            top_k=self._config.top_k,
            current_user_input=current_user_input,
            rewritten_query=rewritten_query,
        ).text

    def _batch_rank_prompt(
        self,
        groups: list[_IntentRecallCandidates],
        *,
        current_user_input: str = "",
        rewritten_query: str = "",
    ) -> str:
        """Return centralized batch recall rank prompt text."""

        return render_intent_memory_recall_batch_rank_prompt(
            intent_groups=[
                {
                    "intent": group.intent,
                    "candidates": group.candidates,
                }
                for group in groups
            ],
            top_k=self._config.top_k,
            current_user_input=current_user_input,
            rewritten_query=rewritten_query,
        ).text

    def _system_prompt(self) -> str:
        """Return centralized node 6 rerank system prompt text for legacy callers."""

        return render_intent_memory_recall_system_prompt().text

    def _parse_rank_response(
        self,
        content: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Parse LLM rank JSON and copy selected candidates with optional compressed text."""

        parsed = json.loads(content)
        raw_results = parsed.get("results") if isinstance(parsed, dict) else parsed
        if not isinstance(raw_results, list):
            raise ValueError("Intent memory recall rank response must contain a results array.")
        by_id = {str(candidate.get("id")): candidate for candidate in candidates}
        selected: list[dict[str, Any]] = []
        for raw_result in raw_results:
            if not isinstance(raw_result, dict):
                continue
            candidate_id = str(raw_result.get("id", "")).strip()
            candidate = by_id.get(candidate_id)
            if candidate is None:
                continue
            selected_candidate = dict(candidate)
            compressed_text = str(raw_result.get("text", "")).strip()
            if compressed_text:
                selected_candidate["text"] = compressed_text
            selected.append(selected_candidate)
        if raw_results and not selected:
            raise ValueError("Intent memory recall rank response did not select known ids.")
        return selected

    def _parse_batch_rank_response(
        self,
        content: str,
        groups: list[_IntentRecallCandidates],
    ) -> list[list[dict[str, Any]]]:
        """Parse one batch rank JSON response into selected candidates per intent."""

        parsed = json.loads(content)
        raw_groups = parsed.get("intents") if isinstance(parsed, dict) else parsed
        if not isinstance(raw_groups, list):
            raise ValueError("Batch recall rank response must contain an intents array.")
        expected_indexes = set(range(len(groups)))
        seen_indexes: set[int] = set()
        selected_by_index: list[list[dict[str, Any]]] = [[] for _ in groups]
        for raw_group in raw_groups:
            if not isinstance(raw_group, dict):
                continue
            intent_index = self._rank_intent_index(raw_group.get("intent_index"))
            if intent_index not in expected_indexes:
                continue
            seen_indexes.add(intent_index)
            raw_results = raw_group.get("results", [])
            if not isinstance(raw_results, list):
                raise ValueError("Batch recall rank group results must be a list.")
            selected_by_index[intent_index] = self._parse_rank_results_for_group(
                raw_results,
                groups[intent_index].candidates,
            )
        if seen_indexes != expected_indexes:
            raise ValueError("Batch recall rank response omitted one or more intent groups.")
        return selected_by_index

    def _rank_intent_index(self, raw_index: Any) -> int:
        """Normalize a batch rank intent_index value."""

        if isinstance(raw_index, bool):
            return -1
        try:
            return int(raw_index)
        except (TypeError, ValueError):
            return -1

    def _parse_rank_results_for_group(
        self,
        raw_results: list[Any],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Copy selected candidates for one batch response group."""

        by_id = {str(candidate.get("id")): candidate for candidate in candidates}
        selected: list[dict[str, Any]] = []
        for raw_result in raw_results:
            if not isinstance(raw_result, dict):
                continue
            candidate_id = str(raw_result.get("id", "")).strip()
            candidate = by_id.get(candidate_id)
            if candidate is None:
                continue
            selected_candidate = dict(candidate)
            compressed_text = str(raw_result.get("text", "")).strip()
            if compressed_text:
                selected_candidate["text"] = compressed_text
            selected.append(selected_candidate)
        if raw_results and not selected:
            raise ValueError("Batch recall rank response did not select known ids.")
        return selected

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

    def _latest_user_input(self, state: dict[str, Any]) -> str:
        """Return the latest user message text used as rerank relevance context."""

        messages = state.get("messages")
        if not isinstance(messages, list):
            return ""
        for message in reversed(messages):
            role = ""
            content: Any = ""
            if isinstance(message, dict):
                role = str(message.get("role", "")).strip().lower()
                content = message.get("content", "")
            else:
                role = str(getattr(message, "role", getattr(message, "type", ""))).lower()
                content = getattr(message, "content", "")
            if role in {"user", "human"}:
                return self._content_to_text(content).strip()
        return ""

    def _content_to_text(self, content: Any) -> str:
        """Render message content into plain text for rerank relevance context."""

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(parts)
        if content is None:
            return ""
        return str(content)

    def _result_payload(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Return the compact public state payload for one selected recall result."""

        payload = {
            "text": str(candidate.get("text", "")),
            "kind": str(candidate.get("kind", "fact")),
            "source": str(candidate.get("source", "")),
            "document_id": str(candidate.get("document_id", "")),
            "source_fact_summary": str(candidate.get("source_fact_summary", "")),
            "generated_at": str(candidate.get("generated_at", "")),
        }
        if candidate.get("kind") == "prediction":
            payload["prediction"] = str(candidate.get("prediction", ""))
            payload["rationale"] = str(candidate.get("rationale", ""))
        return payload


def _elapsed_ms(started_at: float) -> int:
    """Return whole milliseconds elapsed since a monotonic start time."""

    return max(0, int((time.perf_counter() - started_at) * 1000))
