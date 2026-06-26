"""Recall and rerank user memories for each structured sub-intent."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import AgentConfig, IntentMemoryRecallNodeConfig
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.memory_compression import _build_embeddings
from orange_agent.memory_prediction import PREDICTION_NOTICE, MilvusMemoryPredictionStore
from orange_agent.memory_search import MilvusMemorySearchStore
from orange_agent.prompts.graph_nodes import (
    render_intent_memory_recall_rank_prompt,
    render_intent_memory_recall_system_prompt,
)

logger = logging.getLogger("orange_agent")

INTENT_MEMORY_RECALL_STATE_KEY = "intent_memory_recall_result"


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
        intents = self._normalize_intents(state.get(INTENT_SPLIT_STATE_KEY))
        if not user_id or not session_id or not intents:
            return {INTENT_MEMORY_RECALL_STATE_KEY: []}

        semaphore = asyncio.Semaphore(self._config.max_concurrency)
        recalled = await asyncio.gather(
            *[
                self._recall_one_intent(
                    intent=intent,
                    user_id=user_id,
                    session_id=session_id,
                    semaphore=semaphore,
                )
                for intent in intents
            ]
        )
        return {INTENT_MEMORY_RECALL_STATE_KEY: list(recalled)}

    async def _recall_one_intent(
        self,
        *,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        semaphore: asyncio.Semaphore,
    ) -> dict[str, Any]:
        """Recall, dedupe, rerank, and compact results for one normalized sub-intent."""

        async with semaphore:
            candidates = await self._recall_candidates(
                intent=intent,
                user_id=user_id,
                session_id=session_id,
            )
            deduped = self._dedupe_fact_candidates(candidates)
            selected = await self._rank_and_compress(intent=intent, candidates=deduped)
            return {
                "sub_intent": intent["sub_intent"],
                "intent_type": intent["intent_type"],
                "results": [self._result_payload(candidate) for candidate in selected],
            }

    def _normalize_intents(self, raw_intents: Any) -> list[dict[str, Any]]:
        """Normalize node 5 output, including the legacy single-key dictionary shape."""

        if not isinstance(raw_intents, list):
            return []
        intents: list[dict[str, Any]] = []
        for raw_intent in raw_intents:
            intent = self._normalize_intent(raw_intent)
            if intent:
                intents.append(intent)
        return intents

    def _memory_route_mode(self, state: dict[str, Any]) -> str:
        """Return full_recall by default so legacy state keeps existing recall behavior."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return "full_recall"
        mode = str(route.get("mode", "")).strip()
        return mode or "full_recall"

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

    async def _recall_candidates(
        self,
        *,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
    ) -> list[dict[str, Any]]:
        """Run Mongo keyword, Milvus fact, and Milvus prediction recall for one intent."""

        vector = await self._shared_vector_for_intent(intent)
        keyword_results, vector_results, prediction_results = await asyncio.gather(
            self._mongo_keyword_candidates(intent, user_id, session_id),
            self._milvus_fact_candidates(intent, user_id, session_id, vector=vector),
            self._milvus_prediction_candidates(intent, user_id, session_id, vector=vector),
        )
        return [*keyword_results, *vector_results, *prediction_results]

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
    ) -> list[dict[str, Any]]:
        """Recall compressed fact memories from MongoDB using keywords or sub-intent text."""

        if self._memory_store is None:
            return []
        query = " ".join(intent["keywords"]) if intent["keywords"] else intent["sub_intent"]
        try:
            reader = getattr(self._memory_store, "akeyword_search_compressed_memories", None)
            if reader is not None:
                hits = await reader(
                    user_id=user_id,
                    session_id=session_id,
                    query=query,
                    top_k=self._config.top_k,
                )
            else:
                hits = await asyncio.to_thread(
                    self._memory_store.keyword_search_compressed_memories,
                    user_id=user_id,
                    session_id=session_id,
                    query=query,
                    top_k=self._config.top_k,
                )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.intent_memory_recall.mongo_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return []
        return [
            self._fact_candidate(hit, source="mongo_keyword", sub_intent=intent["sub_intent"])
            for hit in hits
        ]

    async def _milvus_fact_candidates(
        self,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        *,
        vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Recall compressed fact memories from Milvus with the sub-intent embedding."""

        if not self._can_vector_search() or vector is None:
            return []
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
            return []
        return [
            self._fact_candidate(hit, source="milvus_fact", sub_intent=intent["sub_intent"])
            for hit in hits
        ]

    async def _milvus_prediction_candidates(
        self,
        intent: dict[str, Any],
        user_id: str,
        session_id: str,
        *,
        vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Recall fact-derived predictions from Milvus with the sub-intent embedding."""

        if not self._can_prediction_search() or vector is None:
            return []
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
            return []
        return [
            self._prediction_candidate(
                hit,
                source="milvus_prediction",
                sub_intent=intent["sub_intent"],
            )
            for hit in hits
        ]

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
        """Normalize one compressed fact hit into a rerank candidate."""

        summary = str(hit.get("summary", "")).strip()
        text = summary or str(hit.get("text", "")).strip()
        document_id = str(hit.get("document_id") or hit.get("_id") or hit.get("id") or "")
        candidate_id = document_id or f"fact:{self._normalized_text(text)}"
        return {
            "id": candidate_id,
            "text": text,
            "kind": "fact",
            "source": source,
            "document_id": document_id,
            "source_fact_summary": "",
            "sub_intent": sub_intent,
        }

    def _prediction_candidate(
        self,
        hit: dict[str, Any],
        *,
        source: str,
        sub_intent: str,
    ) -> dict[str, Any]:
        """Normalize one prediction hit and include its factual basis in text."""

        prediction = str(hit.get("prediction", "")).strip()
        rationale = str(hit.get("rationale", "")).strip()
        source_fact_summary = str(hit.get("source_fact_summary", "")).strip()
        prediction_id = str(hit.get("id") or hit.get("document_id") or "")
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
        }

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

    async def _rank_and_compress(
        self,
        *,
        intent: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Use the node LLM to select and compress candidates, falling back on failures."""

        if not candidates:
            return []
        if not self._config.is_model_configured():
            return candidates[: self._config.top_k]
        try:
            response = await self._get_model().ainvoke(
                [
                    SystemMessage(content=self._system_prompt()),
                    HumanMessage(
                        content=self._truncate_prompt(self._rank_prompt(intent, candidates))
                    ),
                ]
            )
            selected = self._parse_rank_response(self._message_content(response), candidates)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.intent_memory_recall.rank_failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return candidates[: self._config.top_k]
        return selected[: self._config.top_k]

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

    def _rank_prompt(self, intent: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
        """Return centralized memory recall rank prompt text for legacy callers."""

        return render_intent_memory_recall_rank_prompt(
            intent=intent,
            candidates=candidates,
            top_k=self._config.top_k,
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

    def _result_payload(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Return the compact public state payload for one selected recall result."""

        payload = {
            "text": str(candidate.get("text", "")),
            "kind": str(candidate.get("kind", "fact")),
            "source": str(candidate.get("source", "")),
            "document_id": str(candidate.get("document_id", "")),
            "source_fact_summary": str(candidate.get("source_fact_summary", "")),
        }
        if candidate.get("kind") == "prediction":
            payload["prediction"] = str(candidate.get("prediction", ""))
            payload["rationale"] = str(candidate.get("rationale", ""))
        return payload
