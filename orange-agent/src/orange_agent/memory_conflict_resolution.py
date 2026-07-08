"""Best-effort conflict resolution for compressed fact and prediction memories."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.llm_tasks.runner import LlmTaskContext, LlmTaskOptions, LlmTaskRunner
from orange_agent.memory_compression import _build_chat_model, _build_embeddings
from orange_agent.prompts.memory import render_memory_conflict_resolution_prompt

logger = logging.getLogger("orange_agent")

CONFLICT_ACTION_SUPERSEDED = "superseded"
CONFLICT_ACTION_CONTRADICTS = "contradicts"
CONFLICT_ACTION_DUPLICATE = "duplicate"
CONFLICT_ACTION_CONSISTENT = "consistent"
CONFLICT_ACTION_UNRELATED = "unrelated"
CONFLICT_ACTION_UNCERTAIN = "uncertain"

_DELETE_TRIGGER_ACTIONS = {CONFLICT_ACTION_SUPERSEDED, CONFLICT_ACTION_CONTRADICTS}
_VALID_ACTIONS = {
    CONFLICT_ACTION_SUPERSEDED,
    CONFLICT_ACTION_CONTRADICTS,
    CONFLICT_ACTION_DUPLICATE,
    CONFLICT_ACTION_CONSISTENT,
    CONFLICT_ACTION_UNRELATED,
    CONFLICT_ACTION_UNCERTAIN,
}


@dataclass(frozen=True)
class ConflictDecision:
    """Normalized resolver decision for one current/historical item pair."""

    current_id: str
    historical_id: str
    action: str
    reason: str

    @property
    def should_delete(self) -> bool:
        """Return whether this decision should trigger conflict removal."""

        return self.action in _DELETE_TRIGGER_ACTIONS


@dataclass(frozen=True)
class ConflictResolution:
    """Normalized decisions together with the candidates that were inspected."""

    decisions: list[ConflictDecision]
    historical_candidates: list[dict[str, Any]]


class MemoryConflictResolver:
    """Resolve write-side conflicts between new and historical memory records."""

    @classmethod
    def from_agent(cls, agent: Any) -> MemoryConflictResolver | None:
        """Build a resolver when memory conflict handling is enabled for the agent."""

        if (
            not agent.config.memory.enabled
            or not agent.config.memory.conflict_resolution.enabled
            or agent.memory_store is None
        ):
            return None
        return cls(
            config=agent.config,
            memory_store=agent.memory_store,
            lazy_dependencies=True,
        )

    def __init__(
        self,
        *,
        config: AgentConfig,
        chat_model: Any | None = None,
        embeddings: Any | None = None,
        fact_vector_store: Any | None = None,
        prediction_vector_store: Any | None = None,
        memory_store: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Store dependencies for best-effort conflict detection and cleanup."""

        self._config = config
        self._chat_model = chat_model
        self._embeddings = embeddings
        self._fact_vector_store = fact_vector_store
        self._prediction_vector_store = prediction_vector_store
        self._memory_store = memory_store
        self._lazy_dependencies = lazy_dependencies

    async def resolve_fact_conflicts(self, fact: dict[str, Any]) -> ConflictResolution:
        """Resolve conflicts for one new compressed fact against historical facts."""

        if not self._config.memory.conflict_resolution.enabled:
            return ConflictResolution(decisions=[], historical_candidates=[])
        candidates = await self._fact_candidates(fact)
        decisions = await self._decide_conflicts(
            kind="fact",
            current_items=[fact],
            historical_candidates=candidates,
        )
        return ConflictResolution(
            decisions=self._normalize_fact_decisions(decisions, candidates),
            historical_candidates=candidates,
        )

    async def resolve_prediction_conflicts(
        self,
        fact: dict[str, Any],
        prediction_items: list[dict[str, Any]],
    ) -> ConflictResolution:
        """Resolve conflicts for one batch of generated predictions."""

        if not self._config.memory.conflict_resolution.enabled:
            return ConflictResolution(decisions=[], historical_candidates=[])
        current_items = [item for item in prediction_items if isinstance(item, dict)]
        if not current_items:
            return ConflictResolution(decisions=[], historical_candidates=[])
        candidates = await self._prediction_candidates(fact)
        decisions = await self._decide_conflicts(
            kind="prediction",
            current_items=current_items,
            historical_candidates=candidates,
        )
        return ConflictResolution(decisions=decisions, historical_candidates=candidates)

    async def fact_candidates(self, fact: dict[str, Any]) -> list[dict[str, Any]]:
        """Return historical fact candidates without asking the LLM."""

        return await self._fact_candidates(fact)

    async def prediction_candidates(self, fact: dict[str, Any]) -> list[dict[str, Any]]:
        """Return historical prediction candidates without asking the LLM."""

        return await self._prediction_candidates(fact)

    async def delete_fact_history(
        self,
        decisions: list[ConflictDecision],
        *,
        replaced_by_document_id: str,
    ) -> None:
        """Best-effort evict historical fact records and their related predictions."""

        await self._delete_fact_history(
            decisions=decisions,
            replaced_by_document_id=replaced_by_document_id,
        )

    async def delete_prediction_history(self, ids: list[str]) -> None:
        """Best-effort delete historical prediction records."""

        await self._delete_prediction_history(ids)

    async def _fact_candidates(self, fact: dict[str, Any]) -> list[dict[str, Any]]:
        """Collect historical fact candidates for one new compressed fact."""

        if not self._config.milvus.enabled:
            return []
        vector = await self._query_vector(self._fact_text(fact))
        store = self._get_fact_vector_store()
        hits = await asyncio.to_thread(
            store.search,
            vector=vector,
            user_id=str(fact.get("user_id", "")),
            top_k=self._config.memory.conflict_resolution.fact_top_k,
        )
        return [hit for hit in hits if isinstance(hit, dict)]

    async def _prediction_candidates(self, fact: dict[str, Any]) -> list[dict[str, Any]]:
        """Collect historical prediction candidates for one fact."""

        if not self._config.milvus.enabled or not self._config.memory.prediction.search_enabled:
            return []
        vector = await self._query_vector(self._fact_text(fact))
        store = self._get_prediction_vector_store()
        hits = await asyncio.to_thread(
            store.search,
            vector=vector,
            user_id=str(fact.get("user_id", "")),
            session_id=str(fact.get("session_id", "")),
            top_k=self._config.memory.conflict_resolution.prediction_top_k,
        )
        return [hit for hit in hits if isinstance(hit, dict)]

    async def _decide_conflicts(
        self,
        *,
        kind: str,
        current_items: list[dict[str, Any]],
        historical_candidates: list[dict[str, Any]],
    ) -> list[ConflictDecision]:
        """Ask the task runner for strict conflict decisions and normalize the result."""

        chat_model = self._chat_model
        if chat_model is None and self._lazy_dependencies:
            chat_model = _build_chat_model(self._config)
            self._chat_model = chat_model
        result = await LlmTaskRunner(chat_model).ainvoke_json(
            prompt=render_memory_conflict_resolution_prompt(
                kind=kind,
                current_items=current_items,
                historical_candidates=historical_candidates,
            ).text,
            options=LlmTaskOptions(
                name=f"memory_conflict_resolution_{kind}",
                timeout_seconds=self._config.memory.conflict_resolution.llm_timeout_seconds,
                retry_attempts=1,
                repair_json=True,
            ),
            context=LlmTaskContext(),
            validator=lambda parsed: parsed,
            fallback=lambda exc: {"decisions": []},
        )
        parsed = result.value
        raw_decisions = parsed.get("decisions")
        if result.used_fallback or not isinstance(raw_decisions, list):
            return []
        decisions: list[ConflictDecision] = []
        for item in raw_decisions:
            decision = self._normalize_decision(item)
            if decision is not None:
                decisions.append(decision)
        return decisions

    def _normalize_decision(self, item: Any) -> ConflictDecision | None:
        """Normalize one model decision and reject invalid actions."""

        if not isinstance(item, dict):
            return None
        current_id = str(item.get("current_id", "")).strip()
        historical_id = str(item.get("historical_id", "")).strip()
        action = str(item.get("action", "")).strip().lower()
        reason = str(item.get("reason", "")).strip()
        if not current_id or not historical_id or action not in _VALID_ACTIONS:
            return None
        return ConflictDecision(
            current_id=current_id,
            historical_id=historical_id,
            action=action,
            reason=reason,
        )

    async def _query_vector(self, text: str) -> list[float]:
        """Embed one text and validate the configured vector dimension."""

        embeddings = self._embeddings
        if embeddings is None and self._lazy_dependencies:
            embeddings = _build_embeddings(self._config)
            self._embeddings = embeddings
        if embeddings is None:
            raise RuntimeError("Embeddings are required for memory conflict resolution.")
        vectors = await asyncio.to_thread(embeddings.embed_documents, [text])
        vector = vectors[0] if vectors else []
        if len(vector) != self._config.embedding.dimension:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"expected {self._config.embedding.dimension}, got {len(vector)}"
            )
        return vector

    def _get_fact_vector_store(self) -> Any:
        """Return the fact vector store, creating it lazily when configured."""

        if self._fact_vector_store is None and self._lazy_dependencies:
            from orange_agent.memory_compression import MilvusMemoryVectorStore

            self._fact_vector_store = MilvusMemoryVectorStore.from_config(
                self._config.milvus,
                dimension=self._config.embedding.dimension,
            )
        if self._fact_vector_store is None:
            raise RuntimeError("Milvus fact vector store is required for conflict resolution.")
        return self._fact_vector_store

    def _get_prediction_vector_store(self) -> Any:
        """Return the prediction vector store, creating it lazily when configured."""

        if self._prediction_vector_store is None and self._lazy_dependencies:
            from orange_agent.memory_prediction import MilvusMemoryPredictionStore

            self._prediction_vector_store = MilvusMemoryPredictionStore.from_config(
                self._config,
                dimension=self._config.embedding.dimension,
            )
        if self._prediction_vector_store is None:
            raise RuntimeError(
                "Milvus prediction vector store is required for conflict resolution."
            )
        return self._prediction_vector_store

    @staticmethod
    def _fact_text(fact: dict[str, Any]) -> str:
        """Render a compressed fact into a comparison text blob."""

        return "\n".join(
            [
                str(fact.get("topic", "")),
                str(fact.get("title", "")),
                " ".join(
                    str(keyword)
                    for keyword in fact.get("keywords", [])
                    if str(keyword).strip()
                ),
                str(fact.get("summary", "")),
            ]
        )

    async def _delete_fact_history(
        self,
        *,
        decisions: list[ConflictDecision],
        replaced_by_document_id: str,
    ) -> None:
        """Evict historical facts in MongoDB and delete their Milvus vectors best effort."""

        if not decisions:
            return
        reason = _combine_eviction_reason(decisions)
        document_ids = conflict_target_ids(decisions)
        if not document_ids:
            return
        evicted_docs: list[dict[str, Any]] = []
        try:
            if self._memory_store is not None:
                evicted_docs = await asyncio.to_thread(
                    self._memory_store.evict_compressed_memories,
                    document_ids,
                    replaced_by_document_id,
                    reason,
                )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.conflict.fact_soft_delete_failed document_ids=%s",
                document_ids,
            )
        try:
            store = self._get_fact_vector_store()
            await asyncio.to_thread(store.delete_by_document_ids, document_ids)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.conflict.fact_vector_delete_failed document_ids=%s",
                document_ids,
            )
        vector_ids = [
            str(document.get("vector_id", "")).strip()
            for document in evicted_docs
            if isinstance(document, dict) and str(document.get("vector_id", "")).strip()
        ]
        if vector_ids:
            try:
                prediction_store = self._get_prediction_vector_store()
                await asyncio.to_thread(
                    prediction_store.delete_by_source_fact,
                    document_ids,
                    vector_ids,
                )
            except Exception:  # noqa: BLE001
                logger.exception(
                    "agent.memory.conflict.prediction_cascade_delete_failed document_ids=%s",
                    document_ids,
                )

    def _normalize_fact_decisions(
        self,
        decisions: list[ConflictDecision],
        candidates: list[dict[str, Any]],
    ) -> list[ConflictDecision]:
        """Normalize fact decisions to the candidate document ids that are actually deletable."""

        if not decisions or not candidates:
            return decisions
        candidates_by_id = {}
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            candidate_id = str(candidate.get("id") or "").strip()
            document_id = str(candidate.get("document_id") or candidate.get("_id") or "").strip()
            if candidate_id and document_id:
                candidates_by_id[candidate_id] = document_id
        if not candidates_by_id:
            return decisions
        normalized: list[ConflictDecision] = []
        for decision in decisions:
            normalized.append(
                ConflictDecision(
                    current_id=decision.current_id,
                    historical_id=candidates_by_id.get(
                        decision.historical_id,
                        decision.historical_id,
                    ),
                    action=decision.action,
                    reason=decision.reason,
                )
            )
        return normalized

    async def _delete_prediction_history(self, ids: list[str]) -> None:
        """Delete historical prediction rows by vector ids."""

        unique_ids = [str(item).strip() for item in ids if str(item).strip()]
        if not unique_ids:
            return
        try:
            store = self._get_prediction_vector_store()
            await asyncio.to_thread(store.delete_by_ids, unique_ids)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.conflict.prediction_delete_failed ids=%s",
                unique_ids,
            )


def conflict_target_ids(decisions: list[ConflictDecision]) -> list[str]:
    """Return unique historical ids that should be removed or evicted."""

    ids: list[str] = []
    for decision in decisions:
        if decision.should_delete and decision.historical_id not in ids:
            ids.append(decision.historical_id)
    return ids


def _combine_eviction_reason(decisions: list[ConflictDecision]) -> str:
    """Combine one or more conflict reasons into a compact eviction note."""

    reasons: list[str] = []
    for decision in decisions:
        if not decision.should_delete:
            continue
        text = f"{decision.action}: {decision.reason}".strip(": ")
        if text not in reasons:
            reasons.append(text)
    return "; ".join(reasons) or "conflict_resolution"
