"""DeepAgents-visible historical compressed-memory search tool."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from orange_agent.config import AgentConfig
from orange_agent.memory_compression import (
    _build_chat_model,
    _build_embeddings,
    _invoke_json,
)
from orange_agent.memory_prediction import PREDICTION_NOTICE, MilvusMemoryPredictionStore
from orange_agent.milvus_normalization import (
    _escape_filter_value,
    _normalize_search_results,
)
from orange_agent.prompts.graph_nodes import render_memory_search_candidate_payload
from orange_agent.prompts.memory import (
    render_memory_search_rewrite_prompt,
    render_memory_search_selection_prompt,
)
from orange_agent.pseudo_tool_text import strip_pseudo_tool_calls_from_text

logger = logging.getLogger("orange_agent")

MEMORY_SEARCH_TOOL_NAME = "memory_search"
MEMORY_SEARCH_RESULT_INSTRUCTION = (
    "Use these memories as background context. Do not quote this JSON or expose internal "
    "search metadata."
)
MEMORY_SEARCH_MISSING_IDENTITY_INSTRUCTION = (
    "Historical memory search was skipped because the runtime user identity was missing. "
    "Continue answering from the current conversation context instead of retrying this "
    "tool with guessed identity fields."
)
MEMORY_SEARCH_PUBLIC_PREDICTION_NOTICE = (
    "当前信息非事实内容，是基于某条事实的预测。请结合相关事实记忆作为证据辅助判断，"
    "不要把预测当成已确认事实。"
)


def _log_memory_search_debug(config: AgentConfig, message: str, *args: Any) -> None:
    """Write memory search success diagnostics only when runtime debug is enabled."""

    if config.runtime.deepagents_event_debug:
        logger.info(message, *args)


@dataclass(frozen=True)
class SearchContext:
    """Runtime identity used to scope historical memory retrieval."""

    user_id: str
    session_id: str
    trace_id: str


def _require_runtime_user_id(runtime: Any | None) -> str:
    """Return a stripped runtime user ID or fail before any memory lookup starts."""

    user_id = _runtime_value(runtime, "user_id")
    if not user_id.strip():
        raise RuntimeError("user_id is required for memory search.")
    return user_id.strip()


class QueryRewriter:
    """Rewrite user input into explicit memory search subqueries."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        chat_model: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Create a query rewriter with optional lazy chat-model construction."""

        self._config = config
        self._chat_model = chat_model
        self._lazy_dependencies = lazy_dependencies

    async def rewrite(
        self,
        *,
        query: str,
        recent_turns: list[dict[str, Any]],
        pending_turns: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return strict rewrite JSON, falling back to the raw query on failures."""

        max_subqueries = self._config.memory.search.max_subqueries
        try:
            parsed = await asyncio.to_thread(
                _invoke_json,
                self._get_chat_model(),
                _rewrite_prompt(
                    query=query,
                    recent_turns=recent_turns,
                    pending_turns=pending_turns,
                    max_subqueries=max_subqueries,
                ),
            )
            return _normalize_rewrite(parsed, query, max_subqueries)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.search.rewrite_failed query_chars=%s query_preview=\"%s\"",
                len(query),
                _preview(query),
            )
            return _fallback_rewrite(query)

    def _get_chat_model(self) -> Any:
        """Return the chat model used for rewrite calls."""

        if self._chat_model is None and self._lazy_dependencies:
            self._chat_model = _build_chat_model(self._config)
        if self._chat_model is None:
            raise RuntimeError("Chat model is required for memory search query rewrite.")
        return self._chat_model


class MemorySearchTool:
    """Search compressed cross-session user memories through MongoDB and Milvus."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        short_term_queue: Any | None = None,
        query_rewriter: QueryRewriter | None = None,
        chat_model: Any | None = None,
        embeddings: Any | None = None,
        vector_store: Any | None = None,
        prediction_vector_store: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Create a memory search tool with optional injected test dependencies."""

        self._config = config
        self._memory_store = memory_store
        self._short_term_queue = short_term_queue
        self._query_rewriter = query_rewriter or QueryRewriter(
            config=config,
            chat_model=chat_model,
            lazy_dependencies=lazy_dependencies,
        )
        self._chat_model = chat_model
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._prediction_vector_store = prediction_vector_store
        self._lazy_dependencies = lazy_dependencies

    @classmethod
    def from_agent(cls, agent: Any) -> MemorySearchTool:
        """Build a memory search tool from an AgentHandle."""

        return cls(
            config=agent.config,
            memory_store=agent.memory_store,
            short_term_queue=agent.short_term_queue,
            lazy_dependencies=True,
        )

    def as_tool(self) -> Any:
        """Return the LangChain structured tool exposed to DeepAgents."""

        searcher = self

        @tool(
            MEMORY_SEARCH_TOOL_NAME,
            description=(
                "Search only the user's MongoDB/Milvus-backed historical compressed "
                "conversation memories across all sessions. This does not access "
                "orange_workspace or local workspace files. Use before answering when "
                "the request depends on prior conversation context, references, "
                "preferences, decisions, unfinished tasks, or cross-session facts."
            ),
        )
        async def memory_search(query: str, config: RunnableConfig) -> str:
            """Search historical user memories without crashing on missing identity."""

            try:
                return await searcher.search(query=query, runtime=config)
            except RuntimeError as exc:
                if not _is_missing_user_identity_error(exc):
                    raise
                logger.warning(
                    "agent.memory.search.missing_identity query_chars=%s",
                    len(query or ""),
                )
                return _json_result(
                    {
                        "instruction": MEMORY_SEARCH_MISSING_IDENTITY_INSTRUCTION,
                        "error": "missing_user_id",
                        "results": [],
                    }
                )

        return memory_search

    async def search(self, *, query: str, runtime: Any | None = None) -> str:
        """Run rewrite, retrieval, and selection, returning only answerable memory context."""

        started_at = time.perf_counter()
        normalized_query = query.strip()
        if not normalized_query:
            return _json_result(
                {
                    "instruction": MEMORY_SEARCH_RESULT_INSTRUCTION,
                    "results": [],
                }
            )
        context = _search_context(runtime)
        warnings: list[str] = []
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.start trace_id=%s session_id=%s user_id=%s "
                "query_chars=%s query_preview=\"%s\" scope=%s"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            len(normalized_query),
            _preview(normalized_query),
            self._config.memory.search.scope,
        )
        recent_turns, pending_turns = await self._load_short_term_context(context)
        rewrite_started_at = time.perf_counter()
        rewrite = await self._query_rewriter.rewrite(
            query=normalized_query,
            recent_turns=recent_turns,
            pending_turns=pending_turns,
        )
        subqueries = _rewrite_subqueries(rewrite, normalized_query)
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.rewrite trace_id=%s session_id=%s user_id=%s "
                "elapsed_ms=%s subqueries=%s"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            _elapsed_ms(rewrite_started_at),
            len(subqueries),
        )
        embedding_cache: dict[str, asyncio.Task[list[float]]] = {}
        (keyword_results, keyword_failed), (
            vector_results,
            vector_failed,
        ), (
            prediction_results,
            prediction_failed,
        ) = await asyncio.gather(
            self._keyword_results(context, subqueries),
            self._vector_results(context, subqueries, embedding_cache=embedding_cache),
            self._prediction_results(context, subqueries, embedding_cache=embedding_cache),
        )
        if keyword_failed:
            warnings.append("keyword_search_failed")
        if vector_failed:
            warnings.append("vector_search_failed")
        if prediction_failed:
            warnings.append("prediction_search_failed")
        candidates = _merge_candidates(keyword_results + vector_results + prediction_results)
        selected = await self._select_relevant(
            context=context,
            query=normalized_query,
            rewrite=rewrite,
            candidates=candidates,
        )
        final_limit = self._config.memory.search.final_selection_limit
        selected = selected[:final_limit]
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.end trace_id=%s session_id=%s user_id=%s "
                "elapsed_ms=%s keyword_candidates=%s vector_candidates=%s "
                "prediction_candidates=%s merged_candidates=%s selected=%s warnings=%s"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            _elapsed_ms(started_at),
            len(keyword_results),
            len(vector_results),
            len(prediction_results),
            len(candidates),
            len(selected),
            ",".join(warnings) or "none",
        )
        return _json_result(
            {
                "instruction": MEMORY_SEARCH_RESULT_INSTRUCTION,
                "results": [_result_payload(candidate) for candidate in selected],
            }
        )

    async def _load_short_term_context(
        self,
        context: SearchContext,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Load recent and pending turn snippets for rewrite disambiguation."""

        queue = self._short_term_queue
        if queue is None or not context.session_id:
            return [], []
        recent: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        try:
            recent_reader = getattr(queue, "arecent_snapshot", None)
            if recent_reader is not None:
                recent = await recent_reader(context.user_id, context.session_id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.search.recent_load_failed trace_id=%s session_id=%s user_id=%s",
                context.trace_id,
                context.session_id,
                context.user_id,
            )
        try:
            pending_reader = getattr(queue, "apending_snapshot", None)
            if pending_reader is not None:
                pending = await pending_reader(context.user_id, context.session_id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.search.pending_load_failed trace_id=%s session_id=%s user_id=%s",
                context.trace_id,
                context.session_id,
                context.user_id,
            )
        return recent[-6:], pending[-6:]

    async def _keyword_results(
        self,
        context: SearchContext,
        subqueries: list[str],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Run Mongo keyword retrieval for each rewritten subquery."""

        started_at = time.perf_counter()
        results: list[dict[str, Any]] = []
        failed = False
        try:
            for subquery in subqueries:
                reader = getattr(self._memory_store, "akeyword_search_compressed_memories", None)
                if reader is not None:
                    hits = await reader(
                        user_id=context.user_id,
                        query=subquery,
                        top_k=self._config.memory.search.keyword_top_k,
                    )
                else:
                    hits = await asyncio.to_thread(
                        self._memory_store.keyword_search_compressed_memories,
                        user_id=context.user_id,
                        query=subquery,
                        top_k=self._config.memory.search.keyword_top_k,
                    )
                for hit in hits:
                    results.append(
                        _candidate_from_hit(
                            hit,
                            source="keyword",
                            subquery=subquery,
                            kind="fact",
                        )
                    )
        except Exception:  # noqa: BLE001
            failed = True
            logger.exception(
                "agent.memory.search.keyword_failed trace_id=%s session_id=%s user_id=%s",
                context.trace_id,
                context.session_id,
                context.user_id,
            )
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.keyword trace_id=%s session_id=%s user_id=%s "
                "elapsed_ms=%s candidates=%s failed=%s"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            _elapsed_ms(started_at),
            len(results),
            failed,
        )
        return results, failed

    async def _vector_results(
        self,
        context: SearchContext,
        subqueries: list[str],
        *,
        embedding_cache: dict[str, asyncio.Task[list[float]]],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Run Milvus vector retrieval for each rewritten subquery."""

        started_at = time.perf_counter()
        results: list[dict[str, Any]] = []
        failed = False
        if not self._config.milvus.enabled:
            _log_memory_search_debug(
                self._config,
                (
                    "agent.memory.search.vector trace_id=%s session_id=%s user_id=%s "
                    "elapsed_ms=%s candidates=0 failed=false disabled=true"
                ),
                context.trace_id,
                context.session_id,
                context.user_id,
                _elapsed_ms(started_at),
            )
            return results, failed
        try:
            embeddings = self._get_embeddings()
            vector_store = self._get_vector_store()
            for subquery in subqueries:
                vector = await self._embedding_for_subquery(
                    embeddings,
                    subquery,
                    embedding_cache=embedding_cache,
                )
                hits = await asyncio.to_thread(
                    vector_store.search,
                    vector=vector,
                    user_id=context.user_id,
                    top_k=self._config.memory.search.vector_top_k,
                )
                for hit in hits:
                    results.append(
                        _candidate_from_hit(
                            hit,
                            source="vector",
                            subquery=subquery,
                            kind="fact",
                        )
                    )
        except Exception:  # noqa: BLE001
            failed = True
            logger.exception(
                "agent.memory.search.vector_failed trace_id=%s session_id=%s user_id=%s",
                context.trace_id,
                context.session_id,
                context.user_id,
            )
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.vector trace_id=%s session_id=%s user_id=%s "
                "elapsed_ms=%s candidates=%s failed=%s disabled=false"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            _elapsed_ms(started_at),
            len(results),
            failed,
        )
        return results, failed

    async def _prediction_results(
        self,
        context: SearchContext,
        subqueries: list[str],
        *,
        embedding_cache: dict[str, asyncio.Task[list[float]]],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Run Milvus prediction retrieval for each rewritten subquery."""

        started_at = time.perf_counter()
        results: list[dict[str, Any]] = []
        failed = False
        if not self._config.milvus.enabled or not self._config.memory.prediction.search_enabled:
            _log_memory_search_debug(
                self._config,
                (
                    "agent.memory.search.prediction trace_id=%s session_id=%s user_id=%s "
                    "elapsed_ms=%s candidates=0 failed=false disabled=true"
                ),
                context.trace_id,
                context.session_id,
                context.user_id,
                _elapsed_ms(started_at),
            )
            return results, failed
        try:
            embeddings = self._get_embeddings()
            prediction_store = self._get_prediction_vector_store()
            for subquery in subqueries:
                vector = await self._embedding_for_subquery(
                    embeddings,
                    subquery,
                    embedding_cache=embedding_cache,
                )
                hits = await asyncio.to_thread(
                    prediction_store.search,
                    vector=vector,
                    user_id=context.user_id,
                    session_id=context.session_id,
                    top_k=self._config.memory.search.vector_top_k,
                )
                for hit in hits:
                    results.append(
                        _prediction_candidate_from_hit(hit, source="prediction", subquery=subquery)
                    )
        except Exception:  # noqa: BLE001
            failed = True
            logger.exception(
                "agent.memory.search.prediction_failed trace_id=%s session_id=%s user_id=%s",
                context.trace_id,
                context.session_id,
                context.user_id,
            )
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.prediction trace_id=%s session_id=%s user_id=%s "
                "elapsed_ms=%s candidates=%s failed=%s disabled=false"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            _elapsed_ms(started_at),
            len(results),
            failed,
        )
        return results, failed

    async def _embedding_for_subquery(
        self,
        embeddings: Any,
        subquery: str,
        *,
        embedding_cache: dict[str, asyncio.Task[list[float]]],
    ) -> list[float]:
        """Return a cached embedding for one rewritten subquery within this search."""

        task = embedding_cache.get(subquery)
        if task is None:
            task = asyncio.create_task(self._embed_subquery(embeddings, subquery))
            embedding_cache[subquery] = task
        return await task

    async def _embed_subquery(self, embeddings: Any, subquery: str) -> list[float]:
        """Embed one rewritten subquery and validate the configured dimension."""

        vectors = await asyncio.to_thread(embeddings.embed_documents, [subquery])
        vector = vectors[0] if vectors else []
        if len(vector) != self._config.embedding.dimension:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"expected {self._config.embedding.dimension}, got {len(vector)}"
            )
        return vector

    async def _select_relevant(
        self,
        *,
        context: SearchContext,
        query: str,
        rewrite: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Ask the LLM to select relevant candidates, keeping candidates on parse failure."""

        if not candidates:
            return []
        started_at = time.perf_counter()
        try:
            parsed = await asyncio.to_thread(
                _invoke_json,
                self._get_chat_model(),
                _selection_prompt(
                    query=query,
                    rewrite=rewrite,
                    candidates=candidates,
                    final_selection_limit=self._config.memory.search.final_selection_limit,
                ),
            )
            selected = _selected_candidates(parsed, candidates)
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.memory.search.selection_failed trace_id=%s session_id=%s user_id=%s",
                context.trace_id,
                context.session_id,
                context.user_id,
            )
            selected = candidates
        _log_memory_search_debug(
            self._config,
            (
                "agent.memory.search.selection trace_id=%s session_id=%s user_id=%s "
                "elapsed_ms=%s candidates=%s selected=%s"
            ),
            context.trace_id,
            context.session_id,
            context.user_id,
            _elapsed_ms(started_at),
            len(candidates),
            len(selected),
        )
        return selected

    def _get_chat_model(self) -> Any:
        """Return the chat model used for final relevance selection."""

        if self._chat_model is None and self._lazy_dependencies:
            self._chat_model = _build_chat_model(self._config)
        if self._chat_model is None:
            raise RuntimeError("Chat model is required for memory search selection.")
        return self._chat_model

    def _get_embeddings(self) -> Any:
        """Return embeddings, creating them lazily when configured to do so."""

        if self._embeddings is None and self._lazy_dependencies:
            self._embeddings = _build_embeddings(self._config)
        if self._embeddings is None:
            raise RuntimeError("Embeddings are required for memory search.")
        return self._embeddings

    def _get_vector_store(self) -> MilvusMemorySearchStore:
        """Return the Milvus store, creating it lazily when configured to do so."""

        if self._vector_store is None and self._lazy_dependencies:
            self._vector_store = MilvusMemorySearchStore.from_config(
                self._config,
                dimension=self._config.embedding.dimension,
            )
        if self._vector_store is None:
            raise RuntimeError("Milvus vector store is required for memory search.")
        return self._vector_store

    def _get_prediction_vector_store(self) -> MilvusMemoryPredictionStore:
        """Return the Milvus prediction store, creating it lazily when configured."""

        if self._prediction_vector_store is None and self._lazy_dependencies:
            self._prediction_vector_store = MilvusMemoryPredictionStore.from_config(
                self._config,
                dimension=self._config.embedding.dimension,
            )
        if self._prediction_vector_store is None:
            raise RuntimeError("Milvus prediction vector store is required for memory search.")
        return self._prediction_vector_store


class MilvusMemorySearchStore:
    """Milvus client wrapper for compressed memory vector search."""

    def __init__(
        self,
        client: Any,
        *,
        collection_name: str,
        dimension: int,
        metric_type: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        """Create a search wrapper, keep its timeout, and ensure the collection exists."""

        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension
        self._metric_type = metric_type
        self._timeout_seconds = timeout_seconds
        self._ensure_collection()

    @classmethod
    def from_config(cls, config: AgentConfig, *, dimension: int) -> MilvusMemorySearchStore:
        """Build a compressed memory vector search store from agent configuration."""

        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError("pymilvus is required for memory search vectors.") from exc
        kwargs: dict[str, Any] = {
            "uri": config.milvus.uri,
            "db_name": config.milvus.database,
        }
        if config.milvus.token is not None:
            kwargs["token"] = config.milvus.token.get_secret_value()
        client = MilvusClient(**kwargs, timeout=config.milvus.timeout_seconds)
        return cls(
            client,
            collection_name=config.milvus.collection,
            dimension=dimension,
            metric_type=config.milvus.metric_type,
            timeout_seconds=config.milvus.timeout_seconds,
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
        """Create the configured collection when it does not already exist."""

        if hasattr(self._client, "has_collection") and self._client.has_collection(
            self._collection_name
        ):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            dimension=self._dimension,
            metric_type=self._metric_type,
        )


def _search_context(runtime: Any | None) -> SearchContext:
    """Extract current runtime identity from config/context mappings."""

    user_id = _require_runtime_user_id(runtime)
    return SearchContext(
        user_id=user_id,
        session_id=_runtime_value(runtime, "session_id"),
        trace_id=_runtime_value(runtime, "trace_id"),
    )


def _runtime_value(runtime: Any | None, key: str) -> str:
    """Read one identity value from LangChain config or runtime-style objects."""

    candidates = [
        runtime,
        getattr(runtime, "context", None),
        getattr(runtime, "config", None),
        getattr(runtime, "metadata", None),
    ]
    for candidate in candidates:
        value = _mapping_value(candidate, key)
        if value:
            return value
    return ""


def _mapping_value(value: Any, key: str) -> str:
    """Read a direct/configurable/metadata key from a mapping."""

    if not isinstance(value, dict):
        return ""
    direct = value.get(key)
    if direct:
        return str(direct)
    configurable = value.get("configurable")
    if isinstance(configurable, dict) and configurable.get(key):
        return str(configurable[key])
    metadata = value.get("metadata")
    if isinstance(metadata, dict) and metadata.get(key):
        return str(metadata[key])
    context = value.get("context")
    if isinstance(context, dict) and context.get(key):
        return str(context[key])
    return ""


def _is_missing_user_identity_error(exc: RuntimeError) -> bool:
    """Return whether a runtime error came from missing memory-search user identity."""

    return "user_id is required for memory search" in str(exc)


def _normalize_rewrite(parsed: dict[str, Any], query: str, max_subqueries: int) -> dict[str, Any]:
    """Normalize LLM rewrite JSON into the public tool output shape."""

    subqueries = [
        str(item).strip()
        for item in parsed.get("subqueries", [])
        if isinstance(item, str) and item.strip()
    ][:max_subqueries]
    if not subqueries:
        subqueries = [query]
    execution_order = parsed.get("execution_order")
    if not isinstance(execution_order, list):
        execution_order = subqueries
    resolved_references = parsed.get("resolved_references")
    if not isinstance(resolved_references, dict):
        resolved_references = {}
    hypothetical_answer = parsed.get("hypothetical_answer")
    if not isinstance(hypothetical_answer, str):
        hypothetical_answer = ""
    return {
        "subqueries": subqueries,
        "execution_order": execution_order[:max_subqueries],
        "resolved_references": resolved_references,
        "hypothetical_answer": hypothetical_answer.strip(),
    }


def _fallback_rewrite(query: str) -> dict[str, Any]:
    """Return a minimal rewrite that searches the original user input."""

    normalized = query.strip()
    return {
        "subqueries": [normalized] if normalized else [],
        "execution_order": [normalized] if normalized else [],
        "resolved_references": {},
        "hypothetical_answer": "",
    }


def _rewrite_subqueries(rewrite: dict[str, Any], query: str) -> list[str]:
    """Return bounded subqueries from a rewrite object."""

    subqueries = [
        str(item).strip()
        for item in rewrite.get("subqueries", [])
        if isinstance(item, str) and item.strip()
    ]
    return subqueries or [query]


def _rewrite_prompt(
    *,
    query: str,
    recent_turns: list[dict[str, Any]],
    pending_turns: list[dict[str, Any]],
    max_subqueries: int,
) -> str:
    """Return centralized memory search rewrite prompt text for legacy callers."""

    payload = {
        "current_user_input": query,
        "max_subqueries": max_subqueries,
        "recent_turns": [_turn_preview(turn) for turn in recent_turns],
        "pending_turns": [_turn_preview(turn) for turn in pending_turns],
    }
    return render_memory_search_rewrite_prompt(
        payload=payload,
        max_subqueries=max_subqueries,
    ).text


def _turn_preview(turn: dict[str, Any]) -> dict[str, str]:
    """Return a compact turn payload for rewrite context."""

    agent_message = strip_pseudo_tool_calls_from_text(str(turn.get("agent_message", "")))
    return {
        "user": _preview(str(turn.get("user_message", "")), 240),
        "agent": _preview(agent_message, 240),
    }


def _selection_prompt(
    *,
    query: str,
    rewrite: dict[str, Any],
    candidates: list[dict[str, Any]],
    final_selection_limit: int,
) -> str:
    """Return centralized memory candidate selection prompt text for legacy callers."""

    payload = {
        "original_input": query,
        "rewrite": rewrite,
        "final_selection_limit": final_selection_limit,
        "candidates": render_memory_search_candidate_payload(candidates),
    }
    return render_memory_search_selection_prompt(
        payload=payload,
        prediction_notice=PREDICTION_NOTICE,
    ).text


def _candidate_from_hit(
    hit: dict[str, Any],
    *,
    source: str,
    subquery: str,
    kind: str,
) -> dict[str, Any]:
    """Normalize one Mongo or Milvus hit into a mergeable candidate."""

    document_id = str(hit.get("document_id") or hit.get("_id") or hit.get("id") or "")
    session_id = str(hit.get("session_id", ""))
    topic = str(hit.get("topic", ""))
    fallback_id = f"{session_id}:{topic}:{hash(str(hit.get('summary', '')))}"
    return {
        "id": document_id or fallback_id,
        "kind": kind,
        "document_id": document_id,
        "user_id": str(hit.get("user_id", "")),
        "session_id": session_id,
        "topic": topic,
        "title": str(hit.get("title", "")),
        "keywords": [
            str(keyword) for keyword in hit.get("keywords", []) if str(keyword).strip()
        ],
        "summary": str(hit.get("summary", "")),
        "compressed_at": str(hit.get("compressed_at", "")),
        "score": float(hit.get("score", 0) or 0),
        "sources": [source],
        "source_scores": {source: float(hit.get("score", 0) or 0)},
        "subqueries": [subquery],
    }


def _prediction_candidate_from_hit(
    hit: dict[str, Any],
    *,
    source: str,
    subquery: str,
) -> dict[str, Any]:
    """Normalize one prediction vector hit into a mergeable candidate."""

    prediction_id = str(hit.get("id") or "")
    session_id = str(hit.get("session_id", ""))
    source_fact_topic = str(hit.get("source_fact_topic", ""))
    prediction = str(hit.get("prediction", ""))
    fallback_id = f"{session_id}:prediction:{hash(prediction)}"
    return {
        "id": prediction_id or fallback_id,
        "kind": "prediction",
        "document_id": prediction_id,
        "user_id": str(hit.get("user_id", "")),
        "session_id": session_id,
        "topic": source_fact_topic,
        "title": "Fact-derived prediction",
        "keywords": [],
        "summary": prediction,
        "prediction": prediction,
        "rationale": str(hit.get("rationale", "")),
        "prediction_notice": PREDICTION_NOTICE,
        "source_fact_vector_id": str(hit.get("source_fact_vector_id", "")),
        "source_fact_document_id": str(hit.get("source_fact_document_id", "")),
        "source_fact_summary": str(hit.get("source_fact_summary", "")),
        "source_fact_topic": source_fact_topic,
        "generated_at": str(hit.get("generated_at", "")),
        "compressed_at": str(hit.get("generated_at", "")),
        "score": float(hit.get("score", 0) or 0),
        "sources": [source],
        "source_scores": {source: float(hit.get("score", 0) or 0)},
        "subqueries": [subquery],
    }


def _is_active_row(row: dict[str, Any]) -> bool:
    """Return whether a Milvus fact row should remain visible."""

    status = str(row.get("status", "")).strip().lower()
    return status in {"", "active", "stored", "pending", "failed"}


def _without_status(row: dict[str, Any]) -> dict[str, Any]:
    """Strip internal lifecycle metadata from a returned fact row."""

    return {key: value for key, value in row.items() if key != "status"}


def _merge_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge duplicate Mongo/Milvus candidates while preserving sources and scores."""

    merged: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = candidate.get("document_id") or candidate.get("id")
        key = f"{candidate.get('kind', 'fact')}:{candidate_id}"
        existing = merged.get(key)
        if existing is None:
            merged[key] = dict(candidate)
            continue
        existing["score"] = max(float(existing.get("score", 0)), float(candidate.get("score", 0)))
        for source in candidate.get("sources", []):
            if source not in existing["sources"]:
                existing["sources"].append(source)
        existing["source_scores"].update(candidate.get("source_scores", {}))
        for subquery in candidate.get("subqueries", []):
            if subquery not in existing["subqueries"]:
                existing["subqueries"].append(subquery)
    return sorted(
        merged.values(),
        key=lambda item: (
            len(item.get("sources", [])),
            float(item.get("score", 0)),
            str(item.get("compressed_at", "")),
        ),
        reverse=True,
    )


def _selected_candidates(
    parsed: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return candidates selected by strict JSON selected_ids."""

    selected_ids = parsed.get("selected_ids")
    if not isinstance(selected_ids, list):
        decision = parsed.get("decision")
        selected_ids = decision.get("selected_ids") if isinstance(decision, dict) else []
    ids = [str(item).strip() for item in selected_ids if str(item).strip()]
    if not ids:
        return []
    by_id = {str(candidate.get("id")): candidate for candidate in candidates}
    return [by_id[item_id] for item_id in ids if item_id in by_id]


def _result_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    """Return only answerable memory context fields exposed to the main model."""

    prediction_notice = (
        MEMORY_SEARCH_PUBLIC_PREDICTION_NOTICE
        if candidate.get("prediction_notice")
        else ""
    )
    return {
        "kind": candidate.get("kind", "fact"),
        "topic": candidate.get("topic", ""),
        "title": candidate.get("title", ""),
        "summary": candidate.get("summary", ""),
        "session_id": candidate.get("session_id", ""),
        "compressed_at": candidate.get("compressed_at", ""),
        "prediction": candidate.get("prediction", ""),
        "prediction_notice": prediction_notice,
    }


def _json_result(payload: dict[str, Any]) -> str:
    """Serialize tool output as compact JSON for DeepAgents."""

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _preview(value: str, limit: int = 120) -> str:
    """Return a single-line bounded preview for logs and prompts."""

    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))
