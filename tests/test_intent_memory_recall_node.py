import asyncio
import json
import time
from datetime import UTC, datetime, timedelta

import pytest
from orange_agent.config import IntentMemoryRecallNodeConfig
from orange_agent.graph.nodes.intent_memory_recall import (
    INTENT_MEMORY_RECALL_STATE_KEY,
    IntentMemoryRecallNode,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY

RECENT_GENERATED_AT = (datetime.now(UTC) - timedelta(days=7)).isoformat()


class FakeRecallMessage:
    """Simple chat response object with content."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeRecallModel:
    """Fake async recall rerank model for node behavior tests."""

    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        """Store scripted response content or exception."""

        self.content = content
        self.exc = exc
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted rerank result."""

        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return FakeRecallMessage(self.content or '{"results":[]}')


class FakeMemoryStore:
    """Fake Mongo memory store recording keyword recall calls."""

    def __init__(self) -> None:
        """Initialize call history."""

        self.calls = []

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        query: str,
        top_k: int,
        since: str | None = None,
    ) -> list[dict[str, object]]:
        """Return one fact per keyword query while recording identity filters."""

        self.calls.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": top_k,
                "since": since,
            }
        )
        return [
            {
                "document_id": "doc-mongo",
                "summary": f"mongo summary for {query}",
                "compressed_at": RECENT_GENERATED_AT,
                "session_id": session_id,
                "user_id": user_id,
            }
        ]


class FakeEmbeddings:
    """Fake embedding client returning fixed vectors."""

    def __init__(self) -> None:
        """Initialize embedded text history."""

        self.texts = []

    def embed_documents(self, texts):  # noqa: ANN001, ANN201
        """Record texts and return one small vector per text."""

        self.texts.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorStore:
    """Fake Milvus compressed fact store recording searches."""

    def __init__(self) -> None:
        """Initialize call history."""

        self.calls = []

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str | None = None,
        top_k: int,
    ) -> list[dict[str, object]]:
        """Return one fact while recording vector search filters."""

        self.calls.append(
            {
                "vector": vector,
                "user_id": user_id,
                "session_id": session_id,
                "top_k": top_k,
            }
        )
        return [
            {
                "document_id": "doc-vector",
                "summary": "vector fact summary",
                "compressed_at": RECENT_GENERATED_AT,
                "session_id": session_id,
                "user_id": user_id,
            }
        ]


class FakePredictionStore:
    """Fake Milvus prediction store recording searches."""

    def __init__(self) -> None:
        """Initialize call history."""

        self.calls = []

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str,
        top_k: int,
    ) -> list[dict[str, object]]:
        """Return one prediction while recording vector search filters."""

        self.calls.append(
            {
                "vector": vector,
                "user_id": user_id,
                "session_id": session_id,
                "top_k": top_k,
            }
        )
        return [
            {
                "id": "pred-1",
                "prediction": "用户可能继续关心 pytest 回归测试。",
                "rationale": "之前讨论过 pytest。",
                "source_fact_summary": "用户选择 pytest 做回归测试。",
                "generated_at": RECENT_GENERATED_AT,
            }
        ]


@pytest.mark.asyncio
async def test_intent_memory_recall_disabled_returns_empty_without_calls() -> None:
    store = FakeMemoryStore()
    vector_store = FakeVectorStore()
    prediction_store = FakePredictionStore()
    model = FakeRecallModel()
    node = IntentMemoryRecallNode(
        IntentMemoryRecallNodeConfig(enabled=False, top_k=2),
        memory_store=store,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        prediction_vector_store=prediction_store,
        model=model,
    )

    result = await node(_state())

    assert result == {INTENT_MEMORY_RECALL_STATE_KEY: []}
    assert store.calls == []
    assert vector_store.calls == []
    assert prediction_store.calls == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_intent_memory_recall_skips_when_memory_route_is_not_full_recall() -> None:
    store = FakeMemoryStore()
    vector_store = FakeVectorStore()
    prediction_store = FakePredictionStore()
    model = FakeRecallModel()
    node = IntentMemoryRecallNode(
        IntentMemoryRecallNodeConfig(enabled=True, top_k=2),
        memory_store=store,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        prediction_vector_store=prediction_store,
        model=model,
    )
    state = _state()
    state[MEMORY_ROUTE_RESULT_STATE_KEY] = {
        "mode": "rewrite_only",
        "reason": "test",
        "confidence": 1.0,
    }

    result = await node(state)

    assert result == {INTENT_MEMORY_RECALL_STATE_KEY: []}
    assert store.calls == []
    assert vector_store.calls == []
    assert prediction_store.calls == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_intent_memory_recall_unknown_route_defaults_to_full_recall() -> None:
    """Unknown route modes should use the same full_recall fallback as the runtime."""

    store = FakeMemoryStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=1),
        memory_store=store,
    )
    state = _state()
    state[MEMORY_ROUTE_RESULT_STATE_KEY] = {
        "mode": "bogus_mode",
        "reason": "test",
        "confidence": 1.0,
    }

    result = await node(state)

    assert [call["query"] for call in store.calls] == ["查 pytest 记忆 pytest"]
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["sub_intent"] == "查 pytest 记忆"


@pytest.mark.asyncio
async def test_intent_memory_recall_calls_three_paths_per_sub_intent_with_identity() -> None:
    store = FakeMemoryStore()
    vector_store = FakeVectorStore()
    prediction_store = FakePredictionStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=2),
        memory_store=store,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        prediction_vector_store=prediction_store,
    )

    result = await node(
        _state(
            intents=[
                {"sub_intent": "查 pytest 记忆", "keywords": ["pytest"], "intent_type": "read"},
                {"sub_intent": "写测试计划", "keywords": ["测试"], "intent_type": "write"},
            ]
        )
    )

    assert {call["query"] for call in store.calls} == {
        "查 pytest 记忆 pytest",
        "写测试计划 测试",
    }
    assert all(call["user_id"] == "user-1" for call in store.calls)
    assert all(call["session_id"] == "session-1" for call in store.calls)
    assert all(call["since"] for call in store.calls)
    assert len(vector_store.calls) == 2
    assert len(prediction_store.calls) == 2
    assert all(call["session_id"] == "session-1" for call in vector_store.calls)
    assert all(call["session_id"] == "session-1" for call in prediction_store.calls)
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["intent_type"] == "read"
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][1]["intent_type"] == "write"


@pytest.mark.asyncio
async def test_intent_memory_recall_logs_path_metrics(caplog: pytest.LogCaptureFixture) -> None:
    store = FakeMemoryStore()
    vector_store = FakeVectorStore()
    prediction_store = FakePredictionStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=2),
        memory_store=store,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        prediction_vector_store=prediction_store,
    )

    with caplog.at_level("INFO", logger="orange_agent"):
        await node(_state())

    assert "agent.graph.intent_memory_recall.mongo" in caplog.text
    assert "agent.graph.intent_memory_recall.vector" in caplog.text
    assert "agent.graph.intent_memory_recall.prediction" in caplog.text
    assert "elapsed_ms=" in caplog.text
    assert "candidates=" in caplog.text
    assert "failed=" in caplog.text


@pytest.mark.asyncio
async def test_intent_memory_recall_processes_sub_intents_concurrently_in_input_order() -> None:
    store = SlowMemoryStore(delay_seconds=0.1)
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=1, max_concurrency=3),
        memory_store=store,
    )

    started_at = time.perf_counter()
    result = await node(
        _state(
            intents=[
                {"sub_intent": "first intent", "keywords": ["first"], "intent_type": "read"},
                {"sub_intent": "second intent", "keywords": ["second"], "intent_type": "write"},
                {"sub_intent": "third intent", "keywords": ["third"], "intent_type": "read"},
            ]
        )
    )
    elapsed = time.perf_counter() - started_at

    recalls = result[INTENT_MEMORY_RECALL_STATE_KEY]
    assert elapsed < 0.2
    assert [item["sub_intent"] for item in recalls] == [
        "first intent",
        "second intent",
        "third intent",
    ]
    assert [item["results"][0]["text"] for item in recalls] == [
        "mongo summary for first intent first",
        "mongo summary for second intent second",
        "mongo summary for third intent third",
    ]


@pytest.mark.asyncio
async def test_intent_memory_recall_dedupes_and_limits_intents_before_fanout() -> None:
    store = FakeMemoryStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=1, max_intents=2),
        memory_store=store,
    )

    result = await node(
        _state(
            intents=[
                {"sub_intent": "重复意图", "keywords": ["pytest"], "intent_type": "read"},
                {"sub_intent": "重复意图", "keywords": ["pytest"], "intent_type": "read"},
                {"sub_intent": "第二意图", "keywords": ["tests"], "intent_type": "read"},
                {"sub_intent": "第三意图", "keywords": ["later"], "intent_type": "read"},
            ]
        )
    )

    recalls = result[INTENT_MEMORY_RECALL_STATE_KEY]
    assert [call["query"] for call in store.calls] == [
        "重复意图 pytest",
        "第二意图 tests",
    ]
    assert [item["sub_intent"] for item in recalls] == ["重复意图", "第二意图"]


@pytest.mark.asyncio
async def test_intent_memory_recall_adds_rewritten_query_for_multiple_intents() -> None:
    """Multiple sub-intents should also recall against the full rewritten query."""

    store = FakeMemoryStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=1, max_intents=2),
        memory_store=store,
    )
    state = _state(
        intents=[
            {"sub_intent": "查询 Redis 记忆", "keywords": ["Redis"], "intent_type": "read"},
            {"sub_intent": "查询 Mongo 记忆", "keywords": ["Mongo"], "intent_type": "read"},
        ]
    )
    state[QUERY_REWRITE_STATE_KEY] = "对比 Redis 和 Mongo 的长期记忆"

    result = await node(state)

    recalls = result[INTENT_MEMORY_RECALL_STATE_KEY]
    assert [call["query"] for call in store.calls] == [
        "查询 Redis 记忆 Redis",
        "查询 Mongo 记忆 Mongo",
        "对比 Redis 和 Mongo 的长期记忆",
    ]
    assert [item["sub_intent"] for item in recalls] == [
        "查询 Redis 记忆",
        "查询 Mongo 记忆",
        "对比 Redis 和 Mongo 的长期记忆",
    ]


@pytest.mark.asyncio
async def test_intent_memory_recall_does_not_add_rewritten_query_for_single_intent() -> None:
    """Single-intent recall should keep the existing one-query fan-out behavior."""

    store = FakeMemoryStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=1),
        memory_store=store,
    )
    state = _state(
        intents=[
            {"sub_intent": "查询 Redis 记忆", "keywords": ["Redis"], "intent_type": "read"},
        ]
    )
    state[QUERY_REWRITE_STATE_KEY] = "查询 Redis 的长期记忆"

    result = await node(state)

    recalls = result[INTENT_MEMORY_RECALL_STATE_KEY]
    assert [call["query"] for call in store.calls] == ["查询 Redis 记忆 Redis"]
    assert [item["sub_intent"] for item in recalls] == ["查询 Redis 记忆"]


@pytest.mark.asyncio
async def test_intent_memory_recall_uses_sub_intent_when_keywords_empty() -> None:
    store = FakeMemoryStore()
    node = IntentMemoryRecallNode(
        _config_without_model(),
        memory_store=store,
    )

    await node(
        _state(
            intents=[{"sub_intent": "查长期记忆", "keywords": [], "intent_type": "read"}]
        )
    )

    assert store.calls[0]["query"] == "查长期记忆"


@pytest.mark.asyncio
async def test_intent_memory_recall_dedupes_fact_candidates_and_keeps_prediction_basis() -> None:
    store = DuplicateMemoryStore()
    vector_store = DuplicateVectorStore()
    prediction_store = FakePredictionStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=5),
        memory_store=store,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        prediction_vector_store=prediction_store,
    )

    result = await node(_state())

    results = result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]
    facts = [item for item in results if item["kind"] == "fact"]
    predictions = [item for item in results if item["kind"] == "prediction"]
    assert len(facts) == 2
    assert facts[0]["source"] == "mongo_keyword,milvus_fact"
    assert len(predictions) == 1
    assert predictions[0]["prediction"] == "用户可能继续关心 pytest 回归测试。"
    assert predictions[0]["source_fact_summary"] == "用户选择 pytest 做回归测试。"
    assert "source_fact_summary" in predictions[0]["text"]
    assert all(item["generated_at"] for item in results)


@pytest.mark.asyncio
async def test_intent_memory_recall_llm_selects_and_compresses_results() -> None:
    model = FakeRecallModel(
        '{"intents":[{"intent_index":0,'
        '"results":[{"id":"doc-vector","text":"compressed vector"}]}]}'
    )
    node = IntentMemoryRecallNode(
        _config_with_model(top_k=2),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=model,
    )

    state = _state()
    state["messages"] = [{"role": "user", "content": "原始问题：查 pytest 经验"}]
    state[QUERY_REWRITE_STATE_KEY] = "查询 pytest 相关经验记忆"

    result = await node(state)

    results = result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]
    assert results == [
        {
            "text": "compressed vector",
            "kind": "fact",
            "source": "milvus_fact",
            "document_id": "doc-vector",
            "source_fact_summary": "",
            "generated_at": RECENT_GENERATED_AT,
        }
    ]
    payload = json.loads(model.calls[0][1].content.split("Payload:\n", 1)[1])
    assert payload["query_context"] == {
        "current_user_input": "原始问题：查 pytest 经验",
        "rewritten_query": "查询 pytest 相关经验记忆",
    }
    assert payload["intents"][0]["sub_intent"] == "查 pytest 记忆"


@pytest.mark.asyncio
async def test_intent_memory_recall_llm_empty_results_filter_candidates() -> None:
    """Empty rerank results should filter out harmful low-relevance candidates."""

    model = FakeRecallModel('{"intents":[{"intent_index":0,"results":[]}]}')
    node = IntentMemoryRecallNode(
        _config_with_model(top_k=2),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=model,
    )

    result = await node(_state())

    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"] == []


@pytest.mark.asyncio
async def test_intent_memory_recall_filters_single_candidate_with_llm() -> None:
    """A single low-relevance candidate should still pass through LLM filtering."""

    model = FakeRecallModel('{"intents":[{"intent_index":0,"results":[]}]}')
    node = IntentMemoryRecallNode(
        _config_with_model(top_k=2),
        memory_store=FakeMemoryStore(),
        model=model,
    )

    result = await node(_state())

    assert len(model.calls) == 1
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"] == []


@pytest.mark.asyncio
async def test_intent_memory_recall_batches_llm_rerank_for_multiple_intents() -> None:
    """Multiple sub-intents should share one LLM rerank call while keeping groups."""

    model = FakeRecallModel(
        '{"intents":['
        '{"intent_index":0,"results":[{"id":"doc-vector","text":"compressed vector"}]},'
        '{"intent_index":1,"results":[{"id":"doc-mongo","text":"compressed mongo"}]}'
        "]}"
    )
    node = IntentMemoryRecallNode(
        _config_with_model(top_k=2),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=model,
    )

    result = await node(
        _state(
            intents=[
                {"sub_intent": "查 Redis 记忆", "keywords": ["Redis"], "intent_type": "read"},
                {"sub_intent": "查 Mongo 记忆", "keywords": ["Mongo"], "intent_type": "read"},
            ]
        )
    )

    recalls = result[INTENT_MEMORY_RECALL_STATE_KEY]
    assert len(model.calls) == 1
    assert [item["sub_intent"] for item in recalls] == ["查 Redis 记忆", "查 Mongo 记忆"]
    assert recalls[0]["results"][0]["text"] == "compressed vector"
    assert recalls[1]["results"][0]["text"] == "compressed mongo"
    payload = json.loads(model.calls[0][1].content.split("Payload:\n", 1)[1])
    assert [item["sub_intent"] for item in payload["intents"]] == [
        "查 Redis 记忆",
        "查 Mongo 记忆",
    ]


@pytest.mark.asyncio
async def test_intent_memory_recall_skips_llm_when_rerank_disabled() -> None:
    """Disabled rerank keeps only deterministic matches instead of raw top-k."""

    model = FakeRecallModel('{"results":[{"id":"doc-vector","text":"compressed vector"}]}')
    node = IntentMemoryRecallNode(
        IntentMemoryRecallNodeConfig(
            enabled=True,
            model="recall-model",
            address="recall-service",
            url="https://recall.example.test/v1",
            api_key="recall-key",
            context_window=2048,
            top_k=2,
            rerank_enabled=False,
        ),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=model,
    )

    result = await node(_state())

    assert model.calls == []
    assert len(result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]) == 2


@pytest.mark.asyncio
async def test_intent_memory_recall_fallback_drops_unrelated_candidates() -> None:
    """Fallback ranking must not pass through top-k candidates without overlap."""

    node = IntentMemoryRecallNode(
        _config_without_model(top_k=3),
        memory_store=UnrelatedMemoryStore(),
    )

    result = await node(_state())

    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"] == []


@pytest.mark.asyncio
async def test_intent_memory_recall_skips_llm_when_batch_prompt_exceeds_window() -> None:
    """Oversized batch prompts should fallback instead of sending truncated JSON."""

    model = FakeRecallModel(
        '{"intents":[{"intent_index":0,'
        '"results":[{"id":"doc-vector","text":"compressed vector"}]}]}'
    )
    node = IntentMemoryRecallNode(
        _config_with_model(top_k=1, context_window=50),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=model,
    )

    result = await node(_state())

    assert model.calls == []
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"][0]["document_id"] == "doc-mongo"


@pytest.mark.asyncio
async def test_intent_memory_recall_bad_llm_json_falls_back_to_relevant_candidates() -> None:
    """Malformed rerank JSON falls back to deterministic relevance filtering."""

    node = IntentMemoryRecallNode(
        _config_with_model(top_k=1),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=FakeRecallModel("not json"),
    )

    result = await node(_state())

    results = result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]
    assert len(results) == 1
    assert results[0]["document_id"] == "doc-mongo"


@pytest.mark.asyncio
async def test_intent_memory_recall_unknown_llm_ids_fall_back_to_relevant_candidates() -> None:
    """Unknown rerank ids should be treated as a failed filtered rank response."""

    node = IntentMemoryRecallNode(
        _config_with_model(top_k=1),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=FakeRecallModel(
            '{"intents":[{"intent_index":0,'
            '"results":[{"id":"missing-id","text":"bad"}]}]}'
        ),
    )

    result = await node(_state())

    results = result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]
    assert len(results) == 1
    assert results[0]["document_id"] == "doc-mongo"


@pytest.mark.asyncio
async def test_intent_memory_recall_filters_by_generated_time_and_requires_timestamp() -> None:
    store = TimeWindowMemoryStore()
    vector_store = TimeWindowVectorStore()
    prediction_store = TimeWindowPredictionStore()
    node = IntentMemoryRecallNode(
        _config_without_model(top_k=10, recall_lookback_days=180),
        memory_store=store,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
        prediction_vector_store=prediction_store,
    )

    result = await node(_state())

    results = result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]
    assert [item["document_id"] for item in results] == ["recent-mongo", "recent-vector"]
    assert all(item["generated_at"] for item in results)
    assert store.calls[0]["since"]


class DuplicateMemoryStore(FakeMemoryStore):
    """Fake Mongo store that duplicates a Milvus fact by document id."""

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        query: str,
        top_k: int,
        since: str | None = None,
    ) -> list[dict[str, object]]:
        """Return a document-id fact and a text-only fact."""

        self.calls.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": top_k,
                "since": since,
            }
        )
        return [
            {
                "document_id": "doc-dupe",
                "summary": "pytest same fact",
                "compressed_at": RECENT_GENERATED_AT,
            },
            {"summary": "pytest text-only fact", "compressed_at": RECENT_GENERATED_AT},
        ]


class UnrelatedMemoryStore(FakeMemoryStore):
    """Fake Mongo store returning a fresh but unrelated memory candidate."""

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        query: str,
        top_k: int,
        since: str | None = None,
    ) -> list[dict[str, object]]:
        """Return a candidate that should fail deterministic fallback filtering."""

        self.calls.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": top_k,
                "since": since,
            }
        )
        return [
            {
                "document_id": "doc-cooking",
                "summary": "用户最近讨论过意大利面菜谱。",
                "compressed_at": RECENT_GENERATED_AT,
            }
        ]


class SlowMemoryStore(FakeMemoryStore):
    """Fake Mongo store that delays each search to expose sub-intent concurrency."""

    def __init__(self, delay_seconds: float) -> None:
        """Store the per-search delay and initialize call history."""

        super().__init__()
        self.delay_seconds = delay_seconds

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        query: str,
        top_k: int,
        since: str | None = None,
    ) -> list[dict[str, object]]:
        """Delay before delegating to the base fake keyword search."""

        await asyncio.sleep(self.delay_seconds)
        return await super().akeyword_search_compressed_memories(
            user_id=user_id,
            session_id=session_id,
            query=query,
            top_k=top_k,
            since=since,
        )


class DuplicateVectorStore(FakeVectorStore):
    """Fake vector store that duplicates Mongo facts by id and normalized text."""

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str | None = None,
        top_k: int,
    ) -> list[dict[str, object]]:
        """Return duplicate fact hits."""

        self.calls.append(
            {
                "vector": vector,
                "user_id": user_id,
                "session_id": session_id,
                "top_k": top_k,
            }
        )
        return [
            {
                "document_id": "doc-dupe",
                "summary": "pytest same fact",
                "compressed_at": RECENT_GENERATED_AT,
            },
            {"summary": "pytest text-only fact", "compressed_at": RECENT_GENERATED_AT},
        ]


class TimeWindowMemoryStore(FakeMemoryStore):
    """Fake Mongo store with recent, stale, and untimestamped fact hits."""

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        query: str,
        top_k: int,
        since: str | None = None,
    ) -> list[dict[str, object]]:
        """Return facts that exercise recall lookback filtering."""

        self.calls.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": top_k,
                "since": since,
            }
        )
        recent = datetime.now(UTC) - timedelta(days=7)
        stale = datetime.now(UTC) - timedelta(days=181)
        return [
            {
                "document_id": "recent-mongo",
                "summary": "recent pytest mongo fact",
                "compressed_at": recent.isoformat(),
            },
            {
                "document_id": "stale-mongo",
                "summary": "stale mongo fact",
                "compressed_at": stale.isoformat(),
            },
            {
                "document_id": "missing-time-mongo",
                "summary": "missing time mongo fact",
            },
        ]


class TimeWindowVectorStore(FakeVectorStore):
    """Fake Milvus fact store with recent, stale, and untimestamped hits."""

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str | None = None,
        top_k: int,
    ) -> list[dict[str, object]]:
        """Return fact hits that require node-level time filtering."""

        self.calls.append(
            {
                "vector": vector,
                "user_id": user_id,
                "session_id": session_id,
                "top_k": top_k,
            }
        )
        recent = datetime.now(UTC) - timedelta(days=3)
        stale = datetime.now(UTC) - timedelta(days=200)
        return [
            {
                "document_id": "recent-vector",
                "summary": "recent pytest vector fact",
                "compressed_at": recent.isoformat(),
            },
            {
                "document_id": "stale-vector",
                "summary": "stale vector fact",
                "compressed_at": stale.isoformat(),
            },
            {
                "document_id": "missing-time-vector",
                "summary": "missing time vector fact",
            },
        ]


class TimeWindowPredictionStore(FakePredictionStore):
    """Fake prediction store with stale and untimestamped prediction hits."""

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str,
        top_k: int,
    ) -> list[dict[str, object]]:
        """Return prediction hits that should not survive recall filtering."""

        self.calls.append(
            {
                "vector": vector,
                "user_id": user_id,
                "session_id": session_id,
                "top_k": top_k,
            }
        )
        stale = datetime.now(UTC) - timedelta(days=181)
        return [
            {
                "id": "stale-prediction",
                "prediction": "stale prediction",
                "rationale": "too old",
                "source_fact_summary": "old fact",
                "generated_at": stale.isoformat(),
            },
            {
                "id": "missing-time-prediction",
                "prediction": "missing time prediction",
                "rationale": "missing time",
                "source_fact_summary": "unknown fact",
            },
        ]


def _state(intents: list[dict[str, object]] | None = None) -> dict[str, object]:
    """Return a graph state with user/session identity and intent split output."""

    return {
        "user_id": "user-1",
        "session_id": "session-1",
        "intent_split_result": intents
        or [
            {
                "sub_intent": "查 pytest 记忆",
                "keywords": ["pytest"],
                "intent_type": "read",
            }
        ],
    }


def _config_without_model(
    top_k: int = 5,
    max_concurrency: int = 15,
    max_intents: int = 3,
    recall_lookback_days: int = 180,
) -> IntentMemoryRecallNodeConfig:
    """Return an enabled recall config that uses candidate fallback ranking."""

    return IntentMemoryRecallNodeConfig(
        enabled=True,
        model="",
        address="",
        url="",
        api_key="",
        context_window=512,
        top_k=top_k,
        recall_lookback_days=recall_lookback_days,
        max_concurrency=max_concurrency,
        max_intents=max_intents,
    )


def _config_with_model(
    top_k: int = 5,
    context_window: int = 10_000,
) -> IntentMemoryRecallNodeConfig:
    """Return an enabled recall config with rerank model settings."""

    return IntentMemoryRecallNodeConfig(
        enabled=True,
        model="recall-model",
        address="recall-service",
        url="https://recall.example.test/v1",
        api_key="recall-key",
        context_window=context_window,
        top_k=top_k,
    )
