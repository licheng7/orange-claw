import asyncio
import json
import time

import pytest
from orange_agent.config import IntentMemoryRecallNodeConfig
from orange_agent.graph.nodes.intent_memory_recall import (
    INTENT_MEMORY_RECALL_STATE_KEY,
    IntentMemoryRecallNode,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY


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
    ) -> list[dict[str, object]]:
        """Return one fact per keyword query while recording identity filters."""

        self.calls.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": top_k,
            }
        )
        return [
            {
                "document_id": "doc-mongo",
                "summary": f"mongo summary for {query}",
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

    assert {call["query"] for call in store.calls} == {"pytest", "测试"}
    assert all(call["user_id"] == "user-1" for call in store.calls)
    assert all(call["session_id"] == "session-1" for call in store.calls)
    assert len(vector_store.calls) == 2
    assert len(prediction_store.calls) == 2
    assert all(call["session_id"] == "session-1" for call in vector_store.calls)
    assert all(call["session_id"] == "session-1" for call in prediction_store.calls)
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][0]["intent_type"] == "read"
    assert result[INTENT_MEMORY_RECALL_STATE_KEY][1]["intent_type"] == "write"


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
        "mongo summary for first",
        "mongo summary for second",
        "mongo summary for third",
    ]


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


@pytest.mark.asyncio
async def test_intent_memory_recall_llm_selects_and_compresses_results() -> None:
    model = FakeRecallModel('{"results":[{"id":"doc-vector","text":"compressed vector"}]}')
    node = IntentMemoryRecallNode(
        _config_with_model(top_k=2),
        memory_store=FakeMemoryStore(),
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionStore(),
        model=model,
    )

    result = await node(_state())

    results = result[INTENT_MEMORY_RECALL_STATE_KEY][0]["results"]
    assert results == [
        {
            "text": "compressed vector",
            "kind": "fact",
            "source": "milvus_fact",
            "document_id": "doc-vector",
            "source_fact_summary": "",
        }
    ]
    payload = json.loads(model.calls[0][1].content.split("Payload:\n", 1)[1])
    assert payload["sub_intent"] == "查 pytest 记忆"


@pytest.mark.asyncio
async def test_intent_memory_recall_bad_llm_json_falls_back_to_top_k_candidates() -> None:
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


class DuplicateMemoryStore(FakeMemoryStore):
    """Fake Mongo store that duplicates a Milvus fact by document id."""

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        query: str,
        top_k: int,
    ) -> list[dict[str, object]]:
        """Return a document-id fact and a text-only fact."""

        self.calls.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "top_k": top_k,
            }
        )
        return [
            {"document_id": "doc-dupe", "summary": "same fact"},
            {"summary": "text-only fact"},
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
    ) -> list[dict[str, object]]:
        """Delay before delegating to the base fake keyword search."""

        await asyncio.sleep(self.delay_seconds)
        return await super().akeyword_search_compressed_memories(
            user_id=user_id,
            session_id=session_id,
            query=query,
            top_k=top_k,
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
            {"document_id": "doc-dupe", "summary": "same fact"},
            {"summary": "text-only fact"},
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
        max_concurrency=max_concurrency,
    )


def _config_with_model(top_k: int = 5) -> IntentMemoryRecallNodeConfig:
    """Return an enabled recall config with rerank model settings."""

    return IntentMemoryRecallNodeConfig(
        enabled=True,
        model="recall-model",
        address="recall-service",
        url="https://recall.example.test/v1",
        api_key="recall-key",
        context_window=2048,
        top_k=top_k,
    )
