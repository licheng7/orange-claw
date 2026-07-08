import asyncio
import json
import sys
import types
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.memory_prediction import (
    MemoryPredictionWriter,
    MilvusMemoryPredictionStore,
    _generate_predictions,
)


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChatModel:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> FakeMessage:
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, str):
            return FakeMessage(response)
        return FakeMessage(json.dumps(response))


class FakeStoreItem:
    def __init__(self, value: dict[str, Any]) -> None:
        self.value = value


class FakeMemoryStore:
    def __init__(self) -> None:
        self.items = {
            "/memories/user_preferences.json": _item(
                "user_preferences",
                [{"text": "User prefers concise engineering answers."}],
            ),
            "/memories/recent_interests.json": _item(
                "recent_interests",
                [{"text": "User is working on memory search features."}],
            ),
        }

    def get(self, namespace, key):  # noqa: ANN001, ANN201
        assert namespace == ("orange-agent", "user-1", "filesystem")
        return self.items.get(key)


class FakeEmbeddings:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.inputs: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [self.vector for _text in texts]


class FakePredictionVectorStore:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.records: list[dict[str, Any]] = []
        self.deleted_ids: list[list[str]] = []
        self.deleted_source_fact: list[tuple[list[str], list[str]]] = []

    def insert_many(self, records: list[dict[str, Any]]) -> None:
        if self.fail:
            raise RuntimeError("milvus down")
        self.records.extend(records)

    def delete_by_ids(self, ids: list[str]) -> None:
        """Record direct deletion requests for regression coverage."""

        self.deleted_ids.append(list(ids))

    def delete_by_source_fact(self, document_ids: list[str], vector_ids: list[str]) -> None:
        """Record source-fact cascade deletion requests for regression coverage."""

        self.deleted_source_fact.append((list(document_ids), list(vector_ids)))


def _item(section: str, entries: list[dict[str, Any]]) -> FakeStoreItem:
    return FakeStoreItem(
        {
            "content": json.dumps(
                {
                    "version": 1,
                    "type": section,
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "entries": entries,
                }
            )
        }
    )


def _config(**overrides: Any) -> AgentConfig:
    values = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "memory": {
            "enabled": True,
            "prediction": {
                "write_enabled": True,
                "collection": "agent_memory_predictions_test",
                "max_predictions_per_fact": 2,
            },
        },
        "embedding": {"dimension": 3},
        "milvus": {"enabled": True},
        **overrides,
    }
    return AgentConfig(**values)


def _fact() -> dict[str, Any]:
    return {
        "document_id": "doc-1",
        "vector_id": "vector-1",
        "user_id": "user-1",
        "session_id": "session-1",
        "topic": "memory",
        "title": "Memory feature",
        "keywords": ["memory"],
        "summary": "User is implementing fact-derived prediction memory.",
    }


def test_generate_predictions_limits_items_and_prompt_is_cautious() -> None:
    chat = FakeChatModel(
        [
            {
                "predictions": [
                    {"prediction": "p1", "rationale": "r1"},
                    {"prediction": "p2", "rationale": "r2"},
                    {"prediction": "p3", "rationale": "r3"},
                ]
            }
        ]
    )

    predictions = _generate_predictions(
        chat,
        _fact(),
        {
            "user_preferences": [{"text": "pref"}],
            "recent_interests": [{"text": "interest"}],
        },
        2,
    )

    assert predictions == [
        {"prediction": "p1", "rationale": "r1"},
        {"prediction": "p2", "rationale": "r2"},
    ]
    prompt = chat.prompts[0]
    assert "宁缺毋滥" in prompt
    assert "Predictions are not facts" not in prompt
    assert "user_preferences" in prompt
    assert "recent_interests" in prompt
    assert "fact-derived prediction memory" in prompt


def test_generate_predictions_returns_empty_on_sse_non_json() -> None:
    chat = FakeChatModel(
        [
            'data: {"choices":[{"delta":{"content":"not json"}}]}\n\ndata: [DONE]',
            'data: {"choices":[{"delta":{"content":"still not json"}}]}\n\ndata: [DONE]',
        ]
    )

    predictions = _generate_predictions(
        chat,
        _fact(),
        {"user_preferences": [], "recent_interests": []},
        2,
    )

    assert predictions == []
    assert len(chat.prompts) == 2


def test_memory_prediction_writer_skips_empty_predictions() -> None:
    chat = FakeChatModel([{"predictions": []}])
    vector_store = FakePredictionVectorStore()
    writer = MemoryPredictionWriter(
        config=_config(),
        memory_store=FakeMemoryStore(),
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    asyncio.run(writer.generate_and_store(_fact()))

    assert vector_store.records == []


def test_memory_prediction_writer_writes_metadata_and_embedding_text() -> None:
    chat = FakeChatModel(
        [{"predictions": [{"prediction": "User may ask for search tests.", "rationale": "r"}]}]
    )
    embeddings = FakeEmbeddings([0.1, 0.2, 0.3])
    vector_store = FakePredictionVectorStore()
    writer = MemoryPredictionWriter(
        config=_config(),
        memory_store=FakeMemoryStore(),
        chat_model=chat,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(writer.generate_and_store(_fact()))

    assert len(vector_store.records) == 1
    record = vector_store.records[0]
    assert isinstance(record["id"], int)
    assert 1 <= record["id"] < 2**63
    assert record["prediction"] == "User may ask for search tests."
    assert record["source_fact_vector_id"] == "vector-1"
    assert isinstance(record["source_fact_vector_id"], str)
    assert record["source_fact_document_id"] == "doc-1"
    assert record["source_fact_summary"] == _fact()["summary"]
    assert record["source_fact_topic"] == "memory"
    assert "generated_at" in record
    assert "User may ask for search tests." in embeddings.inputs[0]
    assert _fact()["summary"] in embeddings.inputs[0]


def test_memory_prediction_writer_logs_failures_without_raising() -> None:
    chat = FakeChatModel(
        [{"predictions": [{"prediction": "User may ask for search tests.", "rationale": "r"}]}]
    )
    writer = MemoryPredictionWriter(
        config=_config(),
        memory_store=FakeMemoryStore(),
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakePredictionVectorStore(fail=True),
    )

    asyncio.run(writer.generate_and_store(_fact()))


def test_milvus_prediction_store_uses_collection_and_session_filter(monkeypatch) -> None:  # noqa: ANN001
    created_clients: list[dict[str, Any]] = []

    class FakeMilvusClient:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_clients.append(kwargs)
            self.search_kwargs = {}
            self.insert_kwargs = {}

        def has_collection(self, collection_name: str) -> bool:
            assert collection_name == "agent_memory_predictions_test"
            return True

        def insert(self, **kwargs):  # noqa: ANN003, ANN201
            self.insert_kwargs = kwargs

        def search(self, **kwargs):  # noqa: ANN003, ANN201
            self.search_kwargs = kwargs
            return [
                [
                    {
                        "entity": {
                            "id": "prediction-1",
                            "prediction": "Prediction",
                            "source_fact_summary": "Summary",
                            "generated_at": "2026-01-01T00:00:00+00:00",
                        },
                        "score": 0.9,
                    }
                ]
            ]

    monkeypatch.setitem(
        sys.modules,
        "pymilvus",
        types.SimpleNamespace(MilvusClient=FakeMilvusClient),
    )
    store = MilvusMemoryPredictionStore.from_config(_config(), dimension=3)
    store.insert_many([{"id": "prediction-1", "vector": [0.1, 0.2, 0.3]}])
    results = store.search(
        vector=[0.1, 0.2, 0.3],
        user_id='user-"1',
        session_id='session-"1',
        top_k=5,
    )

    assert created_clients == [
        {
            "uri": "http://10.88.7.104:19530",
            "db_name": "orange_claw",
            "timeout": 5.0,
        }
    ]
    assert store._client.insert_kwargs["collection_name"] == "agent_memory_predictions_test"
    assert store._client.insert_kwargs["timeout"] == 5.0
    assert store._client.search_kwargs["filter"] == (
        'user_id == "user-\\"1" && session_id == "session-\\"1"'
    )
    assert store._client.search_kwargs["timeout"] == 5.0
    assert store._client.search_kwargs["limit"] == 5
    assert "source_fact_summary" in store._client.search_kwargs["output_fields"]
    assert results[0]["prediction"] == "Prediction"
    assert results[0]["generated_at"] == "2026-01-01T00:00:00+00:00"


def test_milvus_prediction_store_delete_preserves_integer_ids() -> None:
    """Verify deletion keeps Milvus int64 primary keys as integers."""

    class FakeMilvusClient:
        def __init__(self) -> None:
            self.delete_kwargs: dict[str, Any] = {}
            self.created: dict[str, Any] = {}

        def has_collection(self, collection_name: str) -> bool:
            """Pretend the prediction collection already exists."""

            _ = collection_name
            return True

        def create_collection(self, **kwargs):  # noqa: ANN003, ANN201
            """Record collection creation kwargs when the store builds."""

            self.created = kwargs

        def delete(self, **kwargs):  # noqa: ANN003, ANN201
            self.delete_kwargs = kwargs

    client = FakeMilvusClient()
    store = MilvusMemoryPredictionStore(
        client,
        collection_name="agent_memory_predictions_test",
        dimension=3,
        metric_type="COSINE",
        timeout_seconds=5.0,
    )

    store.delete_by_ids([123, "456", "", None, 123])

    assert client.delete_kwargs["collection_name"] == "agent_memory_predictions_test"
    assert client.delete_kwargs["ids"] == [123, "456"]
    assert client.delete_kwargs["timeout"] == 5.0


def test_milvus_prediction_store_delete_by_source_fact_preserves_identifier_types() -> None:
    """Verify source-fact deletion accepts mixed identifier types."""

    class FakeMilvusClient:
        def __init__(self) -> None:
            self.delete_kwargs: dict[str, Any] = {}

        def has_collection(self, collection_name: str) -> bool:
            _ = collection_name
            return True

        def create_collection(self, **kwargs):  # noqa: ANN003, ANN201
            _ = kwargs

        def delete(self, **kwargs):  # noqa: ANN003, ANN201
            self.delete_kwargs = kwargs

    client = FakeMilvusClient()
    store = MilvusMemoryPredictionStore(
        client,
        collection_name="agent_memory_predictions_test",
        dimension=3,
        metric_type="COSINE",
        timeout_seconds=5.0,
    )

    store.delete_by_source_fact([101, "202"], [303, "404"])

    assert "source_fact_document_id in [101, \"202\"]" in client.delete_kwargs["filter"]
    assert "source_fact_vector_id in [303, \"404\"]" in client.delete_kwargs["filter"]
