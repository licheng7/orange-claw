import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from orange_agent.config import AgentConfig
from orange_agent.memory_inspect import (
    COMPRESSED_FACTS,
    EXPERIENCE_LESSONS,
    FACT_VECTORS,
    LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
    LONG_TERM_PROFILE,
    PREDICTIONS,
    RECENT_PROFILE,
    STORED_IN_LABELS,
    LongTermMemoryManagerTool,
    MilvusFactInspectStore,
)


class FakeCursor:
    def __init__(self, documents: list[dict[str, object]]) -> None:
        self.documents = list(documents)

    def sort(self, fields):  # noqa: ANN001, ANN201
        for field, direction in reversed(fields):
            self.documents.sort(key=lambda item: str(item.get(field, "")), reverse=direction < 0)
        return self

    def limit(self, limit: int):  # noqa: ANN201
        self.documents = self.documents[:limit]
        return self

    def __iter__(self):  # noqa: ANN204
        return iter(self.documents)


class FakeCollection:
    def __init__(self, documents: list[dict[str, object]], *, fail: bool = False) -> None:
        self.documents = documents
        self.fail = fail
        self.find_calls = []

    def find(self, query: dict[str, object]):  # noqa: ANN201
        self.find_calls.append(query)
        if self.fail:
            raise RuntimeError("mongo failed")
        documents = [
            document
            for document in self.documents
            if all(document.get(key) == value for key, value in query.items())
        ]
        return FakeCursor(documents)


class FakeMemoryStore:
    def __init__(self, *, fail_recent_profile: bool = False) -> None:
        self.profile = {
            "/memories/user_identity.json": {
                "content": json.dumps(
                    {
                        "type": "user_identity",
                        "updated_at": "2026-01-05T00:00:00+00:00",
                        "fields": {
                            "assistant_name": "小橘子",
                            "speaking_style": "",
                            "user_name": "李雷",
                            "user_address": "主人",
                        },
                        "onboarding_id": "onboarding:user-1",
                        "session_id": "session-1",
                        "source": "onboarding",
                    }
                )
            },
            "/memories/user_preferences.json": {
                "content": json.dumps(
                    {
                        "updated_at": "2026-01-04T00:00:00+00:00",
                        "entries": [
                            {
                                "text": "User prefers pytest.",
                                "evidence": "They asked for pytest coverage.",
                                "mentioned_at": "2026-01-04T00:00:00+00:00",
                            }
                        ],
                    }
                )
            },
            "/memories/recent_interests.json": {
                "content": json.dumps(
                    {
                        "updated_at": "2026-01-03T00:00:00+00:00",
                        "entries": [{"text": "User is exploring memory tools."}],
                    }
                )
            },
            "/memories/long_term_rules.json": {
                "content": json.dumps(
                    {
                        "updated_at": "2026-01-02T00:00:00+00:00",
                        "entries": [{"text": "Always use pytest."}],
                    }
                )
            },
        }
        self._compressed_collection = FakeCollection(
            [
                {
                    "_id": "doc-1",
                    "kind": "compressed_topic_memory",
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "topic": "testing",
                    "title": "Pytest decision",
                    "keywords": ["pytest"],
                    "summary": "User chose pytest.",
                    "raw_turn_ids": ["turn-1"],
                    "compressed_at": "2026-01-05T00:00:00+00:00",
                    "vector_status": "stored",
                },
                {
                    "_id": "doc-2",
                    "kind": "compressed_topic_memory",
                    "user_id": "user-1",
                    "session_id": "session-2",
                    "topic": "memory",
                    "title": "Memory inspection",
                    "keywords": ["memory"],
                    "summary": "User planned a memory inspector.",
                    "raw_turn_ids": ["turn-2"],
                    "compressed_at": "2026-01-06T00:00:00+00:00",
                    "vector_status": "stored",
                },
            ]
        )
        self._recent_profile_collection = FakeCollection(
            [
                {
                    "kind": "recent_profile_memory",
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "category": "goals",
                    "label": "Ship memory manager",
                    "details": "Read-only first.",
                    "first_seen_at": "2026-01-01T00:00:00+00:00",
                    "last_seen_at": "2026-01-07T00:00:00+00:00",
                    "source_turn_id": "turn-3",
                }
            ],
            fail=fail_recent_profile,
        )
        self.keyword_calls = []

    def get(self, namespace, key):  # noqa: ANN001, ANN201
        assert namespace == ("orange-agent", "user-1", "filesystem")
        value = self.profile.get(key)
        return SimpleNamespace(value=value) if value else None

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int,
    ) -> list[dict[str, object]]:
        self.keyword_calls.append({"user_id": user_id, "query": query, "top_k": top_k})
        return [
            {
                "document_id": "doc-2",
                "user_id": user_id,
                "session_id": "session-2",
                "topic": "memory",
                "title": "Memory inspection",
                "keywords": ["memory"],
                "summary": "User planned a memory inspector.",
                "compressed_at": "2026-01-06T00:00:00+00:00",
            }
        ]


class FakeEmbeddings:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.inputs: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [[0.1] * self.dimension for _text in texts]


class FakeVectorStore:
    def __init__(self, rows: list[dict[str, object]], *, fail: bool = False) -> None:
        self.rows = rows
        self.fail = fail
        self.search_calls = []
        self.list_calls = []

    def list_recent(self, **kwargs):  # noqa: ANN003, ANN201
        self.list_calls.append(kwargs)
        if self.fail:
            raise RuntimeError("milvus failed")
        return self.rows[: kwargs["limit"]]

    def search(self, **kwargs):  # noqa: ANN003, ANN201
        self.search_calls.append(kwargs)
        if self.fail:
            raise RuntimeError("milvus failed")
        return self.rows[: kwargs["top_k"]]


class FakeMilvusClient:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.query_calls = []

    def query(self, **kwargs):  # noqa: ANN003, ANN201
        self.query_calls.append(kwargs)
        return self.rows


def _config(**overrides) -> AgentConfig:  # noqa: ANN003
    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={
            "enabled": True,
            "inspect": {"enabled": True},
            "experience": {"enabled": True},
        },
        embedding={"dimension": 3},
        milvus={"enabled": True},
        **overrides,
    )


def _tool(store: FakeMemoryStore, **kwargs) -> LongTermMemoryManagerTool:  # noqa: ANN003
    return LongTermMemoryManagerTool(
        config=_config(),
        memory_store=store,
        embeddings=kwargs.get("embeddings", FakeEmbeddings(3)),
        fact_vector_store=kwargs.get(
            "fact_vector_store",
            FakeVectorStore(
                [
                    {
                        "id": "vector-1",
                        "document_id": "doc-1",
                        "user_id": "user-1",
                        "session_id": "session-1",
                        "topic": "testing",
                        "title": "Pytest decision",
                        "keywords": ["pytest"],
                        "summary": "User chose pytest.",
                        "compressed_at": "2026-01-05T00:00:00+00:00",
                    }
                ]
            ),
        ),
        prediction_vector_store=kwargs.get(
            "prediction_vector_store",
            FakeVectorStore(
                [
                    {
                        "id": "prediction-1",
                        "user_id": "user-1",
                        "session_id": "session-1",
                        "prediction": "User may ask for pytest tests.",
                        "rationale": "They chose pytest.",
                        "source_fact_document_id": "doc-1",
                        "source_fact_vector_id": "vector-1",
                        "source_fact_topic": "testing",
                        "source_fact_summary": "User chose pytest.",
                        "generated_at": "2026-01-08T00:00:00+00:00",
                    }
                ]
            ),
        ),
        experience_vector_store=kwargs.get(
            "experience_vector_store",
            FakeVectorStore(
                [
                    {
                        "id": "lesson-1",
                        "user_id": "user-1",
                        "session_id": "session-1",
                        "scenario": "User asked for tests.",
                        "guidance": "Add regression tests.",
                        "lesson": "Cover public behavior.",
                        "trigger_reasons": ["testing"],
                        "extracted_at": "2026-01-09T00:00:00+00:00",
                        "updated_at": "2026-01-09T00:00:00+00:00",
                    }
                ]
            ),
        ),
    )


@pytest.mark.asyncio
async def test_memory_inspect_rejects_blank_runtime_user_id() -> None:
    """Verify memory inspection fails when the runtime user identity is missing."""

    with pytest.raises(RuntimeError, match="user_id is required"):
        await _tool(FakeMemoryStore()).inspect(
            runtime={"configurable": {"user_id": "   ", "session_id": "session-1"}},
        )


@pytest.mark.asyncio
async def test_memory_inspect_lists_default_groups_and_hides_collection_names() -> None:
    raw = await _tool(FakeMemoryStore()).inspect(
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert [group["dimension"] for group in result["groups"]] == [
        LONG_TERM_PROFILE,
        COMPRESSED_FACTS,
        RECENT_PROFILE,
        FACT_VECTORS,
        PREDICTIONS,
        EXPERIENCE_LESSONS,
    ]
    assert result["total_items"] == 10
    serialized = json.dumps(result, ensure_ascii=False)
    identity_items = result["groups"][0]["items"]
    assert identity_items[0]["fields"]["speaking_style"] == ""
    assert "agent_memory_vectors" not in serialized
    assert "agent_compressed_memory" not in serialized
    assert STORED_IN_LABELS[LONG_TERM_PROFILE] in serialized
    assert STORED_IN_LABELS[FACT_VECTORS] in serialized
    assert any(
        item.get("text") == "Always use pytest."
        for item in result["groups"][0]["items"]
    )


@pytest.mark.asyncio
async def test_memory_inspect_clamps_limit_and_warns() -> None:
    raw = await _tool(FakeMemoryStore()).inspect(
        limit=99,
        dimensions=[COMPRESSED_FACTS],
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert result["warnings"] == ["limit_clamped_to_50"]
    assert len(result["groups"][0]["items"]) <= 50


@pytest.mark.asyncio
async def test_memory_inspect_marks_fact_and_prediction_relationships() -> None:
    raw = await _tool(FakeMemoryStore()).inspect(
        dimensions=[COMPRESSED_FACTS, FACT_VECTORS, PREDICTIONS],
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)
    by_dimension = {group["dimension"]: group["items"] for group in result["groups"]}

    assert by_dimension[COMPRESSED_FACTS][0]["document_id"] == "doc-2"
    assert by_dimension[FACT_VECTORS][0]["document_id"] == "doc-1"
    assert by_dimension[PREDICTIONS][0]["source_fact_document_id"] == "doc-1"
    assert by_dimension[PREDICTIONS][0]["source_fact_vector_id"] == "vector-1"


@pytest.mark.asyncio
async def test_memory_inspect_skips_evicted_prediction_rows() -> None:
    """Verify inspection filters out inactive prediction vector rows."""

    store = FakeMemoryStore()
    embeddings = FakeEmbeddings(3)
    prediction_vector_store = FakeVectorStore(
        [
            {
                "id": "prediction-1",
                "user_id": "user-1",
                "session_id": "session-1",
                "prediction": "User may ask for pytest tests.",
                "rationale": "They chose pytest.",
                "source_fact_document_id": "doc-1",
                "source_fact_vector_id": "vector-1",
                "source_fact_topic": "testing",
                "source_fact_summary": "User chose pytest.",
                "generated_at": "2026-01-08T00:00:00+00:00",
                "status": "evicted",
            }
        ]
    )

    raw = await _tool(
        store,
        embeddings=embeddings,
        prediction_vector_store=prediction_vector_store,
    ).inspect(
        dimensions=[PREDICTIONS],
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert result["groups"][0]["items"] == []


@pytest.mark.asyncio
async def test_memory_inspect_query_uses_embedding_and_mongo_keyword_search() -> None:
    store = FakeMemoryStore()
    embeddings = FakeEmbeddings(3)
    fact_vector_store = FakeVectorStore([])

    raw = await _tool(
        store,
        embeddings=embeddings,
        fact_vector_store=fact_vector_store,
    ).inspect(
        query="memory",
        dimensions=[COMPRESSED_FACTS, FACT_VECTORS],
        limit=3,
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert store.keyword_calls == [{"user_id": "user-1", "query": "memory", "top_k": 3}]
    assert embeddings.inputs == ["memory"]
    assert fact_vector_store.search_calls[0]["top_k"] == 3
    assert result["groups"][0]["items"][0]["document_id"] == "doc-2"


@pytest.mark.asyncio
async def test_memory_inspect_storage_failure_keeps_other_groups() -> None:
    raw = await _tool(FakeMemoryStore(fail_recent_profile=True)).inspect(
        dimensions=[LONG_TERM_PROFILE, RECENT_PROFILE],
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert [group["dimension"] for group in result["groups"]] == [LONG_TERM_PROFILE]
    assert "recent_profile_failed" in result["warnings"]
    assert result["total_items"] == 4


def test_memory_inspect_tool_exposes_expected_name_and_args() -> None:
    inspect_tool = _tool(FakeMemoryStore()).as_tool()

    assert inspect_tool.name == LONG_TERM_MEMORY_MANAGER_TOOL_NAME
    assert {"query", "dimensions", "limit", "scope"}.issubset(inspect_tool.args)
    assert "config" not in inspect_tool.args
    assert "MongoDB/Milvus-backed" in inspect_tool.description
    assert "does not access orange_workspace" in inspect_tool.description
    assert "local workspace files" in inspect_tool.description
    for dimension in (
        LONG_TERM_PROFILE,
        COMPRESSED_FACTS,
        RECENT_PROFILE,
        FACT_VECTORS,
        PREDICTIONS,
        EXPERIENCE_LESSONS,
    ):
        assert dimension in inspect_tool.description


def test_milvus_fact_inspect_store_queries_metadata_without_vectors() -> None:
    class FakeMilvusClient:
        def __init__(self) -> None:
            self.query_kwargs = {}

        def query(self, **kwargs):  # noqa: ANN003, ANN201
            self.query_kwargs = kwargs
            return [
                {
                    "id": "vector-1",
                    "document_id": "doc-1",
                    "vector": [0.1, 0.2, 0.3],
                    "compressed_at": datetime(2026, 1, 1, tzinfo=UTC),
                }
            ]

    client = FakeMilvusClient()
    store = MilvusFactInspectStore(client, collection_name="agent_memory_vectors")

    rows = store.list_recent(
        user_id='user-"1',
        session_id="session-1",
        limit=5,
        scope="all_sessions",
    )

    assert client.query_kwargs["filter"] == 'user_id == "user-\\"1"'
    assert "vector" not in client.query_kwargs["output_fields"]
    assert "vector" not in rows[0]
