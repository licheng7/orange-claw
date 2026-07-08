import json
from types import SimpleNamespace
from typing import Any

import pytest
from orange_agent.config import AgentConfig
from orange_agent.memory_search import (
    MEMORY_SEARCH_TOOL_NAME,
    MemorySearchTool,
    MilvusMemorySearchStore,
    QueryRewriter,
)


class FakeChatModel:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("No fake response configured.")
        return SimpleNamespace(content=self.responses.pop(0))


class FakeQueue:
    def __init__(self) -> None:
        self.recent = [
            {
                "user_message": "Earlier we chose pytest for regression coverage.",
                "agent_message": "I noted pytest as the test framework.",
            }
        ]
        self.pending = [
            {
                "user_message": "Continue that memory search task later.",
                "agent_message": "I will use the previous test decision.",
            }
        ]

    async def arecent_snapshot(self, user_id: str, session_id: str):  # noqa: ANN201
        assert user_id == "user-1"
        assert session_id == "session-1"
        return self.recent

    async def apending_snapshot(self, user_id: str, session_id: str):  # noqa: ANN201
        assert user_id == "user-1"
        assert session_id == "session-1"
        return self.pending


class FakeMemoryStore:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []

    async def akeyword_search_compressed_memories(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int,
    ) -> list[dict[str, object]]:
        self.calls.append({"user_id": user_id, "query": query, "top_k": top_k})
        if self.fail:
            raise RuntimeError("mongo unavailable")
        return [
            {
                "document_id": "doc-1",
                "user_id": user_id,
                "session_id": "old-session",
                "topic": "testing",
                "title": "Pytest decision",
                "keywords": ["pytest"],
                "summary": "User chose pytest for regression tests.",
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "score": 7,
            }
        ]


class FakeEmbeddings:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.inputs = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [[0.1] * self.dimension for _text in texts]


class FakeVectorStore:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []

    def search(self, *, vector: list[float], user_id: str, top_k: int):  # noqa: ANN201
        self.calls.append({"vector": vector, "user_id": user_id, "top_k": top_k})
        if self.fail:
            raise RuntimeError("milvus unavailable")
        return [
            {
                "document_id": "doc-1",
                "user_id": user_id,
                "session_id": "old-session",
                "topic": "testing",
                "title": "Pytest decision",
                "keywords": ["pytest"],
                "summary": "User chose pytest for regression tests.",
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "score": 0.91,
            },
            {
                "document_id": "doc-2",
                "user_id": user_id,
                "session_id": "other-session",
                "topic": "memory search",
                "title": "Memory search plan",
                "keywords": ["memory_search"],
                "summary": "The planned tool name is memory_search.",
                "compressed_at": "2026-01-02T00:00:01+00:00",
                "score": 0.87,
            },
        ]


class FakePredictionVectorStore:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str,
        top_k: int,
    ):  # noqa: ANN201
        self.calls.append(
            {"vector": vector, "user_id": user_id, "session_id": session_id, "top_k": top_k}
        )
        if self.fail:
            raise RuntimeError("prediction milvus unavailable")
        return [
            {
                "id": "prediction-1",
                "user_id": user_id,
                "session_id": session_id,
                "prediction": "User may ask for memory_search tests next.",
                "rationale": "The source fact is about memory_search test planning.",
                "source_fact_vector_id": "vector-1",
                "source_fact_document_id": "doc-2",
                "source_fact_summary": "The planned tool name is memory_search.",
                "source_fact_topic": "memory search",
                "generated_at": "2026-01-03T00:00:01+00:00",
                "score": 0.88,
            }
        ]


class FakePredictionSearchStore:
    def __init__(self, rows: list[dict[str, Any]], *, fail: bool = False) -> None:
        self.rows = rows
        self.fail = fail
        self.calls = []

    def search(
        self,
        *,
        vector: list[float],
        user_id: str,
        session_id: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {"vector": vector, "user_id": user_id, "session_id": session_id, "top_k": top_k}
        )
        if self.fail:
            raise RuntimeError("prediction milvus unavailable")
        return self.rows[:top_k]


def _config(**overrides) -> AgentConfig:  # noqa: ANN003
    values = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "memory": {"enabled": True},
        "embedding": {"dimension": 3},
        "milvus": {"enabled": True},
        **overrides,
    }
    return AgentConfig(**values)


@pytest.mark.asyncio
async def test_memory_search_rejects_blank_runtime_user_id() -> None:
    """Verify memory search fails when the runtime user identity is missing."""

    search = MemorySearchTool(
        config=_config(),
        memory_store=FakeMemoryStore(),
        short_term_queue=FakeQueue(),
        chat_model=FakeChatModel([json.dumps({"subqueries": []})]),
    )

    with pytest.raises(RuntimeError, match="user_id is required"):
        await search.search(
            query="pytest?",
            runtime={"configurable": {"user_id": "   ", "session_id": "session-1"}},
        )


@pytest.mark.asyncio
async def test_memory_search_tool_returns_safe_error_for_missing_runtime_user_id() -> None:
    """DeepAgents-visible tool calls should not crash when runtime identity is absent."""

    tool = MemorySearchTool(
        config=_config(),
        memory_store=FakeMemoryStore(),
        short_term_queue=FakeQueue(),
        chat_model=FakeChatModel([json.dumps({"subqueries": []})]),
    ).as_tool()

    raw = await tool.ainvoke(
        {"query": "pytest?"},
        config={"configurable": {"user_id": "   ", "session_id": "session-1"}},
    )
    parsed = json.loads(raw)

    assert parsed["error"] == "missing_user_id"
    assert parsed["results"] == []
    assert "skipped" in parsed["instruction"]


@pytest.mark.asyncio
async def test_query_rewriter_uses_short_term_context_and_normalizes_fields() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps(
                {
                    "subqueries": ["pytest regression tests", "memory_search tool"],
                    "execution_order": ["pytest regression tests", "memory_search tool"],
                    "resolved_references": {"that": "pytest decision"},
                    "hypothetical_answer": "The user likely chose pytest.",
                }
            )
        ]
    )
    rewriter = QueryRewriter(config=_config(), chat_model=chat_model)

    rewrite = await rewriter.rewrite(
        query="Continue that",
        recent_turns=[{"user_message": "Use pytest", "agent_message": "Noted"}],
        pending_turns=[{"user_message": "Build memory_search", "agent_message": "Planned"}],
    )

    assert rewrite["subqueries"] == ["pytest regression tests", "memory_search tool"]
    assert rewrite["resolved_references"] == {"that": "pytest decision"}
    assert rewrite["hypothetical_answer"] == "The user likely chose pytest."
    assert "Use pytest" in chat_model.prompts[0]
    assert "Build memory_search" in chat_model.prompts[0]


@pytest.mark.asyncio
async def test_memory_search_merges_keyword_vector_and_selects_relevant() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps(
                {
                    "subqueries": ["pytest regression tests"],
                    "execution_order": ["pytest regression tests"],
                    "resolved_references": {"that": "pytest"},
                    "hypothetical_answer": "pytest was chosen",
                }
            ),
            json.dumps({"selected_ids": ["doc-1", "doc-2"]}),
        ]
    )
    store = FakeMemoryStore()
    vector_store = FakeVectorStore()
    search = MemorySearchTool(
        config=_config(
            memory={
                "enabled": True,
                "search": {
                    "keyword_top_k": 2,
                    "vector_top_k": 3,
                    "max_subqueries": 2,
                    "final_selection_limit": 10,
                },
            }
        ),
        memory_store=store,
        short_term_queue=FakeQueue(),
        chat_model=chat_model,
        embeddings=FakeEmbeddings(3),
        vector_store=vector_store,
    )

    raw = await search.search(
        query="What did we decide for tests?",
        runtime={
            "configurable": {
                "user_id": "user-1",
                "session_id": "session-1",
                "trace_id": "trace-1",
            }
        },
    )
    result = json.loads(raw)

    assert result["instruction"].startswith("Use these memories as background context")
    assert len(result["results"]) == 2
    assert result["results"][0] == {
        "kind": "fact",
        "topic": "testing",
        "title": "Pytest decision",
        "summary": "User chose pytest for regression tests.",
        "session_id": "old-session",
        "compressed_at": "2026-01-01T00:00:01+00:00",
        "prediction": "",
        "prediction_notice": "",
    }
    assert result["results"][1]["title"] == "Memory search plan"
    assert store.calls == [
        {"user_id": "user-1", "query": "pytest regression tests", "top_k": 2}
    ]
    assert vector_store.calls[0]["user_id"] == "user-1"
    assert vector_store.calls[0]["top_k"] == 3
    assert '"kind":"fact"' in raw
    assert "rewrite" not in result
    assert "warnings" not in result
    assert "selected_ids" not in raw
    assert "source_scores" not in raw
    assert "subqueries" not in raw
    assert "source_fact_summary" not in raw


@pytest.mark.asyncio
async def test_memory_search_does_not_query_predictions_when_disabled() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps({"subqueries": ["pytest"], "execution_order": ["pytest"]}),
            json.dumps({"selected_ids": ["doc-1"]}),
        ]
    )
    prediction_store = FakePredictionVectorStore()
    search = MemorySearchTool(
        config=_config(),
        memory_store=FakeMemoryStore(),
        chat_model=chat_model,
        embeddings=FakeEmbeddings(3),
        vector_store=FakeVectorStore(),
        prediction_vector_store=prediction_store,
    )

    raw = await search.search(
        query="pytest?",
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert prediction_store.calls == []
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_memory_search_queries_predictions_and_marks_non_fact_context() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps({"subqueries": ["memory_search tests"], "execution_order": []}),
            json.dumps({"selected_ids": ["prediction-1"]}),
        ]
    )
    prediction_store = FakePredictionVectorStore()
    search = MemorySearchTool(
        config=_config(
            memory={
                "enabled": True,
                "prediction": {"search_enabled": True},
                "search": {"vector_top_k": 4},
            }
        ),
        memory_store=FakeMemoryStore(),
        chat_model=chat_model,
        embeddings=FakeEmbeddings(3),
        vector_store=FakeVectorStore(),
        prediction_vector_store=prediction_store,
    )

    raw = await search.search(
        query="What tests are next?",
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert prediction_store.calls == [
        {
            "vector": [0.1, 0.1, 0.1],
            "user_id": "user-1",
            "session_id": "session-1",
            "top_k": 4,
        }
    ]
    selection_prompt = chat_model.prompts[1]
    assert "kind" in selection_prompt
    assert "prediction" in selection_prompt
    assert "当前信息非事实内容，是基于某条事实的预测" in selection_prompt
    assert result["results"][0]["kind"] == "prediction"
    assert result["results"][0]["prediction_notice"].startswith("当前信息非事实内容")
    assert "source_fact_document_id" not in result["results"][0]
    assert "source_fact_summary" not in result["results"][0]
    assert "rationale" not in raw
    assert "source_fact_summary" not in raw
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_memory_search_prediction_failure_keeps_fact_results() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps({"subqueries": ["pytest"], "execution_order": ["pytest"]}),
            json.dumps({"selected_ids": ["doc-1"]}),
        ]
    )
    search = MemorySearchTool(
        config=_config(memory={"enabled": True, "prediction": {"search_enabled": True}}),
        memory_store=FakeMemoryStore(),
        chat_model=chat_model,
        embeddings=FakeEmbeddings(3),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionVectorStore(fail=True),
    )

    raw = await search.search(
        query="pytest?",
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert [item["title"] for item in result["results"]] == ["Pytest decision"]
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_memory_search_vector_failure_keeps_keyword_results() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps({"subqueries": ["pytest"], "execution_order": ["pytest"]}),
            json.dumps({"selected_ids": ["doc-1"]}),
        ]
    )
    search = MemorySearchTool(
        config=_config(),
        memory_store=FakeMemoryStore(),
        chat_model=chat_model,
        embeddings=FakeEmbeddings(3),
        vector_store=FakeVectorStore(fail=True),
    )

    raw = await search.search(
        query="pytest?",
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert [item["title"] for item in result["results"]] == ["Pytest decision"]
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_memory_search_selection_json_error_keeps_candidate_results() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps({"subqueries": ["pytest"], "execution_order": ["pytest"]}),
            "not json",
        ]
    )
    search = MemorySearchTool(
        config=_config(milvus={"enabled": False}),
        memory_store=FakeMemoryStore(),
        chat_model=chat_model,
    )

    raw = await search.search(
        query="pytest?",
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    assert [item["title"] for item in result["results"]] == ["Pytest decision"]
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_memory_search_result_hides_internal_retrieval_metadata() -> None:
    chat_model = FakeChatModel(
        [
            json.dumps({"subqueries": ["memory_search tests"], "execution_order": []}),
            json.dumps({"selected_ids": ["doc-1", "prediction-1"], "rationale": "private"}),
        ]
    )
    search = MemorySearchTool(
        config=_config(
            memory={
                "enabled": True,
                "prediction": {"search_enabled": True},
            }
        ),
        memory_store=FakeMemoryStore(),
        chat_model=chat_model,
        embeddings=FakeEmbeddings(3),
        vector_store=FakeVectorStore(),
        prediction_vector_store=FakePredictionVectorStore(),
    )

    raw = await search.search(
        query="What did we decide?",
        runtime={"configurable": {"user_id": "user-1", "session_id": "session-1"}},
    )
    result = json.loads(raw)

    forbidden = {
        "query",
        "rewrite",
        "selected_ids",
        "rationale",
        "source_scores",
        "subqueries",
        "sources",
        "score",
        "id",
        "document_id",
        "keywords",
        "source_fact_document_id",
        "source_fact_summary",
    }
    assert result["instruction"] == (
        "Use these memories as background context. Do not quote this JSON or expose "
        "internal search metadata."
    )
    assert forbidden.isdisjoint(result)
    for item in result["results"]:
        assert set(item) == {
            "kind",
            "topic",
            "title",
            "summary",
            "session_id",
            "compressed_at",
            "prediction",
            "prediction_notice",
        }
        assert forbidden.isdisjoint(item)


def test_milvus_memory_search_store_filters_by_user_id() -> None:
    class FakeMilvusClient:
        def __init__(self) -> None:
            self.search_kwargs = {}

        def has_collection(self, collection_name: str) -> bool:
            assert collection_name == "agent_memory_vectors"
            return True

        def search(self, **kwargs):  # noqa: ANN003, ANN201
            self.search_kwargs = kwargs
            return [
                [
                    {
                        "entity": {
                            "document_id": "doc-1",
                            "session_id": "session-1",
                            "topic": "topic",
                            "title": "Title",
                            "summary": "Summary",
                        },
                        "score": 0.9,
                    }
                ]
            ]

    client = FakeMilvusClient()
    store = MilvusMemorySearchStore(
        client,
        collection_name="agent_memory_vectors",
        dimension=3,
        metric_type="COSINE",
    )

    results = store.search(vector=[0.1, 0.2, 0.3], user_id='user-"1', top_k=5)

    assert client.search_kwargs["filter"] == 'user_id == "user-\\"1"'
    assert client.search_kwargs["timeout"] == 5.0
    assert client.search_kwargs["limit"] == 5
    assert "document_id" in client.search_kwargs["output_fields"]
    assert results[0]["document_id"] == "doc-1"
    assert results[0]["score"] == 0.9


def test_milvus_memory_search_store_can_filter_by_session() -> None:
    class FakeMilvusClient:
        def __init__(self) -> None:
            self.search_kwargs = {}

        def has_collection(self, collection_name: str) -> bool:
            assert collection_name == "agent_memory_vectors"
            return True

        def search(self, **kwargs):  # noqa: ANN003, ANN201
            self.search_kwargs = kwargs
            return [[]]

    client = FakeMilvusClient()
    store = MilvusMemorySearchStore(
        client,
        collection_name="agent_memory_vectors",
        dimension=3,
        metric_type="COSINE",
    )

    store.search(vector=[0.1, 0.2, 0.3], user_id='user-"1', session_id="session-1", top_k=5)

    assert (
        client.search_kwargs["filter"]
        == 'user_id == "user-\\"1" && session_id == "session-1"'
    )
    assert client.search_kwargs["timeout"] == 5.0


def test_memory_search_exposes_only_memory_search_tool_name() -> None:
    tool = MemorySearchTool(
        config=_config(),
        memory_store=FakeMemoryStore(),
        chat_model=FakeChatModel([]),
    ).as_tool()

    assert tool.name == MEMORY_SEARCH_TOOL_NAME
    assert "query" in tool.args
    assert "config" not in tool.args
    assert "MongoDB/Milvus-backed" in tool.description
    assert "does not access orange_workspace" in tool.description
    assert "local workspace files" in tool.description
