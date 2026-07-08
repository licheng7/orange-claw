import asyncio
import re
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from orange_agent.memory_store import MongoMemoryStore, user_memory_namespace
from orange_agent.short_term_memory import ShortTermTurn


class FakeCursor:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents

    def sort(self, fields: list[tuple[str, int]]) -> "FakeCursor":
        for field, direction in reversed(fields):
            self._documents.sort(key=lambda document: document[field], reverse=direction < 0)
        return self

    def skip(self, offset: int) -> "FakeCursor":
        self._documents = self._documents[offset:]
        return self

    def limit(self, limit: int) -> "FakeCursor":
        self._documents = self._documents[:limit]
        return self

    def __iter__(self):  # noqa: ANN204
        return iter(self._documents)


class FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []
        self.dropped_indexes: list[str] = []

    def create_index(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        self.indexes.append({"args": args, "kwargs": kwargs})

    def drop_index(self, name: str) -> None:
        self.dropped_indexes.append(name)

    def find_one(
        self,
        query: dict[str, Any],
        projection: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        for document in self.documents:
            if _matches(document, query):
                if projection:
                    return {key: document[key] for key in projection if key in document}
                return deepcopy(document)
        return None

    def update_one(self, query: dict[str, Any], update: dict[str, Any], upsert: bool) -> None:
        set_document = update.get("$set", {})
        set_on_insert_document = update.get("$setOnInsert", {})
        overlap = set(set_document) & set(set_on_insert_document)
        if overlap:
            field = sorted(overlap)[0]
            raise ValueError(f"Updating the path '{field}' would create a conflict at '{field}'")
        for index, document in enumerate(self.documents):
            if _matches(document, query):
                self.documents[index] = deepcopy({**document, **set_document})
                return
        if upsert:
            inserted = deepcopy({**set_on_insert_document, **set_document})
            for key, value in query.items():
                if not isinstance(value, dict):
                    inserted.setdefault(key, value)
            self.documents.append(inserted)

    def delete_one(self, query: dict[str, Any]) -> None:
        self.documents = [document for document in self.documents if not _matches(document, query)]

    def insert_one(self, document: dict[str, Any]) -> SimpleNamespace:
        inserted = deepcopy(document)
        inserted["_id"] = f"id-{len(self.documents) + 1}"
        self.documents.append(inserted)
        return SimpleNamespace(inserted_id=inserted["_id"])

    def find(self, query: dict[str, Any], **kwargs: Any) -> FakeCursor:
        return FakeCursor(
            [deepcopy(document) for document in self.documents if _matches(document, query)]
        )

    def distinct(self, field: str) -> list[Any]:
        values: list[Any] = []
        for document in self.documents:
            value = document[field]
            if value not in values:
                values.append(value)
        return values


class BoolRaisingCollection(FakeCollection):
    def __bool__(self) -> bool:
        raise NotImplementedError("Collection objects do not implement truth value testing.")


def test_user_memory_namespace() -> None:
    assert user_memory_namespace("orange-agent", "user-1") == (
        "orange-agent",
        "user-1",
        "filesystem",
    )


def test_mongo_memory_store_put_get_search_delete_isolates_namespaces() -> None:
    store = MongoMemoryStore(FakeCollection())
    user_1 = user_memory_namespace("orange-agent", "user-1")
    user_2 = user_memory_namespace("orange-agent", "user-2")

    store.put(user_1, "/memories/AGENTS.md", {"content": "alpha", "kind": "memory"})
    store.put(user_2, "/memories/AGENTS.md", {"content": "beta", "kind": "memory"})

    assert store.get(user_1, "/memories/AGENTS.md").value["content"] == "alpha"
    assert store.get(user_2, "/memories/AGENTS.md").value["content"] == "beta"
    assert [item.value["content"] for item in store.search(user_1)] == ["alpha"]
    assert [item.value["content"] for item in store.search(("orange-agent",))] == [
        "alpha",
        "beta",
    ]
    assert store.list_namespaces(prefix=("orange-agent",), max_depth=2) == [
        ("orange-agent", "user-1"),
        ("orange-agent", "user-2"),
    ]

    store.delete(user_1, "/memories/AGENTS.md")

    assert store.get(user_1, "/memories/AGENTS.md") is None
    assert store.get(user_2, "/memories/AGENTS.md") is not None


def test_mongo_memory_store_get_documents_by_keys_batches_and_isolates_namespace() -> None:
    store = MongoMemoryStore(FakeCollection())
    user_1 = user_memory_namespace("orange-agent", "user-1")
    user_2 = user_memory_namespace("orange-agent", "user-2")
    store.put(user_1, "/memories/user_preferences.json", {"content": "prefs", "kind": "memory"})
    store.put(user_1, "/memories/user_identity.json", {"content": "identity", "kind": "memory"})
    store.put(user_2, "/memories/user_preferences.json", {"content": "other", "kind": "memory"})

    result = store.get_documents_by_keys(
        user_1,
        [
            "/memories/user_preferences.json",
            "/memories/user_identity.json",
            "/memories/missing.json",
        ],
    )

    assert result["/memories/user_preferences.json"].value["content"] == "prefs"
    assert result["/memories/user_identity.json"].value["content"] == "identity"
    assert result["/memories/missing.json"] is None
    # Only the requested keys are returned, and the other user's doc never leaks in.
    assert set(result) == {
        "/memories/user_preferences.json",
        "/memories/user_identity.json",
        "/memories/missing.json",
    }


def test_mongo_memory_store_get_documents_by_keys_empty_keys_skips_query() -> None:
    store = MongoMemoryStore(FakeCollection())
    namespace = user_memory_namespace("orange-agent", "user-1")

    assert store.get_documents_by_keys(namespace, []) == {}


def test_mongo_memory_store_async_methods() -> None:
    async def run() -> None:
        store = MongoMemoryStore(FakeCollection())
        namespace = user_memory_namespace("orange-agent", "user-1")
        await store.aput(namespace, "file", {"content": "alpha"})
        item = await store.aget(namespace, "file")
        assert item is not None
        assert item.value["content"] == "alpha"
        assert len(await store.asearch(namespace)) == 1
        await store.adelete(namespace, "file")
        assert await store.aget(namespace, "file") is None

    asyncio.run(run())


def test_mongo_memory_store_inserts_compressed_memory_with_user_and_session() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)

    document_id = store.insert_compressed_memory(
        user_id="user-1",
        session_id="session-1",
        topic="preferences",
        title="Preferences",
        keywords=["python"],
        summary="User prefers pytest.",
        raw_turn_ids=["turn-1"],
        token_estimate=4,
        vector_status="pending",
    )

    assert document_id == "id-1"
    assert long_term_collection.documents == []
    document = compressed_collection.documents[0]
    assert document["kind"] == "compressed_topic_memory"
    assert document["user_id"] == "user-1"
    assert document["session_id"] == "session-1"
    assert any(
        index["kwargs"].get("name") == "compressed_memory_recent_lookup"
        for index in compressed_collection.indexes
    )
    assert not any(
        index["kwargs"].get("name") == "compressed_memory_recent_lookup"
        for index in long_term_collection.indexes
    )


def test_mongo_memory_store_namespace_unique_index_is_partial() -> None:
    collection = FakeCollection()

    MongoMemoryStore(collection)

    namespace_index = next(
        index
        for index in collection.indexes
        if index["kwargs"].get("name") == "namespace_key_unique"
    )
    assert namespace_index["kwargs"]["unique"]
    assert namespace_index["kwargs"]["partialFilterExpression"] == {
        "namespace_text": {"$exists": True},
        "key": {"$exists": True},
    }


def test_mongo_memory_store_replaces_legacy_namespace_unique_index() -> None:
    class IndexOptionsConflict(Exception):
        code = 85

    class ConflictingCollection(FakeCollection):
        def __init__(self) -> None:
            super().__init__()
            self._first_namespace_index = True

        def create_index(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            if (
                kwargs.get("name") == "namespace_key_unique"
                and self._first_namespace_index
            ):
                self._first_namespace_index = False
                raise IndexOptionsConflict("IndexOptionsConflict")
            super().create_index(*args, **kwargs)

    collection = ConflictingCollection()

    MongoMemoryStore(collection)

    assert collection.dropped_indexes == ["namespace_key_unique"]
    assert any(
        index["kwargs"].get("name") == "namespace_key_unique"
        and index["kwargs"].get("partialFilterExpression")
        for index in collection.indexes
    )


def test_mongo_memory_store_recent_compressed_memories_filters_and_orders() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.extend(
        [
            {
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-1",
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "topic": "old",
                "title": "Old",
                "keywords": ["one"],
                "summary": "old summary",
                "raw_turn_ids": ["turn-1"],
            },
            {
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-1",
                "compressed_at": "2026-01-01T00:00:03+00:00",
                "topic": "new",
                "title": "New",
                "keywords": ["three"],
                "summary": "new summary",
                "raw_turn_ids": ["turn-3"],
            },
            {
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-1",
                "compressed_at": "2026-01-01T00:00:02+00:00",
                "topic": "middle",
                "title": "Middle",
                "keywords": ["two"],
                "summary": "middle summary",
                "raw_turn_ids": ["turn-2"],
            },
            {
                "kind": "compressed_topic_memory",
                "user_id": "user-2",
                "session_id": "session-1",
                "compressed_at": "2026-01-01T00:00:04+00:00",
                "topic": "other-user",
                "title": "Other User",
                "keywords": [],
                "summary": "wrong user",
                "raw_turn_ids": ["turn-4"],
            },
            {
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-2",
                "compressed_at": "2026-01-01T00:00:05+00:00",
                "topic": "other-session",
                "title": "Other Session",
                "keywords": [],
                "summary": "wrong session",
                "raw_turn_ids": ["turn-5"],
            },
        ]
    )

    memories = store.recent_compressed_memories(
        user_id="user-1",
        session_id="session-1",
        limit=2,
    )

    assert [memory["topic"] for memory in memories] == ["middle", "new"]
    assert memories[0]["raw_turn_ids"] == ["turn-2"]
    assert store.recent_compressed_memories(
        user_id="user-1",
        session_id="session-1",
        limit=0,
    ) == []


def test_mongo_memory_store_initializes_short_term_turn_indexes() -> None:
    short_term_turn_collection = FakeCollection()

    MongoMemoryStore(
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
        short_term_turn_collection,
    )

    assert any(
        index["kwargs"].get("name") == "short_term_turn_recent_lookup"
        for index in short_term_turn_collection.indexes
    )
    assert any(
        index["kwargs"].get("name") == "short_term_turn_id_lookup"
        for index in short_term_turn_collection.indexes
    )


def test_mongo_memory_store_inserts_short_term_turn_with_session_content() -> None:
    short_term_turn_collection = FakeCollection()
    store = MongoMemoryStore(
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
        short_term_turn_collection,
    )
    turn = ShortTermTurn(
        turn_id="turn-1",
        session_id="session-1",
        user_id="user-1",
        user_message="hello",
        agent_message="done",
        source="tui",
        created_at="2026-01-01T00:00:01+00:00",
        tool_calls=[{"name": "lookup", "input": "q", "output": "result"}],
    )

    document_id = store.insert_short_term_turn(turn)

    assert document_id == "turn-1"
    document = short_term_turn_collection.documents[0]
    assert document["kind"] == "agent_short_term_turn"
    assert document["turn_id"] == "turn-1"
    assert document["user_id"] == "user-1"
    assert document["session_id"] == "session-1"
    assert document["created_at"] == "2026-01-01T00:00:01+00:00"
    assert document["source"] == "tui"
    assert document["user_message"] == "hello"
    assert document["agent_message"] == "done"
    assert document["tool_calls"][0] == {"name": "lookup", "output": "result"}
    assert document["raw_tool_calls"][0] == {
        "name": "lookup",
        "input": "q",
        "output": "result",
    }
    assert document["memory_id"] == "turn-1"


def test_mongo_memory_store_reads_short_term_turn_by_id() -> None:
    short_term_turn_collection = FakeCollection()
    store = MongoMemoryStore(
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
        short_term_turn_collection,
    )
    short_term_turn_collection.documents.append(
        {
            "kind": "agent_short_term_turn",
            "turn_id": "turn-1",
            "memory_id": "turn-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "created_at": "2026-01-01T00:00:01+00:00",
            "source": "tui",
            "user_message": "hello",
            "agent_message": "done",
            "tool_calls": [{"name": "lookup", "output": "result"}],
        }
    )

    turn = store.get_short_term_turn_by_id("turn-1")

    assert turn is not None
    assert turn["turn_id"] == "turn-1"
    assert turn["memory_id"] == "turn-1"
    assert turn["tool_calls"][0] == {"name": "lookup", "output": "result"}
    assert turn["raw_tool_calls"][0] == {
        "name": "lookup",
        "input": "",
        "output": "result",
    }


def test_mongo_memory_store_recent_short_term_turns_filters_and_orders() -> None:
    short_term_turn_collection = FakeCollection()
    store = MongoMemoryStore(
        FakeCollection(),
        FakeCollection(),
        FakeCollection(),
        short_term_turn_collection,
    )
    short_term_turn_collection.documents.extend(
        [
            {
                "kind": "agent_short_term_turn",
                "turn_id": "turn-1",
                "user_id": "user-1",
                "session_id": "session-1",
                "created_at": "2026-01-01T00:00:01+00:00",
                "source": "tui",
                "user_message": "old user",
                "agent_message": "old agent",
                "tool_calls": [],
            },
            {
                "kind": "agent_short_term_turn",
                "turn_id": "turn-3",
                "user_id": "user-1",
                "session_id": "session-1",
                "created_at": "2026-01-01T00:00:03+00:00",
                "source": "tui",
                "user_message": "new user",
                "agent_message": "new agent",
                "tool_calls": [],
            },
            {
                "kind": "agent_short_term_turn",
                "turn_id": "turn-2",
                "user_id": "user-1",
                "session_id": "session-1",
                "created_at": "2026-01-01T00:00:02+00:00",
                "source": "tui",
                "user_message": "middle user",
                "agent_message": "middle agent",
                "tool_calls": [{"name": "lookup", "input": "q", "output": "result"}],
            },
            {
                "kind": "agent_short_term_turn",
                "turn_id": "turn-other-user",
                "user_id": "user-2",
                "session_id": "session-1",
                "created_at": "2026-01-01T00:00:04+00:00",
                "source": "tui",
                "user_message": "wrong user",
                "agent_message": "wrong agent",
                "tool_calls": [],
            },
            {
                "kind": "agent_short_term_turn",
                "turn_id": "turn-other-session",
                "user_id": "user-1",
                "session_id": "session-2",
                "created_at": "2026-01-01T00:00:05+00:00",
                "source": "tui",
                "user_message": "wrong session",
                "agent_message": "wrong agent",
                "tool_calls": [],
            },
        ]
    )

    turns = store.recent_short_term_turns(
        user_id="user-1",
        session_id="session-1",
        limit=2,
    )

    assert [turn["turn_id"] for turn in turns] == ["turn-2", "turn-3"]
    assert turns[0]["tool_calls"][0]["name"] == "lookup"
    assert store.recent_short_term_turns(
        user_id="user-1",
        session_id="session-1",
        limit=0,
    ) == []


def test_mongo_memory_store_langgraph_ops_only_use_long_term_collection() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    namespace = user_memory_namespace("orange-agent", "user-1")

    store.put(namespace, "/memories/user_preferences.json", {"content": "alpha"})

    assert len(long_term_collection.documents) == 1
    assert compressed_collection.documents == []
    assert store.get(namespace, "/memories/user_preferences.json") is not None
    assert any(
        index["kwargs"].get("name") == "namespace_key_unique"
        for index in long_term_collection.indexes
    )
    assert not any(
        index["kwargs"].get("name") == "namespace_key_unique"
        for index in compressed_collection.indexes
    )


def test_mongo_memory_store_accepts_bool_raising_compressed_collection() -> None:
    long_term_collection = BoolRaisingCollection()
    compressed_collection = BoolRaisingCollection()

    store = MongoMemoryStore(long_term_collection, compressed_collection)

    store.insert_compressed_memory(
        user_id="user-1",
        session_id="session-1",
        topic="preferences",
        title="Preferences",
        keywords=["python"],
        summary="User prefers pytest.",
        raw_turn_ids=["turn-1"],
        token_estimate=4,
        vector_status="pending",
    )

    assert long_term_collection.documents == []
    assert compressed_collection.documents[0]["topic"] == "preferences"


def test_mongo_memory_store_falls_back_to_long_term_collection_when_compressed_is_none() -> None:
    long_term_collection = BoolRaisingCollection()
    store = MongoMemoryStore(long_term_collection)

    store.insert_compressed_memory(
        user_id="user-1",
        session_id="session-1",
        topic="preferences",
        title="Preferences",
        keywords=["python"],
        summary="User prefers pytest.",
        raw_turn_ids=["turn-1"],
        token_estimate=4,
        vector_status="pending",
    )

    assert long_term_collection.documents[0]["topic"] == "preferences"


def test_mongo_memory_store_updates_compressed_vector_status_on_compressed_collection() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.append(
        {
            "_id": "compressed-1",
            "kind": "compressed_topic_memory",
            "vector_status": "pending",
        }
    )

    store.update_compressed_memory_vector_status("compressed-1", "written")

    assert compressed_collection.documents[0]["vector_status"] == "written"
    assert "vector_updated_at" in compressed_collection.documents[0]
    assert long_term_collection.documents == []


def test_mongo_memory_store_soft_eviction_marks_history_without_removing_document() -> None:
    """Verify compressed memories are soft-evicted before any physical deletion path."""

    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.append(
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
            "compressed_at": "2026-01-01T00:00:00+00:00",
            "vector_status": "stored",
            "status": "active",
        }
    )

    evicted = store.evict_compressed_memories(
        ["doc-1"],
        replaced_by_document_id="doc-new",
        reason="superseded: updated fact",
    )

    assert len(evicted) == 1
    assert compressed_collection.documents[0]["status"] == "evicted"
    assert compressed_collection.documents[0]["replaced_by_document_id"] == "doc-new"
    assert compressed_collection.documents[0]["eviction_reason"] == "superseded: updated fact"
    assert "evicted_at" in compressed_collection.documents[0]
    assert long_term_collection.documents == []


def test_mongo_memory_store_active_queries_skip_evicted_compressed_memories() -> None:
    """Verify read paths ignore soft-evicted compressed memories."""

    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.extend(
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
                "compressed_at": "2026-01-01T00:00:00+00:00",
                "vector_status": "stored",
                "status": "evicted",
            },
            {
                "_id": "doc-2",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-1",
                "topic": "testing",
                "title": "Ruff decision",
                "keywords": ["ruff"],
                "summary": "User chose ruff.",
                "raw_turn_ids": ["turn-2"],
                "compressed_at": "2026-01-02T00:00:00+00:00",
                "vector_status": "stored",
                "status": "active",
            },
        ]
    )

    recent = store.recent_compressed_memories(
        user_id="user-1",
        session_id="session-1",
        limit=10,
    )
    keyword = store.keyword_search_compressed_memories(
        user_id="user-1",
        query="pytest ruff",
        top_k=10,
    )

    assert [item["summary"] for item in recent] == ["User chose ruff."]
    assert [item["summary"] for item in keyword] == ["User chose ruff."]


def test_mongo_memory_store_keyword_searches_user_all_sessions_and_sorts_hits() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.extend(
        [
            {
                "_id": "doc-1",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-old",
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "topic": "python preferences",
                "title": "Pytest choice",
                "keywords": ["pytest"],
                "summary": "User prefers pytest for regression tests.",
                "raw_turn_ids": ["turn-1"],
            },
            {
                "_id": "doc-2",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-new",
                "compressed_at": "2026-01-01T00:00:02+00:00",
                "topic": "testing",
                "title": "Regression tests",
                "keywords": ["pytest"],
                "summary": "pytest should cover memory search behavior.",
                "raw_turn_ids": ["turn-2"],
            },
            {
                "_id": "doc-3",
                "kind": "compressed_topic_memory",
                "user_id": "user-2",
                "session_id": "session-other",
                "compressed_at": "2026-01-01T00:00:03+00:00",
                "topic": "python preferences",
                "title": "Wrong user",
                "keywords": ["pytest"],
                "summary": "Wrong user result.",
                "raw_turn_ids": ["turn-3"],
            },
        ]
    )

    results = store.keyword_search_compressed_memories(
        user_id="user-1",
        query="pytest preferences",
        top_k=1,
    )

    assert [result["document_id"] for result in results] == ["doc-1"]
    assert results[0]["session_id"] == "session-old"
    assert results[0]["score"] > 0


def test_mongo_memory_store_keyword_search_can_filter_by_session() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.extend(
        [
            {
                "_id": "doc-old",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-old",
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "topic": "testing",
                "title": "Old",
                "keywords": ["pytest"],
                "summary": "old pytest fact",
                "raw_turn_ids": ["turn-1"],
            },
            {
                "_id": "doc-new",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-new",
                "compressed_at": "2026-01-01T00:00:02+00:00",
                "topic": "testing",
                "title": "New",
                "keywords": ["pytest"],
                "summary": "new pytest fact",
                "raw_turn_ids": ["turn-2"],
            },
        ]
    )

    results = store.keyword_search_compressed_memories(
        user_id="user-1",
        session_id="session-new",
        query="pytest",
        top_k=5,
    )

    assert [result["document_id"] for result in results] == ["doc-new"]


def test_mongo_memory_store_keyword_search_can_filter_by_since() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    store = MongoMemoryStore(long_term_collection, compressed_collection)
    compressed_collection.documents.extend(
        [
            {
                "_id": "doc-old",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-1",
                "compressed_at": "2025-12-31T00:00:00+00:00",
                "topic": "testing",
                "title": "Old",
                "keywords": ["pytest"],
                "summary": "old pytest fact",
                "raw_turn_ids": ["turn-1"],
            },
            {
                "_id": "doc-new",
                "kind": "compressed_topic_memory",
                "user_id": "user-1",
                "session_id": "session-1",
                "compressed_at": "2026-06-01T00:00:00+00:00",
                "topic": "testing",
                "title": "New",
                "keywords": ["pytest"],
                "summary": "new pytest fact",
                "raw_turn_ids": ["turn-2"],
            },
        ]
    )

    results = store.keyword_search_compressed_memories(
        user_id="user-1",
        query="pytest",
        top_k=5,
        since="2026-01-01T00:00:00+00:00",
    )

    assert [result["document_id"] for result in results] == ["doc-new"]


def test_mongo_memory_store_upserts_recent_profile_items_by_user_session_and_label() -> None:
    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    recent_profile_collection = FakeCollection()
    store = MongoMemoryStore(
        long_term_collection,
        compressed_collection,
        recent_profile_collection,
    )

    store.upsert_recent_profile_items(
        user_id="user-1",
        session_id="session-1",
        max_items=30,
        items=[
            {
                "category": "interests",
                "label": "Python Testing",
                "normalized_label": "python testing",
                "details": "User is comparing pytest patterns.",
                "source_turn_id": "turn-1",
            }
        ],
    )
    first_seen_at = recent_profile_collection.documents[0]["first_seen_at"]
    store.upsert_recent_profile_items(
        user_id="user-1",
        session_id="session-1",
        max_items=30,
        items=[
            {
                "category": "interests",
                "label": "python testing",
                "normalized_label": "python testing",
                "details": "Mentioned regression coverage.",
                "source_turn_id": "turn-2",
            }
        ],
    )

    assert len(recent_profile_collection.documents) == 1
    document = recent_profile_collection.documents[0]
    assert document["first_seen_at"] == first_seen_at
    assert document["last_seen_at"] >= first_seen_at
    assert document["label"] == "python testing"
    assert document["details"] == "Mentioned regression coverage."
    assert document["source_turn_id"] == "turn-2"
    assert long_term_collection.documents == []
    assert compressed_collection.documents == []


def test_mongo_memory_store_recent_profile_prunes_oldest_and_isolates_sessions() -> None:
    recent_profile_collection = FakeCollection()
    store = MongoMemoryStore(FakeCollection(), FakeCollection(), recent_profile_collection)

    for index in range(4):
        store.upsert_recent_profile_items(
            user_id="user-1",
            session_id="session-1",
            max_items=3,
            items=[
                {
                    "category": "goals",
                    "label": f"Goal {index}",
                    "normalized_label": f"goal {index}",
                    "details": "",
                    "source_turn_id": f"turn-{index}",
                }
            ],
        )
    store.upsert_recent_profile_items(
        user_id="user-1",
        session_id="session-2",
        max_items=3,
        items=[
            {
                "category": "goals",
                "label": "Other session",
                "normalized_label": "other session",
                "source_turn_id": "turn-other-session",
            }
        ],
    )
    store.upsert_recent_profile_items(
        user_id="user-2",
        session_id="session-1",
        max_items=3,
        items=[
            {
                "category": "goals",
                "label": "Other user",
                "normalized_label": "other user",
                "source_turn_id": "turn-other-user",
            }
        ],
    )

    items = store.recent_profile_items(user_id="user-1", session_id="session-1", limit=30)

    assert [item["label"] for item in items] == ["Goal 1", "Goal 2", "Goal 3"]
    assert store.recent_profile_items(
        user_id="user-1",
        session_id="session-2",
        limit=30,
    )[0]["label"] == "Other session"
    assert store.recent_profile_items(
        user_id="user-2",
        session_id="session-1",
        limit=30,
    )[0]["label"] == "Other user"


def test_mongo_memory_store_reflection_candidate_and_evaluation_persistence() -> None:
    """Verify reflection rows are stored and queried through dedicated APIs."""

    long_term_collection = FakeCollection()
    compressed_collection = FakeCollection()
    recent_profile_collection = FakeCollection()
    short_term_turn_collection = FakeCollection()
    reflection_candidate_collection = FakeCollection()
    reflection_evaluation_collection = FakeCollection()
    store = MongoMemoryStore(
        long_term_collection,
        compressed_collection,
        recent_profile_collection,
        short_term_turn_collection,
        reflection_candidate_collection,
        reflection_evaluation_collection,
    )

    store.upsert_reflection_candidate(
        user_id="user-1",
        session_id="session-1",
        issue_type="tool_failure",
        evidence="tool failed",
        user_correction="fix it",
        assistant_miss="missed retry",
        trace_id="trace-1",
        source_turn_ids=["turn-1"],
        confidence=0.9,
        memory_target="experience_rules",
        expiry_at="2026-01-01T00:00:00+00:00",
    )
    store.record_reflection_evaluation(
        {
            "trace_id": "trace-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "turn_id": "turn-1",
            "issue_type": "tool_failure",
            "score": 0.9,
            "signals": ["tool_failure"],
            "should_reflect": True,
            "created_at": "2026-01-01T00:00:00+00:00",
        }
    )

    candidates = store.recent_reflection_candidates(
        user_id="user-1",
        issue_type="tool_failure",
        limit=10,
    )

    assert len(candidates) == 1
    assert candidates[0]["issue_type"] == "tool_failure"
    assert reflection_evaluation_collection.documents[0]["trace_id"] == "trace-1"
    assert reflection_evaluation_collection.documents[0]["kind"] == "reflection_evaluation"
    assert any(
        index["kwargs"].get("name") == "reflection_candidate_unique"
        for index in reflection_candidate_collection.indexes
    )


def _matches(document: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, expected in query.items():
        if key == "$or":
            if not any(_matches(document, clause) for clause in expected):
                return False
            continue
        actual = _get_path(document, key)
        if isinstance(expected, dict) and "$regex" in expected:
            flags = re.IGNORECASE if "i" in str(expected.get("$options", "")) else 0
            if isinstance(actual, list):
                text = " ".join(str(item) for item in actual)
            else:
                text = str(actual)
            if not re.search(expected["$regex"], text, flags=flags):
                return False
        elif isinstance(expected, dict) and "$in" in expected:
            candidates = expected["$in"]
            if isinstance(actual, list):
                if not any(item in candidates for item in actual):
                    return False
            elif actual not in candidates:
                return False
        elif isinstance(expected, dict) and "$gte" in expected:
            if actual is None or actual < expected["$gte"]:
                return False
        elif actual != expected:
            return False
    return True


def _get_path(document: dict[str, Any], path: str) -> Any:
    current: Any = document
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current
