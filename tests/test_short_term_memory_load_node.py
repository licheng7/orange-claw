import pytest
from orange_agent.config import ShortTermMemoryConfig, ShortTermMemoryLoadNodeConfig
from orange_agent.graph.nodes.short_term_memory_load import (
    SHORT_TERM_MEMORY_STATE_KEY,
    ShortTermMemoryLoadNode,
    render_short_term_memory_context,
)


class FakeShortTermQueue:
    """In-memory queue fake for short-term memory load node tests."""

    def __init__(  # noqa: ANN001
        self,
        *,
        pending=None,
        recent=None,
        fail: bool = False,
        fail_pending: bool = False,
        fail_recent: bool = False,
    ) -> None:
        """Store scripted pending and recent snapshot values."""

        self.pending = pending or []
        self.recent = recent or []
        self.fail = fail
        self.fail_pending = fail_pending
        self.fail_recent = fail_recent
        self.cache_reads = []
        self.cache_writes = []
        self.pending_reads = []
        self.recent_reads = []

    async def acompressed_memory_cache(self, user_id: str, session_id: str, limit: int):  # noqa: ANN201
        """Record any accidental legacy compressed-memory cache read."""

        self.cache_reads.append((user_id, session_id, limit))
        return [{"summary": "cached context"}]

    async def aset_compressed_memory_cache(
        self,
        user_id: str,
        session_id: str,
        limit: int,
        memories,  # noqa: ANN001
    ) -> None:
        """Record any accidental legacy compressed-memory cache write."""

        self.cache_writes.append((user_id, session_id, limit, memories))

    async def apending_snapshot(self, user_id: str, session_id: str):  # noqa: ANN201
        """Return scripted pending turns or raise when failure mode is enabled."""

        self.pending_reads.append((user_id, session_id))
        if self.fail or self.fail_pending:
            raise RuntimeError("pending unavailable")
        return self.pending

    async def arecent_snapshot(self, user_id: str, session_id: str):  # noqa: ANN201
        """Return scripted recent turns or raise when failure mode is enabled."""

        self.recent_reads.append((user_id, session_id))
        if self.fail or self.fail_recent:
            raise RuntimeError("recent unavailable")
        return self.recent


class FakeMemoryStore:
    """Store fake that records short-term fallback and legacy compressed-memory reads."""

    def __init__(self, *, short_term_turns=None, fail: bool = False) -> None:  # noqa: ANN001
        """Initialize call recording and scripted short-term fallback values."""

        self.calls = []
        self.short_term_turns = short_term_turns or []
        self.short_term_calls = []
        self.fail = fail

    async def arecent_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        """Record any accidental Mongo compressed-memory load."""

        self.calls.append((user_id, session_id, limit))
        return [{"summary": "mongo context"}]

    async def arecent_short_term_turns(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        """Return scripted Mongo fallback turns or raise when requested."""

        self.short_term_calls.append((user_id, session_id, limit))
        if self.fail:
            raise RuntimeError("mongo unavailable")
        return self.short_term_turns


@pytest.mark.asyncio
async def test_short_term_memory_load_returns_empty_when_disabled() -> None:
    queue = FakeShortTermQueue(pending=[{"turn_id": "pending-1"}])
    store = FakeMemoryStore()
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=False),
        short_term_config=ShortTermMemoryConfig(),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result == {
        SHORT_TERM_MEMORY_STATE_KEY: {
            "pending_turns": [],
            "recent_turns": [],
        }
    }
    assert queue.cache_reads == []
    assert queue.pending_reads == []
    assert queue.recent_reads == []
    assert store.calls == []
    assert store.short_term_calls == []


@pytest.mark.asyncio
async def test_short_term_memory_load_returns_empty_when_short_term_config_disabled() -> None:
    """The agent-level short-term switch disables Redis and Mongo short-term reads."""

    queue = FakeShortTermQueue(
        pending=[{"turn_id": "pending-1"}],
        recent=[{"turn_id": "recent-1"}],
    )
    store = FakeMemoryStore(short_term_turns=[{"turn_id": "mongo-1"}])
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(enabled=False),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result == {
        SHORT_TERM_MEMORY_STATE_KEY: {
            "pending_turns": [],
            "recent_turns": [],
        }
    }
    assert queue.pending_reads == []
    assert queue.recent_reads == []
    assert store.short_term_calls == []


@pytest.mark.asyncio
async def test_short_term_memory_load_reads_pending_and_recent_turns_only() -> None:
    pending = [{"turn_id": "pending-1", "user_message": "old user"}]
    recent = [
        {
            "turn_id": "recent-1",
            "user_message": "recent user",
            "agent_message": "recent agent",
            "tool_calls": [{"name": "lookup", "input": "q", "output": "result"}],
        }
    ]
    queue = FakeShortTermQueue(pending=pending, recent=recent)
    store = FakeMemoryStore()
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})
    context = render_short_term_memory_context(result[SHORT_TERM_MEMORY_STATE_KEY])

    assert result[SHORT_TERM_MEMORY_STATE_KEY] == {
        "pending_turns": pending,
        "recent_turns": recent,
    }
    assert queue.pending_reads == [("user-1", "abc")]
    assert queue.recent_reads == [("user-1", "abc")]
    assert queue.cache_reads == []
    assert queue.cache_writes == []
    assert store.calls == []
    assert store.short_term_calls == []
    assert "Compressed memories:" not in context
    assert "Pending turns:" in context
    assert "old user" in context
    assert "Recent turns:" in context
    assert "recent user" in context
    assert "lookup" in context


def test_short_term_memory_context_strips_pseudo_tool_json_from_agent_message() -> None:
    """Historical assistant text should not re-inject literal pseudo tool calls."""

    context = render_short_term_memory_context(
        {
            "recent_turns": [
                {
                    "turn_id": "recent-1",
                    "user_message": "所以呢？",
                    "agent_message": (
                        "我来查一下。\n"
                        "{\"tool\": \"memory_search\", \"arguments\": {\"query\": \"初始化\"}}\n"
                        "没有查到可确认的初始化结果。"
                    ),
                }
            ]
        }
    )

    assert "我来查一下" in context
    assert "没有查到可确认的初始化结果" in context
    assert "{\"tool\"" not in context
    assert "memory_search" not in context


@pytest.mark.asyncio
async def test_short_term_memory_load_falls_back_to_mongo_on_pending_redis_error() -> None:
    fallback_turns = [{"turn_id": "mongo-1", "user_message": "fallback user"}]
    queue = FakeShortTermQueue(fail_pending=True)
    store = FakeMemoryStore(short_term_turns=fallback_turns)
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(recent_turn_limit=3),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result == {
        SHORT_TERM_MEMORY_STATE_KEY: {
            "pending_turns": [],
            "recent_turns": fallback_turns,
        }
    }
    assert queue.cache_reads == []
    assert queue.pending_reads == [("user-1", "abc")]
    assert queue.recent_reads == [("user-1", "abc")]
    assert store.calls == []
    assert store.short_term_calls == [("user-1", "abc", 3)]


@pytest.mark.asyncio
async def test_short_term_memory_load_falls_back_to_mongo_on_recent_redis_error() -> None:
    fallback_turns = [{"turn_id": "mongo-1", "user_message": "fallback user"}]
    queue = FakeShortTermQueue(pending=[{"turn_id": "pending-1"}], fail_recent=True)
    store = FakeMemoryStore(short_term_turns=fallback_turns)
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(recent_turn_limit=2),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result[SHORT_TERM_MEMORY_STATE_KEY] == {
        "pending_turns": [],
        "recent_turns": fallback_turns,
    }
    assert queue.pending_reads == [("user-1", "abc")]
    assert queue.recent_reads == [("user-1", "abc")]
    assert store.short_term_calls == [("user-1", "abc", 2)]


@pytest.mark.asyncio
async def test_short_term_memory_load_does_not_fallback_when_redis_returns_empty() -> None:
    queue = FakeShortTermQueue()
    store = FakeMemoryStore(short_term_turns=[{"turn_id": "mongo-1"}])
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result[SHORT_TERM_MEMORY_STATE_KEY] == {
        "pending_turns": [],
        "recent_turns": [],
    }
    assert store.short_term_calls == []


@pytest.mark.asyncio
async def test_short_term_memory_load_returns_empty_when_mongo_fallback_fails() -> None:
    queue = FakeShortTermQueue(fail_recent=True)
    store = FakeMemoryStore(short_term_turns=[{"turn_id": "mongo-1"}], fail=True)
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(),
        short_term_queue=queue,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result[SHORT_TERM_MEMORY_STATE_KEY] == {
        "pending_turns": [],
        "recent_turns": [],
    }
    assert store.short_term_calls == [("user-1", "abc", 20)]


@pytest.mark.asyncio
async def test_short_term_memory_load_uses_mongo_when_queue_absent() -> None:
    """With no Redis queue wired, recent turns come from the durable Mongo snapshot."""

    fallback_turns = [{"turn_id": "mongo-1", "user_message": "fallback user"}]
    store = FakeMemoryStore(short_term_turns=fallback_turns)
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(recent_turn_limit=4),
        short_term_queue=None,
        memory_store=store,
    )

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result[SHORT_TERM_MEMORY_STATE_KEY] == {
        "pending_turns": [],
        "recent_turns": fallback_turns,
    }
    # Mongo recent snapshot is consulted with the configured recent-turn limit.
    assert store.short_term_calls == [("user-1", "abc", 4)]


@pytest.mark.asyncio
async def test_short_term_memory_load_logs_failed_source_on_redis_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed Redis snapshot is logged with the specific source that failed."""

    queue = FakeShortTermQueue(pending=[{"turn_id": "pending-1"}], fail_recent=True)
    store = FakeMemoryStore(short_term_turns=[{"turn_id": "mongo-1"}])
    node = ShortTermMemoryLoadNode(
        ShortTermMemoryLoadNodeConfig(enabled=True),
        short_term_config=ShortTermMemoryConfig(),
        short_term_queue=queue,
        memory_store=store,
    )

    with caplog.at_level("ERROR", logger="orange_agent"):
        await node({"user_id": "user-1", "session_id": "abc"})

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "redis_snapshot_failed" in messages
    assert "source=recent" in messages
    assert "source=pending" not in messages
