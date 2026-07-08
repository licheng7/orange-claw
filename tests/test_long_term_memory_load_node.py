from datetime import UTC, datetime, timedelta

import pytest
from orange_agent.config import AgentConfig, LongTermMemoryLoadNodeConfig
from orange_agent.graph.nodes.long_term_memory_load import (
    USER_LONG_TERM_MEMORY_STATE_KEY,
    LongTermMemoryLoadNode,
    render_user_long_term_memory_context,
)


class FakeMemoryStore:
    """In-memory store implementing the recall read surface used by the node.

    The node no longer reads the persistent documents (those moved to the resident memory
    node), so ``get``/``get_documents_by_keys`` are recorded only to assert they are not
    called for documents here.
    """

    def __init__(
        self,
        profile_items=None,  # noqa: ANN001
        compressed_memories=None,  # noqa: ANN001
    ) -> None:
        """Store fake recent profile rows and compressed memories for recall tests."""

        self.profile_items = profile_items or []
        self.compressed_memories = compressed_memories or []
        self.gets = []
        self.profile_calls = []
        self.compressed_calls = []

    def get(self, namespace, key):  # noqa: ANN001
        """Record document reads so tests can assert documents are not loaded here."""

        self.gets.append((namespace, key))
        return None

    async def arecent_profile_items(self, *, user_id: str, session_id: str, limit: int):
        """Return fake recent profile items for the requested identity."""

        self.profile_calls.append((user_id, session_id, limit))
        return self.profile_items[:limit]

    async def arecent_compressed_memories(self, *, user_id: str, session_id: str, limit: int):
        """Return fake compressed memory rows for the requested identity."""

        self.compressed_calls.append((user_id, session_id, limit))
        return self.compressed_memories[:limit]


class FakeExperienceLessonStore:
    """In-memory experience lesson store for long-term memory load tests."""

    def __init__(self, lessons=None, error: Exception | None = None) -> None:  # noqa: ANN001
        """Store fake lesson rows and optional failure behavior."""

        self.lessons = lessons or []
        self.error = error
        self.calls = []

    def list_recent(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
        since: str | None = None,
    ):
        """Return fake lessons for the requested identity, or raise the configured error."""

        self.calls.append((user_id, session_id, limit, since))
        if self.error is not None:
            raise self.error
        return self.lessons[:limit]


def _agent_config(**overrides) -> AgentConfig:  # noqa: ANN003
    """Return an agent config that enables Milvus-backed experience memory."""

    base = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "milvus": {"enabled": True},
        "memory": {"enabled": True, "experience": {"enabled": True}},
        "embedding": {"dimension": 3},
    }
    base.update(overrides)
    return AgentConfig(**base)


def _node(store, **kwargs) -> LongTermMemoryLoadNode:  # noqa: ANN001
    """Build an enabled deterministic recall node over a fake store."""

    return LongTermMemoryLoadNode(
        kwargs.pop("config", LongTermMemoryLoadNodeConfig(enabled=True)),
        memory_store=store,
        agent_config=kwargs.pop("agent_config", _agent_config()),
        experience_vector_store=kwargs.pop(
            "experience_vector_store", FakeExperienceLessonStore()
        ),
        **kwargs,
    )


def _state() -> dict:
    """Return a minimal graph state carrying identity for the recall node."""

    return {"user_id": "user-1", "session_id": "abc", "messages": []}


@pytest.mark.asyncio
async def test_long_term_memory_load_passes_empty_when_disabled() -> None:
    node = LongTermMemoryLoadNode(LongTermMemoryLoadNodeConfig(enabled=False))

    result = await node(_state())

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    assert all(memory[section] == [] for section in memory)


@pytest.mark.asyncio
async def test_long_term_memory_load_passes_empty_without_store() -> None:
    node = LongTermMemoryLoadNode(LongTermMemoryLoadNodeConfig(enabled=True))

    result = await node(_state())

    assert all(value == [] for value in result[USER_LONG_TERM_MEMORY_STATE_KEY].values())


@pytest.mark.asyncio
async def test_long_term_memory_load_passes_empty_when_agent_memory_disabled() -> None:
    """The agent-level memory switch disables Mongo and Milvus recall reads."""

    store = FakeMemoryStore(
        profile_items=[{"label": "should not read"}],
        compressed_memories=[{"summary": "should not read"}],
    )
    experience = FakeExperienceLessonStore(lessons=[{"lesson": "should not read"}])
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        agent_config=_agent_config(memory={"enabled": False, "experience": {"enabled": True}}),
        experience_vector_store=experience,
    )

    result = await node(_state())

    assert all(value == [] for value in result[USER_LONG_TERM_MEMORY_STATE_KEY].values())
    assert store.profile_calls == []
    assert store.compressed_calls == []
    assert experience.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_assembles_recall_without_documents() -> None:
    """Recall sources map deterministically; no persistent document is read here."""

    store = FakeMemoryStore(
        profile_items=[{"label": "bubble sort", "details": "interested", "category": "topic"}],
        compressed_memories=[{"summary": "older compressed memory"}],
    )
    node = _node(
        store,
        experience_vector_store=FakeExperienceLessonStore(
            lessons=[
                {
                    "lesson": "Run focused tests.",
                    "extracted_at": (datetime.now(UTC) - timedelta(days=7)).isoformat(),
                }
            ]
        ),
    )

    memory = (await node(_state()))[USER_LONG_TERM_MEMORY_STATE_KEY]

    assert [t["text"] for t in memory["recent_interested_topics"]] == ["bubble sort - interested"]
    assert memory["compressed_memories"] == [{"summary": "older compressed memory"}]
    assert memory["experience_lessons"][0]["lesson"] == "Run focused tests."
    assert memory["experience_lessons"][0]["created_at"]
    # Document-owned sections are not produced here anymore.
    assert "user_identity" not in memory
    assert "user_preferences" not in memory
    assert "long_term_rules" not in memory
    # No persistent-document reads happen in the recall node.
    assert store.gets == []


@pytest.mark.asyncio
async def test_long_term_memory_load_skips_compressed_memory_when_limit_zero() -> None:
    store = FakeMemoryStore(compressed_memories=[{"summary": "x"}])
    node = _node(
        store,
        config=LongTermMemoryLoadNodeConfig(enabled=True, compressed_memory_limit=0),
    )

    memory = (await node(_state()))[USER_LONG_TERM_MEMORY_STATE_KEY]

    assert memory["compressed_memories"] == []
    assert store.compressed_calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_uses_configured_compressed_memory_limit() -> None:
    store = FakeMemoryStore(compressed_memories=[{"summary": "a"}, {"summary": "b"}])
    node = _node(
        store,
        config=LongTermMemoryLoadNodeConfig(enabled=True, compressed_memory_limit=1),
    )

    memory = (await node(_state()))[USER_LONG_TERM_MEMORY_STATE_KEY]

    assert memory["compressed_memories"] == [{"summary": "a"}]
    assert store.compressed_calls == [("user-1", "abc", 1)]


@pytest.mark.asyncio
async def test_long_term_memory_load_skips_experience_lessons_when_limit_zero() -> None:
    store = FakeMemoryStore(compressed_memories=[{"summary": "x"}])
    experience = FakeExperienceLessonStore(lessons=[{"lesson": "y"}])
    node = _node(
        store,
        config=LongTermMemoryLoadNodeConfig(enabled=True, experience_lesson_limit=0),
        experience_vector_store=experience,
    )

    memory = (await node(_state()))[USER_LONG_TERM_MEMORY_STATE_KEY]

    assert memory["experience_lessons"] == []
    assert experience.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_isolates_experience_failure() -> None:
    """A Milvus failure degrades only experience lessons; other recall survives."""

    store = FakeMemoryStore(compressed_memories=[{"summary": "kept"}])
    experience = FakeExperienceLessonStore(error=RuntimeError("milvus down"))
    node = _node(store, experience_vector_store=experience)

    memory = (await node(_state()))[USER_LONG_TERM_MEMORY_STATE_KEY]

    assert memory["experience_lessons"] == []
    assert memory["compressed_memories"] == [{"summary": "kept"}]


@pytest.mark.asyncio
async def test_long_term_memory_load_filters_experience_lessons_by_created_time() -> None:
    recent = (datetime.now(UTC) - timedelta(days=7)).isoformat()
    older = (datetime.now(UTC) - timedelta(days=181)).isoformat()
    store = FakeMemoryStore(compressed_memories=[{"summary": "kept"}])
    experience = FakeExperienceLessonStore(
        lessons=[
            {"id": "new", "lesson": "new lesson", "extracted_at": recent},
            {"id": "old", "lesson": "old lesson", "extracted_at": older},
            {"id": "missing", "lesson": "missing time"},
        ]
    )
    node = _node(
        store,
        config=LongTermMemoryLoadNodeConfig(
            enabled=True,
            experience_lesson_limit=5,
            experience_lesson_lookback_days=180,
        ),
        experience_vector_store=experience,
    )

    memory = (await node(_state()))[USER_LONG_TERM_MEMORY_STATE_KEY]

    assert [lesson["id"] for lesson in memory["experience_lessons"]] == ["new"]
    assert memory["experience_lessons"][0]["created_at"] == recent
    assert experience.calls[0][3]


def test_render_user_long_term_memory_context_includes_compressed_memories() -> None:
    context = render_user_long_term_memory_context(
        {"compressed_memories": [{"summary": "compressed fact"}]}
    )

    assert "compressed fact" in context
    assert "MongoDB/Milvus-backed virtual memory" in context


def test_render_user_long_term_memory_context_includes_experience_lessons() -> None:
    context = render_user_long_term_memory_context(
        {
            "experience_lessons": [
                {
                    "lesson": "experience lesson text",
                    "created_at": "2026-06-01T00:00:00+00:00",
                }
            ]
        }
    )

    assert "experience lesson text" in context
    assert "时间线越近的经验教训置信度越高" in context
    assert "如果多条经验教训发生冲突，以时间线更近的为准" in context


def test_render_user_long_term_memory_context_empty_for_no_memory() -> None:
    assert render_user_long_term_memory_context({}) == ""
    assert render_user_long_term_memory_context({"long_term_rules": []}) == ""
