import json
from types import SimpleNamespace

import pytest
from orange_agent.config import AgentConfig, LongTermMemoryLoadNodeConfig
from orange_agent.graph.nodes.long_term_memory_load import (
    USER_LONG_TERM_MEMORY_STATE_KEY,
    LongTermMemoryLoadNode,
    render_user_long_term_memory_context,
)
from orange_agent.long_term_memory import (
    EXPLICIT_MEMORIES_KEY,
    LONG_TERM_RULES_KEY,
    RECENT_INTERESTS_KEY,
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
)


class FakeReviewMessage:
    """Simple chat response object with content."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeMemoryOrganizerModel:
    """Fake async organizer model for long-term memory load tests."""

    def __init__(self, content: str | None = None) -> None:
        """Store scripted response content and capture prompts."""

        self.content = content or json.dumps(
            {
                USER_LONG_TERM_MEMORY_STATE_KEY: {
                    "user_identity": [{"assistant_name": "小橘子"}],
                    "user_preferences": [{"text": "User prefers concise answers."}],
                    "long_term_rules": [{"text": "Always use pytest for this repo."}],
                    "recent_interested_topics": [{"text": "LangGraph memory nodes"}],
                    "explicit_memories": [{"text": "Remember the Orange Claw plan."}],
                }
            }
        )
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted organizer result."""

        self.calls.append(messages)
        return FakeReviewMessage(self.content)


class FailingMemoryOrganizerModel:
    """Fake async organizer model that raises to test fallback behavior."""

    def __init__(self) -> None:
        """Initialize call recording for the failing model."""

        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and raise as an organizer failure."""

        self.calls.append(messages)
        raise RuntimeError("organizer unavailable")


class FakeMemoryStore:
    """In-memory store implementing the node's Mongo memory read surface."""

    def __init__(
        self,
        filesystem=None,  # noqa: ANN001
        profile_items=None,  # noqa: ANN001
        compressed_memories=None,  # noqa: ANN001
    ) -> None:
        """Store fake long-term documents and recent profile rows."""

        self.filesystem = filesystem or {}
        self.profile_items = profile_items or []
        self.compressed_memories = compressed_memories or []
        self.gets = []
        self.profile_calls = []
        self.compressed_calls = []

    def get(self, namespace, key):  # noqa: ANN001
        """Return a fake LangGraph store item for one managed memory key."""

        self.gets.append((namespace, key))
        value = self.filesystem.get((namespace, key))
        if value is None:
            return None
        return SimpleNamespace(value=value)

    async def arecent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        """Return fake recent profile items for the requested identity."""

        self.profile_calls.append((user_id, session_id, limit))
        return self.profile_items[:limit]

    async def arecent_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        """Return fake compressed memory rows for the requested identity."""

        self.compressed_calls.append((user_id, session_id, limit))
        return self.compressed_memories[:limit]


class FakeExperienceLessonStore:
    """In-memory experience lesson store for long-term memory load tests."""

    def __init__(
        self,
        lessons=None,  # noqa: ANN001
        error: Exception | None = None,
    ) -> None:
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
    ) -> list[dict[str, object]]:
        """Return fake lessons for the requested identity or raise the configured error."""

        self.calls.append((user_id, session_id, limit))
        if self.error is not None:
            raise self.error
        return self.lessons[:limit]


@pytest.mark.asyncio
async def test_long_term_memory_load_passes_empty_when_disabled() -> None:
    model = FakeMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=False),
        memory_store=FakeMemoryStore(profile_items=[{"label": "Python"}]),
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    assert result == {
        USER_LONG_TERM_MEMORY_STATE_KEY: {
            "user_preferences": [],
            "user_identity": [],
            "long_term_rules": [],
            "recent_interested_topics": [],
            "explicit_memories": [],
            "compressed_memories": [],
            "experience_lessons": [],
        }
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_skips_llm_when_model_unconfigured() -> None:
    memories = [{"summary": "Compressed context.", "raw_turn_ids": ["turn-1"]}]
    lessons = [{"lesson": "Preserve the session lesson.", "updated_at": "2026-06-02"}]
    model = FakeMemoryOrganizerModel()
    store = FakeMemoryStore(
        profile_items=[{"category": "interests", "label": "Python"}],
        compressed_memories=memories,
    )
    lesson_store = FakeExperienceLessonStore(lessons=lessons)
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=lesson_store,
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["compressed_memories"] == memories
    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["experience_lessons"] == lessons
    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["recent_interested_topics"] == [
        {
            "text": "Python",
            "source": "recent_profile",
            "category": "interests",
            "label": "Python",
        }
    ]
    assert store.profile_calls == [("user-1", "abc", 30)]
    assert store.compressed_calls == [("user-1", "abc", 3)]
    assert lesson_store.calls == [("user-1", "abc", 3)]
    assert model.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_assembles_mongo_memories_without_llm() -> None:
    namespace = ("orange-agent", "user-1", "filesystem")
    store = FakeMemoryStore(
        filesystem={
            (namespace, USER_PREFERENCES_KEY): {
                "content": json.dumps(
                    {
                        "version": 1,
                        "type": "user_preferences",
                        "entries": [
                            {
                                "id": "pref-1",
                                "text": "User prefers concise answers.",
                                "category": "style",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "updated_at": "2026-06-03T12:00:00+00:00",
                            }
                        ],
                    }
                ),
                "encoding": "utf-8",
                "kind": "long_term_memory",
            },
            (namespace, USER_IDENTITY_KEY): {
                "content": json.dumps(
                    {
                        "version": 1,
                        "type": "user_identity",
                        "updated_at": "2026-06-03T12:00:00+00:00",
                        "fields": {
                            "assistant_name": "小橘子",
                            "user_name": "李雷",
                            "user_address": "主人",
                        },
                        "onboarding_id": "onboarding:user-1",
                        "session_id": "abc",
                    }
                ),
                "encoding": "utf-8",
                "kind": "long_term_memory",
            },
            (namespace, RECENT_INTERESTS_KEY): {
                "content": json.dumps(
                    {
                        "version": 1,
                        "type": "recent_interests",
                        "entries": [
                            {
                                "id": "interest-1",
                                "text": "LangGraph memory nodes",
                                "category": "engineering",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "updated_at": "2026-06-03T12:00:00+00:00",
                            }
                        ],
                    }
                ),
                "encoding": "utf-8",
                "kind": "long_term_memory",
            },
            (namespace, EXPLICIT_MEMORIES_KEY): {
                "content": json.dumps(
                    {
                        "version": 1,
                        "type": "explicit_memories",
                        "entries": [
                            {
                                "id": "explicit-1",
                                "text": "Remember the Orange Claw plan.",
                                "category": "project",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "updated_at": "2026-06-03T12:00:00+00:00",
                            }
                        ],
                    }
                ),
                "encoding": "utf-8",
                "kind": "long_term_memory",
            },
        },
        profile_items=[
            {
                "category": "interests",
                "label": "LangGraph",
                "details": "Memory graph work.",
            }
        ],
        compressed_memories=[
            {
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "topic": "project",
                "title": "Project",
                "keywords": ["orange"],
                "summary": "Compressed project context.",
                "raw_turn_ids": ["turn-1"],
            }
        ],
    )
    lessons = [{"lesson": "Reuse focused pytest after a failure.", "updated_at": "2026-06-02"}]
    lesson_store = FakeExperienceLessonStore(lessons=lessons)
    model = FakeMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        _configured_node_config(context_window=10_000),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=lesson_store,
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    assert memory["user_identity"] == [
        {
            "assistant_name": "小橘子",
            "user_name": "李雷",
            "user_address": "主人",
            "updated_at": "2026-06-03T12:00:00+00:00",
            "onboarding_id": "onboarding:user-1",
            "session_id": "abc",
        }
    ]
    assert memory["user_preferences"] == [
        {
            "id": "pref-1",
            "text": "User prefers concise answers.",
            "category": "style",
            "mentioned_at": "2026-06-03T12:00:00+00:00",
            "updated_at": "2026-06-03T12:00:00+00:00",
        }
    ]
    assert memory["long_term_rules"] == []
    assert memory["recent_interested_topics"] == [
        {
            "id": "interest-1",
            "text": "LangGraph memory nodes",
            "category": "engineering",
            "mentioned_at": "2026-06-03T12:00:00+00:00",
            "updated_at": "2026-06-03T12:00:00+00:00",
        },
        {
            "text": "LangGraph - Memory graph work.",
            "source": "recent_profile",
            "category": "interests",
            "label": "LangGraph",
            "details": "Memory graph work.",
        },
    ]
    assert memory["explicit_memories"] == [
        {
            "id": "explicit-1",
            "text": "Remember the Orange Claw plan.",
            "category": "project",
            "mentioned_at": "2026-06-03T12:00:00+00:00",
            "updated_at": "2026-06-03T12:00:00+00:00",
        }
    ]
    assert memory["compressed_memories"] == [
        {
            "compressed_at": "2026-01-01T00:00:01+00:00",
            "topic": "project",
            "title": "Project",
            "keywords": ["orange"],
            "summary": "Compressed project context.",
            "raw_turn_ids": ["turn-1"],
        }
    ]
    assert memory["experience_lessons"] == lessons
    assert store.profile_calls == [("user-1", "abc", 30)]
    assert store.compressed_calls == [("user-1", "abc", 3)]
    assert lesson_store.calls == [("user-1", "abc", 3)]
    assert model.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_fallback_organizes_unmapped_profile_items() -> None:
    store = FakeMemoryStore(
        profile_items=[
            {
                "category": "rules",
                "details": "Always use pytest for this repo.",
            }
        ],
        compressed_memories=[{"summary": "Preserved compressed context."}],
    )
    model = FakeMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        _configured_node_config(),
        memory_store=store,
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    assert memory["user_identity"] == [{"assistant_name": "小橘子"}]
    assert memory["user_preferences"] == [{"text": "User prefers concise answers."}]
    assert memory["long_term_rules"] == [{"text": "Always use pytest for this repo."}]
    assert memory["recent_interested_topics"] == [{"text": "LangGraph memory nodes"}]
    assert memory["explicit_memories"] == [{"text": "Remember the Orange Claw plan."}]
    assert memory["compressed_memories"] == [{"summary": "Preserved compressed context."}]
    assert model.calls


@pytest.mark.asyncio
async def test_long_term_memory_load_uses_configured_compressed_memory_limit() -> None:
    memories = [
        {"summary": "first"},
        {"summary": "second"},
        {"summary": "third"},
        {"summary": "fourth"},
    ]
    store = FakeMemoryStore(compressed_memories=memories)
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True, compressed_memory_limit=2),
        memory_store=store,
        model=FakeMemoryOrganizerModel(),
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["compressed_memories"] == memories[:2]
    assert store.compressed_calls == [("user-1", "abc", 2)]
    assert node._model.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_skips_compressed_memory_when_limit_zero() -> None:
    model = FakeMemoryOrganizerModel()
    store = FakeMemoryStore(compressed_memories=[{"summary": "unused"}])
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True, compressed_memory_limit=0),
        memory_store=store,
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["compressed_memories"] == []
    assert store.compressed_calls == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_skips_experience_lessons_when_limit_zero() -> None:
    lesson_store = FakeExperienceLessonStore(lessons=[{"lesson": "unused"}])
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True, experience_lesson_limit=0),
        memory_store=FakeMemoryStore(),
        agent_config=_agent_config(),
        experience_vector_store=lesson_store,
        model=FakeMemoryOrganizerModel(),
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["experience_lessons"] == []
    assert lesson_store.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_preserves_compressed_memories_when_llm_fails() -> None:
    memories = [{"summary": "Preserved compressed context.", "raw_turn_ids": ["turn-1"]}]
    lessons = [{"lesson": "Preserved experience lesson.", "updated_at": "2026-06-02"}]
    store = FakeMemoryStore(
        profile_items=[{"category": "rules", "details": "Organizer-only row"}],
        compressed_memories=memories,
    )
    lesson_store = FakeExperienceLessonStore(lessons=lessons)
    model = FailingMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        _configured_node_config(),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=lesson_store,
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    assert memory["compressed_memories"] == memories
    assert memory["experience_lessons"] == lessons
    assert memory["recent_interested_topics"] == []
    assert model.calls


@pytest.mark.asyncio
async def test_long_term_memory_load_returns_other_memory_when_experience_load_fails() -> None:
    memories = [{"summary": "Compressed context.", "raw_turn_ids": ["turn-1"]}]
    store = FakeMemoryStore(compressed_memories=memories)
    lesson_store = FakeExperienceLessonStore(error=RuntimeError("milvus unavailable"))
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=lesson_store,
        model=FakeMemoryOrganizerModel(),
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["compressed_memories"] == memories
    assert result[USER_LONG_TERM_MEMORY_STATE_KEY]["experience_lessons"] == []
    assert lesson_store.calls == [("user-1", "abc", 3)]


def test_render_user_long_term_memory_context_includes_compressed_memories() -> None:
    context = render_user_long_term_memory_context(
        {
            "user_identity": [],
            "user_preferences": [],
            "long_term_rules": [],
            "recent_interested_topics": [],
            "explicit_memories": [],
            "compressed_memories": [{"summary": "Raw compressed context."}],
        }
    )

    assert "user_long_term_memory" in context
    assert "MongoDB-backed virtual memory context" in context
    assert "不是本地 orange_workspace 文件内容" in context
    assert "compressed_memories" in context
    assert "Raw compressed context." in context


def test_render_user_long_term_memory_context_includes_experience_lessons() -> None:
    context = render_user_long_term_memory_context(
        {
            "user_identity": [],
            "user_preferences": [],
            "long_term_rules": [],
            "recent_interested_topics": [],
            "explicit_memories": [],
            "compressed_memories": [],
            "experience_lessons": [{"lesson": "Reuse session-specific recovery."}],
        }
    )

    assert "user_long_term_memory" in context
    assert "experience_lessons" in context
    assert "Reuse session-specific recovery." in context


def _configured_node_config(context_window: int = 4096) -> LongTermMemoryLoadNodeConfig:
    """Return a valid configured long-term memory load node config."""

    return LongTermMemoryLoadNodeConfig(
        enabled=True,
        model="memory-model",
        address="memory-service",
        url="https://memory.example.test/v1",
        api_key="memory-key",
        context_window=context_window,
    )


def _agent_config(**overrides) -> AgentConfig:  # noqa: ANN003
    """Return an agent config that enables Milvus-backed experience memory."""

    base = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "milvus": {"enabled": True},
        "memory": {"experience": {"enabled": True}},
        "embedding": {"dimension": 3},
    }
    base.update(overrides)
    return AgentConfig(**base)


@pytest.mark.asyncio
async def test_long_term_memory_load_includes_stabilized_long_term_rules() -> None:
    """Stabilized reflection rules must reach the long_term_rules context section.

    Regression: reflection._stabilize persists rules to LONG_TERM_RULES_KEY, but the
    load node only iterated LONG_TERM_MEMORY_KEYS (which excludes that document), so
    durable rules never reached the assembled context.
    """

    namespace = ("orange-agent", "user-1", "filesystem")
    store = FakeMemoryStore(
        filesystem={
            (namespace, LONG_TERM_RULES_KEY): {
                "content": json.dumps(
                    {
                        "version": 1,
                        "type": "long_term_rules",
                        "entries": [
                            {
                                "id": "tool_failure",
                                "text": "工具失败后先收窄重试范围，再记录失败原因和可复现条件。",
                                "category": "reflection_rule",
                                "status": "stable",
                            }
                        ],
                    }
                ),
                "encoding": "utf-8",
                "kind": "long_term_memory",
            },
        },
    )
    model = FakeMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    # The reflection rule reaches the context section. Entry passes through
    # _normalize_entries, which augments it with semantic_key/timestamps, so assert on the
    # stable identifying fields rather than exact equality.
    assert len(memory["long_term_rules"]) == 1
    rule = memory["long_term_rules"][0]
    assert rule["id"] == "tool_failure"
    assert rule["text"] == "工具失败后先收窄重试范围，再记录失败原因和可复现条件。"
    assert rule["category"] == "reflection_rule"
    assert rule["status"] == "stable"
    # Deterministic assembly only: a configured-but-unused organizer model is never called.
    assert model.calls == []
    assert (namespace, LONG_TERM_RULES_KEY) in store.gets


class _DocumentsFailingStore(FakeMemoryStore):
    """Store whose managed-document reads fail, to test per-source isolation."""

    def get(self, namespace, key):  # noqa: ANN001
        raise RuntimeError("documents unavailable")

    def get_documents_by_keys(self, namespace, keys):  # noqa: ANN001
        raise RuntimeError("documents unavailable")


class _BatchDocumentStore(FakeMemoryStore):
    """Store exposing a single-query batch document read."""

    def __init__(self, documents_by_key=None, **kwargs) -> None:  # noqa: ANN001, ANN003
        super().__init__(**kwargs)
        self.documents_by_key = documents_by_key or {}
        self.batch_calls = []

    def get_documents_by_keys(self, namespace, keys):  # noqa: ANN001
        self.batch_calls.append((namespace, tuple(keys)))
        return {
            key: (
                SimpleNamespace(value=self.documents_by_key[key])
                if key in self.documents_by_key
                else None
            )
            for key in keys
        }

    def get(self, namespace, key):  # noqa: ANN001
        raise AssertionError("per-key get must not run when batch read is available")


@pytest.mark.asyncio
async def test_long_term_memory_load_isolates_document_failure_from_other_sources() -> None:
    """A managed-document read failure degrades only that source, not all memory."""

    memories = [{"summary": "Compressed context.", "raw_turn_ids": ["turn-1"]}]
    store = _DocumentsFailingStore(compressed_memories=memories)
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=FakeExperienceLessonStore(),
        model=FakeMemoryOrganizerModel(),
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    # Compressed memories still load even though the document read raised.
    assert memory["compressed_memories"] == memories
    assert memory["user_preferences"] == []
    assert memory["user_identity"] == []


@pytest.mark.asyncio
async def test_long_term_memory_load_uses_batch_document_read_when_available() -> None:
    """When the store offers a batch read, documents load in one call (no per-key get)."""

    namespace = ("orange-agent", "user-1", "filesystem")
    preferences_doc = {
        "content": json.dumps(
            {
                "version": 1,
                "type": "user_preferences",
                "entries": [{"id": "pref-1", "text": "User prefers concise answers."}],
            }
        ),
        "encoding": "utf-8",
        "kind": "long_term_memory",
    }
    store = _BatchDocumentStore(
        documents_by_key={(namespace, USER_PREFERENCES_KEY): None}  # placeholder, replaced below
    )
    # Key the batch payload by the bare key (the node passes keys, not (namespace, key)).
    store.documents_by_key = {USER_PREFERENCES_KEY: preferences_doc}
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=FakeExperienceLessonStore(),
        model=FakeMemoryOrganizerModel(),
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    memory = result[USER_LONG_TERM_MEMORY_STATE_KEY]
    assert [entry["text"] for entry in memory["user_preferences"]] == [
        "User prefers concise answers."
    ]
    # Exactly one batched read covering every managed document key, no per-key get.
    assert len(store.batch_calls) == 1
    assert store.gets == []


class _ReflectionStore(FakeMemoryStore):
    """Store fake that also serves stabilized reflection candidates from Mongo."""

    def __init__(self, reflection_candidates=None, **kwargs) -> None:  # noqa: ANN001, ANN003
        super().__init__(**kwargs)
        self.reflection_candidates = reflection_candidates or []
        self.reflection_calls = []

    def recent_reflection_candidates(self, *, user_id, issue_type, limit):  # noqa: ANN001, ANN201
        self.reflection_calls.append((user_id, issue_type, limit))
        return self.reflection_candidates[:limit]


@pytest.mark.asyncio
async def test_long_term_memory_load_surfaces_reflection_only_memory() -> None:
    """Reflection candidates alone still reach long_term_rules (R2 fix).

    Without any documents/profile/compressed/experience, the node previously treated the
    source as empty and dropped reflection rules entirely.
    """

    store = _ReflectionStore(
        reflection_candidates=[
            {
                "evidence": "工具失败后先收窄重试范围。",
                "issue_type": "tool_failure",
                "support_count": 3,
                "updated_at": "2026-06-02",
            }
        ]
    )
    model = FakeMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        LongTermMemoryLoadNodeConfig(enabled=True),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=FakeExperienceLessonStore(),
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    rules = result[USER_LONG_TERM_MEMORY_STATE_KEY]["long_term_rules"]
    assert [rule["text"] for rule in rules] == ["工具失败后先收窄重试范围。"]
    assert rules[0]["source"] == "reflection"
    # Deterministic path only: no organizable documents/profile, so the LLM is not called.
    assert model.calls == []


@pytest.mark.asyncio
async def test_long_term_memory_load_keeps_reflection_rules_on_organize_path() -> None:
    """Reflection rules survive the LLM-organize path (R1 fix).

    The organizer never receives reflection candidates, so its output cannot contain
    them; they must be re-applied after organize instead of being silently dropped.
    """

    store = _ReflectionStore(
        reflection_candidates=[
            {
                "evidence": "失败后先收窄重试。",
                "issue_type": "tool_failure",
                "support_count": 2,
                "updated_at": "2026-06-02",
            }
        ],
        # A profile row with no label is unmappable, which triggers LLM organize.
        profile_items=[{"category": "rules", "details": "Organizer-only row"}],
    )
    model = FakeMemoryOrganizerModel()
    node = LongTermMemoryLoadNode(
        _configured_node_config(),
        memory_store=store,
        agent_config=_agent_config(),
        experience_vector_store=FakeExperienceLessonStore(),
        model=model,
    )

    result = await node({"user_id": "user-1", "session_id": "abc", "messages": []})

    texts = [rule["text"] for rule in result[USER_LONG_TERM_MEMORY_STATE_KEY]["long_term_rules"]]
    assert model.calls  # the organize path actually ran
    # Both the organizer's rule and the deterministic reflection rule are present.
    assert "Always use pytest for this repo." in texts
    assert "失败后先收窄重试。" in texts
