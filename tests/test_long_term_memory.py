import asyncio
import json
from logging import WARNING
from types import SimpleNamespace
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.long_term_memory import (
    EXPLICIT_MEMORIES_KEY,
    LONG_TERM_RULES_KEY,
    RECENT_INTERESTS_KEY,
    RECENT_INTERESTS_LIMIT,
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
    LongTermMemoryTurn,
    LongTermMemoryUpdater,
    load_long_term_memory_documents,
    render_long_term_memory_context,
)
from orange_common.onboarding import IDENTITY_FIELD_KEYS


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


class FakeFilesystemStore:
    def __init__(self) -> None:
        self.values: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
        self.puts: list[tuple[tuple[str, ...], str, dict[str, Any]]] = []

    def get(self, namespace: tuple[str, ...], key: str) -> SimpleNamespace | None:
        value = self.values.get((namespace, key))
        if value is None:
            return None
        return SimpleNamespace(value=value)

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        self.values[(namespace, key)] = value
        self.puts.append((namespace, key, value))


def _config() -> AgentConfig:
    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True, "namespace_prefix": "orange-agent"},
    )


def _turn(message: str = "I prefer pytest today.") -> LongTermMemoryTurn:
    return LongTermMemoryTurn(
        user_id="user-1",
        session_id="session-1",
        user_message=message,
        mentioned_at="2026-06-03T12:00:00+00:00",
    )


def _stored_content(store: FakeFilesystemStore, key: str) -> dict[str, Any]:
    namespace = ("orange-agent", "user-1", "filesystem")
    stored = store.values[(namespace, key)]
    assert stored["encoding"] == "utf-8"
    assert stored["kind"] == "long_term_memory"
    return json.loads(stored["content"])


def _seed_memory(
    store: FakeFilesystemStore,
    key: str,
    *,
    memory_type: str,
    entries: list[dict[str, Any]] | None = None,
    fields: dict[str, str] | None = None,
) -> None:
    namespace = ("orange-agent", "user-1", "filesystem")
    store.values[(namespace, key)] = {
        "content": json.dumps(
            {
                "version": 1,
                "type": memory_type,
                "updated_at": "2026-06-01T00:00:00+00:00",
                "entries": entries or [],
                "fields": fields or {},
                "onboarding_id": "onboarding:user-1",
                "session_id": "session-1",
            }
        ),
        "encoding": "utf-8",
        "kind": "long_term_memory",
    }


def test_long_term_memory_updater_appends_user_preference() -> None:
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {
                        "action": "append",
                        "entries": [
                            {
                                "text": "User prefers pytest for Python tests.",
                                "category": "testing",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": ["2026-06-03"],
                                "evidence": "I prefer pytest today.",
                            }
                        ],
                    },
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn()))

    content = _stored_content(store, USER_PREFERENCES_KEY)
    assert content["type"] == "user_preferences"
    assert content["entries"][0]["text"] == "User prefers pytest for Python tests."
    assert content["entries"][0]["mentioned_at"] == "2026-06-03T12:00:00+00:00"
    assert content["entries"][0]["text_dates"] == ["2026-06-03"]
    assert USER_PREFERENCES_KEY in chat.prompts[0] or "user_preferences" in chat.prompts[0]


def test_long_term_memory_updater_updates_identity_and_preferences_once() -> None:
    """Verify one LLM response can update identity fields and list memories together."""

    store = FakeFilesystemStore()
    _seed_memory(
        store,
        USER_IDENTITY_KEY,
        memory_type="user_identity",
        fields={"assistant_name": "旧名", "unknown": "ignored"},
    )
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_identity": {
                        "action": "update",
                        "fields": {
                            "assistant_name": "小橘子",
                            "user_name": "Alex",
                            "user_occupation": "工程师",
                            "unknown": "ignored",
                        },
                    },
                    "user_preferences": {
                        "action": "append",
                        "entries": [
                            {
                                "text": "User prefers concise answers.",
                                "category": "style",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": [],
                                "evidence": "以后回答简洁。",
                            }
                        ],
                    },
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("我叫 Alex，我是工程师，以后回答简洁。")))

    identity = _stored_content(store, USER_IDENTITY_KEY)
    preferences = _stored_content(store, USER_PREFERENCES_KEY)
    assert len(chat.prompts) == 1
    assert identity["fields"]["assistant_name"] == "小橘子"
    assert identity["fields"]["user_name"] == "Alex"
    assert identity["fields"]["user_occupation"] == "工程师"
    assert tuple(identity["fields"]) == IDENTITY_FIELD_KEYS
    assert "unknown" not in identity["fields"]
    assert preferences["entries"][0]["text"] == "User prefers concise answers."


def test_long_term_memory_updater_repairs_non_json_before_writing_memory() -> None:
    chat = FakeChatModel(
        [
            "Memory update: prefers pytest.",
            {
                "memories": {
                    "user_preferences": {
                        "action": "append",
                        "entries": [
                            {
                                "text": "User prefers pytest for Python tests.",
                                "category": "testing",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": ["2026-06-03"],
                                "evidence": "I prefer pytest today.",
                            }
                        ],
                    },
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            },
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn()))

    content = _stored_content(store, USER_PREFERENCES_KEY)
    assert len(chat.prompts) == 2
    assert "Invalid response:\nMemory update: prefers pytest." in chat.prompts[1]
    assert content["entries"][0]["text"] == "User prefers pytest for Python tests."


def test_long_term_memory_updater_no_ops_on_sse_non_json_without_writing(
    caplog,
) -> None:  # noqa: ANN001
    chat = FakeChatModel(
        [
            'data: {"choices":[{"delta":{"content":"not json"}}]}\n\ndata: [DONE]',
            'data: {"choices":[{"delta":{"content":"still not json"}}]}\n\ndata: [DONE]',
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(updater.update_from_turn(_turn()))

    assert len(chat.prompts) == 2
    assert store.puts == []
    assert "agent.memory.long_term.no_op" in caplog.text


def test_long_term_memory_updater_rule_fallback_writes_assistant_alias(caplog) -> None:  # noqa: ANN001
    """Verify deterministic fallback still stores alias preference after LLM failure."""

    chat = FakeChatModel(
        [
            'data: {"choices":[{"delta":{"content":"not json"}}]}\n\ndata: [DONE]',
            'data: {"choices":[{"delta":{"content":"still not json"}}]}\n\ndata: [DONE]',
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(
            updater.update_from_turn(
                LongTermMemoryTurn(
                    user_id="user-1",
                    session_id="session-1",
                    user_message="以后你就叫可爱的橘橘橘",
                    mentioned_at="2026-06-03T12:00:00+00:00",
                    source_turn_id="session-1:trace-1",
                )
            )
        )

    content = _stored_content(store, USER_PREFERENCES_KEY)
    assert content["entries"][0]["semantic_key"] == "assistant_alias"
    assert content["entries"][0]["text"] == "用户希望助手称为“可爱的橘橘橘”。"
    assert content["entries"][0]["source_turn_id"] == "session-1:trace-1"
    assert (("orange-agent", "user-1", "filesystem"), USER_IDENTITY_KEY) not in store.values
    assert "agent.memory.long_term.rule_fallback" in caplog.text


def test_long_term_memory_updater_skips_duplicate_entry_source_turn_id() -> None:
    """Verify duplicate post-turn delivery is detected inside list entries."""

    store = FakeFilesystemStore()
    _seed_memory(
        store,
        USER_PREFERENCES_KEY,
        memory_type="user_preferences",
        entries=[
            {
                "id": "entry-1",
                "text": "User prefers pytest for Python tests.",
                "category": "testing",
                "source_turn_ids": ["session-1:trace-1"],
            }
        ],
    )
    chat = FakeChatModel([{"memories": {"user_preferences": {"action": "append"}}}])
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(
        updater.update_from_turn(
            LongTermMemoryTurn(
                user_id="user-1",
                session_id="session-1",
                user_message="I prefer pytest today.",
                mentioned_at="2026-06-03T12:00:00+00:00",
                source_turn_id="session-1:trace-1",
            )
        )
    )

    assert chat.prompts == []
    assert store.puts == []


def test_long_term_memory_updater_append_keeps_existing_entries() -> None:
    store = FakeFilesystemStore()
    _seed_memory(
        store,
        USER_PREFERENCES_KEY,
        memory_type="user_preferences",
        entries=[
            {
                "id": "entry-1",
                "text": "User prefers pytest for Python tests.",
                "category": "testing",
                "mentioned_at": "2026-06-01T00:00:00+00:00",
                "text_dates": [],
                "evidence": "I prefer pytest.",
                "updated_at": "2026-06-01T00:00:00+00:00",
            }
        ],
    )
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {
                        "action": "append",
                        "entries": [
                            {
                                "id": "entry-2",
                                "text": "User prefers concise answers.",
                                "category": "style",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": [],
                                "evidence": "Keep answers concise.",
                            }
                        ],
                    },
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("Keep answers concise.")))

    content = _stored_content(store, USER_PREFERENCES_KEY)
    assert [entry["id"] for entry in content["entries"]] == ["entry-1", "entry-2"]
    assert [entry["text"] for entry in content["entries"]] == [
        "User prefers pytest for Python tests.",
        "User prefers concise answers.",
    ]


def test_long_term_memory_updater_no_op_does_not_write() -> None:
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {"action": "no_op", "entries": []},
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("hello")))

    assert store.puts == []


def test_long_term_memory_updater_uses_configured_llm_timeout(monkeypatch) -> None:  # noqa: ANN001
    """Verify post-turn memory extraction takes its LLM timeout from config."""

    observed_timeouts: list[float | None] = []

    class CapturingTaskRunner:
        """Minimal LLM task runner that records timeout options passed by the updater."""

        def __init__(self, chat_model) -> None:  # noqa: ANN001
            """Accept the configured chat model without invoking it."""

            self.chat_model = chat_model

        async def ainvoke_json(self, *, options, **kwargs):  # noqa: ANN001, ANN003
            """Return a no-op memory update while capturing the per-attempt timeout."""

            del kwargs
            observed_timeouts.append(options.timeout_seconds)
            return SimpleNamespace(
                value={
                    "memories": {
                        "user_preferences": {"action": "no_op", "entries": []},
                        "recent_interests": {"action": "no_op", "entries": []},
                        "explicit_memories": {"action": "no_op", "entries": []},
                    }
                },
                used_fallback=False,
                error_type=None,
            )

    monkeypatch.setattr("orange_agent.long_term_memory.LlmTaskRunner", CapturingTaskRunner)
    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={
            "enabled": True,
            "namespace_prefix": "orange-agent",
            "long_term_update": {"llm_timeout_seconds": 12.5},
        },
    )
    updater = LongTermMemoryUpdater(
        config=config,
        memory_store=FakeFilesystemStore(),
        chat_model=object(),
    )

    asyncio.run(updater.update_from_turn(_turn("Please remember pytest.")))

    assert observed_timeouts == [12.5]


def test_long_term_memory_updater_builds_chat_model_with_long_term_timeout(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify lazy long-term updates do not inherit the short-term SDK timeout."""

    observed_build_timeouts: list[float | None] = []

    def fake_build_chat_model(config: AgentConfig, *, timeout_seconds: float | None = None) -> str:
        """Capture the timeout used for the lazy chat model build."""

        del config
        observed_build_timeouts.append(timeout_seconds)
        return "long-term-chat-model"

    class CapturingTaskRunner:
        """Minimal task runner that records the lazily built chat model."""

        def __init__(self, chat_model: Any) -> None:
            """Store the model passed by the updater for assertion."""

            self.chat_model = chat_model

        async def ainvoke_json(self, *, options, **kwargs):  # noqa: ANN001, ANN003
            """Return a no-op update without invoking a provider."""

            del options, kwargs
            assert self.chat_model == "long-term-chat-model"
            return SimpleNamespace(
                value={
                    "memories": {
                        "user_preferences": {"action": "no_op", "entries": []},
                        "recent_interests": {"action": "no_op", "entries": []},
                        "explicit_memories": {"action": "no_op", "entries": []},
                    }
                },
                used_fallback=False,
                error_type=None,
            )

    monkeypatch.setattr("orange_agent.long_term_memory._build_chat_model", fake_build_chat_model)
    monkeypatch.setattr("orange_agent.long_term_memory.LlmTaskRunner", CapturingTaskRunner)
    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={
            "enabled": True,
            "namespace_prefix": "orange-agent",
            "short_term": {"llm_timeout_seconds": 8},
            "long_term_update": {"llm_timeout_seconds": 45},
        },
    )
    updater = LongTermMemoryUpdater(
        config=config,
        memory_store=FakeFilesystemStore(),
        lazy_dependencies=True,
    )

    asyncio.run(updater.update_from_turn(_turn("Please remember pytest.")))

    assert observed_build_timeouts == [45]


def test_long_term_memory_updater_updates_existing_memory() -> None:
    store = FakeFilesystemStore()
    _seed_memory(
        store,
        EXPLICIT_MEMORIES_KEY,
        memory_type="explicit_memories",
        entries=[
            {
                "id": "entry-1",
                "text": "Remember the project codename is Orange.",
                "category": "project",
                "mentioned_at": "2026-06-01T00:00:00+00:00",
                "text_dates": [],
                "evidence": "remember Orange",
                "updated_at": "2026-06-01T00:00:00+00:00",
            }
        ],
    )
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {"action": "no_op", "entries": []},
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {
                        "action": "update",
                        "entries": [
                            {
                                "id": "entry-1",
                                "text": "Remember the project codename is Orange Claw 2.",
                                "category": "project",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": [],
                                "evidence": "remember Orange Claw 2",
                            }
                        ],
                    },
                }
            }
        ]
    )
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("Please remember Orange Claw 2.")))

    content = _stored_content(store, EXPLICIT_MEMORIES_KEY)
    assert content["entries"][0]["id"] == "entry-1"
    assert content["entries"][0]["text"] == "Remember the project codename is Orange Claw 2."


def test_long_term_memory_updater_suppresses_explicit_memories_after_parse() -> None:
    """Verify suppressed turns cannot write explicit memories even if the model asks."""

    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {"action": "no_op", "entries": []},
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {
                        "action": "append",
                        "entries": [
                            {
                                "text": "Remember to remind the user to stretch tomorrow.",
                                "category": "reminder",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": ["2026-06-04"],
                                "evidence": "remind me tomorrow",
                            }
                        ],
                    },
                }
            }
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(
        updater.update_from_turn(
            LongTermMemoryTurn(
                user_id="user-1",
                session_id="session-1",
                user_message="Remind me to stretch tomorrow.",
                mentioned_at="2026-06-03T12:00:00+00:00",
                suppress_explicit_memories=True,
            )
        )
    )

    namespace = ("orange-agent", "user-1", "filesystem")
    assert (namespace, EXPLICIT_MEMORIES_KEY) not in store.values
    assert store.puts == []


def test_long_term_memory_updater_correction_overwrites_existing_preference() -> None:
    store = FakeFilesystemStore()
    _seed_memory(
        store,
        USER_PREFERENCES_KEY,
        memory_type="user_preferences",
        entries=[
            {
                "id": "pref-1",
                "text": "User prefers pytest for Python tests.",
                "category": "testing",
                "mentioned_at": "2026-06-01T00:00:00+00:00",
                "text_dates": [],
                "evidence": "I prefer pytest.",
                "updated_at": "2026-06-01T00:00:00+00:00",
            }
        ],
    )
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {
                        "action": "update",
                        "entries": [
                            {
                                "id": "pref-1",
                                "text": "User prefers unittest for Python tests.",
                                "category": "testing",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": [],
                                "evidence": "Actually I prefer unittest, not pytest.",
                            }
                        ],
                    },
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("Actually I prefer unittest, not pytest.")))

    content = _stored_content(store, USER_PREFERENCES_KEY)
    assert len(content["entries"]) == 1
    assert content["entries"][0]["id"] == "pref-1"
    assert content["entries"][0]["text"] == "User prefers unittest for Python tests."
    assert "pytest" not in content["entries"][0]["text"]


def test_long_term_memory_prompt_describes_strict_extraction_rules() -> None:
    """Verify the extraction prompt carries strict no-op and suppression guidance."""

    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {"action": "no_op", "entries": []},
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("What is pytest?")))

    prompt = chat.prompts[0]
    assert "all four memory types to return no_op" in prompt
    assert "strict long-term value threshold" in prompt
    assert "do not store full sentences, task descriptions" in prompt
    assert "suppress_explicit_memories" in prompt
    assert "explicit_memories must return action no_op with entries []" in prompt


def test_long_term_memory_updater_merge_removes_conflicting_old_entries() -> None:
    store = FakeFilesystemStore()
    _seed_memory(
        store,
        USER_PREFERENCES_KEY,
        memory_type="user_preferences",
        entries=[
            {
                "id": "pref-1",
                "text": "User prefers verbose answers.",
                "category": "style",
                "mentioned_at": "2026-06-01T00:00:00+00:00",
                "text_dates": [],
                "evidence": "Give me more details.",
                "updated_at": "2026-06-01T00:00:00+00:00",
            },
            {
                "id": "pref-2",
                "text": "User prefers concise answers.",
                "category": "style",
                "mentioned_at": "2026-06-02T00:00:00+00:00",
                "text_dates": [],
                "evidence": "Keep it short.",
                "updated_at": "2026-06-02T00:00:00+00:00",
            },
        ],
    )
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {
                        "action": "merge",
                        "entries": [
                            {
                                "id": "pref-2",
                                "text": "User prefers concise answers.",
                                "category": "style",
                                "mentioned_at": "2026-06-03T12:00:00+00:00",
                                "text_dates": [],
                                "evidence": "Going forward, keep it short.",
                            }
                        ],
                    },
                    "recent_interests": {"action": "no_op", "entries": []},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("Going forward, keep it short.")))

    content = _stored_content(store, USER_PREFERENCES_KEY)
    assert [entry["id"] for entry in content["entries"]] == ["pref-2"]
    assert not any("verbose" in entry["text"] for entry in content["entries"])


def test_long_term_memory_updater_applies_retention_limits() -> None:
    """Recent interests retain only the default last 20 entries."""

    assert RECENT_INTERESTS_LIMIT == 20
    entries = [
        {
            "id": f"topic-{index}",
            "text": f"Topic {index}",
            "category": "topic",
            "mentioned_at": "2026-06-03T12:00:00+00:00",
            "text_dates": [],
            "evidence": "",
        }
        for index in range(25)
    ]
    chat = FakeChatModel(
        [
            {
                "memories": {
                    "user_preferences": {"action": "no_op", "entries": []},
                    "recent_interests": {"action": "append", "entries": entries},
                    "explicit_memories": {"action": "no_op", "entries": []},
                }
            }
        ]
    )
    store = FakeFilesystemStore()
    updater = LongTermMemoryUpdater(config=_config(), memory_store=store, chat_model=chat)

    asyncio.run(updater.update_from_turn(_turn("I am interested in many topics.")))

    content = _stored_content(store, RECENT_INTERESTS_KEY)
    assert len(content["entries"]) == RECENT_INTERESTS_LIMIT
    assert content["entries"][0]["id"] == "topic-5"
    assert content["entries"][-1]["id"] == "topic-24"


def test_load_and_render_long_term_memory_context() -> None:
    store = FakeFilesystemStore()
    _seed_memory(
        store,
        USER_IDENTITY_KEY,
        memory_type="user_identity",
        fields={
            "assistant_name": "小橘子",
            "user_name": "李雷",
            "speaking_style": "",
        },
    )
    _seed_memory(
        store,
        USER_PREFERENCES_KEY,
        memory_type="user_preferences",
        entries=[
            {
                "id": "entry-1",
                "text": "User prefers concise answers.",
                "category": "style",
                "mentioned_at": "2026-06-03T12:00:00+00:00",
                "text_dates": [],
                "evidence": "keep it concise",
                "updated_at": "2026-06-03T12:00:00+00:00",
            }
        ],
    )
    _seed_memory(
        store,
        LONG_TERM_RULES_KEY,
        memory_type="long_term_rules",
        entries=[
            {
                "id": "rule-1",
                "text": "Always use pytest.",
                "category": "testing",
                "mentioned_at": "2026-06-03T12:00:00+00:00",
                "text_dates": [],
                "evidence": "stable rule",
                "updated_at": "2026-06-03T12:00:00+00:00",
            }
        ],
    )

    documents = asyncio.run(
        load_long_term_memory_documents(
            config=_config(),
            memory_store=store,
            user_id="user-1",
        )
    )
    lines = render_long_term_memory_context(documents)

    assert "Long-term user memories:" in lines
    assert any("assistant_name: 小橘子" in line for line in lines)
    assert not any("speaking_style:" in line for line in lines)
    assert any("User prefers concise answers." in line for line in lines)
    assert any("Always use pytest." in line for line in lines)


def test_render_long_term_memory_context_omits_overwritten_conflict() -> None:
    documents = {
        USER_PREFERENCES_KEY: {
            "version": 1,
            "type": "user_preferences",
            "updated_at": "2026-06-03T12:00:00+00:00",
            "entries": [
                {
                    "id": "pref-1",
                    "text": "User prefers unittest for Python tests.",
                    "category": "testing",
                    "mentioned_at": "2026-06-03T12:00:00+00:00",
                    "text_dates": [],
                    "evidence": "Actually I prefer unittest, not pytest.",
                    "updated_at": "2026-06-03T12:00:00+00:00",
                }
            ],
        }
    }

    lines = render_long_term_memory_context(documents)

    context = "\n".join(lines)
    assert "User prefers unittest for Python tests." in context
    assert "User prefers pytest for Python tests." not in context
