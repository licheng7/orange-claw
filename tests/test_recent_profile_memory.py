import asyncio
import json
from logging import WARNING
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.recent_profile_memory import (
    RecentProfileMemoryUpdater,
    RecentProfileTurn,
    normalize_recent_profile_items,
    render_recent_profile_context,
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


class FakeRecentProfileStore:
    def __init__(self) -> None:
        self.writes: list[dict[str, Any]] = []

    async def aupsert_recent_profile_items(self, **kwargs) -> None:  # noqa: ANN003
        self.writes.append(kwargs)


def _config() -> AgentConfig:
    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={
            "enabled": True,
            "recent_profile": {"enabled": True, "max_items_per_session": 7},
        },
    )


def _turn() -> RecentProfileTurn:
    return RecentProfileTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="I am learning chess and want to finish a FastAPI project.",
        agent_output="We discussed a plan for the FastAPI project.",
        source_turn_id="turn-1",
    )


def test_recent_profile_updater_parses_strict_json_categories() -> None:
    chat = FakeChatModel(
        [
            {
                "interests": [
                    {"label": "FastAPI", "details": "Current project framework."}
                ],
                "hobbies": [{"label": "Chess"}],
                "recent_activities": [
                    {"label": "Learning chess", "details": "Mentioned today."}
                ],
                "goals": [{"label": "Finish FastAPI project"}],
            }
        ]
    )
    store = FakeRecentProfileStore()
    updater = RecentProfileMemoryUpdater(
        config=_config(),
        memory_store=store,
        chat_model=chat,
    )

    asyncio.run(updater.update_from_turn(_turn()))

    assert len(store.writes) == 1
    write = store.writes[0]
    assert write["user_id"] == "user-1"
    assert write["session_id"] == "session-1"
    assert write["max_items"] == 7
    assert [item["category"] for item in write["items"]] == [
        "interests",
        "hobbies",
        "recent_activities",
        "goals",
    ]
    assert write["items"][0]["normalized_label"] == "fastapi"
    assert "exactly these top-level arrays" in chat.prompts[0]


def test_normalize_recent_profile_items_ignores_empty_unknown_and_duplicate_labels() -> None:
    items = normalize_recent_profile_items(
        {
            "interests": [
                {"label": " Python Testing "},
                {"label": "python testing"},
                {"label": ""},
            ],
            "hobbies": ["Climbing"],
            "unknown": [{"label": "ignored"}],
            "goals": [123],
        },
        source_turn_id="turn-1",
    )

    assert items == [
        {
            "category": "interests",
            "label": "Python Testing",
            "normalized_label": "python testing",
            "semantic_key": "python testing",
            "details": None,
            "source_turn_id": "turn-1",
            "source_turn_ids": ["turn-1"],
            "support_count": 1,
            "status": "candidate",
        },
        {
            "category": "hobbies",
            "label": "Climbing",
            "normalized_label": "climbing",
            "semantic_key": "climbing",
            "details": None,
            "source_turn_id": "turn-1",
            "source_turn_ids": ["turn-1"],
            "support_count": 1,
            "status": "candidate",
        },
    ]


def test_recent_profile_updater_falls_back_safely_on_malformed_model_output(
    caplog,
) -> None:  # noqa: ANN001
    chat = FakeChatModel(["not json"])
    store = FakeRecentProfileStore()
    updater = RecentProfileMemoryUpdater(
        config=_config(),
        memory_store=store,
        chat_model=chat,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(updater.update_from_turn(_turn()))

    assert store.writes == []
    assert "agent.memory.recent_profile.extract_failed" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_recent_profile_updater_repairs_non_json_before_normalizing_items() -> None:
    chat = FakeChatModel(
        [
            "Profile update: FastAPI",
            {
                "interests": [
                    {"label": " FastAPI ", "details": "Current project framework."}
                ],
                "hobbies": [],
                "recent_activities": [],
                "goals": [],
            },
        ]
    )
    store = FakeRecentProfileStore()
    updater = RecentProfileMemoryUpdater(
        config=_config(),
        memory_store=store,
        chat_model=chat,
    )

    asyncio.run(updater.update_from_turn(_turn()))

    assert len(chat.prompts) == 2
    assert "Invalid response:\nProfile update: FastAPI" in chat.prompts[1]
    assert len(store.writes) == 1
    assert store.writes[0]["items"] == [
        {
            "category": "interests",
            "label": "FastAPI",
            "normalized_label": "fastapi",
            "semantic_key": "fastapi",
            "details": "Current project framework.",
            "source_turn_id": "turn-1",
            "source_turn_ids": ["turn-1"],
            "support_count": 1,
            "status": "candidate",
        }
    ]


def test_render_recent_profile_context_groups_supported_categories() -> None:
    lines = render_recent_profile_context(
        [
            {
                "category": "goals",
                "label": "Ship memory feature",
                "details": "Add Mongo-backed recent profile memory.",
                "first_seen_at": "2026-06-01T00:00:00+00:00",
                "last_seen_at": "2026-06-02T00:00:00+00:00",
            }
        ]
    )

    assert lines[0] == "Recent profile memory:"
    assert "Goals:" in lines
    assert "1. Ship memory feature - Add Mongo-backed recent profile memory." in lines
