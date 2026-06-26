import pytest

from orange_agent.config import AgentConfig
from orange_agent.memory_routing import build_memory_write_plan


class FakeMemoryStore:
    def __init__(self, documents=None, profile_items=None) -> None:  # noqa: ANN001
        self.documents = documents or {}
        self.profile_items = profile_items or []

    async def arecent_profile_items(self, *, user_id: str, session_id: str, limit: int):  # noqa: ANN003
        return self.profile_items[:limit]

    def get(self, namespace, key):  # noqa: ANN001
        value = self.documents.get((namespace, key))
        if value is None:
            return None
        return type("Item", (), {"value": value})()


def _config() -> AgentConfig:
    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True, "namespace_prefix": "orange-agent"},
    )


@pytest.mark.asyncio
async def test_memory_routing_keeps_first_preference_in_recent_profile() -> None:
    plan = await build_memory_write_plan(
        config=_config(),
        memory_store=FakeMemoryStore(),
        user_id="user-1",
        session_id="session-1",
        user_message="I prefer pytest today.",
        agent_output="",
        runtime_events=[],
        recent_history=[],
    )

    assert plan.write_user_preferences is False
    assert plan.write_recent_profile is True
    assert plan.write_experience is False


@pytest.mark.asyncio
async def test_memory_routing_promotes_stable_preference_when_supported() -> None:
    namespace = ("orange-agent", "user-1", "filesystem")
    documents = {
        (namespace, "/memories/user_preferences.json"): {
            "entries": [
                {
                    "id": "pref-1",
                    "text": "User prefers pytest for Python tests.",
                    "category": "testing",
                    "semantic_key": "pytest",
                }
            ]
        }
    }
    profile_items = [
        {
            "category": "interests",
            "label": "pytest",
            "normalized_label": "pytest",
            "semantic_key": "pytest",
            "support_count": 2,
            "source_turn_id": "turn-1",
        }
    ]
    plan = await build_memory_write_plan(
        config=_config(),
        memory_store=FakeMemoryStore(documents=documents, profile_items=profile_items),
        user_id="user-1",
        session_id="session-1",
        user_message="I prefer pytest going forward.",
        agent_output="",
        runtime_events=[],
        recent_history=[],
    )

    assert plan.write_user_preferences is True
    assert plan.write_recent_profile is False


@pytest.mark.asyncio
async def test_memory_routing_detects_reusable_success_pattern() -> None:
    plan = await build_memory_write_plan(
        config=_config(),
        memory_store=FakeMemoryStore(),
        user_id="user-1",
        session_id="session-1",
        user_message="I switched to pytest, ran the focused test, and it passed.",
        agent_output="The focused run worked and is repeatable.",
        runtime_events=[{"event": "on_tool_end", "name": "pytest"}],
        recent_history=[],
    )

    assert plan.write_experience is True
