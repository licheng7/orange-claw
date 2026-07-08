from types import SimpleNamespace

import pytest
from orange_agent.agent import _build_tools
from orange_agent.config import AgentConfig
from orange_agent.tools.short_term_memory_reader import ShortTermMemoryReaderTool


class FakeMemoryStore:
    """Minimal memory store fake for short-term memory reader tests."""

    def __init__(self, turn: dict | None = None) -> None:
        """Store one scripted turn payload."""

        self.turn = turn
        self.calls: list[str] = []

    async def aget_short_term_turn_by_id(self, turn_id: str):  # noqa: ANN201
        """Return the scripted turn and record the lookup key."""

        self.calls.append(turn_id)
        return self.turn


def _config() -> AgentConfig:
    """Build a focused agent config for tool tests."""

    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
    )


def test_build_tools_omits_short_term_memory_reader_when_disabled() -> None:
    """The agent-level short-term switch hides read-only short-term memory tools."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True, "short_term": {"enabled": False}},
        documents={"enabled": False},
        scheduled_tasks={"enabled": False},
        web={"enabled": False},
    )

    tool_names = [
        getattr(tool, "name", "")
        for tool in _build_tools(config, memory_store=object(), short_term_queue=None)
    ]

    assert "read_short_term_memory_by_id" not in tool_names
    assert "recall_full_short_term_memory_by_id" not in tool_names


@pytest.mark.asyncio
async def test_short_term_memory_reader_returns_turn_by_id() -> None:
    store = FakeMemoryStore(
        {
            "turn_id": "turn-1",
            "memory_id": "turn-1",
            "user_message": "hello",
            "agent_message": "done",
            "tool_calls": [{"name": "lookup", "output": "result"}],
        }
    )
    tool = ShortTermMemoryReaderTool(config=_config(), memory_store=store)

    result = await tool.read(turn_id="turn-1", runtime=SimpleNamespace())

    assert '"status": "ok"' in result
    assert '"turn_id": "turn-1"' in result
    assert store.calls == ["turn-1"]


@pytest.mark.asyncio
async def test_short_term_memory_reader_full_recall_returns_raw_tool_calls() -> None:
    store = FakeMemoryStore(
        {
            "turn_id": "turn-1",
            "memory_id": "turn-1",
            "user_message": "hello",
            "agent_message": "done",
            "tool_calls": [{"name": "lookup", "output": "result"}],
            "raw_tool_calls": [{"name": "lookup", "input": "q", "output": "result"}],
        }
    )
    tool = ShortTermMemoryReaderTool(config=_config(), memory_store=store)

    result = await tool.recall(turn_id="turn-1", runtime=SimpleNamespace())

    assert '"status": "ok"' in result
    assert '"raw_tool_calls"' in result
    assert '"input": "q"' in result


@pytest.mark.asyncio
async def test_short_term_memory_reader_returns_not_found_for_blank_id() -> None:
    store = FakeMemoryStore()
    tool = ShortTermMemoryReaderTool(config=_config(), memory_store=store)

    result = await tool.read(turn_id="   ", runtime=None)

    assert '"status": "error"' in result
    assert store.calls == []
