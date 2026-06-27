"""Tests for the user resident memory graph node."""

from __future__ import annotations

from pathlib import Path

import pytest
from orange_agent.graph.nodes.user_resident_memory import (
    SYSTEM_CONSTRAINTS_STATE_KEY,
    UserResidentMemoryNode,
)


@pytest.mark.asyncio
async def test_user_resident_memory_loads_constraints_into_state() -> None:
    """The node loads the repository constraint file into the system_constraints key."""

    node = UserResidentMemoryNode("config/ORANGE-AGENT.md")

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert set(result) == {SYSTEM_CONSTRAINTS_STATE_KEY}
    assert "决不允许暴露" in result[SYSTEM_CONSTRAINTS_STATE_KEY]


@pytest.mark.asyncio
async def test_user_resident_memory_absolute_source_path(tmp_path: Path) -> None:
    """An absolute source path is read directly into state."""

    target = tmp_path / "rules.md"
    target.write_text("禁止越权操作。", encoding="utf-8")
    node = UserResidentMemoryNode(str(target))

    result = await node({})

    assert result[SYSTEM_CONSTRAINTS_STATE_KEY] == "禁止越权操作。"


@pytest.mark.asyncio
async def test_user_resident_memory_missing_source_is_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing source warns and yields an empty constraint string, never raising."""

    node = UserResidentMemoryNode("config/does-not-exist.md")

    with caplog.at_level("WARNING", logger="orange_agent"):
        result = await node({})

    assert result[SYSTEM_CONSTRAINTS_STATE_KEY] == ""
    assert any(
        "agent.system_constraints.not_found" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_user_resident_memory_empty_source_path() -> None:
    """An unset source path yields an empty constraint without touching the filesystem."""

    node = UserResidentMemoryNode("")

    result = await node({})

    assert result[SYSTEM_CONSTRAINTS_STATE_KEY] == ""
