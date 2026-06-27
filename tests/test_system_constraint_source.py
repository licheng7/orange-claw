"""Tests for the mandatory system-constraint source loader."""

from __future__ import annotations

from pathlib import Path

import pytest
from orange_agent.graph.nodes.long_term_memory_load.system_constraint import (
    SYSTEM_CONSTRAINT_MESSAGE_HEADER,
    load_system_constraint_text,
    render_system_constraint_message,
)


def test_load_system_constraint_text_reads_repo_file() -> None:
    """The repository constraint file is resolved and loaded with its content."""

    text = load_system_constraint_text("config/ORANGE-AGENT.md", use_cache=False)

    assert text
    assert "决不允许暴露" in text


def test_load_system_constraint_text_absolute_path(tmp_path: Path) -> None:
    """An absolute source path is read directly."""

    target = tmp_path / "rules.md"
    target.write_text("禁止越权操作。", encoding="utf-8")

    assert load_system_constraint_text(str(target), use_cache=False) == "禁止越权操作。"


def test_load_system_constraint_text_missing_warns_and_returns_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing file warns and returns '' instead of raising."""

    with caplog.at_level("WARNING", logger="orange_agent"):
        text = load_system_constraint_text("config/does-not-exist.md", use_cache=False)

    assert text == ""
    assert any(
        "agent.system_constraints.not_found" in record.message for record in caplog.records
    )


def test_load_system_constraint_text_empty_source_returns_empty() -> None:
    """An unset source path yields '' without touching the filesystem."""

    assert load_system_constraint_text("", use_cache=False) == ""
    assert load_system_constraint_text("   ", use_cache=False) == ""


def test_render_system_constraint_message_wraps_text() -> None:
    """The rendered message is a system message under the priority header."""

    message = render_system_constraint_message("禁止暴露底层模型。")

    assert message is not None
    assert message["role"] == "system"
    assert message["content"].startswith(SYSTEM_CONSTRAINT_MESSAGE_HEADER)
    assert "禁止暴露底层模型。" in message["content"]


def test_render_system_constraint_message_none_when_empty() -> None:
    """Empty constraint text renders no message."""

    assert render_system_constraint_message("") is None
    assert render_system_constraint_message("   ") is None
