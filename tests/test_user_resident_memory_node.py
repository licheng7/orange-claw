"""Tests for the user resident memory graph node."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from orange_agent.graph.nodes.user_resident_memory import (
    RESIDENT_DOCUMENT_STATE_KEYS,
    RESIDENT_EXPLICIT_MEMORIES_STATE_KEY,
    RESIDENT_LONG_TERM_RULES_STATE_KEY,
    RESIDENT_RECENT_INTERESTS_STATE_KEY,
    RESIDENT_USER_IDENTITY_STATE_KEY,
    RESIDENT_USER_PREFERENCES_STATE_KEY,
    SYSTEM_CONSTRAINTS_STATE_KEY,
    UserResidentMemoryNode,
)
from orange_agent.long_term_memory import (
    EXPLICIT_MEMORIES_KEY,
    LONG_TERM_RULES_KEY,
    RECENT_INTERESTS_KEY,
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
)


def _store_item(payload: dict) -> SimpleNamespace:
    """Wrap a document payload the way the memory store returns it."""

    return SimpleNamespace(value={"content": json.dumps(payload, ensure_ascii=False)})


def _entry_texts(entries: list[dict]) -> list[str]:
    """Return the ``text`` field of each entry (entries carry extra metadata)."""

    return [entry.get("text") for entry in entries]


class FakeDocumentStore:
    """In-memory store serving the resident persistent documents by key suffix."""

    def __init__(self, documents: dict[str, dict], *, batch: bool = False) -> None:
        """Map each document KEY to its payload; ``batch`` exposes get_documents_by_keys."""

        self._by_key = {key: _store_item(payload) for key, payload in documents.items()}
        self.get_calls: list[str] = []
        self.batch_calls = 0
        if batch:
            self.get_documents_by_keys = self._batch  # type: ignore[attr-defined]

    def get(self, namespace, key):  # noqa: ANN001
        """Return one document item by key, recording the read."""

        self.get_calls.append(key)
        return self._by_key.get(key)

    def _batch(self, namespace, keys):  # noqa: ANN001
        """Return all requested documents in one read."""

        self.batch_calls += 1
        return {key: self._by_key.get(key) for key in keys}


def _full_documents() -> dict[str, dict]:
    """Return a payload for each resident persistent document."""

    return {
        USER_IDENTITY_KEY: {"fields": {"assistant_name": "小橘子", "user_name": "李雷"}},
        USER_PREFERENCES_KEY: {"entries": [{"text": "concise answers"}]},
        RECENT_INTERESTS_KEY: {"entries": [{"text": "bubble sort"}]},
        EXPLICIT_MEMORIES_KEY: {"entries": [{"text": "remember the plan"}]},
        LONG_TERM_RULES_KEY: {"entries": [{"text": "always explain tradeoffs"}]},
    }


@pytest.mark.asyncio
async def test_user_resident_memory_loads_constraints_into_state() -> None:
    """The node loads the repository constraint file into the system_constraints key."""

    node = UserResidentMemoryNode("config/ORANGE-AGENT.md")

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert "决不允许暴露" in result[SYSTEM_CONSTRAINTS_STATE_KEY]
    # Without a memory store the resident document fields are present but empty.
    assert set(result) == {SYSTEM_CONSTRAINTS_STATE_KEY, *RESIDENT_DOCUMENT_STATE_KEYS}
    assert all(result[key] == [] for key in RESIDENT_DOCUMENT_STATE_KEYS)


@pytest.mark.asyncio
async def test_user_resident_memory_empty_documents_without_user(tmp_path: Path) -> None:
    """Missing user_id yields empty document fields without touching the store."""

    target = tmp_path / "rules.md"
    target.write_text("禁止越权操作。", encoding="utf-8")
    store = FakeDocumentStore(_full_documents())
    node = UserResidentMemoryNode(str(target), memory_store=store)

    result = await node({"session_id": "abc"})

    assert result[SYSTEM_CONSTRAINTS_STATE_KEY] == "禁止越权操作。"
    assert all(result[key] == [] for key in RESIDENT_DOCUMENT_STATE_KEYS)
    assert store.get_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_user_resident_memory_loads_documents_into_distinct_fields(batch: bool) -> None:
    """Each persistent document lands in its own resident state field."""

    store = FakeDocumentStore(_full_documents(), batch=batch)
    node = UserResidentMemoryNode("", memory_store=store)

    result = await node({"user_id": "user-1", "session_id": "abc"})

    assert result[RESIDENT_USER_IDENTITY_STATE_KEY][0]["assistant_name"] == "小橘子"
    assert _entry_texts(result[RESIDENT_USER_PREFERENCES_STATE_KEY]) == ["concise answers"]
    assert _entry_texts(result[RESIDENT_RECENT_INTERESTS_STATE_KEY]) == ["bubble sort"]
    assert _entry_texts(result[RESIDENT_EXPLICIT_MEMORIES_STATE_KEY]) == ["remember the plan"]
    assert _entry_texts(result[RESIDENT_LONG_TERM_RULES_STATE_KEY]) == [
        "always explain tradeoffs"
    ]
    if batch:
        assert store.batch_calls == 1
    else:
        assert set(store.get_calls) == {
            USER_IDENTITY_KEY,
            USER_PREFERENCES_KEY,
            RECENT_INTERESTS_KEY,
            EXPLICIT_MEMORIES_KEY,
            LONG_TERM_RULES_KEY,
        }


@pytest.mark.asyncio
async def test_user_resident_memory_document_failure_yields_empty_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A store error degrades documents to empty fields without raising."""

    class _ExplodingStore:
        def get(self, namespace, key):  # noqa: ANN001
            raise RuntimeError("mongo down")

    node = UserResidentMemoryNode("", memory_store=_ExplodingStore())

    with caplog.at_level("ERROR", logger="orange_agent"):
        result = await node({"user_id": "user-1", "session_id": "abc"})

    assert all(result[key] == [] for key in RESIDENT_DOCUMENT_STATE_KEYS)
    assert any(
        "user_resident_memory.documents_load_failed" in record.message
        for record in caplog.records
    )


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
