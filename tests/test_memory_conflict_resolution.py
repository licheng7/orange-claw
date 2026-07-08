from __future__ import annotations

import asyncio
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.memory_conflict_resolution import (
    ConflictDecision,
    MemoryConflictResolver,
)


class FakeMemoryStore:
    """Memory store double that records fact eviction document ids."""

    def __init__(self) -> None:
        self.evictions: list[tuple[list[str], str, str]] = []

    def evict_compressed_memories(
        self,
        document_ids: list[str],
        replaced_by_document_id: str,
        reason: str,
    ) -> list[dict[str, Any]]:
        self.evictions.append((list(document_ids), replaced_by_document_id, reason))
        return [{"vector_id": "vec-1"}]


class FakeFactVectorStore:
    """Fact vector store double that records delete-by-document-id calls."""

    def __init__(self) -> None:
        self.deleted_ids: list[list[str]] = []

    def delete_by_document_ids(self, document_ids: list[str]) -> None:
        self.deleted_ids.append(list(document_ids))


def _config() -> AgentConfig:
    """Build a minimal AgentConfig for conflict-resolution tests."""

    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True, "conflict_resolution": {"enabled": True}},
        embedding={"dimension": 3},
        milvus={"enabled": True},
    )


def test_delete_fact_history_prefers_document_ids_over_vector_ids() -> None:
    """Verify fact eviction uses document ids even when model returns vector ids."""

    memory_store = FakeMemoryStore()
    fact_vector_store = FakeFactVectorStore()
    resolver = MemoryConflictResolver(
        config=_config(),
        memory_store=memory_store,
        fact_vector_store=fact_vector_store,
        lazy_dependencies=False,
    )
    decisions = [
        ConflictDecision(
            current_id="current-1",
            historical_id="vec-1",
            action="superseded",
            reason="duplicate fact",
        )
    ]
    candidates = [
        {
            "id": "vec-1",
            "document_id": "doc-1",
        }
    ]

    async def scenario() -> None:
        """Run one fact eviction against the fake store."""

        normalized = resolver._normalize_fact_decisions(decisions, candidates)
        await resolver.delete_fact_history(normalized, replaced_by_document_id="doc-new")

    asyncio.run(scenario())

    assert memory_store.evictions == [(["doc-1"], "doc-new", "superseded: duplicate fact")]
    assert fact_vector_store.deleted_ids == [["doc-1"]]
