"""Persistent heartbeat document access for one user's long-term memory."""

from __future__ import annotations

import asyncio
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from orange_agent.memory_store import user_memory_namespace

HEARTBEAT_MEMORY_KEY = "/memories/heartbeat.json"
HEARTBEAT_DOCUMENT_VERSION = 1


class HeartbeatDocumentStore:
    """Read and write the heartbeat.json memory document for one user."""

    def __init__(self, *, memory_store: Any, namespace_prefix: str) -> None:
        """Store the LangGraph memory store and namespace prefix."""

        self._memory_store = memory_store
        self._namespace_prefix = namespace_prefix

    async def aget(self, user_id: str) -> dict[str, Any]:
        """Return the user's heartbeat document or a default empty document."""

        return await asyncio.to_thread(self.get, user_id)

    def get(self, user_id: str) -> dict[str, Any]:
        """Read the heartbeat document synchronously for tool code paths."""

        item = self._memory_store.get(self._namespace(user_id), HEARTBEAT_MEMORY_KEY)
        value = getattr(item, "value", None)
        if isinstance(value, dict):
            return _normalize_document(value)
        return _empty_document()

    async def aput(self, user_id: str, document: dict[str, Any]) -> None:
        """Write a normalized heartbeat document without blocking the event loop."""

        await asyncio.to_thread(self.put, user_id, document)

    def put(self, user_id: str, document: dict[str, Any]) -> None:
        """Persist a normalized heartbeat document synchronously."""

        self._memory_store.put(
            self._namespace(user_id),
            HEARTBEAT_MEMORY_KEY,
            _normalize_document(document),
        )

    async def aadd_entry(
        self,
        *,
        user_id: str,
        session_id: str,
        trace_id: str,
        behavior: str,
        source_user_input: str,
    ) -> dict[str, Any]:
        """Append one heartbeat behavior and mark the document for organization."""

        return await asyncio.to_thread(
            self.add_entry,
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            behavior=behavior,
            source_user_input=source_user_input,
        )

    def add_entry(
        self,
        *,
        user_id: str,
        session_id: str,
        trace_id: str,
        behavior: str,
        source_user_input: str,
    ) -> dict[str, Any]:
        """Append one heartbeat behavior and return the created entry."""

        document = self.get(user_id)
        entry = {
            "heartbeat_id": str(uuid.uuid4()),
            "behavior": behavior.strip(),
            "created_at": _utc_now_iso(),
            "source": {
                "user_input": source_user_input.strip(),
                "session_id": session_id.strip(),
                "trace_id": trace_id.strip(),
            },
        }
        entries = document.setdefault("entries", [])
        entries.append(entry)
        document["pending_organize"] = True
        document["updated_at"] = _utc_now_iso()
        self.put(user_id, document)
        return deepcopy(entry)

    def _namespace(self, user_id: str) -> tuple[str, str, str]:
        """Return the long-term memory namespace for one normalized user."""

        return user_memory_namespace(self._namespace_prefix, user_id.strip())


def _empty_document() -> dict[str, Any]:
    """Return the canonical empty heartbeat document shape."""

    return {
        "version": HEARTBEAT_DOCUMENT_VERSION,
        "type": "heartbeat",
        "pending_organize": False,
        "updated_at": _utc_now_iso(),
        "entries": [],
    }


def _normalize_document(document: dict[str, Any]) -> dict[str, Any]:
    """Coerce persisted heartbeat data into the canonical document shape."""

    normalized = _empty_document()
    normalized["pending_organize"] = bool(document.get("pending_organize", False))
    updated_at = document.get("updated_at")
    if isinstance(updated_at, str) and updated_at.strip():
        normalized["updated_at"] = updated_at.strip()
    entries = document.get("entries")
    if isinstance(entries, list):
        normalized["entries"] = [_normalize_entry(entry) for entry in entries]
        normalized["entries"] = [entry for entry in normalized["entries"] if entry is not None]
    return normalized


def _normalize_entry(entry: Any) -> dict[str, Any] | None:
    """Return a valid heartbeat entry or None when required text is absent."""

    if not isinstance(entry, dict):
        return None
    behavior = str(entry.get("behavior", "")).strip()
    if not behavior:
        return None
    source = entry.get("source") if isinstance(entry.get("source"), dict) else {}
    heartbeat_id = str(entry.get("heartbeat_id") or uuid.uuid4()).strip()
    created_at = str(entry.get("created_at") or _utc_now_iso()).strip()
    return {
        "heartbeat_id": heartbeat_id,
        "behavior": behavior,
        "created_at": created_at,
        "source": {
            "user_input": str(source.get("user_input", "")).strip(),
            "session_id": str(source.get("session_id", "")).strip(),
            "trace_id": str(source.get("trace_id", "")).strip(),
        },
    }


def _utc_now_iso() -> str:
    """Return a UTC ISO timestamp for heartbeat document updates."""

    return datetime.now(UTC).isoformat()
