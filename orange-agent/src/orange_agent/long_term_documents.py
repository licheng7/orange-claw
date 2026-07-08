"""Shared loading and deterministic assembly of the persistent long-term documents.

These five MongoDB-backed "virtual memory" documents - user identity, user preferences,
recent interests, explicit memories, and long-term rules - describe durable facts about the
user. They must reach the model on every turn regardless of route mode, so the user resident
memory node loads them here (deterministically, no LLM) into distinct graph-state fields, and
the message-context composer fuses them with the route-gated recall memory at assembly time.

This module is the single source of truth for reading and normalizing those documents,
shared so the resident node and any other reader stay consistent.
"""

from __future__ import annotations

import asyncio
from typing import Any

from orange_agent.long_term_memory import (
    EXPLICIT_MEMORIES_KEY,
    LONG_TERM_RULES_KEY,
    RECENT_INTERESTS_KEY,
    USER_IDENTITY_KEY,
    USER_PREFERENCES_KEY,
    _document_from_store_item,
)
from orange_agent.memory_store import user_memory_namespace

# Every persistent document this module owns, mapped to its graph-state section name.
_SECTION_BY_KEY: dict[str, str] = {
    USER_IDENTITY_KEY: "user_identity",
    USER_PREFERENCES_KEY: "user_preferences",
    RECENT_INTERESTS_KEY: "recent_interests",
    EXPLICIT_MEMORIES_KEY: "explicit_memories",
    LONG_TERM_RULES_KEY: "long_term_rules",
}
RESIDENT_DOCUMENT_KEYS: tuple[str, ...] = tuple(_SECTION_BY_KEY)
# Section names produced by assemble_resident_sections, in stable order.
RESIDENT_SECTIONS: tuple[str, ...] = tuple(_SECTION_BY_KEY.values())


async def load_long_term_documents(
    memory_store: Any,
    namespace_prefix: str,
    user_id: str,
) -> dict[str, dict[str, Any]]:
    """Read every persistent long-term document for ``user_id`` from the memory store.

    Uses one batched store read when the store exposes ``get_documents_by_keys`` (a single
    MongoDB query for every key), otherwise falls back to concurrent per-key reads so any
    store/fake without the batch method keeps working. Returns a mapping of section name to
    its parsed document; missing documents parse to their empty default.
    """

    namespace = user_memory_namespace(namespace_prefix, user_id)
    batch_get = getattr(memory_store, "get_documents_by_keys", None)
    if callable(batch_get):
        items_by_key = await asyncio.to_thread(
            batch_get, namespace, list(RESIDENT_DOCUMENT_KEYS)
        )
        return {
            _SECTION_BY_KEY[key]: _document_from_store_item(
                items_by_key.get(key), _SECTION_BY_KEY[key]
            )
            for key in RESIDENT_DOCUMENT_KEYS
        }
    items = await asyncio.gather(
        *[
            asyncio.to_thread(memory_store.get, namespace, key)
            for key in RESIDENT_DOCUMENT_KEYS
        ]
    )
    return {
        _SECTION_BY_KEY[key]: _document_from_store_item(item, _SECTION_BY_KEY[key])
        for key, item in zip(RESIDENT_DOCUMENT_KEYS, items, strict=True)
    }


def assemble_resident_sections(
    documents: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Return JSON-safe entry lists for each persistent document section.

    Deterministic only (never calls an LLM): ``user_identity`` is rendered from its stable
    field map, the other three sections from their document entries. Sections with no usable
    content yield an empty list.
    """

    if not isinstance(documents, dict):
        documents = {}
    return {
        "user_identity": identity_document_entries(documents.get("user_identity")),
        "user_preferences": document_entries(documents.get("user_preferences")),
        "recent_interests": document_entries(documents.get("recent_interests")),
        "explicit_memories": document_entries(documents.get("explicit_memories")),
        "long_term_rules": document_entries(documents.get("long_term_rules")),
    }


def document_entries(document: Any) -> list[dict[str, Any]]:
    """Return normalized JSON-safe entries from one managed long-term document."""

    if not isinstance(document, dict):
        return []
    return normalize_items(document.get("entries"))


def identity_document_entries(document: Any) -> list[dict[str, Any]]:
    """Return user identity fields as a single stable long-term memory item."""

    if not isinstance(document, dict):
        return []
    fields = document.get("fields")
    if not isinstance(fields, dict):
        return []
    identity: dict[str, Any] = {
        str(key): json_safe_value(value)
        for key, value in fields.items()
        if str(key).strip() and json_safe_value(value) not in ("", None, [], {})
    }
    if not identity:
        return []
    for metadata_key in ("updated_at", "onboarding_id", "session_id"):
        value = json_safe_value(document.get(metadata_key))
        if value not in ("", None, [], {}):
            identity[metadata_key] = value
    return [identity]


def normalize_items(raw_items: Any) -> list[dict[str, Any]]:
    """Normalize one document entry list into JSON-safe dict items."""

    if not isinstance(raw_items, list):
        return []
    items: list[dict[str, Any]] = []
    for raw_item in raw_items:
        if isinstance(raw_item, str):
            text = raw_item.strip()
            if text:
                items.append({"text": text})
            continue
        if not isinstance(raw_item, dict):
            continue
        item = {
            str(key): json_safe_value(value)
            for key, value in raw_item.items()
            if str(key).strip() and json_safe_value(value) not in ("", None, [], {})
        }
        if item:
            items.append(item)
    return items


def json_safe_value(value: Any) -> Any:
    """Convert stored values into simple JSON-safe containers."""

    if isinstance(value, dict):
        return {
            str(key): json_safe_value(child)
            for key, child in value.items()
            if str(key).strip()
        }
    if isinstance(value, list):
        return [json_safe_value(item) for item in value]
    if value is None or isinstance(value, bool | int | float):
        return value
    return str(value).strip()
