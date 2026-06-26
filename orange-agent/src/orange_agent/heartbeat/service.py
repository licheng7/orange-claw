"""Heartbeat prepare service used by the Agent HTTP endpoint."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.heartbeat.store import HeartbeatDocumentStore
from orange_agent.memory_compression import _build_chat_model, _invoke_json
from orange_agent.prompts.heartbeat import (
    render_heartbeat_organize_prompt,
    render_heartbeat_selection_prompt,
)

logger = logging.getLogger("orange_agent")


@dataclass(frozen=True)
class HeartbeatPrepare:
    """Input for preparing one online session heartbeat run."""

    user_id: str
    session_id: str
    trace_id: str
    timezone: str
    triggered_at: str


@dataclass(frozen=True)
class HeartbeatPrepareResult:
    """Prepared heartbeat decision returned by the Agent API."""

    should_run: bool
    agent_input: str
    selected_entries: list[dict[str, Any]]
    organized: bool
    skipped_reason: str | None = None


class HeartbeatPrepareService:
    """Organize heartbeat.json and decide whether an online session should run."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        memory_store: Any,
        chat_model: Any | None = None,
        lazy_dependencies: bool = False,
    ) -> None:
        """Store service dependencies and optional injected model for tests."""

        self._config = config
        self._document_store = HeartbeatDocumentStore(
            memory_store=memory_store,
            namespace_prefix=config.memory.namespace_prefix,
        )
        self._chat_model = chat_model
        self._lazy_dependencies = lazy_dependencies

    @classmethod
    def from_agent(cls, agent: Any, *, chat_model: Any | None = None) -> HeartbeatPrepareService:
        """Build a prepare service from an AgentHandle."""

        return cls(
            config=agent.config,
            memory_store=agent.memory_store,
            chat_model=chat_model,
            lazy_dependencies=chat_model is None,
        )

    async def prepare(self, request: HeartbeatPrepare) -> HeartbeatPrepareResult:
        """Return the heartbeat run decision for one online session."""

        if not self._config.heartbeat.enabled:
            return HeartbeatPrepareResult(
                should_run=False,
                agent_input="",
                selected_entries=[],
                organized=False,
                skipped_reason="disabled",
            )
        if not self._config.memory.enabled:
            return HeartbeatPrepareResult(
                should_run=False,
                agent_input="",
                selected_entries=[],
                organized=False,
                skipped_reason="memory_disabled",
            )

        document = await self._document_store.aget(request.user_id)
        organized = False
        if document.get("pending_organize"):
            document = await self._organized_document(document)
            await self._document_store.aput(request.user_id, document)
            organized = True

        entries = list(document.get("entries", []))
        if not entries:
            return HeartbeatPrepareResult(
                should_run=False,
                agent_input="",
                selected_entries=[],
                organized=organized,
                skipped_reason="no_entries",
            )
        selected_entries = await self._selected_entries(request, entries)
        if not selected_entries:
            return HeartbeatPrepareResult(
                should_run=False,
                agent_input="",
                selected_entries=[],
                organized=organized,
                skipped_reason="no_triggerable_entries",
            )
        return HeartbeatPrepareResult(
            should_run=True,
            agent_input=_agent_input(request, selected_entries),
            selected_entries=selected_entries,
            organized=organized,
        )

    async def _organized_document(self, document: dict[str, Any]) -> dict[str, Any]:
        """Merge and prune heartbeat entries, falling back to deterministic cleanup."""

        entries = list(document.get("entries", []))
        try:
            parsed = await asyncio.to_thread(
                _invoke_json,
                self._get_chat_model(),
                _organize_prompt(entries, self._config.heartbeat.max_records),
            )
            organized_entries = _normalize_llm_entries(
                parsed.get("entries"),
                fallback_entries=entries,
                max_records=self._config.heartbeat.max_records,
            )
        except Exception:  # noqa: BLE001
            logger.exception("agent.heartbeat.organize_failed")
            organized_entries = _fallback_organized_entries(
                entries,
                max_records=self._config.heartbeat.max_records,
            )
        return {
            "version": 1,
            "type": "heartbeat",
            "pending_organize": False,
            "updated_at": _utc_now_iso(),
            "entries": organized_entries,
        }

    async def _selected_entries(
        self,
        request: HeartbeatPrepare,
        entries: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Ask the model which entries are worth running, falling back to all entries."""

        try:
            parsed = await asyncio.to_thread(
                _invoke_json,
                self._get_chat_model(),
                _selection_prompt(request, entries),
            )
            return _selected_from_response(parsed, entries)
        except Exception:  # noqa: BLE001
            logger.exception("agent.heartbeat.selection_failed")
            return list(entries)

    def _get_chat_model(self) -> Any:
        """Return the heartbeat model, building one lazily when requested."""

        if self._chat_model is None and self._lazy_dependencies:
            self._chat_model = _build_heartbeat_chat_model(self._config)
        if self._chat_model is None:
            raise RuntimeError("Chat model is required for heartbeat prepare.")
        return self._chat_model


def _build_heartbeat_chat_model(config: AgentConfig) -> Any:
    """Build the heartbeat chat model, using Agent defaults for unset provider fields."""

    heartbeat = config.heartbeat
    if heartbeat.model is None and heartbeat.base_url is None and heartbeat.api_key is None:
        return _build_chat_model(config)
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError("langchain-openai is required for heartbeat prepare.") from exc
    return ChatOpenAI(
        model=heartbeat.model or config.model,
        api_key=heartbeat.api_key or config.api_key,
        base_url=heartbeat.base_url or config.base_url,
        timeout=heartbeat.timeout_seconds,
        use_responses_api=False,
    )


def _organize_prompt(entries: list[dict[str, Any]], max_records: int) -> str:
    """Return centralized heartbeat organization prompt text for legacy callers."""

    return render_heartbeat_organize_prompt(entries, max_records).text


def _selection_prompt(request: HeartbeatPrepare, entries: list[dict[str, Any]]) -> str:
    """Return centralized heartbeat run selection prompt text for legacy callers."""

    return render_heartbeat_selection_prompt(request, entries).text


def _normalize_llm_entries(
    raw_entries: Any,
    *,
    fallback_entries: list[dict[str, Any]],
    max_records: int,
) -> list[dict[str, Any]]:
    """Normalize model-produced entries and fall back if the model returns none."""

    if not isinstance(raw_entries, list):
        return _fallback_organized_entries(fallback_entries, max_records=max_records)
    normalized = [_matching_entry(raw_entry, fallback_entries) for raw_entry in raw_entries]
    entries = [entry for entry in normalized if entry is not None]
    if not entries:
        return _fallback_organized_entries(fallback_entries, max_records=max_records)
    return _oldest_pruned(entries, max_records)


def _matching_entry(
    raw_entry: Any,
    fallback_entries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Map a model entry back to the full persisted entry shape."""

    if not isinstance(raw_entry, dict):
        return None
    heartbeat_id = str(raw_entry.get("heartbeat_id") or "").strip()
    for entry in fallback_entries:
        if heartbeat_id and heartbeat_id == str(entry.get("heartbeat_id", "")).strip():
            return dict(entry)
    behavior = str(raw_entry.get("behavior") or "").strip()
    if not behavior:
        return None
    source = dict(raw_entry.get("source")) if isinstance(raw_entry.get("source"), dict) else {}
    return {
        "heartbeat_id": heartbeat_id or str(raw_entry.get("id") or "").strip(),
        "behavior": behavior,
        "created_at": str(raw_entry.get("created_at") or _utc_now_iso()).strip(),
        "source": source,
    }


def _fallback_organized_entries(
    entries: list[dict[str, Any]],
    *,
    max_records: int,
) -> list[dict[str, Any]]:
    """Deduplicate exact behavior text with later entries overriding earlier ones."""

    by_behavior: dict[str, dict[str, Any]] = {}
    for entry in sorted(entries, key=lambda item: str(item.get("created_at", ""))):
        behavior = str(entry.get("behavior", "")).strip()
        if not behavior:
            continue
        by_behavior[behavior.casefold()] = dict(entry)
    return _oldest_pruned(list(by_behavior.values()), max_records)


def _oldest_pruned(entries: list[dict[str, Any]], max_records: int) -> list[dict[str, Any]]:
    """Return entries in chronological order after removing oldest overflow records."""

    sorted_entries = sorted(entries, key=lambda item: str(item.get("created_at", "")))
    overflow = len(sorted_entries) - max_records
    if overflow > 0:
        sorted_entries = sorted_entries[overflow:]
    return sorted_entries


def _selected_from_response(
    parsed: dict[str, Any],
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return selected entries using model-provided heartbeat IDs."""

    raw_ids = parsed.get("selected_heartbeat_ids")
    if not isinstance(raw_ids, list):
        return list(entries)
    selected_ids = {str(item).strip() for item in raw_ids if str(item).strip()}
    if not selected_ids:
        return []
    return [
        entry
        for entry in entries
        if str(entry.get("heartbeat_id", "")).strip() in selected_ids
    ]


def _agent_input(request: HeartbeatPrepare, entries: list[dict[str, Any]]) -> str:
    """Build the normal Agent chat input used by Gateway after prepare succeeds."""

    lines = [
        "HEARTBEAT: 当前在线 session 触发了一次主动检查。",
        f"触发时间: {request.triggered_at}",
        f"用户时区: {request.timezone}",
        "请根据以下用户期望你未来主动执行的行为，判断现在是否需要行动。",
        "如需要行动，请直接完成；如不需要实质行动，请简短说明当前无需处理。",
        "",
        "待检查行为:",
    ]
    for index, entry in enumerate(entries, start=1):
        lines.append(f"{index}. [{entry.get('heartbeat_id')}] {entry.get('behavior')}")
    return "\n".join(lines)


def _utc_now_iso() -> str:
    """Return the current UTC time for heartbeat write metadata."""

    return datetime.now(UTC).isoformat()
