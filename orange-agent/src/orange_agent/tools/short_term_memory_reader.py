"""Read-only tools for inspecting short-term memory turns by ID."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from orange_agent.config import AgentConfig
from orange_agent.pseudo_tool_text import strip_pseudo_tool_calls_from_text

logger = logging.getLogger("orange_agent")

SHORT_TERM_MEMORY_READER_TOOL_NAME = "read_short_term_memory_by_id"
SHORT_TERM_MEMORY_RECALL_TOOL_NAME = "recall_full_short_term_memory_by_id"


class ShortTermMemoryReaderTool:
    """Expose Mongo-backed short-term memory lookup as a DeepAgents tool."""

    def __init__(self, *, config: AgentConfig, memory_store: Any) -> None:
        """Store memory dependencies used for read-only short-term lookup."""

        self._config = config
        self._memory_store = memory_store

    def as_tool(self) -> Any:
        """Return the compact short-term memory lookup tool exposed to DeepAgents."""

        reader = self

        @tool(
            SHORT_TERM_MEMORY_READER_TOOL_NAME,
            description=(
                "Read-only tool for looking up one MongoDB-backed short-term memory turn "
                "by its canonical ID. Use when you need the original short-term turn "
                "content behind a Redis entry. It does not access workspace files."
            ),
        )
        async def read_short_term_memory_by_id(
            config: RunnableConfig,
            turn_id: str,
        ) -> str:
            """Return one stored short-term turn by ID for the current runtime user."""

            return await reader.read(turn_id=turn_id, runtime=config)

        return read_short_term_memory_by_id

    def as_recall_tool(self) -> Any:
        """Return the full short-term memory recall tool exposed to DeepAgents."""

        reader = self

        @tool(
            SHORT_TERM_MEMORY_RECALL_TOOL_NAME,
            description=(
                "Read-only tool for looking up one MongoDB-backed short-term memory turn "
                "by its canonical ID and returning the raw tool-call details. Use when "
                "the Redis short-term summary is not enough and the original tool "
                "arguments or full call trail are required."
            ),
        )
        async def recall_full_short_term_memory_by_id(
            config: RunnableConfig,
            turn_id: str,
        ) -> str:
            """Return one stored short-term turn with raw tool calls.

            The lookup remains scoped to the current runtime user.
            """

            return await reader.recall(turn_id=turn_id, runtime=config)

        return recall_full_short_term_memory_by_id

    async def read(self, *, turn_id: str, runtime: Any | None = None) -> str:
        """Return one short-term memory turn as compact JSON."""

        _ = runtime
        normalized_turn_id = turn_id.strip()
        if not normalized_turn_id:
            return _json_result({"status": "error", "error": "turn_id is empty"})
        reader = getattr(self._memory_store, "aget_short_term_turn_by_id", None)
        try:
            if reader is not None:
                turn = await reader(normalized_turn_id)
            else:
                turn = await _read_turn_via_thread(self._memory_store, normalized_turn_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("agent.memory.short_term.read_failed turn_id=%s", normalized_turn_id)
            return _json_result({"status": "error", "error": type(exc).__name__})
        if not turn:
            return _json_result({"status": "not_found", "turn_id": normalized_turn_id})
        return _json_result({"status": "ok", "turn": _sanitize_turn_agent_message(turn)})

    async def recall(self, *, turn_id: str, runtime: Any | None = None) -> str:
        """Return one short-term memory turn with raw tool calls as compact JSON."""

        _ = runtime
        normalized_turn_id = turn_id.strip()
        if not normalized_turn_id:
            return _json_result({"status": "error", "error": "turn_id is empty"})
        reader = getattr(self._memory_store, "aget_short_term_turn_by_id", None)
        try:
            if reader is not None:
                turn = await reader(normalized_turn_id)
            else:
                turn = await _read_turn_via_thread(self._memory_store, normalized_turn_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("agent.memory.short_term.recall_failed turn_id=%s", normalized_turn_id)
            return _json_result({"status": "error", "error": type(exc).__name__})
        if not turn:
            return _json_result({"status": "not_found", "turn_id": normalized_turn_id})
        return _json_result({"status": "ok", "turn": _sanitize_turn_agent_message(turn)})


async def _read_turn_via_thread(memory_store: Any, turn_id: str) -> dict[str, Any] | None:
    """Read one short-term turn through the synchronous memory store API."""

    import asyncio

    return await asyncio.to_thread(memory_store.get_short_term_turn_by_id, turn_id)


def _json_result(payload: dict[str, Any]) -> str:
    """Serialize a memory lookup response for tool output."""

    return json.dumps(payload, ensure_ascii=False)


def _sanitize_turn_agent_message(turn: dict[str, Any]) -> dict[str, Any]:
    """Return a turn copy with assistant pseudo tool-call text removed."""

    sanitized = dict(turn)
    agent_message = sanitized.get("agent_message")
    if isinstance(agent_message, str):
        sanitized["agent_message"] = strip_pseudo_tool_calls_from_text(agent_message)
    return sanitized
