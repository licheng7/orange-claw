"""Redis-backed short-term memory loading graph node."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from orange_agent.config import ShortTermMemoryConfig, ShortTermMemoryLoadNodeConfig
from orange_agent.pseudo_tool_text import strip_pseudo_tool_calls_from_text

logger = logging.getLogger("orange_agent")

SHORT_TERM_MEMORY_STATE_KEY = "short_term_memory"
SHORT_TERM_MEMORY_SYSTEM_PREFIX = "以下是按时间顺序排列的历史上下文，仅作背景，当前用户消息优先。"
EMPTY_SHORT_TERM_MEMORY: dict[str, list[dict[str, Any]]] = {
    "pending_turns": [],
    "recent_turns": [],
}


class ShortTermMemoryLoadNode:
    """Load short-term queue snapshots into graph state with Mongo fallback."""

    def __init__(
        self,
        config: ShortTermMemoryLoadNodeConfig,
        *,
        short_term_config: ShortTermMemoryConfig,
        short_term_queue: Any | None = None,
        memory_store: Any | None = None,
    ) -> None:
        """Store queue dependencies used for best-effort short-term memory reads."""

        self._config = config
        self._short_term_config = short_term_config
        self._short_term_queue = short_term_queue
        self._memory_store = memory_store

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a state update containing pending and recent turn sections.

        Reads the Redis pending/recent snapshots in parallel when short-term memory
        is enabled. Any snapshot failure is treated as an unreliable Redis connection
        and degrades to the durable Mongo recent-turn snapshot (pending compression
        is Redis-only, so it stays empty). When no Redis queue is wired but short-term
        memory remains enabled, Mongo is used directly.
        """

        if not self._config.enabled or not self._short_term_config.enabled:
            return self._empty_result()
        user_id = self._state_text(state, "user_id")
        session_id = self._state_text(state, "session_id")
        if not user_id or not session_id:
            return self._empty_result()

        if self._short_term_queue is None:
            # No Redis queue wired: fall back to the durable Mongo recent snapshot
            # instead of silently returning empty short-term memory.
            return await self._mongo_fallback_result(user_id, session_id)

        pending_result, recent_result = await asyncio.gather(
            self._load_pending_turns(user_id, session_id),
            self._load_recent_turns(user_id, session_id),
            return_exceptions=True,
        )
        failed_sources = self._failed_snapshot_sources(pending_result, recent_result)
        if failed_sources:
            for source, exc in failed_sources:
                logger.error(
                    "agent.graph.short_term_memory_load.redis_snapshot_failed "
                    "source=%s session_id=%s user_id=%s",
                    source,
                    session_id,
                    user_id,
                    exc_info=exc,
                )
            return await self._mongo_fallback_result(user_id, session_id)
        return {
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": pending_result,
                "recent_turns": recent_result,
            }
        }

    def _failed_snapshot_sources(
        self,
        pending_result: Any,
        recent_result: Any,
    ) -> list[tuple[str, Exception]]:
        """Return (source, exception) pairs for failed snapshots.

        Non-``Exception`` ``BaseException`` results (e.g. ``CancelledError``) are
        re-raised so cancellation/interrupt semantics are preserved rather than being
        swallowed into a Mongo fallback.
        """

        failures: list[tuple[str, Exception]] = []
        for source, result in (("pending", pending_result), ("recent", recent_result)):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                failures.append((source, result))
        return failures

    async def _load_pending_turns(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        """Load pending compression turns from Redis short-term memory."""

        queue = self._short_term_queue
        if queue is None:
            return []
        reader = getattr(queue, "apending_snapshot", None)
        if reader is None:
            return []
        turns = await reader(user_id, session_id)
        if not isinstance(turns, list):
            return []
        return [turn for turn in turns if isinstance(turn, dict)]

    async def _load_recent_turns(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        """Load recent turns from Redis short-term memory."""

        queue = self._short_term_queue
        if queue is None:
            return []
        reader = getattr(queue, "arecent_snapshot", None)
        if reader is None:
            return []
        turns = await reader(user_id, session_id)
        if not isinstance(turns, list):
            return []
        return [turn for turn in turns if isinstance(turn, dict)]

    async def _mongo_fallback_result(
        self,
        user_id: str,
        session_id: str,
    ) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Load recent compacted turns from Mongo when Redis snapshots fail."""

        store = self._memory_store
        reader = getattr(store, "arecent_short_term_turns", None)
        if reader is None:
            return self._empty_result()
        try:
            turns = await reader(
                user_id=user_id,
                session_id=session_id,
                limit=self._short_term_config.recent_turn_limit,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.graph.short_term_memory_load.mongo_fallback_failed "
                "session_id=%s user_id=%s",
                session_id,
                user_id,
            )
            return self._empty_result()
        if not isinstance(turns, list):
            turns = []
        return {
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [],
                "recent_turns": [turn for turn in turns if isinstance(turn, dict)],
            }
        }

    def _empty_result(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Return an isolated empty state update for the short-term memory key."""

        return {SHORT_TERM_MEMORY_STATE_KEY: _empty_short_term_memory()}

    def _state_text(self, state: dict[str, Any], key: str) -> str:
        """Extract a trimmed string value from graph state."""

        value = state.get(key)
        return value.strip() if isinstance(value, str) else ""


def render_short_term_memory_context(memory: dict[str, Any]) -> str:
    """Render short-term memory state as a read-only system context message."""

    pending_turns = _memory_items(memory, "pending_turns")
    recent_turns = _memory_items(memory, "recent_turns")
    if not pending_turns and not recent_turns:
        return ""
    lines = [SHORT_TERM_MEMORY_SYSTEM_PREFIX]
    if pending_turns:
        lines.extend(["", "Pending turns:"])
        for turn in pending_turns:
            lines.extend(_turn_context_lines(turn))
    if recent_turns:
        lines.extend(["", "Recent turns:"])
        for turn in recent_turns:
            lines.extend(_turn_context_lines(turn))
    return "\n".join(lines)


def _memory_items(memory: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Return one short-term memory section as a list of dict items."""

    value = memory.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _turn_context_lines(turn: dict[str, Any]) -> list[str]:
    """Render one short-term memory turn for runtime context."""

    agent_message = strip_pseudo_tool_calls_from_text(str(turn.get("agent_message", "")))
    lines = [
        f"Turn {turn.get('turn_id', '')}",
        f"created_at: {turn.get('created_at', '')}",
        f"source: {turn.get('source', '')}",
        f"User: {turn.get('user_message', '')}",
        f"Agent: {agent_message}",
    ]
    tool_calls = turn.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        lines.append("Tool calls:")
        for index, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            lines.extend(
                [
                    f"{index}. Name: {tool_call.get('name', '')}",
                    f"   Output: {tool_call.get('output', '')}",
                ]
            )
    return lines


def _empty_short_term_memory() -> dict[str, list[dict[str, Any]]]:
    """Return a fresh empty short-term memory state payload."""

    return {key: list(value) for key, value in EMPTY_SHORT_TERM_MEMORY.items()}
