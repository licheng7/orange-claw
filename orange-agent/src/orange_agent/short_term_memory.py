"""Redis-backed short-term turn queues for Orange Agent."""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

ToolCallSummary = dict[str, str]
ShortTermTurnPayload = dict[str, Any]
LINE_TRUNCATION_MARKER = "[... ...]"
CHAR_TRUNCATION_MARKER = "[... truncated by chars ...]"


@dataclass(frozen=True)
class ToolOutputTruncation:
    """Tool output text and truncation metrics prepared for short-term memory."""

    text: str
    original_chars: int
    stored_chars: int
    line_count: int
    truncated_by_lines: bool
    truncated_by_chars: bool


@dataclass(frozen=True)
class ShortTermTurn:
    """A completed user/agent turn queued for memory compression."""

    turn_id: str
    session_id: str
    user_id: str
    user_message: str
    agent_message: str
    source: str
    created_at: str
    tool_calls: list[ToolCallSummary] = field(default_factory=list)
    raw_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    memory_id: str | None = None

    def __post_init__(self) -> None:
        """Keep a raw tool-call copy available for MongoDB recall if none was provided."""

        if not self.raw_tool_calls and self.tool_calls:
            object.__setattr__(self, "raw_tool_calls", deepcopy(self.tool_calls))

    @classmethod
    def create(
        cls,
        *,
        session_id: str,
        user_id: str,
        user_message: str,
        agent_message: str,
        source: str,
        tool_calls: list[ToolCallSummary] | None = None,
        raw_tool_calls: list[dict[str, Any]] | None = None,
        memory_id: str | None = None,
    ) -> ShortTermTurn:
        """Build a queued turn with a stable memory identifier and timestamp.

        The turn keeps a raw copy of tool calls for MongoDB recall while the queue
        later stores a compressed summary in Redis.
        """

        return cls(
            turn_id=memory_id or str(uuid.uuid4()),
            session_id=session_id,
            user_id=user_id,
            user_message=user_message,
            agent_message=agent_message,
            tool_calls=list(tool_calls or []),
            raw_tool_calls=deepcopy(raw_tool_calls if raw_tool_calls is not None else tool_calls or []),
            source=source,
            created_at=datetime.now(UTC).isoformat(),
            memory_id=memory_id,
        )

    def to_dict(self) -> ShortTermTurnPayload:
        """Convert the turn to a JSON-serializable mapping for Redis storage."""

        return {
            "turn_id": self.turn_id,
            "memory_id": self.memory_id or self.turn_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "user_message": self.user_message,
            "agent_message": self.agent_message,
            "tool_calls": [normalize_tool_call_summary(tool_call) for tool_call in self.tool_calls],
            "source": self.source,
            "created_at": self.created_at,
        }


class ShortTermMemoryQueue:
    """Maintain recent and pending-compression turn queues in Redis."""

    def __init__(
        self,
        client: Any,
        *,
        key_prefix: str,
        recent_turn_limit: int,
        pending_compression_limit: int,
        ttl_seconds: int | None = None,
    ) -> None:
        """Store Redis queue settings and optional key TTL for future writes."""

        self._client = client
        self._key_prefix = key_prefix.rstrip(":")
        self._recent_turn_limit = recent_turn_limit
        self._pending_compression_limit = pending_compression_limit
        self._ttl_seconds = ttl_seconds

    @classmethod
    def from_config(cls, redis_config: Any, short_term_config: Any) -> ShortTermMemoryQueue:
        """Build the queue from Redis connection and short-term memory settings."""

        try:
            import redis
        except ImportError as exc:
            raise RuntimeError("redis is required for short-term agent memory.") from exc

        kwargs: dict[str, Any] = {
            "host": redis_config.host,
            "port": redis_config.port,
            "db": redis_config.db,
            "decode_responses": True,
        }
        if redis_config.username is not None:
            kwargs["username"] = redis_config.username
        if redis_config.password is not None:
            kwargs["password"] = redis_config.password.get_secret_value()
        return cls(
            redis.Redis(**kwargs),
            key_prefix=short_term_config.redis.key_prefix,
            recent_turn_limit=short_term_config.recent_turn_limit,
            pending_compression_limit=short_term_config.pending_compression_limit,
            ttl_seconds=short_term_config.redis.ttl_seconds,
        )

    def append_turn(self, turn: ShortTermTurn) -> list[ShortTermTurnPayload] | None:
        """Persist a turn by reference and return a pending snapshot when compression is due."""

        recent_key = self._recent_key(turn.user_id, turn.session_id)
        pending_key = self._pending_key(turn.user_id, turn.session_id)
        turn_key = self._turn_key(turn.user_id, turn.session_id, turn.turn_id)
        self._client.set(turn_key, _encode(turn.to_dict()))
        self._expire(turn_key)
        self._client.rpush(recent_key, turn_key)
        self._expire(recent_key)
        while int(self._client.llen(recent_key)) > self._recent_turn_limit:
            moved = self._client.lpop(recent_key)
            if moved is not None:
                self._client.rpush(pending_key, moved)
                self._expire(pending_key)
                self._expire(str(moved))
        if int(self._client.llen(pending_key)) >= self._pending_compression_limit:
            return self.pending_snapshot(turn.user_id, turn.session_id)
        return None

    async def aappend_turn(self, turn: ShortTermTurn) -> list[ShortTermTurnPayload] | None:
        """Append a completed turn without blocking the event loop."""

        return await asyncio.to_thread(self.append_turn, turn)

    def pending_snapshot(self, user_id: str, session_id: str) -> list[ShortTermTurnPayload]:
        """Return pending-compression turns by resolving their Redis content keys.

        Reading also refreshes the TTL of the pending list and its turn payloads so an
        actively-used session does not expire mid-conversation.
        """

        list_key = self._pending_key(user_id, session_id)
        keys = self._client.lrange(list_key, 0, -1)
        self._refresh_ttl(list_key, keys)
        return self._turn_payloads_for_keys(keys)

    async def apending_snapshot(self, user_id: str, session_id: str) -> list[ShortTermTurnPayload]:
        """Return pending-compression turns without blocking the event loop."""

        return await asyncio.to_thread(self.pending_snapshot, user_id, session_id)

    def recent_snapshot(self, user_id: str, session_id: str) -> list[ShortTermTurnPayload]:
        """Return recent turns by resolving their Redis content keys.

        Reading also refreshes the TTL of the recent list and its turn payloads so an
        actively-used session does not expire mid-conversation.
        """

        list_key = self._recent_key(user_id, session_id)
        keys = self._client.lrange(list_key, 0, -1)
        self._refresh_ttl(list_key, keys)
        return self._turn_payloads_for_keys(keys)

    async def arecent_snapshot(self, user_id: str, session_id: str) -> list[ShortTermTurnPayload]:
        """Return recent turns without blocking the event loop."""

        return await asyncio.to_thread(self.recent_snapshot, user_id, session_id)

    def clear_pending(self, user_id: str, session_id: str) -> None:
        """Clear pending-compression references and their turn payload keys."""

        pending_key = self._pending_key(user_id, session_id)
        turn_keys = [str(key) for key in self._client.lrange(pending_key, 0, -1)]
        self._delete_keys([pending_key, *turn_keys])

    async def aclear_pending(self, user_id: str, session_id: str) -> None:
        """Clear pending turns without blocking the event loop."""

        await asyncio.to_thread(self.clear_pending, user_id, session_id)

    def _recent_key(self, user_id: str, session_id: str) -> str:
        """Return the Redis key for the recent-turn queue."""

        return (
            f"{self._key_prefix}:user:{_component(user_id)}:"
            f"session:{_component(session_id)}:recent"
        )

    def _pending_key(self, user_id: str, session_id: str) -> str:
        """Return the Redis key for the pending-compression queue."""

        return (
            f"{self._key_prefix}:user:{_component(user_id)}:"
            f"session:{_component(session_id)}:pending"
        )

    def _turn_key(self, user_id: str, session_id: str, turn_id: str) -> str:
        """Return the Redis key for a stored short-term turn payload."""

        return (
            f"{self._key_prefix}:user:{_component(user_id)}:"
            f"session:{_component(session_id)}:turn:{_component(turn_id)}"
        )

    def _turn_payloads_for_keys(self, keys: list[Any]) -> list[ShortTermTurnPayload]:
        """Resolve turn payload keys and skip missing or malformed content values."""

        values = self._mget_keys(keys)
        payloads: list[ShortTermTurnPayload] = []
        for value in values:
            if value is None:
                continue
            try:
                payloads.append(_decode(value))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        return payloads

    def _mget_keys(self, keys: list[Any]) -> list[Any]:
        """Read Redis string values in one call while tolerating empty key lists."""

        string_keys = [str(key) for key in keys]
        if not string_keys:
            return []
        return list(self._client.mget(string_keys))

    def _delete_keys(self, keys: list[str]) -> None:
        """Delete one or more Redis keys while avoiding empty delete calls."""

        if keys:
            self._client.delete(*keys)

    def _expire(self, key: str) -> None:
        """Apply the configured TTL to a queue or cache key when enabled."""

        if self._ttl_seconds is not None:
            self._client.expire(key, self._ttl_seconds)

    def _refresh_ttl(self, list_key: str, turn_keys: list[Any]) -> None:
        """Refresh the TTL of a queue list and its turn payloads on read.

        Makes short-term memory expiry track time-since-last-access instead of
        time-since-write, so an actively-used session is not dropped mid-conversation.
        No-op when TTL is disabled. Uses a single pipeline round trip when the client
        supports it, falling back to per-key expiry otherwise. Expiring a missing/expired
        key is a harmless no-op.
        """

        if self._ttl_seconds is None:
            return
        keys = [list_key, *[str(turn_key) for turn_key in turn_keys]]
        pipeline_factory = getattr(self._client, "pipeline", None)
        if callable(pipeline_factory):
            pipe = pipeline_factory(transaction=False)
            for key in keys:
                pipe.expire(key, self._ttl_seconds)
            pipe.execute()
            return
        for key in keys:
            self._client.expire(key, self._ttl_seconds)


def create_tool_call_summary(
    *,
    name: str,
    input_value: Any,
    output_value: Any,
    output_line_limit: int,
    output_char_limit: int,
) -> ToolCallSummary:
    """Normalize a tool call into the short-term memory summary shape."""

    return {
        "name": str(name),
        "output": truncate_tool_output(output_value, output_line_limit, output_char_limit),
    }


def normalize_tool_call_summary(tool_call: dict[str, Any]) -> ToolCallSummary:
    """Normalize one tool-call record to the Redis short-term memory summary shape."""

    return {
        "name": str(tool_call.get("name", "")),
        "output": str(tool_call.get("output", "")),
    }


def serialize_tool_call_input(value: Any) -> str:
    """Serialize tool input for runtime logging, favoring JSON when possible."""

    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def truncate_tool_output(
    value: Any,
    line_limit: int,
    char_limit: int = 8000,
) -> str:
    """Convert tool output to text and truncate it by line count and character count."""

    return truncate_tool_output_with_metadata(value, line_limit, char_limit).text


def truncate_tool_output_with_metadata(
    value: Any,
    line_limit: int,
    char_limit: int,
) -> ToolOutputTruncation:
    """Normalize tool output and return bounded text with truncation diagnostics."""

    output_text = _tool_output_text(value)
    original_chars = len(output_text)
    lines = output_text.splitlines()
    line_count = len(lines)
    truncated_by_lines = line_count > line_limit
    if truncated_by_lines:
        output_text = _truncate_output_lines(lines, line_limit)

    truncated_by_chars = len(output_text) > char_limit
    if truncated_by_chars:
        output_text = _truncate_output_chars(output_text, char_limit)

    return ToolOutputTruncation(
        text=output_text,
        original_chars=original_chars,
        stored_chars=len(output_text),
        line_count=line_count,
        truncated_by_lines=truncated_by_lines,
        truncated_by_chars=truncated_by_chars,
    )


def _truncate_output_lines(lines: list[str], line_limit: int) -> str:
    """Keep the head and tail lines around a line-count truncation marker."""

    head_count = line_limit // 2
    tail_count = line_limit - head_count
    truncated_lines = lines[:head_count] + [LINE_TRUNCATION_MARKER] + lines[-tail_count:]
    return "\n".join(truncated_lines)


def _truncate_output_chars(output_text: str, char_limit: int) -> str:
    """Keep the head and tail characters around a character-count truncation marker."""

    if char_limit <= 0:
        return ""
    if char_limit <= len(CHAR_TRUNCATION_MARKER):
        return CHAR_TRUNCATION_MARKER[:char_limit]
    if LINE_TRUNCATION_MARKER in output_text:
        marker_budget = len(LINE_TRUNCATION_MARKER) + (len(CHAR_TRUNCATION_MARKER) * 2)
        if char_limit >= marker_budget:
            remaining_chars = char_limit - marker_budget
            head_count = remaining_chars // 2
            tail_count = remaining_chars - head_count
            return (
                output_text[:head_count]
                + CHAR_TRUNCATION_MARKER
                + LINE_TRUNCATION_MARKER
                + CHAR_TRUNCATION_MARKER
                + (output_text[-tail_count:] if tail_count else "")
            )
    remaining_chars = char_limit - len(CHAR_TRUNCATION_MARKER)
    head_count = remaining_chars // 2
    tail_count = remaining_chars - head_count
    return (
        output_text[:head_count]
        + CHAR_TRUNCATION_MARKER
        + (output_text[-tail_count:] if tail_count else "")
    )


def _tool_output_text(value: Any) -> str:
    """Convert tool output objects into stable text for memory storage."""

    content = getattr(value, "content", value)
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list, tuple)):
        try:
            return json.dumps(content, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(content)
    return str(content)


def _encode(value: ShortTermTurnPayload) -> str:
    """Encode a turn payload as compact JSON for Redis storage."""

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _decode(value: Any) -> ShortTermTurnPayload:
    """Decode a Redis value into a normalized short-term turn payload."""

    if isinstance(value, bytes):
        value = value.decode("utf-8")
    parsed = json.loads(str(value))
    if not isinstance(parsed, dict):
        raise ValueError("Short-term memory payload must decode to a mapping.")
    return _normalize_turn_payload(parsed)


def _normalize_turn_payload(value: dict[str, Any]) -> ShortTermTurnPayload:
    """Normalize stored turn data while keeping nested tool call structures intact."""

    tool_calls = value.get("tool_calls", [])
    if not isinstance(tool_calls, list):
        tool_calls = []
    normalized_tool_calls: list[ToolCallSummary] = []
    for item in tool_calls:
        if not isinstance(item, dict):
            continue
        normalized_tool_calls.append(
            {
                "name": str(item.get("name", "")),
                "output": str(item.get("output", "")),
            }
        )

    return {
        "turn_id": str(value.get("turn_id", "")),
        "memory_id": str(value.get("memory_id", value.get("turn_id", ""))),
        "session_id": str(value.get("session_id", "")),
        "user_id": str(value.get("user_id", "")),
        "user_message": str(value.get("user_message", "")),
        "agent_message": str(value.get("agent_message", "")),
        "tool_calls": normalized_tool_calls,
        "source": str(value.get("source", "")),
        "created_at": str(value.get("created_at", "")),
    }


def _component(value: str) -> str:
    """Encode a Redis key component with URL-safe base64."""

    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")
