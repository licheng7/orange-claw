import asyncio
from typing import Any

from orange_agent.short_term_memory import (
    CHAR_TRUNCATION_MARKER,
    LINE_TRUNCATION_MARKER,
    ShortTermMemoryQueue,
    ShortTermTurn,
    create_tool_call_summary,
    truncate_tool_output,
    truncate_tool_output_with_metadata,
)


class FakeRedisList:
    def __init__(self) -> None:
        self.lists: dict[str, list[Any]] = {}
        self.values: dict[str, Any] = {}
        self.expirations: dict[str, int] = {}

    def rpush(self, key: str, value: Any) -> None:
        self.lists.setdefault(key, []).append(value)

    def lpop(self, key: str) -> Any:
        values = self.lists.setdefault(key, [])
        if not values:
            return None
        return values.pop(0)

    def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def lrange(self, key: str, start: int, end: int) -> list[Any]:
        values = self.lists.get(key, [])
        if end == -1:
            end = len(values) - 1
        return values[start : end + 1]

    def delete(self, *keys: str) -> None:
        for key in keys:
            self.lists.pop(key, None)
            self.values.pop(key, None)
            self.expirations.pop(key, None)

    def get(self, key: str) -> Any:
        return self.values.get(key)

    def mget(self, keys: list[str]) -> list[Any]:
        return [self.values.get(key) for key in keys]

    def set(self, key: str, value: Any) -> None:
        self.values[key] = value

    def expire(self, key: str, ttl: int) -> None:
        self.expirations[key] = ttl


def _queue(redis: FakeRedisList) -> ShortTermMemoryQueue:
    return ShortTermMemoryQueue(
        redis,
        key_prefix="test:memory",
        recent_turn_limit=2,
        pending_compression_limit=2,
        ttl_seconds=60,
    )


def _turn(user_id: str, session_id: str, index: int) -> ShortTermTurn:
    return ShortTermTurn(
        turn_id=f"turn-{index}",
        user_id=user_id,
        session_id=session_id,
        user_message=f"user-{index}",
        agent_message=f"agent-{index}",
        source="test",
        created_at=f"2026-01-01T00:00:0{index}+00:00",
    )


def test_short_term_memory_queue_moves_overflow_to_pending_and_snapshots() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)

    assert queue.append_turn(_turn("user-1", "session-1", 1)) is None
    assert queue.append_turn(_turn("user-1", "session-1", 2)) is None
    assert queue.append_turn(_turn("user-1", "session-1", 3)) is None
    snapshot = queue.append_turn(_turn("user-1", "session-1", 4))

    assert snapshot is not None
    assert [turn["turn_id"] for turn in snapshot] == ["turn-1", "turn-2"]
    recent_key = next(key for key in redis.lists if key.endswith(":recent"))
    assert [turn["turn_id"] for turn in queue.pending_snapshot("user-1", "session-1")] == [
        "turn-1",
        "turn-2",
    ]
    pending_key = next(key for key in redis.lists if key.endswith(":pending"))
    assert all(key in redis.values for key in redis.lists[recent_key])
    assert all(key in redis.values for key in redis.lists[pending_key])
    assert '"turn_id":"turn-3"' in redis.values[redis.lists[recent_key][0]]
    assert '"turn_id":"turn-4"' in redis.values[redis.lists[recent_key][1]]


def test_short_term_memory_queue_applies_ttl_to_recent_after_append() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)

    queue.append_turn(_turn("user-1", "session-1", 1))

    recent_key = next(key for key in redis.lists if key.endswith(":recent"))
    turn_key = redis.lists[recent_key][0]
    assert redis.expirations[recent_key] == 60
    assert redis.expirations[turn_key] == 60


def test_short_term_memory_queue_applies_ttl_to_pending_after_overflow() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)

    queue.append_turn(_turn("user-1", "session-1", 1))
    queue.append_turn(_turn("user-1", "session-1", 2))
    queue.append_turn(_turn("user-1", "session-1", 3))

    pending_key = next(key for key in redis.lists if key.endswith(":pending"))
    turn_key = redis.lists[pending_key][0]
    assert redis.expirations[pending_key] == 60
    assert redis.expirations[turn_key] == 60


def test_short_term_memory_queue_isolates_user_and_session() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)

    queue.append_turn(_turn("user-1", "session-1", 1))
    queue.append_turn(_turn("user-1", "session-2", 2))
    queue.append_turn(_turn("user-2", "session-1", 3))

    assert len(redis.lists) == 3
    assert queue.pending_snapshot("user-1", "session-1") == []


def test_short_term_memory_queue_clears_pending_after_success() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)
    for index in range(1, 5):
        queue.append_turn(_turn("user-1", "session-1", index))

    pending_key = next(key for key in redis.lists if key.endswith(":pending"))
    pending_turn_keys = list(redis.lists[pending_key])
    queue.clear_pending("user-1", "session-1")

    assert queue.pending_snapshot("user-1", "session-1") == []
    assert pending_key not in redis.lists
    assert all(turn_key not in redis.values for turn_key in pending_turn_keys)


def test_short_term_memory_queue_reads_recent_snapshot() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)
    queue.append_turn(_turn("user-1", "session-1", 1))
    queue.append_turn(_turn("user-1", "session-1", 2))

    assert [turn["turn_id"] for turn in queue.recent_snapshot("user-1", "session-1")] == [
        "turn-1",
        "turn-2",
    ]


def test_short_term_memory_queue_refreshes_ttl_on_recent_snapshot_read() -> None:
    """Reading the recent snapshot refreshes the TTL of the list and its turn payloads."""

    redis = FakeRedisList()
    queue = _queue(redis)
    queue.append_turn(_turn("user-1", "session-1", 1))
    recent_key = queue._recent_key("user-1", "session-1")
    turn_key = queue._turn_key("user-1", "session-1", "turn-1")
    # Simulate TTLs having decayed since write, then read.
    redis.expirations[recent_key] = 5
    redis.expirations[turn_key] = 5

    queue.recent_snapshot("user-1", "session-1")

    assert redis.expirations[recent_key] == 60
    assert redis.expirations[turn_key] == 60


def test_short_term_memory_queue_read_does_not_refresh_ttl_when_disabled() -> None:
    """With TTL disabled (None), reading a snapshot performs no expiry writes."""

    redis = FakeRedisList()
    queue = ShortTermMemoryQueue(
        redis,
        key_prefix="test:memory",
        recent_turn_limit=2,
        pending_compression_limit=2,
        ttl_seconds=None,
    )
    queue.append_turn(_turn("user-1", "session-1", 1))

    queue.recent_snapshot("user-1", "session-1")

    assert redis.expirations == {}


def test_short_term_memory_queue_skips_missing_or_malformed_turn_payloads() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)
    queue.append_turn(_turn("user-1", "session-1", 1))
    recent_key = next(key for key in redis.lists if key.endswith(":recent"))
    redis.rpush(recent_key, "missing-turn-key")
    redis.rpush(recent_key, "malformed-turn-key")
    redis.values["malformed-turn-key"] = "not-json"

    assert [turn["turn_id"] for turn in queue.recent_snapshot("user-1", "session-1")] == [
        "turn-1"
    ]


def test_short_term_memory_queue_async_methods() -> None:
    async def run() -> None:
        redis = FakeRedisList()
        queue = _queue(redis)
        assert await queue.aappend_turn(_turn("user-1", "session-1", 1)) is None
        recent_snapshot = await queue.arecent_snapshot("user-1", "session-1")
        assert [turn["turn_id"] for turn in recent_snapshot] == ["turn-1"]
        assert await queue.apending_snapshot("user-1", "session-1") == []
        await queue.aclear_pending("user-1", "session-1")

    asyncio.run(run())


def test_short_term_memory_queue_preserves_tool_call_structures() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)
    turn = _turn("user-1", "session-1", 1)
    turn = ShortTermTurn(
        turn_id=turn.turn_id,
        user_id=turn.user_id,
        session_id=turn.session_id,
        user_message=turn.user_message,
        agent_message=turn.agent_message,
        source=turn.source,
        created_at=turn.created_at,
        tool_calls=[
            {
                "name": "lookup",
                "input": '{"query":"orange"}',
                "output": "line 1\nline 2",
            }
        ],
    )

    queue.append_turn(turn)

    recent_key = next(key for key in redis.lists if key.endswith(":recent"))
    turn_key = redis.lists[recent_key][0]
    decoded = queue.pending_snapshot("user-1", "session-1")
    assert decoded == []
    assert '"tool_calls":[{"name":"lookup","output":"line 1\\nline 2"}]' in redis.values[turn_key]


def test_short_term_memory_queue_decodes_legacy_turn_without_tool_calls() -> None:
    redis = FakeRedisList()
    queue = _queue(redis)
    queue.append_turn(_turn("user-1", "session-1", 1))
    queue.append_turn(_turn("user-1", "session-1", 2))
    queue.append_turn(_turn("user-1", "session-1", 3))

    snapshot = queue.pending_snapshot("user-1", "session-1")

    assert snapshot == [
        {
            "turn_id": "turn-1",
            "memory_id": "turn-1",
            "session_id": "session-1",
            "user_id": "user-1",
            "user_message": "user-1",
            "agent_message": "agent-1",
            "tool_calls": [],
            "source": "test",
            "created_at": "2026-01-01T00:00:01+00:00",
        }
    ]


def test_truncate_tool_output_preserves_outputs_within_line_limit() -> None:
    assert truncate_tool_output("line 1\nline 2", 2) == "line 1\nline 2"


def test_truncate_tool_output_omits_middle_lines_when_over_limit() -> None:
    output = "\n".join(f"line {index}" for index in range(1, 7))

    assert (
        truncate_tool_output(output, 4)
        == f"line 1\nline 2\n{LINE_TRUNCATION_MARKER}\nline 5\nline 6"
    )


def test_truncate_tool_output_uses_floor_head_and_ceil_tail_for_odd_limit() -> None:
    output = "\n".join(f"line {index}" for index in range(1, 7))

    assert truncate_tool_output(output, 3) == f"line 1\n{LINE_TRUNCATION_MARKER}\nline 5\nline 6"


def test_truncate_tool_output_converts_non_string_values() -> None:
    assert truncate_tool_output({"ok": True, "items": [1]}, 10) == '{"ok": true, "items": [1]}'


def test_truncate_tool_output_preserves_head_and_tail_when_line_limit_exceeded() -> None:
    output = "\n".join(f"line {index}" for index in range(1, 206))

    truncated = truncate_tool_output(output, line_limit=200, char_limit=100_000)

    assert LINE_TRUNCATION_MARKER in truncated
    assert truncated.startswith("line 1\nline 2")
    assert truncated.endswith("line 204\nline 205")
    assert "line 101" not in truncated


def test_truncate_tool_output_limits_large_single_line_json_by_chars() -> None:
    output = '{"items":[' + ",".join('"value"' for _ in range(10_000)) + "]}"

    truncation = truncate_tool_output_with_metadata(output, line_limit=200, char_limit=8000)

    assert len(truncation.text) <= 8000
    assert CHAR_TRUNCATION_MARKER in truncation.text
    assert truncation.truncated_by_chars
    assert not truncation.truncated_by_lines
    assert truncation.original_chars > 70_000


def test_truncate_tool_output_applies_char_limit_after_line_limit() -> None:
    output = "\n".join(f"line {index} {'x' * 80}" for index in range(1, 260))

    truncation = truncate_tool_output_with_metadata(output, line_limit=20, char_limit=500)

    assert len(truncation.text) <= 500
    assert LINE_TRUNCATION_MARKER in truncation.text
    assert CHAR_TRUNCATION_MARKER in truncation.text
    assert truncation.truncated_by_lines


def test_create_tool_call_summary_drops_tool_input() -> None:
    summary = create_tool_call_summary(
        name="lookup",
        input_value={"query": "orange"},
        output_value="result",
        output_line_limit=10,
        output_char_limit=120,
    )

    assert summary == {"name": "lookup", "output": "result"}


def test_short_term_turn_to_dict_normalizes_tool_call_summary() -> None:
    turn = ShortTermTurn(
        turn_id="turn-1",
        session_id="session-1",
        user_id="user-1",
        user_message="hello",
        agent_message="done",
        source="test",
        created_at="2026-01-01T00:00:00+00:00",
        tool_calls=[{"name": "lookup", "input": "q", "output": "result"}],
    )

    payload = turn.to_dict()

    assert payload["memory_id"] == "turn-1"
    assert payload["tool_calls"] == [{"name": "lookup", "output": "result"}]


def test_short_term_turn_create_keeps_raw_tool_calls_for_mongo_recall() -> None:
    turn = ShortTermTurn.create(
        session_id="session-1",
        user_id="user-1",
        user_message="hello",
        agent_message="done",
        source="test",
        tool_calls=[{"name": "lookup", "output": "result"}],
        raw_tool_calls=[{"name": "lookup", "input": "q", "output": "result"}],
        memory_id="turn-1",
    )

    assert turn.turn_id == "turn-1"
    assert turn.memory_id == "turn-1"
    assert turn.raw_tool_calls == [{"name": "lookup", "input": "q", "output": "result"}]


def test_create_tool_call_summary_limits_serialized_dict_output_by_chars() -> None:
    summary = create_tool_call_summary(
        name="lookup",
        input_value={"query": "orange"},
        output_value={"items": [{"id": index, "text": "x" * 100} for index in range(100)]},
        output_line_limit=200,
        output_char_limit=800,
    )

    assert summary["name"] == "lookup"
    assert len(summary["output"]) <= 800
    assert CHAR_TRUNCATION_MARKER in summary["output"]
