from __future__ import annotations

import asyncio
import time

import pytest
from orange_gateway.conversation.redis_queue import (
    ConversationQueueFullError,
    RedisConversationQueueConsumer,
    RedisConversationQueueStore,
)


class FakeRedisQueueClient:
    """Redis async client double for per-session queue tests."""

    def __init__(self) -> None:
        """Initialize in-memory lists, values, and expirations."""

        self.values: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.sorted_sets: dict[str, dict[str, float]] = {}
        self.expirations: dict[str, float] = {}

    async def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object:
        """Route the queue scripts to deterministic in-memory operations."""

        keys = [str(value) for value in keys_and_args[:numkeys]]
        args = [str(value) for value in keys_and_args[numkeys:]]
        if "conversation_queue_enqueue" in script:
            return await self._enqueue(keys, args)
        if "conversation_queue_refresh" in script:
            return await self._refresh(keys, args)
        if "conversation_queue_ack" in script:
            return await self._ack(keys, args)
        if "conversation_queue_recover" in script:
            return await self._recover(keys, args)
        if "conversation_queue_claim" in script:
            return await self._claim(keys, args)
        if "conversation_queue_clear_session" in script:
            return await self._clear_session(keys, args)
        return await self._release(keys, args)

    async def llen(self, key: str) -> int:
        """Return the current simulated Redis list length."""

        return len(self.lists.get(key, []))

    async def rpush(self, key: str, value: str) -> int:
        """Append a payload to a simulated Redis list."""

        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpop(self, key: str) -> str | None:
        """Pop the head value from a simulated Redis list."""

        values = self.lists.get(key, [])
        if not values:
            return None
        return values.pop(0)

    async def lpush(self, key: str, value: str) -> int:
        """Push a payload to the simulated Redis list head."""

        self.lists.setdefault(key, []).insert(0, value)
        return len(self.lists[key])

    async def rpoplpush(self, source: str, destination: str) -> str | None:
        """Move one payload from source tail to destination head."""

        values = self.lists.get(source, [])
        if not values:
            return None
        value = values.pop()
        await self.lpush(destination, value)
        return value

    async def lrem(self, key: str, count: int, value: str) -> int:
        """Remove up to one matching processing payload."""

        _ = count
        values = self.lists.get(key, [])
        for index, item in enumerate(values):
            if item == value:
                del values[index]
                return 1
        return 0

    async def sadd(self, key: str, value: str) -> int:
        """Add one member to a simulated Redis set."""

        values = self.sets.setdefault(key, set())
        before = len(values)
        values.add(value)
        return int(len(values) > before)

    async def sismember(self, key: str, value: str) -> int:
        """Return whether a simulated Redis set contains the member."""

        await self.exists(key)
        return int(value in self.sets.get(key, set()))

    async def set(self, key: str, value: str, ex: int) -> None:
        """Set a value with a simulated expiration."""

        self.values[key] = value
        self.expirations[key] = time.monotonic() + ex

    async def exists(self, key: str) -> int:
        """Return whether a simulated key is still present."""

        if key in self.expirations and self.expirations[key] <= time.monotonic():
            self.values.pop(key, None)
            self.lists.pop(key, None)
            self.sets.pop(key, None)
            self.expirations.pop(key, None)
        return int(key in self.values or key in self.lists or key in self.sets)

    async def expire(self, key: str, ttl: int) -> bool:
        """Refresh a simulated key TTL when the key exists."""

        if not await self.exists(key):
            return False
        self.expirations[key] = time.monotonic() + ttl
        return True

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        """Store one simulated sorted-set entry."""

        self.sorted_sets.setdefault(key, {}).update(mapping)
        return len(mapping)

    async def zrangebyscore(self, key: str, minimum: str, maximum: int) -> list[str]:
        """Return sorted-set members whose scores are at or below maximum."""

        _ = minimum
        members = self.sorted_sets.get(key, {})
        return [member for member, score in members.items() if score <= maximum]

    async def blpop(self, key: str, *, timeout: float):  # noqa: ANN201
        """Return the next ready session if one is available."""

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = await self.lpop(key)
            if value is not None:
                return key, value
            await asyncio.sleep(0.001)
        return None

    async def aclose(self) -> None:
        """Satisfy the Redis close contract."""

        return None

    async def _enqueue(self, keys: list[str], args: list[str]) -> str:
        """Simulate session queue enqueue with capacity checks."""

        (
            queue_key,
            lease_key,
            ready_key,
            idle_key,
            index_key,
            processing_key,
            lease_index_key,
            dedupe_key,
        ) = keys
        conversation_key = args[0]
        payload = args[1]
        max_messages = int(args[2])
        idle_ttl_seconds = int(args[3])
        dedupe_id = args[4]
        now = int(args[5])
        if dedupe_id and await self.sismember(dedupe_key, dedupe_id):
            await self.expire(dedupe_key, idle_ttl_seconds)
            await self.expire(queue_key, idle_ttl_seconds)
            await self.expire(processing_key, idle_ttl_seconds)
            if await self.exists(lease_key):
                await self.expire(lease_key, idle_ttl_seconds)
                await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
            self.values.pop(idle_key, None)
            return "duplicate"
        if await self.llen(queue_key) + await self.llen(processing_key) >= max_messages:
            return "queue_full"
        await self.rpush(queue_key, payload)
        await self.expire(queue_key, idle_ttl_seconds)
        if dedupe_id:
            await self.sadd(dedupe_key, dedupe_id)
            await self.expire(dedupe_key, idle_ttl_seconds)
        self.lists.setdefault(index_key, [])
        self.sorted_sets.setdefault(lease_index_key, {})
        self.values.pop(idle_key, None)
        if await self.exists(lease_key) == 0:
            await self.set(lease_key, "ready", ex=idle_ttl_seconds)
            await self.rpush(ready_key, conversation_key)
        return "queued"

    async def _claim(self, keys: list[str], args: list[str]) -> str | None:
        """Simulate atomic restore from processing then claim into processing."""

        queue_key, lease_key, _ready_key, idle_key, processing_key, lease_index_key, dedupe_key = (
            keys
        )
        conversation_key = args[0]
        idle_ttl_seconds = int(args[1])
        now = int(args[2])
        if await self.llen(processing_key) > 0:
            if await self.exists(lease_key):
                await self.expire(lease_key, idle_ttl_seconds)
                await self.expire(processing_key, idle_ttl_seconds)
                await self.expire(queue_key, idle_ttl_seconds)
                await self.expire(dedupe_key, idle_ttl_seconds)
                await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
                self.values.pop(idle_key, None)
                return None
            while await self.llen(processing_key) > 0:
                value = await self.lpop(processing_key)
                if value is not None:
                    await self.lpush(queue_key, value)
        payload = await self.lpop(queue_key)
        if payload is None:
            self.values.pop(lease_key, None)
            self.sorted_sets.get(lease_index_key, {}).pop(conversation_key, None)
            await self.expire(dedupe_key, idle_ttl_seconds)
            await self.set(idle_key, "1", ex=idle_ttl_seconds)
            return None
        await self.rpush(processing_key, payload)
        await self.expire(queue_key, idle_ttl_seconds)
        await self.expire(processing_key, idle_ttl_seconds)
        await self.set(lease_key, "processing", ex=idle_ttl_seconds)
        await self.expire(dedupe_key, idle_ttl_seconds)
        await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
        self.values.pop(idle_key, None)
        return payload

    async def _ack(self, keys: list[str], args: list[str]) -> int:
        """Simulate processing ack by removing the claimed payload."""

        processing_key, queue_key, lease_key, lease_index_key, dedupe_key = keys
        payload = args[0]
        idle_ttl_seconds = int(args[1])
        conversation_key = args[2]
        now = int(args[3])
        removed = await self.lrem(processing_key, 1, payload)
        queue_len = await self.llen(queue_key)
        processing_len = await self.llen(processing_key)
        if queue_len + processing_len > 0:
            if queue_len > 0:
                await self.expire(queue_key, idle_ttl_seconds)
            if processing_len > 0:
                await self.expire(processing_key, idle_ttl_seconds)
            await self.expire(lease_key, idle_ttl_seconds)
            await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
        else:
            self.values.pop(lease_key, None)
            self.sorted_sets.get(lease_index_key, {}).pop(conversation_key, None)
            self.lists.pop(processing_key, None)
        await self.expire(dedupe_key, idle_ttl_seconds)
        return removed

    async def _release(self, keys: list[str], args: list[str]) -> str:
        """Simulate session release with requeue on backlog."""

        queue_key, lease_key, ready_key, idle_key, processing_key, lease_index_key, dedupe_key = (
            keys
        )
        conversation_key = args[0]
        idle_ttl_seconds = int(args[1])
        now = int(args[2])
        while await self.llen(processing_key) > 0:
            value = await self.lpop(processing_key)
            if value is not None:
                await self.lpush(queue_key, value)
        if await self.llen(queue_key) > 0:
            await self.set(lease_key, "ready", ex=idle_ttl_seconds)
            await self.rpush(ready_key, conversation_key)
            await self.expire(queue_key, idle_ttl_seconds)
            await self.expire(processing_key, idle_ttl_seconds)
            await self.expire(dedupe_key, idle_ttl_seconds)
            await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
            return "requeued"
        self.values.pop(lease_key, None)
        self.lists.pop(queue_key, None)
        self.lists.pop(processing_key, None)
        self.sorted_sets.get(lease_index_key, {}).pop(conversation_key, None)
        await self.expire(dedupe_key, idle_ttl_seconds)
        self.values[idle_key] = "1"
        await self.expire(idle_key, idle_ttl_seconds)
        return "idle"

    async def _recover(self, keys: list[str], args: list[str]) -> str:
        """Simulate expired-session recovery."""

        queue_key, lease_key, ready_key, idle_key, processing_key, lease_index_key, dedupe_key = (
            keys
        )
        conversation_key = args[0]
        idle_ttl_seconds = int(args[1])
        now = int(args[2])
        if await self.exists(lease_key):
            return "held"
        if await self.llen(queue_key) + await self.llen(processing_key) <= 0:
            self.sorted_sets.get(lease_index_key, {}).pop(conversation_key, None)
            return "idle"
        while await self.llen(processing_key) > 0:
            value = await self.lpop(processing_key)
            if value is not None:
                await self.lpush(queue_key, value)
        await self.set(lease_key, "ready", ex=idle_ttl_seconds)
        await self.rpush(ready_key, conversation_key)
        await self.expire(queue_key, idle_ttl_seconds)
        await self.expire(processing_key, idle_ttl_seconds)
        await self.expire(dedupe_key, idle_ttl_seconds)
        await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
        self.values.pop(idle_key, None)
        return "requeued"

    async def _refresh(self, keys: list[str], args: list[str]) -> str:
        """Simulate session lease refresh across queue, processing, and dedupe keys."""

        queue_key, lease_key, processing_key, dedupe_key, lease_index_key = keys
        conversation_key = args[0]
        idle_ttl_seconds = int(args[1])
        now = int(args[2])
        if not await self.exists(lease_key):
            return "missing"
        await self.expire(lease_key, idle_ttl_seconds)
        await self.expire(queue_key, idle_ttl_seconds)
        await self.expire(processing_key, idle_ttl_seconds)
        await self.expire(dedupe_key, idle_ttl_seconds)
        await self.zadd(lease_index_key, {conversation_key: now + idle_ttl_seconds})
        return "refreshed"

    async def _clear_session(self, keys: list[str], args: list[str]) -> list[int]:
        """Simulate atomic queue cleanup for one invalidated conversation key."""

        (
            queue_key,
            processing_key,
            lease_key,
            idle_key,
            dedupe_key,
            ready_key,
            lease_index_key,
            index_key,
        ) = keys
        conversation_key = args[0]
        queued_messages = await self.llen(queue_key)
        processing_messages = await self.llen(processing_key)
        ready_values = self.lists.get(ready_key, [])
        ready_signals_removed = ready_values.count(conversation_key)
        self.lists[ready_key] = [value for value in ready_values if value != conversation_key]
        lease_index_removed = int(
            self.sorted_sets.get(lease_index_key, {}).pop(conversation_key, None) is not None
        )
        self.sets.get(index_key, set()).discard(conversation_key)
        keys_deleted = 0
        for key in (queue_key, processing_key, lease_key, idle_key, dedupe_key):
            existed = (
                key in self.values
                or key in self.lists
                or key in self.sets
                or key in self.expirations
            )
            self.values.pop(key, None)
            self.lists.pop(key, None)
            self.sets.pop(key, None)
            self.expirations.pop(key, None)
            keys_deleted += int(existed)
        return [
            queued_messages,
            processing_messages,
            ready_signals_removed,
            lease_index_removed,
            keys_deleted,
        ]


class FakeRedisConnectionPool:
    """Record Redis connection pool disconnect calls from retry recovery."""

    def __init__(self) -> None:
        """Initialize disconnect call counters."""

        self.disconnect_calls = 0
        self.inuse_connection_flags: list[bool] = []

    async def disconnect(self, *, inuse_connections: bool = False) -> None:
        """Record one simulated connection-pool disconnect."""

        self.disconnect_calls += 1
        self.inuse_connection_flags.append(inuse_connections)


class ClosedTransportOnceRedisQueueClient(FakeRedisQueueClient):
    """Redis fake that raises one uvloop closed-transport error during enqueue."""

    def __init__(self) -> None:
        """Initialize the fake connection pool and enqueue attempt counter."""

        super().__init__()
        self.connection_pool = FakeRedisConnectionPool()
        self.enqueue_eval_calls = 0

    async def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object:
        """Fail the first enqueue eval like redis-py on a stale closed transport."""

        if "conversation_queue_enqueue" in script:
            self.enqueue_eval_calls += 1
            if self.enqueue_eval_calls == 1:
                raise RuntimeError(
                    "unable to perform operation on <TCPTransport closed=True "
                    "reading=False>; the handler is closed"
                )
        return await super().eval(script, numkeys, *keys_and_args)


class HangingRedisQueueClient(FakeRedisQueueClient):
    """Redis fake whose blocking pop never returns unless the store timeout fires."""

    async def blpop(self, key: str, *, timeout: float):  # noqa: ANN201, ARG002
        """Simulate a Redis client socket stuck beyond the configured timeout."""

        await asyncio.sleep(3600)
        return None


class FlakyReadyStore:
    """Queue store fake that fails once before returning a ready conversation."""

    def __init__(self) -> None:
        """Initialize call counters for consumer recovery assertions."""

        self.calls = 0
        self.closed = 0

    async def claim_ready_session(self, *, timeout_seconds: float = 1.0) -> str | None:  # noqa: ARG002
        """Raise once, then return one ready key to prove the consumer keeps polling."""

        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("redis down")
        return "tui:user-1:session-1"

    async def close(self) -> None:
        """Record consumer cleanup without external Redis."""

        self.closed += 1


@pytest.fixture()
def queue_store() -> RedisConversationQueueStore:
    """Build a Redis queue store backed by the in-memory fake client."""

    client = FakeRedisQueueClient()
    return RedisConversationQueueStore(
        client,
        blocking_client=client,
        key_prefix="queue:test",
        queue_max_messages=2,
        idle_ttl_seconds=30,
    )


def test_redis_conversation_queue_claim_timeout_returns_none() -> None:
    """Verify a stuck blocking Redis read cannot hang the ingress consumer forever."""

    client = HangingRedisQueueClient()
    store = RedisConversationQueueStore(
        client,
        blocking_client=client,
        key_prefix="queue:test",
        queue_max_messages=2,
        idle_ttl_seconds=30,
        command_timeout_seconds=0.01,
    )

    async def scenario() -> tuple[str | None, float]:
        started_at = time.monotonic()
        value = await store.claim_ready_session(timeout_seconds=1.0)
        return value, time.monotonic() - started_at

    value, elapsed = asyncio.run(scenario())

    assert value is None
    assert elapsed < 0.5


def test_redis_conversation_queue_consumer_recovers_after_poll_error() -> None:
    """Verify one Redis poll failure does not permanently stop ready-session delivery."""

    store = FlakyReadyStore()
    consumer = RedisConversationQueueConsumer(store, poll_timeout_seconds=0.01)

    async def scenario() -> tuple[str, dict[str, object]]:
        messages = consumer.messages()
        try:
            message = await asyncio.wait_for(messages.__anext__(), timeout=1.0)
            return message.key, consumer.health_snapshot()
        finally:
            await consumer.stop()
            await messages.aclose()

    key, snapshot = asyncio.run(scenario())

    assert key == "tui:user-1:session-1"
    assert store.calls == 2
    assert store.closed == 1
    assert snapshot["status"] == "yielding"
    assert snapshot["last_error"] == "RuntimeError: redis down"


def test_redis_conversation_queue_retries_enqueue_after_closed_transport() -> None:
    """Verify enqueue recovers once when Redis reuses a closed TCP transport."""

    client = ClosedTransportOnceRedisQueueClient()
    store = RedisConversationQueueStore(
        client,
        blocking_client=client,
        key_prefix="queue:test",
        queue_max_messages=2,
        idle_ttl_seconds=30,
    )

    async def scenario() -> dict[str, object]:
        conversation_key = "tui:user-1:session-1"
        await store.enqueue(conversation_key=conversation_key, payload={"id": "1"})
        payload = await store.pop(conversation_key)
        return {
            "payload_id": payload["id"] if payload else None,
            "enqueue_eval_calls": client.enqueue_eval_calls,
            "disconnect_calls": client.connection_pool.disconnect_calls,
            "inuse_connection_flags": client.connection_pool.inuse_connection_flags,
        }

    result = asyncio.run(scenario())

    assert result == {
        "payload_id": "1",
        "enqueue_eval_calls": 2,
        "disconnect_calls": 1,
        "inuse_connection_flags": [True],
    }


def test_redis_conversation_queue_enforces_capacity_and_fifo(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify a session queue keeps FIFO order and rejects overflow."""

    async def scenario() -> tuple[list[str], str]:
        await queue_store.enqueue(conversation_key="tui:user-1:session-1", payload={"id": "1"})
        await queue_store.enqueue(conversation_key="tui:user-1:session-1", payload={"id": "2"})
        with pytest.raises(ConversationQueueFullError):
            await queue_store.enqueue(
                conversation_key="tui:user-1:session-1",
                payload={"id": "3"},
            )
        first = await queue_store.pop("tui:user-1:session-1")
        await queue_store.ack("tui:user-1:session-1", first)
        second = await queue_store.pop("tui:user-1:session-1")
        await queue_store.ack("tui:user-1:session-1", second)
        return [str(first["id"]), str(second["id"])], await queue_store.release_session(
            "tui:user-1:session-1"
        )

    values, release_status = asyncio.run(scenario())

    assert values == ["1", "2"]
    assert release_status == "idle"


def test_redis_conversation_queue_deduplicates_inflight_idempotency_key(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify duplicate upstream messages are not enqueued while the first copy is retained."""

    async def scenario() -> tuple[str, str]:
        conversation_key = "tui:user-1:session-1"
        await queue_store.enqueue(
            conversation_key=conversation_key,
            payload={"id": "1", "idempotency_key": "upstream-1"},
        )
        await queue_store.enqueue(
            conversation_key=conversation_key,
            payload={"id": "duplicate", "idempotency_key": "upstream-1"},
        )
        first = await queue_store.pop(conversation_key)
        assert first is not None
        await queue_store.ack(conversation_key, first)
        release_status = await queue_store.release_session(conversation_key)
        second = await queue_store.pop(conversation_key)
        return str(first["id"]), release_status if second is None else str(second["id"])

    first_id, second_status = asyncio.run(scenario())

    assert first_id == "1"
    assert second_status == "idle"


def test_redis_conversation_queue_does_not_replay_live_processing_claim(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify a duplicate ready signal cannot reclaim an unacked processing payload."""

    async def scenario() -> tuple[str, str | None, str]:
        conversation_key = "tui:user-1:session-1"
        await queue_store.enqueue(
            conversation_key=conversation_key,
            payload={"id": "1", "idempotency_key": "upstream-1"},
        )
        first = await queue_store.claim(conversation_key)
        assert first is not None
        first_payload, first_raw = first
        await queue_store._client.rpush(queue_store._ready_key(), conversation_key)  # noqa: SLF001
        duplicate_ready = await queue_store.claim_ready_session(timeout_seconds=0)
        duplicate_claim = await queue_store.claim(conversation_key)
        await queue_store.ack(conversation_key, first_raw)
        release_status = await queue_store.release_session(conversation_key)
        replay_status = release_status if duplicate_claim is None else "replayed"
        return str(first_payload["id"]), duplicate_ready, replay_status

    first_id, duplicate_ready, replay_status = asyncio.run(scenario())

    assert first_id == "1"
    assert duplicate_ready == "tui:user-1:session-1"
    assert replay_status == "idle"


def test_redis_conversation_queue_claims_ready_sessions_independently(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify two sessions can be scheduled separately without global serialization."""

    async def scenario() -> list[str]:
        await queue_store.enqueue(conversation_key="tui:user-1:session-1", payload={"id": "1"})
        await queue_store.enqueue(conversation_key="tui:user-2:session-2", payload={"id": "2"})
        first = await queue_store.claim_ready_session(timeout_seconds=0)
        second = await queue_store.claim_ready_session(timeout_seconds=0)
        return [str(first), str(second)]

    ready_sessions = asyncio.run(scenario())

    assert ready_sessions == ["tui:user-1:session-1", "tui:user-2:session-2"]


def test_redis_conversation_queue_restores_unacked_claim_on_release(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify unacked processing messages survive worker cancellation."""

    async def scenario() -> tuple[str, str, str]:
        conversation_key = "tui:user-1:session-1"
        await queue_store.enqueue(conversation_key=conversation_key, payload={"id": "1"})
        first_claim = await queue_store.pop(conversation_key)
        release_status = await queue_store.release_session(conversation_key)
        await queue_store.claim_ready_session(timeout_seconds=0)
        second_claim = await queue_store.pop(conversation_key)
        await queue_store.ack(conversation_key, second_claim)
        return str(first_claim["id"]), release_status, str(second_claim["id"])

    first_id, release_status, second_id = asyncio.run(scenario())

    assert first_id == "1"
    assert release_status == "requeued"
    assert second_id == "1"


def test_redis_conversation_queue_recovers_expired_claim_before_next_session(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify an expired claimed session is requeued before the next poll."""

    async def scenario() -> tuple[str | None, str | None]:
        conversation_key = "tui:user-1:session-1"
        await queue_store.enqueue(conversation_key=conversation_key, payload={"id": "1"})
        first_claim = await queue_store.pop(conversation_key)
        assert first_claim is not None
        queue_store._client.expirations[queue_store._lease_key(conversation_key)] = (
            time.monotonic() - 1
        )
        ready_session = await queue_store.claim_ready_session(timeout_seconds=0)
        recovered_claim = await queue_store.pop(conversation_key)
        return ready_session, str(recovered_claim["id"]) if recovered_claim else None

    ready_session, recovered_id = asyncio.run(scenario())

    assert ready_session == "tui:user-1:session-1"
    assert recovered_id == "1"


def test_redis_conversation_queue_clear_session_removes_backlog_and_ready_signals(
    queue_store: RedisConversationQueueStore,
) -> None:
    """Verify invalidated-session cleanup drops queued and claimed ingress payloads."""

    async def scenario() -> dict[str, object]:
        conversation_key = "tui:user-1:old-session"
        await queue_store.enqueue(
            conversation_key=conversation_key,
            payload={"id": "1", "idempotency_key": "trace-1"},
        )
        await queue_store.enqueue(
            conversation_key=conversation_key,
            payload={
                "id": "2",
                "idempotency_key": "trace-2",
                "attachments": [{"temporary_relative_path": "user/upload/file.txt"}],
            },
        )
        await queue_store.claim_ready_session(timeout_seconds=0)
        claimed = await queue_store.claim(conversation_key)
        assert claimed is not None
        await queue_store._client.rpush(queue_store._ready_key(), conversation_key)  # noqa: SLF001
        await queue_store._client.rpush(queue_store._ready_key(), conversation_key)  # noqa: SLF001

        result = await queue_store.clear_session(conversation_key)
        next_ready = await queue_store.claim_ready_session(timeout_seconds=0)
        next_claim = await queue_store.claim(conversation_key)

        return {
            **result.as_dict(),
            "next_ready": next_ready,
            "next_claim": next_claim,
            "queue_exists": await queue_store._client.exists(  # noqa: SLF001
                queue_store._queue_key(conversation_key)  # noqa: SLF001
            ),
            "processing_exists": await queue_store._client.exists(  # noqa: SLF001
                queue_store._processing_key(conversation_key)  # noqa: SLF001
            ),
        }

    result = asyncio.run(scenario())

    assert result["queued_messages"] == 1
    assert result["processing_messages"] == 1
    assert result["ready_signals_removed"] == 2
    assert result["lease_index_removed"] == 1
    assert result["next_ready"] is None
    assert result["next_claim"] is None
    assert result["queue_exists"] == 0
    assert result["processing_exists"] == 0
