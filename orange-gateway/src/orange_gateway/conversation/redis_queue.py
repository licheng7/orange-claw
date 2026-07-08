"""Redis-backed per-session queue for Gateway conversation ingress."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("orange_gateway")

QUEUE_STATUS_QUEUED = "queued"
QUEUE_STATUS_FULL = "queue_full"
QUEUE_STATUS_DUPLICATE = "duplicate"
REDIS_HEALTH_CHECK_INTERVAL_SECONDS = 30

_ENQUEUE_SCRIPT = """
-- conversation_queue_enqueue
local queue_key = KEYS[1]
local lease_key = KEYS[2]
local ready_key = KEYS[3]
local idle_key = KEYS[4]
local index_key = KEYS[5]
local processing_key = KEYS[6]
local lease_index_key = KEYS[7]
local dedupe_key = KEYS[8]
local conversation_key = ARGV[1]
local payload = ARGV[2]
local max_messages = tonumber(ARGV[3])
local idle_ttl_seconds = tonumber(ARGV[4])
local dedupe_id = ARGV[5]
local now = tonumber(ARGV[6])

if dedupe_id ~= nil and dedupe_id ~= "" and redis.call("SISMEMBER", dedupe_key, dedupe_id) == 1 then
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
    if redis.call("EXISTS", queue_key) == 1 then
        redis.call("EXPIRE", queue_key, idle_ttl_seconds)
    end
    if redis.call("EXISTS", processing_key) == 1 then
        redis.call("EXPIRE", processing_key, idle_ttl_seconds)
    end
    if redis.call("EXISTS", lease_key) == 1 then
        redis.call("EXPIRE", lease_key, idle_ttl_seconds)
        redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
    end
    redis.call("DEL", idle_key)
    return "duplicate"
end

if (redis.call("LLEN", queue_key) + redis.call("LLEN", processing_key)) >= max_messages then
    return "queue_full"
end

redis.call("RPUSH", queue_key, payload)
redis.call("EXPIRE", queue_key, idle_ttl_seconds)
if dedupe_id ~= nil and dedupe_id ~= "" then
    redis.call("SADD", dedupe_key, dedupe_id)
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
end
redis.call("SADD", index_key, conversation_key)
redis.call("EXPIRE", index_key, idle_ttl_seconds)
redis.call("DEL", idle_key)

if redis.call("EXISTS", lease_key) == 0 then
    redis.call("SET", lease_key, "ready", "EX", idle_ttl_seconds)
    redis.call("RPUSH", ready_key, conversation_key)
end
return "queued"
"""

_CLAIM_SCRIPT = """
-- conversation_queue_claim
local queue_key = KEYS[1]
local lease_key = KEYS[2]
local ready_key = KEYS[3]
local idle_key = KEYS[4]
local processing_key = KEYS[5]
local lease_index_key = KEYS[6]
local dedupe_key = KEYS[7]
local conversation_key = ARGV[1]
local idle_ttl_seconds = tonumber(ARGV[2])
local now = tonumber(ARGV[3])

if redis.call("LLEN", processing_key) > 0 then
    if redis.call("EXISTS", lease_key) == 1 then
        redis.call("EXPIRE", lease_key, idle_ttl_seconds)
        redis.call("EXPIRE", processing_key, idle_ttl_seconds)
        if redis.call("EXISTS", queue_key) == 1 then
            redis.call("EXPIRE", queue_key, idle_ttl_seconds)
        end
        if redis.call("EXISTS", dedupe_key) == 1 then
            redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
        end
        redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
        redis.call("DEL", idle_key)
        return nil
    end
    while redis.call("LLEN", processing_key) > 0 do
        redis.call("LPUSH", queue_key, redis.call("LPOP", processing_key))
    end
end

local payload = redis.call("LPOP", queue_key)
if payload then
    redis.call("RPUSH", processing_key, payload)
    redis.call("EXPIRE", queue_key, idle_ttl_seconds)
    redis.call("SET", lease_key, "processing", "EX", idle_ttl_seconds)
    redis.call("EXPIRE", processing_key, idle_ttl_seconds)
    if redis.call("EXISTS", dedupe_key) == 1 then
        redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
    end
    redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
    redis.call("DEL", idle_key)
    return payload
end

redis.call("DEL", lease_key)
redis.call("ZREM", lease_index_key, conversation_key)
if redis.call("EXISTS", dedupe_key) == 1 then
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
end
redis.call("SET", idle_key, "1", "EX", idle_ttl_seconds)
return nil
"""

_ACK_SCRIPT = """
-- conversation_queue_ack
local processing_key = KEYS[1]
local queue_key = KEYS[2]
local lease_key = KEYS[3]
local lease_index_key = KEYS[4]
local dedupe_key = KEYS[5]
local payload = ARGV[1]
local idle_ttl_seconds = tonumber(ARGV[2])
local conversation_key = ARGV[3]
local now = tonumber(ARGV[4])

local removed = redis.call("LREM", processing_key, 1, payload)
local queue_len = redis.call("LLEN", queue_key)
local processing_len = redis.call("LLEN", processing_key)
if queue_len + processing_len > 0 then
    if queue_len > 0 then
        redis.call("EXPIRE", queue_key, idle_ttl_seconds)
    end
    if processing_len > 0 then
        redis.call("EXPIRE", processing_key, idle_ttl_seconds)
    end
    redis.call("EXPIRE", lease_key, idle_ttl_seconds)
    redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
else
    redis.call("DEL", processing_key)
    redis.call("DEL", queue_key)
    redis.call("DEL", lease_key)
    if conversation_key ~= nil and conversation_key ~= "" then
        redis.call("ZREM", lease_index_key, conversation_key)
    end
end
if redis.call("EXISTS", dedupe_key) == 1 then
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
end
return removed
"""

_RELEASE_SCRIPT = """
-- conversation_queue_release
local queue_key = KEYS[1]
local lease_key = KEYS[2]
local ready_key = KEYS[3]
local idle_key = KEYS[4]
local processing_key = KEYS[5]
local lease_index_key = KEYS[6]
local dedupe_key = KEYS[7]
local conversation_key = ARGV[1]
local idle_ttl_seconds = tonumber(ARGV[2])
local now = tonumber(ARGV[3])

while redis.call("LLEN", processing_key) > 0 do
    redis.call("LPUSH", queue_key, redis.call("LPOP", processing_key))
end

if redis.call("LLEN", queue_key) > 0 then
    redis.call("SET", lease_key, "ready", "EX", idle_ttl_seconds)
    redis.call("RPUSH", ready_key, conversation_key)
    redis.call("EXPIRE", queue_key, idle_ttl_seconds)
    redis.call("EXPIRE", processing_key, idle_ttl_seconds)
    if redis.call("EXISTS", dedupe_key) == 1 then
        redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
    end
    redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
    redis.call("DEL", idle_key)
    return "requeued"
end

redis.call("DEL", lease_key)
redis.call("DEL", queue_key)
redis.call("DEL", processing_key)
redis.call("ZREM", lease_index_key, conversation_key)
if redis.call("EXISTS", dedupe_key) == 1 then
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
end
redis.call("SET", idle_key, "1", "EX", idle_ttl_seconds)
return "idle"
"""

_RECOVER_SCRIPT = """
-- conversation_queue_recover
local queue_key = KEYS[1]
local lease_key = KEYS[2]
local ready_key = KEYS[3]
local idle_key = KEYS[4]
local processing_key = KEYS[5]
local lease_index_key = KEYS[6]
local dedupe_key = KEYS[7]
local conversation_key = ARGV[1]
local idle_ttl_seconds = tonumber(ARGV[2])
local now = tonumber(ARGV[3])

if redis.call("EXISTS", lease_key) == 1 then
    return "held"
end
local queue_len = redis.call("LLEN", queue_key)
local processing_len = redis.call("LLEN", processing_key)
if queue_len + processing_len <= 0 then
    redis.call("ZREM", lease_index_key, conversation_key)
    return "idle"
end
while redis.call("LLEN", processing_key) > 0 do
    redis.call("LPUSH", queue_key, redis.call("LPOP", processing_key))
end
redis.call("SET", lease_key, "ready", "EX", idle_ttl_seconds)
redis.call("RPUSH", ready_key, conversation_key)
redis.call("EXPIRE", queue_key, idle_ttl_seconds)
redis.call("EXPIRE", processing_key, idle_ttl_seconds)
if redis.call("EXISTS", dedupe_key) == 1 then
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
end
redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
redis.call("DEL", idle_key)
return "requeued"
"""

_REFRESH_SCRIPT = """
-- conversation_queue_refresh
local queue_key = KEYS[1]
local lease_key = KEYS[2]
local processing_key = KEYS[3]
local dedupe_key = KEYS[4]
local lease_index_key = KEYS[5]
local conversation_key = ARGV[1]
local idle_ttl_seconds = tonumber(ARGV[2])
local now = tonumber(ARGV[3])

if redis.call("EXISTS", lease_key) == 0 then
    return "missing"
end
redis.call("EXPIRE", lease_key, idle_ttl_seconds)
if redis.call("EXISTS", queue_key) == 1 then
    redis.call("EXPIRE", queue_key, idle_ttl_seconds)
end
if redis.call("EXISTS", processing_key) == 1 then
    redis.call("EXPIRE", processing_key, idle_ttl_seconds)
end
if redis.call("EXISTS", dedupe_key) == 1 then
    redis.call("EXPIRE", dedupe_key, idle_ttl_seconds)
end
redis.call("ZADD", lease_index_key, now + idle_ttl_seconds, conversation_key)
return "refreshed"
"""

_CLEAR_SESSION_SCRIPT = """
-- conversation_queue_clear_session
local queue_key = KEYS[1]
local processing_key = KEYS[2]
local lease_key = KEYS[3]
local idle_key = KEYS[4]
local dedupe_key = KEYS[5]
local ready_key = KEYS[6]
local lease_index_key = KEYS[7]
local index_key = KEYS[8]
local conversation_key = ARGV[1]

local queued_messages = redis.call("LLEN", queue_key)
local processing_messages = redis.call("LLEN", processing_key)
local ready_removed = redis.call("LREM", ready_key, 0, conversation_key)
local lease_index_removed = redis.call("ZREM", lease_index_key, conversation_key)
redis.call("SREM", index_key, conversation_key)
local keys_deleted = redis.call(
    "DEL",
    queue_key,
    processing_key,
    lease_key,
    idle_key,
    dedupe_key
)
return {queued_messages, processing_messages, ready_removed, lease_index_removed, keys_deleted}
"""


class ConversationQueueFullError(RuntimeError):
    """Raised when one conversation queue exceeds the configured capacity."""

    def __init__(self, *, conversation_key: str, max_messages: int) -> None:
        """Store the rejected conversation key and capacity for route error mapping."""

        super().__init__("Conversation session queue is full.")
        self.conversation_key = conversation_key
        self.max_messages = max_messages


@dataclass(frozen=True, slots=True)
class RedisConversationQueueMessage:
    """Represent one ready conversation session claimed from Redis."""

    key: str
    value: dict[str, Any]
    store: RedisConversationQueueStore

    async def commit(self) -> None:
        """Satisfy the worker message contract; session release is actor-owned."""

        return None


@dataclass(frozen=True, slots=True)
class RedisConversationQueueClearResult:
    """Summarize the Redis queue state removed for one invalidated session."""

    conversation_key: str
    queued_messages: int
    processing_messages: int
    ready_signals_removed: int
    lease_index_removed: int
    keys_deleted: int

    def as_dict(self) -> dict[str, int | str]:
        """Return a structured log payload for queue cleanup telemetry."""

        return {
            "conversation_key": self.conversation_key,
            "queued_messages": self.queued_messages,
            "processing_messages": self.processing_messages,
            "ready_signals_removed": self.ready_signals_removed,
            "lease_index_removed": self.lease_index_removed,
            "keys_deleted": self.keys_deleted,
        }


class RedisConversationQueueStore:
    """Maintain independent FIFO ingress queues for each conversation session."""

    def __init__(
        self,
        client: Any,
        *,
        blocking_client: Any | None = None,
        key_prefix: str,
        queue_max_messages: int,
        idle_ttl_seconds: int,
        command_timeout_seconds: float = 10.0,
    ) -> None:
        """Store Redis clients and validate queue lifecycle and timeout settings."""

        self._client = client
        self._blocking_client = blocking_client if blocking_client is not None else client
        self._key_prefix = key_prefix.strip().rstrip(":")
        self._queue_max_messages = queue_max_messages
        self._idle_ttl_seconds = idle_ttl_seconds
        self._command_timeout_seconds = float(command_timeout_seconds)
        if not self._key_prefix:
            raise ValueError("key_prefix must not be empty.")
        if queue_max_messages < 1:
            raise ValueError("queue_max_messages must be at least 1.")
        if idle_ttl_seconds < 1:
            raise ValueError("idle_ttl_seconds must be at least 1.")
        if self._command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be greater than 0.")

    @classmethod
    def from_config(cls, config: Any) -> RedisConversationQueueStore:
        """Build a conversation queue store from Gateway Redis queue settings."""

        try:
            import redis.asyncio as async_redis
        except ImportError as exc:
            raise RuntimeError("redis is required for conversation Redis queues.") from exc

        kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "db": config.db,
            "decode_responses": True,
            "max_connections": config.max_connections,
            "health_check_interval": REDIS_HEALTH_CHECK_INTERVAL_SECONDS,
        }
        if config.username is not None:
            kwargs["username"] = config.username
        if config.password is not None:
            kwargs["password"] = config.password.get_secret_value()
        blocking_kwargs = dict(kwargs)
        blocking_kwargs["max_connections"] = config.blocking_max_connections
        return cls(
            async_redis.Redis(**kwargs),
            blocking_client=async_redis.Redis(**blocking_kwargs),
            key_prefix=config.key_prefix,
            queue_max_messages=config.queue_max_messages,
            idle_ttl_seconds=config.idle_ttl_seconds,
            command_timeout_seconds=config.command_timeout_seconds,
        )

    async def enqueue(self, *, conversation_key: str, payload: dict[str, Any]) -> None:
        """Append one inbound message unless its idempotency key is already in flight."""

        resolved_key = conversation_key.strip()
        if not resolved_key:
            raise ValueError("conversation_key must not be empty.")
        result = await self._with_connection_retry(
            lambda: self._client.eval(
                _ENQUEUE_SCRIPT,
                8,
                self._queue_key(resolved_key),
                self._lease_key(resolved_key),
                self._ready_key(),
                self._idle_key(resolved_key),
                self._index_key(),
                self._processing_key(resolved_key),
                self._lease_index_key(),
                self._dedupe_key(resolved_key),
                resolved_key,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                self._queue_max_messages,
                self._idle_ttl_seconds,
                self._dedupe_id(payload),
                int(time.time()),
            ),
            operation="enqueue",
        )
        status = self._decode(result)
        if status in {QUEUE_STATUS_QUEUED, QUEUE_STATUS_DUPLICATE}:
            if status == QUEUE_STATUS_DUPLICATE:
                logger.info(
                    "gateway.conversation.redis_queue_duplicate conversation_key=%s "
                    "idempotency_key=%s",
                    resolved_key,
                    self._dedupe_id(payload),
                )
            return
        if status == QUEUE_STATUS_FULL:
            raise ConversationQueueFullError(
                conversation_key=resolved_key,
                max_messages=self._queue_max_messages,
            )
        raise RuntimeError(f"Unexpected conversation queue enqueue status: {status!r}")

    async def claim_ready_session(self, *, timeout_seconds: float = 1.0) -> str | None:
        """Block for the next ready conversation key without popping its messages."""

        try:
            await self._recover_expired_sessions()
            if timeout_seconds <= 0:
                return self._decode(
                    await self._with_timeout(
                        self._client.lpop(self._ready_key()),
                        operation="claim_ready_lpop",
                    )
                )
            value = await self._with_timeout(
                self._blocking_client.blpop(
                    self._ready_key(),
                    timeout=timeout_seconds,
                ),
                operation="claim_ready_blpop",
            )
        except TimeoutError:
            return None
        if value is None:
            return None
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return self._decode(value[1])
        return self._decode(value)

    async def claim(self, conversation_key: str) -> tuple[dict[str, Any], str] | None:
        """Claim one queued inbound message and return its original Redis payload."""

        value = self._decode(
            await self._with_timeout(
                self._client.eval(
                    _CLAIM_SCRIPT,
                    7,
                    self._queue_key(conversation_key),
                    self._lease_key(conversation_key),
                    self._ready_key(),
                    self._idle_key(conversation_key),
                    self._processing_key(conversation_key),
                    self._lease_index_key(),
                    self._dedupe_key(conversation_key),
                    conversation_key,
                    self._idle_ttl_seconds,
                    int(time.time()),
                ),
                operation="claim_message",
            )
        )
        if value is None:
            return None
        decoded = json.loads(value)
        if not isinstance(decoded, dict):
            raise ValueError("Conversation queue payload must decode to an object.")
        return decoded, value

    async def pop(self, conversation_key: str) -> dict[str, Any] | None:
        """Claim one queued inbound message without deleting its durable Redis copy."""

        claimed = await self.claim(conversation_key)
        if claimed is None:
            return None
        decoded, _raw_payload = claimed
        return decoded

    async def ack(self, conversation_key: str, payload: dict[str, Any] | str) -> None:
        """Remove one processing message after the actor durably accepts it."""

        raw_payload = (
            payload
            if isinstance(payload, str)
            else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        await self._with_timeout(
            self._client.eval(
                _ACK_SCRIPT,
                5,
                self._processing_key(conversation_key),
                self._queue_key(conversation_key),
                self._lease_key(conversation_key),
                self._lease_index_key(),
                self._dedupe_key(conversation_key),
                raw_payload,
                self._idle_ttl_seconds,
                conversation_key,
                int(time.time()),
            ),
            operation="ack_message",
        )

    async def refresh_session(self, conversation_key: str) -> None:
        """Extend the claimed session lease and queued payload TTLs during execution."""

        await self._with_timeout(
            self._client.eval(
                _REFRESH_SCRIPT,
                5,
                self._queue_key(conversation_key),
                self._lease_key(conversation_key),
                self._processing_key(conversation_key),
                self._dedupe_key(conversation_key),
                self._lease_index_key(),
                conversation_key,
                self._idle_ttl_seconds,
                int(time.time()),
            ),
            operation="refresh_session",
        )

    async def release_session(self, conversation_key: str) -> str:
        """Release a session lease, requeueing it if messages arrived meanwhile."""

        result = await self._with_timeout(
            self._client.eval(
                _RELEASE_SCRIPT,
                7,
                self._queue_key(conversation_key),
                self._lease_key(conversation_key),
                self._ready_key(),
                self._idle_key(conversation_key),
                self._processing_key(conversation_key),
                self._lease_index_key(),
                self._dedupe_key(conversation_key),
                conversation_key,
                self._idle_ttl_seconds,
                int(time.time()),
            ),
            operation="release_session",
        )
        return self._decode(result) or "idle"

    async def clear_session(self, conversation_key: str) -> RedisConversationQueueClearResult:
        """Delete all Redis queue bookkeeping for one invalidated conversation session."""

        resolved_key = conversation_key.strip()
        if not resolved_key:
            raise ValueError("conversation_key must not be empty.")
        result = await self._with_timeout(
            self._client.eval(
                _CLEAR_SESSION_SCRIPT,
                8,
                self._queue_key(resolved_key),
                self._processing_key(resolved_key),
                self._lease_key(resolved_key),
                self._idle_key(resolved_key),
                self._dedupe_key(resolved_key),
                self._ready_key(),
                self._lease_index_key(),
                self._index_key(),
                resolved_key,
            ),
            operation="clear_session",
        )
        values = list(result or [])
        while len(values) < 5:
            values.append(0)
        return RedisConversationQueueClearResult(
            conversation_key=resolved_key,
            queued_messages=int(values[0] or 0),
            processing_messages=int(values[1] or 0),
            ready_signals_removed=int(values[2] or 0),
            lease_index_removed=int(values[3] or 0),
            keys_deleted=int(values[4] or 0),
        )

    async def _recover_expired_sessions(self) -> None:
        """Move expired processing sessions back onto the ready queue."""

        expired_keys = await self._with_timeout(
            self._client.zrangebyscore(
                self._lease_index_key(),
                "-inf",
                int(time.time()),
            ),
            operation="recover_expired_scan",
        )
        for key in expired_keys or []:
            conversation_key = self._decode(key) or ""
            if not conversation_key:
                continue
            await self._with_timeout(
                self._client.eval(
                    _RECOVER_SCRIPT,
                    7,
                    self._queue_key(conversation_key),
                    self._lease_key(conversation_key),
                    self._ready_key(),
                    self._idle_key(conversation_key),
                    self._processing_key(conversation_key),
                    self._lease_index_key(),
                    self._dedupe_key(conversation_key),
                    conversation_key,
                    self._idle_ttl_seconds,
                    int(time.time()),
                ),
                operation="recover_expired_session",
            )

    async def close(self) -> None:
        """Close Redis clients when the installed redis package supports aclose."""

        close = getattr(self._client, "aclose", None)
        if close is not None:
            await close()
        if self._blocking_client is self._client:
            return
        blocking_close = getattr(self._blocking_client, "aclose", None)
        if blocking_close is not None:
            await blocking_close()

    async def _with_timeout(self, awaitable: Any, *, operation: str) -> Any:
        """Await one Redis operation with a hard timeout and structured warning."""

        try:
            return await asyncio.wait_for(
                awaitable,
                timeout=self._command_timeout_seconds,
            )
        except TimeoutError:
            logger.warning(
                "gateway.conversation.redis_queue_command_timeout operation=%s "
                "timeout_seconds=%s",
                operation,
                self._command_timeout_seconds,
            )
            raise

    async def _with_connection_retry(
        self,
        awaitable_factory: Callable[[], Any],
        *,
        operation: str,
    ) -> Any:
        """Retry one Redis command after dropping stale pooled TCP connections.

        Redis-py may surface a closed uvloop transport as ``RuntimeError`` before
        it has a chance to reconnect. The command factory lets us create a fresh
        awaitable for the retry after disconnecting the underlying pools.
        """

        try:
            return await self._with_timeout(awaitable_factory(), operation=operation)
        except Exception as exc:
            if not self._is_retryable_connection_error(exc):
                raise
            await self._disconnect_client_pools(operation=operation)
            logger.warning(
                "gateway.conversation.redis_queue_connection_retry operation=%s error=%s",
                operation,
                f"{type(exc).__name__}: {exc}",
            )
            return await self._with_timeout(awaitable_factory(), operation=operation)

    def _is_retryable_connection_error(self, exc: Exception) -> bool:
        """Return whether a Redis failure likely came from a stale closed connection."""

        if isinstance(exc, OSError):
            return True
        error_name = type(exc).__name__.lower()
        if "connection" in error_name:
            return True
        message = str(exc).lower()
        return (
            isinstance(exc, RuntimeError)
            and "closed" in message
            and ("transport" in message or "handler" in message or "connection" in message)
        )

    async def _disconnect_client_pools(self, *, operation: str) -> None:
        """Best-effort disconnect Redis connection pools before a retry."""

        seen: set[int] = set()
        for client in (self._client, self._blocking_client):
            if id(client) in seen:
                continue
            seen.add(id(client))
            try:
                await self._disconnect_client_pool(client)
            except Exception as disconnect_exc:  # noqa: BLE001
                logger.warning(
                    "gateway.conversation.redis_queue_disconnect_failed operation=%s error=%s",
                    operation,
                    f"{type(disconnect_exc).__name__}: {disconnect_exc}",
                    exc_info=True,
                )

    async def _disconnect_client_pool(self, client: Any) -> None:
        """Disconnect one Redis client's connection pool if the client exposes it."""

        pool = getattr(client, "connection_pool", None)
        disconnect = getattr(pool, "disconnect", None)
        if disconnect is None:
            return
        kwargs: dict[str, Any] = {}
        try:
            if "inuse_connections" in inspect.signature(disconnect).parameters:
                kwargs["inuse_connections"] = True
        except (TypeError, ValueError):
            kwargs["inuse_connections"] = True
        result = disconnect(**kwargs)
        if inspect.isawaitable(result):
            await result

    def _queue_key(self, conversation_key: str) -> str:
        """Return the Redis list key for one conversation session FIFO."""

        return f"{self._key_prefix}:queue:{self._key_part(conversation_key)}"

    def _lease_key(self, conversation_key: str) -> str:
        """Return the Redis lease key that prevents duplicate ready scheduling."""

        return f"{self._key_prefix}:lease:{self._key_part(conversation_key)}"

    def _idle_key(self, conversation_key: str) -> str:
        """Return the Redis idle marker that expires after empty-queue retention."""

        return f"{self._key_prefix}:idle:{self._key_part(conversation_key)}"

    def _processing_key(self, conversation_key: str) -> str:
        """Return the Redis processing list for unacknowledged session messages."""

        return f"{self._key_prefix}:processing:{self._key_part(conversation_key)}"

    def _ready_key(self) -> str:
        """Return the Redis list of conversation sessions ready for workers."""

        return f"{self._key_prefix}:ready"

    def _index_key(self) -> str:
        """Return the Redis set tracking recently seen conversation sessions."""

        return f"{self._key_prefix}:sessions"

    def _lease_index_key(self) -> str:
        """Return the Redis sorted set tracking processing lease deadlines."""

        return f"{self._key_prefix}:processing_leases"

    def _dedupe_key(self, conversation_key: str) -> str:
        """Return the Redis set key tracking in-flight idempotency keys for a session."""

        return f"{self._key_prefix}:dedupe:{self._key_part(conversation_key)}"

    def _dedupe_id(self, payload: dict[str, Any]) -> str:
        """Return the payload idempotency key used to suppress duplicate enqueues."""

        value = payload.get("idempotency_key")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return ""

    def _key_part(self, value: str) -> str:
        """Encode arbitrary conversation text into a stable Redis key segment."""

        return json.dumps(value.strip(), ensure_ascii=False, separators=(",", ":"))

    def _decode(self, value: Any) -> str | None:
        """Decode Redis bytes or strings into nullable text."""

        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)


class RedisConversationQueueProducer:
    """Expose a Kafka-producer-shaped API backed by Redis session queues."""

    def __init__(self, store: RedisConversationQueueStore) -> None:
        """Store the Redis queue used by Gateway ingress routes."""

        self._store = store

    @classmethod
    def from_config(cls, config: Any) -> RedisConversationQueueProducer:
        """Build a queue producer from Gateway conversation Redis settings."""

        return cls(RedisConversationQueueStore.from_config(config))

    async def start(self) -> None:
        """Satisfy the producer lifecycle contract; Redis connects lazily."""

        return None

    async def send(self, topic: str | None = None, *, key: str, value: dict[str, Any]) -> None:
        """Enqueue one inbound message and ignore the legacy topic argument."""

        await self._store.enqueue(conversation_key=key, payload=value)

    async def clear_session(self, conversation_key: str) -> RedisConversationQueueClearResult:
        """Clear queued Redis ingress for one invalidated conversation session."""

        return await self._store.clear_session(conversation_key)

    async def stop(self) -> None:
        """Close the underlying Redis queue store."""

        await self._store.close()


class RedisConversationQueueConsumer:
    """Yield ready Redis conversation sessions to the conversation worker."""

    def __init__(self, store: RedisConversationQueueStore, *, poll_timeout_seconds: float = 1.0):
        """Store the queue, blocking timeout, and live poll health fields."""

        self._store = store
        self._poll_timeout_seconds = poll_timeout_seconds
        self._stopped = False
        self._status = "not_started"
        self._last_poll_started_at: float | None = None
        self._last_poll_completed_at: float | None = None
        self._last_error: str | None = None
        self._last_message_key: str | None = None
        self._poll_count = 0

    @classmethod
    def from_config(cls, config: Any) -> RedisConversationQueueConsumer:
        """Build a queue consumer from Gateway conversation Redis settings."""

        return cls(RedisConversationQueueStore.from_config(config))

    async def messages(self):  # noqa: ANN201
        """Yield claimed ready sessions until the worker is stopped or cancelled."""

        self._status = "running"
        while not self._stopped:
            self._status = "polling"
            self._last_poll_started_at = time.time()
            try:
                conversation_key = await self._store.claim_ready_session(
                    timeout_seconds=self._poll_timeout_seconds,
                )
            except asyncio.CancelledError:
                self._status = "cancelled"
                raise
            except Exception as exc:
                self._status = "recovering"
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_poll_completed_at = time.time()
                logger.warning(
                    "gateway.conversation.redis_queue_consumer_poll_failed "
                    "error_type=%s error=%s",
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                await asyncio.sleep(self._error_sleep_seconds())
                continue
            self._poll_count += 1
            self._last_poll_completed_at = time.time()
            if conversation_key is None:
                self._status = "idle"
                continue
            self._status = "yielding"
            self._last_message_key = conversation_key
            yield RedisConversationQueueMessage(
                key=conversation_key,
                value={
                    "__redis_conversation_ready": True,
                    "conversation_key": conversation_key,
                },
                store=self._store,
            )

    async def stop(self) -> None:
        """Stop future polling and close the Redis queue store."""

        self._stopped = True
        if self._status not in {"cancelled", "recovering"}:
            self._status = "stopped"
        await self._store.close()

    def health_snapshot(self) -> dict[str, Any]:
        """Return live Redis poll status for Gateway readiness diagnostics."""

        return {
            "status": self._status,
            "poll_timeout_seconds": self._poll_timeout_seconds,
            "command_timeout_seconds": getattr(
                self._store,
                "_command_timeout_seconds",
                None,
            ),
            "last_poll_started_at": self._last_poll_started_at,
            "last_poll_completed_at": self._last_poll_completed_at,
            "last_error": self._last_error,
            "last_message_key": self._last_message_key,
            "poll_count": self._poll_count,
        }

    def _error_sleep_seconds(self) -> float:
        """Return bounded backoff after a failed Redis poll to avoid tight retry loops."""

        return min(1.0, max(0.05, float(self._poll_timeout_seconds)))
