"""Redis-backed FIFO store for Gateway session mailboxes."""

from __future__ import annotations

import json
import logging
from typing import Any

from orange_gateway.session_mailbox.models import (
    MAILBOX_SEND_DELIVERED,
    MAILBOX_SEND_RECIPIENT_INACTIVE,
    MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
    SessionMail,
    SessionMailboxSendStatus,
)

logger = logging.getLogger("orange_gateway.session_mailbox")

_SEND_SCRIPT = """
local owner_index_key = KEYS[1]
local queue_key = KEYS[2]
local max_messages = tonumber(ARGV[1])
local payload = ARGV[2]

local owners = redis.call("SMEMBERS", owner_index_key)
for _, owner_key in ipairs(owners) do
    if redis.call("EXISTS", owner_key) == 0 then
        redis.call("SREM", owner_index_key, owner_key)
    end
end

if redis.call("SCARD", owner_index_key) == 0 then
    return "recipient_inactive"
end
if redis.call("LLEN", queue_key) >= max_messages then
    return "recipient_queue_full"
end
redis.call("RPUSH", queue_key, payload)
return "delivered"
"""

_ACTIVATE_SCRIPT = """
local owner_key = KEYS[1]
local owner_index_key = KEYS[2]
local owner_id = ARGV[1]
local owner_ttl_seconds = tonumber(ARGV[2])
local owner_index_ttl_seconds = tonumber(ARGV[3])

redis.call("SET", owner_key, owner_id, "EX", owner_ttl_seconds)
redis.call("SADD", owner_index_key, owner_key)
redis.call("EXPIRE", owner_index_key, owner_index_ttl_seconds)
return 1
"""

_REFRESH_SCRIPT = """
local owner_key = KEYS[1]
local owner_index_key = KEYS[2]
local owner_id = ARGV[1]
local owner_ttl_seconds = tonumber(ARGV[2])
local owner_index_ttl_seconds = tonumber(ARGV[3])

if redis.call("GET", owner_key) ~= owner_id then
    return 0
end
redis.call("EXPIRE", owner_key, owner_ttl_seconds)
redis.call("SADD", owner_index_key, owner_key)
redis.call("EXPIRE", owner_index_key, owner_index_ttl_seconds)
return 1
"""

_RELEASE_SCRIPT = """
local owner_index_key = KEYS[1]
local owner_key = KEYS[2]
local queue_key = KEYS[3]

redis.call("DEL", owner_key)
redis.call("SREM", owner_index_key, owner_key)
local owners = redis.call("SMEMBERS", owner_index_key)
for _, existing_owner_key in ipairs(owners) do
    if redis.call("EXISTS", existing_owner_key) == 0 then
        redis.call("SREM", owner_index_key, existing_owner_key)
    end
end

if redis.call("SCARD", owner_index_key) > 0 then
    return 0
end

local discarded = redis.call("LLEN", queue_key)
redis.call("DEL", queue_key, owner_index_key)
return discarded
"""

_CLEANUP_SCRIPT = """
local owner_index_key = KEYS[1]
local queue_key = KEYS[2]

local owners = redis.call("SMEMBERS", owner_index_key)
for _, owner_key in ipairs(owners) do
    if redis.call("EXISTS", owner_key) == 0 then
        redis.call("SREM", owner_index_key, owner_key)
    end
end

if redis.call("SCARD", owner_index_key) > 0 then
    return 0
end

local discarded = redis.call("LLEN", queue_key)
if discarded > 0 then
    redis.call("DEL", queue_key)
end
redis.call("DEL", owner_index_key)
return discarded
"""


class RedisSessionMailboxStore:
    """Persist per-session mailbox queues and online owner markers in Redis."""

    def __init__(
        self,
        client: Any,
        *,
        blocking_client: Any | None = None,
        owner_id: str,
        key_prefix: str,
        queue_max_messages: int,
        owner_ttl_seconds: int,
    ) -> None:
        """Store Redis connection details and mailbox limits."""

        self._client = client
        self._blocking_client = blocking_client if blocking_client is not None else client
        self._owner_id = owner_id.strip()
        self._key_prefix = key_prefix.strip().rstrip(":")
        self._queue_max_messages = queue_max_messages
        self._owner_ttl_seconds = owner_ttl_seconds
        self._owner_index_ttl_seconds = owner_ttl_seconds * 2
        if not self._owner_id:
            raise ValueError("owner_id must not be empty.")
        if not self._key_prefix:
            raise ValueError("key_prefix must not be empty.")
        if queue_max_messages < 1:
            raise ValueError("queue_max_messages must be at least 1.")
        if owner_ttl_seconds < 1:
            raise ValueError("owner_ttl_seconds must be at least 1.")

    @classmethod
    def from_config(cls, config: Any, *, owner_id: str) -> RedisSessionMailboxStore:
        """Build a mailbox store from Gateway session mailbox Redis settings."""

        try:
            import redis.asyncio as async_redis
        except ImportError as exc:
            raise RuntimeError("redis is required for session mailbox.") from exc

        kwargs: dict[str, Any] = {
            "host": config.redis.host,
            "port": config.redis.port,
            "db": config.redis.db,
            "decode_responses": True,
            "max_connections": config.redis.max_connections,
        }
        if config.redis.username is not None:
            kwargs["username"] = config.redis.username
        if config.redis.password is not None:
            kwargs["password"] = config.redis.password.get_secret_value()
        blocking_kwargs = dict(kwargs)
        blocking_kwargs["max_connections"] = config.redis.blocking_max_connections
        return cls(
            async_redis.Redis(**kwargs),
            blocking_client=async_redis.Redis(**blocking_kwargs),
            owner_id=owner_id,
            key_prefix=config.key_prefix,
            queue_max_messages=config.queue_max_messages,
            owner_ttl_seconds=config.owner_ttl_seconds,
        )

    async def activate(self, *, user_id: str, session_id: str) -> None:
        """Atomically create or refresh this process lease and owner index TTL."""

        owner_key = self._owner_key(user_id, session_id)
        await self._client.eval(
            _ACTIVATE_SCRIPT,
            2,
            owner_key,
            self._owner_index_key(user_id, session_id),
            self._owner_id,
            self._owner_ttl_seconds,
            self._owner_index_ttl_seconds,
        )

    async def refresh(self, *, user_id: str, session_id: str) -> bool:
        """Atomically refresh this process lease only when the owner value matches."""

        owner_key = self._owner_key(user_id, session_id)
        refreshed = await self._client.eval(
            _REFRESH_SCRIPT,
            2,
            owner_key,
            self._owner_index_key(user_id, session_id),
            self._owner_id,
            self._owner_ttl_seconds,
            self._owner_index_ttl_seconds,
        )
        return bool(int(refreshed))

    async def has_owner(self, *, user_id: str, session_id: str) -> bool:
        """Return whether at least one unexpired process lease owns the mailbox."""

        owner_index_key = self._owner_index_key(user_id, session_id)
        owner_keys = await self._client.smembers(owner_index_key)
        active_found = False
        for raw_owner_key in owner_keys:
            owner_key = self._decode(raw_owner_key)
            if owner_key is None:
                continue
            if await self._client.exists(owner_key):
                active_found = True
                continue
            await self._client.srem(owner_index_key, owner_key)
        return active_found

    async def send(self, mail: SessionMail) -> SessionMailboxSendStatus:
        """Atomically append mail only when recipient has an owner and capacity."""

        owner_index_key = self._owner_index_key(
            mail.recipient_user_id,
            mail.recipient_session_id,
        )
        queue_key = self._queue_key(mail.recipient_user_id, mail.recipient_session_id)
        payload = mail.model_dump_json()
        result = await self._client.eval(
            _SEND_SCRIPT,
            2,
            owner_index_key,
            queue_key,
            self._queue_max_messages,
            payload,
        )
        return self._decode_send_status(result)

    async def receive(
        self,
        *,
        user_id: str,
        session_id: str,
        max_count: int,
        timeout_seconds: float,
    ) -> list[SessionMail]:
        """Pop up to max_count messages in FIFO order, blocking for the first item only."""

        if max_count < 1:
            raise ValueError("max_count must be at least 1.")
        queue_key = self._queue_key(user_id, session_id)
        values: list[str] = []
        first = await self._pop_first(queue_key, timeout_seconds=timeout_seconds)
        if first is None:
            return []
        values.append(first)
        while len(values) < max_count:
            value = await self._client.lpop(queue_key)
            decoded = self._decode(value)
            if decoded is None:
                break
            values.append(decoded)
        return [SessionMail.model_validate_json(value) for value in values]

    async def release(self, *, user_id: str, session_id: str) -> int:
        """Release this process lease and discard the queue only if it is last."""

        owner_index_key = self._owner_index_key(user_id, session_id)
        owner_key = self._owner_key(user_id, session_id)
        queue_key = self._queue_key(user_id, session_id)
        discarded = int(
            await self._client.eval(
                _RELEASE_SCRIPT,
                3,
                owner_index_key,
                owner_key,
                queue_key,
            )
        )
        if discarded:
            logger.warning(
                "gateway.session_mailbox.discarded user_id=%s session_id=%s count=%s",
                user_id,
                session_id,
                discarded,
            )
        return discarded

    async def cleanup_expired_owner(self, *, user_id: str, session_id: str) -> int:
        """Atomically delete orphaned queue data when all owner leases expired."""

        owner_index_key = self._owner_index_key(user_id, session_id)
        queue_key = self._queue_key(user_id, session_id)
        discarded = int(
            await self._client.eval(
                _CLEANUP_SCRIPT,
                2,
                owner_index_key,
                queue_key,
            )
        )
        if discarded:
            logger.warning(
                "gateway.session_mailbox.orphan_discarded user_id=%s session_id=%s count=%s",
                user_id,
                session_id,
                discarded,
            )
        return discarded

    async def close(self) -> None:
        """Close the normal and blocking Redis clients when supported."""

        close = getattr(self._client, "aclose", None)
        if close is not None:
            await close()
        if self._blocking_client is self._client:
            return
        blocking_close = getattr(self._blocking_client, "aclose", None)
        if blocking_close is not None:
            await blocking_close()

    async def _pop_first(self, queue_key: str, *, timeout_seconds: float) -> str | None:
        """Pop the first queue item with optional BLPOP timeout semantics."""

        if timeout_seconds <= 0:
            return self._decode(await self._client.lpop(queue_key))
        value = await self._blocking_client.blpop(queue_key, timeout=timeout_seconds)
        if value is None:
            return None
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return self._decode(value[1])
        return self._decode(value)

    def _owner_key(self, user_id: str, session_id: str) -> str:
        """Return this process lease key for a session mailbox owner."""

        return (
            f"{self._key_prefix}:owner:{self._key_part(user_id)}:"
            f"{self._key_part(session_id)}:"
            f"{self._key_part(self._owner_id)}"
        )

    def _owner_index_key(self, user_id: str, session_id: str) -> str:
        """Return the Redis set key that indexes per-process owner leases."""

        return f"{self._key_prefix}:owners:{self._key_part(user_id)}:{self._key_part(session_id)}"

    def _queue_key(self, user_id: str, session_id: str) -> str:
        """Return the Redis list key storing queued mail for a session."""

        return f"{self._key_prefix}:queue:{self._key_part(user_id)}:{self._key_part(session_id)}"

    def _key_part(self, value: str) -> str:
        """Encode arbitrary identity text into a stable Redis key segment."""

        return json.dumps(value.strip(), ensure_ascii=False, separators=(",", ":"))

    def _decode(self, value: Any) -> str | None:
        """Decode Redis bytes or strings into a nullable text value."""

        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    def _decode_send_status(self, value: Any) -> SessionMailboxSendStatus:
        """Decode and validate the Redis Lua delivery status string."""

        status = self._decode(value)
        if status in {
            MAILBOX_SEND_DELIVERED,
            MAILBOX_SEND_RECIPIENT_INACTIVE,
            MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
        }:
            return status
        raise RuntimeError(f"Unexpected mailbox send status: {status!r}")
