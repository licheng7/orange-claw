from __future__ import annotations

import asyncio
import threading
import time
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from orange_gateway import GatewayConfig, create_app
from orange_gateway.session_mailbox import (
    ERROR_NOTIFICATION_MESSAGE_TYPE,
    MAILBOX_SEND_DELIVERED,
    MAILBOX_SEND_RECIPIENT_INACTIVE,
    MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
    SessionMail,
    SessionMailboxAckRequest,
    SessionMailboxLifecycleRunner,
)
from orange_gateway.session_mailbox.mongo_store import MongoSessionMailboxStore
from orange_gateway.session_mailbox.redis_store import RedisSessionMailboxStore
from orange_gateway.websocket_manager import ConnectionManager
from orange_gateway.session_store import ACTIVE_SESSION_STATUS


class FakeRedisListClient:
    """Redis async client test double for mailbox list and owner operations."""

    def __init__(self) -> None:
        """Initialize empty Redis-like value and list stores."""

        self.values: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.expirations: dict[str, float] = {}
        self.blpop_calls: list[str] = []

    async def set(self, key: str, value: str, *, ex: int) -> None:
        """Set a string value with a simulated expiration timestamp."""

        self.values[key] = value
        self.expirations[key] = time.monotonic() + ex

    async def get(self, key: str) -> str | None:
        """Return a value unless its simulated TTL has expired."""

        if key in self.expirations and self.expirations[key] <= time.monotonic():
            self.values.pop(key, None)
            self.expirations.pop(key, None)
        return self.values.get(key)

    async def expire(self, key: str, ttl: int) -> bool:
        """Refresh a simulated key TTL when the key exists."""

        if not await self.exists(key):
            return False
        self.expirations[key] = time.monotonic() + ttl
        return True

    async def exists(self, key: str) -> int:
        """Return whether a simulated Redis key currently exists."""

        await self.get(key)
        return int(key in self.values or key in self.lists or key in self.sets)

    async def sadd(self, key: str, *values: str) -> int:
        """Add values to a simulated Redis set and return the new value count."""

        target = self.sets.setdefault(key, set())
        before = len(target)
        target.update(values)
        return len(target) - before

    async def ttl(self, key: str) -> int:
        """Return a coarse simulated TTL for keys with expirations."""

        if key not in self.expirations:
            return -1 if await self.exists(key) else -2
        remaining = int(self.expirations[key] - time.monotonic())
        if remaining < 0:
            await self.exists(key)
            return -2
        return remaining

    async def smembers(self, key: str) -> set[str]:
        """Return a copy of simulated Redis set members."""

        return set(self.sets.get(key, set()))

    async def srem(self, key: str, *values: str) -> int:
        """Remove values from a simulated Redis set."""

        target = self.sets.get(key)
        if target is None:
            return 0
        removed = 0
        for value in values:
            if value in target:
                target.remove(value)
                removed += 1
        if not target:
            self.sets.pop(key, None)
        return removed

    async def llen(self, key: str) -> int:
        """Return the simulated Redis list length."""

        return len(self.lists.get(key, []))

    async def rpush(self, key: str, value: str) -> int:
        """Append a value to the simulated Redis list."""

        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def lpop(self, key: str) -> str | None:
        """Pop a value from the simulated Redis list head."""

        values = self.lists.get(key, [])
        if not values:
            return None
        return values.pop(0)

    async def blpop(self, key: str, *, timeout: float) -> tuple[str, str] | None:
        """Poll briefly to simulate BLPOP timeout behavior."""

        self.blpop_calls.append(key)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = await self.lpop(key)
            if value is not None:
                return key, value
            await asyncio.sleep(0.001)
        return None

    async def delete(self, *keys: str) -> int:
        """Delete simulated string and list keys and return removed key count."""

        removed = 0
        for key in keys:
            if key in self.values:
                removed += 1
                self.values.pop(key, None)
                self.expirations.pop(key, None)
            if key in self.lists:
                removed += 1
                self.lists.pop(key, None)
            if key in self.sets:
                removed += 1
                self.sets.pop(key, None)
        return removed

    async def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object:
        """Route Redis Lua calls to deterministic fake atomic operations."""

        keys = [str(value) for value in keys_and_args[:numkeys]]
        args = [str(value) for value in keys_and_args[numkeys:]]
        if "recipient_queue_full" in script:
            return await self._eval_send(keys, args)
        if "owner_index_ttl_seconds" in script and 'redis.call("SET"' in script:
            return await self._eval_activate(keys, args)
        if "owner_index_ttl_seconds" in script and 'redis.call("GET"' in script:
            return await self._eval_refresh(keys, args)
        if numkeys == 3:
            return await self._eval_release(keys)
        return await self._eval_cleanup(keys)

    async def _eval_activate(self, keys: list[str], args: list[str]) -> int:
        """Simulate atomic owner activation and owner index TTL refresh."""

        owner_key, owner_index_key = keys
        owner_id = args[0]
        owner_ttl_seconds = int(args[1])
        owner_index_ttl_seconds = int(args[2])
        await self.set(owner_key, owner_id, ex=owner_ttl_seconds)
        await self.sadd(owner_index_key, owner_key)
        self.expirations[owner_index_key] = time.monotonic() + owner_index_ttl_seconds
        return 1

    async def _eval_refresh(self, keys: list[str], args: list[str]) -> int:
        """Simulate atomic owner refresh when the stored owner ID still matches."""

        owner_key, owner_index_key = keys
        owner_id = args[0]
        owner_ttl_seconds = int(args[1])
        owner_index_ttl_seconds = int(args[2])
        if await self.get(owner_key) != owner_id:
            return 0
        await self.expire(owner_key, owner_ttl_seconds)
        await self.sadd(owner_index_key, owner_key)
        self.expirations[owner_index_key] = time.monotonic() + owner_index_ttl_seconds
        return 1

    async def _eval_send(self, keys: list[str], args: list[str]) -> str:
        """Simulate the send Lua script's owner, capacity, and append checks."""

        owner_index_key, queue_key = keys
        max_messages = int(args[0])
        payload = args[1]
        await self._prune_owner_index(owner_index_key)
        if not self.sets.get(owner_index_key):
            return MAILBOX_SEND_RECIPIENT_INACTIVE
        if await self.llen(queue_key) >= max_messages:
            return MAILBOX_SEND_RECIPIENT_QUEUE_FULL
        await self.rpush(queue_key, payload)
        return MAILBOX_SEND_DELIVERED

    async def _eval_release(self, keys: list[str]) -> int:
        """Simulate the release Lua script for one owner lease."""

        owner_index_key, owner_key, queue_key = keys
        await self.delete(owner_key)
        await self.srem(owner_index_key, owner_key)
        await self._prune_owner_index(owner_index_key)
        if self.sets.get(owner_index_key):
            return 0
        discarded = await self.llen(queue_key)
        await self.delete(queue_key, owner_index_key)
        return discarded

    async def _eval_cleanup(self, keys: list[str]) -> int:
        """Simulate orphan queue cleanup after all owner leases expire."""

        owner_index_key, queue_key = keys
        await self._prune_owner_index(owner_index_key)
        if self.sets.get(owner_index_key):
            return 0
        discarded = await self.llen(queue_key)
        if discarded:
            await self.delete(queue_key)
        await self.delete(owner_index_key)
        return discarded

    async def _prune_owner_index(self, owner_index_key: str) -> None:
        """Remove expired owner lease keys from one simulated owner index."""

        for owner_key in list(self.sets.get(owner_index_key, set())):
            if not await self.exists(owner_key):
                await self.srem(owner_index_key, owner_key)


class FakeSessionStore:
    """Session store fake exposing active session documents to Gateway tests."""

    def __init__(self) -> None:
        """Initialize an empty active-session map."""

        self.sessions: dict[str, dict[str, str]] = {}
        self.users: dict[str, dict[str, Any]] = {}

    def get_session(self, *, session_id: str) -> dict[str, str] | None:
        """Return one fake session document by ID."""

        return self.sessions.get(session_id)

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """Return one fake user document by ID."""

        return self.users.get(user_id)

    def list_active_sessions_for_user(self, *, user_id: str) -> list[dict[str, str]]:
        """Return the fake active sessions for one user."""

        return [
            session
            for session in self.sessions.values()
            if session.get("user_id") == user_id and session.get("status") == ACTIVE_SESSION_STATUS
        ]

    def list_users_by_name(self, user_name: str) -> list[dict[str, Any]]:
        """Return fake users whose onboarding user name matches exactly."""

        normalized = "".join(user_name.split())
        users = []
        for user in self.users.values():
            onboarding_data = user.get("onboarding_data")
            if isinstance(onboarding_data, dict):
                name = onboarding_data.get("user_name")
                if isinstance(name, str) and "".join(name.split()) == normalized:
                    users.append(user)
        return users


class FakeMailboxStore:
    """Mailbox fake for HTTP and WebSocket lifecycle assertions."""

    def __init__(self, *, queue_max_messages: int = 100) -> None:
        """Initialize owner and message queues with an optional capacity."""

        self.owners: set[tuple[str, str]] = set()
        self.queues: dict[tuple[str, str], list[SessionMail]] = {}
        self.queue_max_messages = queue_max_messages
        self.forced_send_statuses: dict[tuple[str, str], str] = {}
        self.releases: list[tuple[str, str]] = []
        self.activations: list[tuple[str, str]] = []

    async def activate(self, *, user_id: str, session_id: str) -> None:
        """Mark a session mailbox active."""

        key = (user_id, session_id)
        self.owners.add(key)
        self.activations.append(key)

    async def has_owner(self, *, user_id: str, session_id: str) -> bool:
        """Return whether the fake mailbox owner exists."""

        return (user_id, session_id) in self.owners

    async def refresh(self, *, user_id: str, session_id: str) -> bool:
        """Keep a fake owner active when it already exists."""

        return (user_id, session_id) in self.owners

    async def send(self, mail: SessionMail) -> str:
        """Append mail to a fake queue and return the Redis-like send status."""

        key = (mail.recipient_user_id, mail.recipient_session_id)
        forced_status = self.forced_send_statuses.get(key)
        if forced_status is not None:
            return forced_status
        queue = self.queues.setdefault(key, [])
        if len(queue) >= self.queue_max_messages:
            return MAILBOX_SEND_RECIPIENT_QUEUE_FULL
        queue.append(mail)
        return MAILBOX_SEND_DELIVERED

    async def receive(
        self,
        *,
        user_id: str,
        session_id: str,
        max_count: int,
        timeout_seconds: float,
    ) -> list[SessionMail]:
        """Return up to max_count queued fake messages in FIFO order."""

        queue = self.queues.setdefault((user_id, session_id), [])
        result = queue[:max_count]
        del queue[:max_count]
        return result

    async def release(self, *, user_id: str, session_id: str) -> int:
        """Remove owner and queued fake mail for a session."""

        key = (user_id, session_id)
        self.releases.append(key)
        self.owners.discard(key)
        return len(self.queues.pop(key, []))

    async def cleanup_expired_owner(self, *, user_id: str, session_id: str) -> int:
        """Return zero because fake owners have no independent TTL indexes."""

        return 0


class FakeMongoUpdateResult:
    """Minimal update result used by Mongo mailbox store tests."""

    def __init__(
        self,
        *,
        matched_count: int = 0,
        modified_count: int = 0,
        deleted_count: int = 0,
    ) -> None:
        """Store fake PyMongo counts."""

        self.matched_count = matched_count
        self.modified_count = modified_count
        self.deleted_count = deleted_count


class FakeMongoCollection:
    """Tiny in-memory collection fake with basic Mongo filter/update semantics."""

    def __init__(self) -> None:
        """Initialize empty documents and captured indexes."""

        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        """Record requested indexes without enforcing them."""

        self.indexes.append({"keys": keys, **kwargs})
        return str(kwargs.get("name", len(self.indexes)))

    def find_one(
        self,
        filter_query: dict[str, Any],
        projection: dict[str, int] | None = None,
        **_: Any,
    ) -> dict[str, Any] | None:
        """Return the first matching document."""

        with self.lock:
            for document in self.documents:
                if _mongo_matches(document, filter_query):
                    return _mongo_project(document, projection)
        return None

    def insert_one(self, document: dict[str, Any], **_: Any) -> SimpleNamespace:
        """Insert one document and return a minimal result object."""

        with self.lock:
            self.documents.append(deepcopy(document))
            return SimpleNamespace(inserted_id=str(len(self.documents)))

    def update_one(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
        **_: Any,
    ) -> FakeMongoUpdateResult:
        """Apply one update to the first matching document."""

        with self.lock:
            for document in self.documents:
                if _mongo_matches(document, filter_query):
                    _mongo_apply_update(document, update, inserting=False)
                    return FakeMongoUpdateResult(matched_count=1, modified_count=1)
            if not upsert:
                return FakeMongoUpdateResult()
            new_document = {
                key: deepcopy(value)
                for key, value in filter_query.items()
                if not key.startswith("$") and not isinstance(value, dict)
            }
            _mongo_apply_update(new_document, update, inserting=True)
            self.documents.append(new_document)
            return FakeMongoUpdateResult(matched_count=1, modified_count=1)

    def update_many(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        **_: Any,
    ) -> FakeMongoUpdateResult:
        """Apply one update to every matching document."""

        modified = 0
        with self.lock:
            for document in self.documents:
                if _mongo_matches(document, filter_query):
                    _mongo_apply_update(document, update, inserting=False)
                    modified += 1
        return FakeMongoUpdateResult(modified_count=modified)

    def delete_one(self, filter_query: dict[str, Any], **_: Any) -> FakeMongoUpdateResult:
        """Delete the first matching document."""

        with self.lock:
            for index, document in enumerate(self.documents):
                if _mongo_matches(document, filter_query):
                    self.documents.pop(index)
                    return FakeMongoUpdateResult(deleted_count=1)
        return FakeMongoUpdateResult()

    def delete_many(self, filter_query: dict[str, Any], **_: Any) -> FakeMongoUpdateResult:
        """Delete all matching documents."""

        deleted = 0
        with self.lock:
            kept: list[dict[str, Any]] = []
            for document in self.documents:
                if _mongo_matches(document, filter_query):
                    deleted += 1
                else:
                    kept.append(document)
            self.documents = kept
        return FakeMongoUpdateResult(deleted_count=deleted)

    def count_documents(self, filter_query: dict[str, Any], **_: Any) -> int:
        """Count documents matching the supported filter subset."""

        with self.lock:
            return sum(1 for document in self.documents if _mongo_matches(document, filter_query))

    def find_one_and_update(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        sort: list[tuple[str, int]] | None = None,
        return_document: Any = None,
        **_: Any,
    ) -> dict[str, Any] | None:
        """Find one matching document, update it, and return the updated copy."""

        _ = return_document
        with self.lock:
            matches = [
                (index, document)
                for index, document in enumerate(self.documents)
                if _mongo_matches(document, filter_query)
            ]
            if not matches:
                return None
            if sort:
                matches.sort(
                    key=lambda item: tuple(item[1].get(field) for field, _direction in sort)
                )
            index, document = matches[0]
            _mongo_apply_update(self.documents[index], update, inserting=False)
            return deepcopy(self.documents[index])


def _mongo_matches(document: dict[str, Any], filter_query: dict[str, Any]) -> bool:
    """Return whether a fake Mongo document satisfies the supported filter subset."""

    for key, expected in filter_query.items():
        if key == "$or":
            if not any(_mongo_matches(document, item) for item in expected):
                return False
            continue
        if isinstance(expected, dict):
            actual = document.get(key)
            if "$lt" in expected and not (actual is not None and actual < expected["$lt"]):
                return False
            if "$lte" in expected and not (actual is not None and actual <= expected["$lte"]):
                return False
            if "$gt" in expected and not (actual is not None and actual > expected["$gt"]):
                return False
            if "$exists" in expected and (key in document) is not bool(expected["$exists"]):
                return False
            if "$in" in expected and actual not in expected["$in"]:
                return False
            continue
        if document.get(key) != expected:
            return False
    return True


def _mongo_apply_update(
    document: dict[str, Any],
    update: dict[str, Any],
    *,
    inserting: bool,
) -> None:
    """Apply the Mongo update operators used by mailbox store tests."""

    for operator, values in update.items():
        if operator == "$set":
            document.update(deepcopy(values))
        elif operator == "$setOnInsert" and inserting:
            document.update(deepcopy(values))
        elif operator == "$inc":
            for field, amount in values.items():
                document[field] = int(document.get(field) or 0) + int(amount)


def _mongo_project(document: dict[str, Any], projection: dict[str, int] | None) -> dict[str, Any]:
    """Apply a tiny projection subset to a fake Mongo document."""

    if projection is None:
        return deepcopy(document)
    fields = {field for field, enabled in projection.items() if enabled}
    return {field: deepcopy(document[field]) for field in fields if field in document}


class FakeWebSocket:
    """Minimal hashable WebSocket stand-in for ConnectionManager tests."""


def _enabled_config() -> GatewayConfig:
    """Return Gateway config with session mailbox enabled and short receive limits."""

    config = GatewayConfig(agent_url="http://agent.test")
    config.session_mailbox.enabled = True
    config.session_mailbox.receive_max_count = 5
    config.session_mailbox.receive_max_timeout_seconds = 1
    return config


def _enabled_mailbox_config(**updates: object) -> GatewayConfig:
    """Return enabled mailbox config with selected mailbox overrides applied."""

    config = _enabled_config()
    for name, value in updates.items():
        setattr(config.session_mailbox, name, value)
    return config


def _active_session(user_id: str, session_id: str) -> dict[str, str]:
    """Build an active session document used by fake stores."""

    return {"user_id": user_id, "session_id": session_id, "status": "active"}


def test_session_mail_rejects_blank_identity_and_unknown_type() -> None:
    """Verify SessionMail enforces identity and message_type constraints."""

    with pytest.raises(ValueError):
        SessionMail(
            sender_user_id=" ",
            sender_session_id="sender-session",
            recipient_user_id="recipient",
            recipient_session_id="recipient-session",
            body={"content": "hello"},
        )
    with pytest.raises(ValueError):
        SessionMail(
            sender_user_id="sender",
            sender_session_id="sender-session",
            recipient_user_id="recipient",
            recipient_session_id="recipient-session",
            body={"content": "hello"},
            message_type="unsupported",  # type: ignore[arg-type]
        )


def test_redis_session_mailbox_store_consumes_fifo_batches_and_rejects_full_queue() -> None:
    """Verify Redis mailbox FIFO ordering, batch receive, and full-queue behavior."""

    redis_client = FakeRedisListClient()
    store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=2,
        owner_ttl_seconds=30,
    )

    async def run_test() -> tuple[list[str], str]:
        """Send three messages and receive the accepted batch in order."""

        await store.activate(user_id="recipient", session_id="recipient-session")
        first = SessionMail(
            message_id="first",
            sender_user_id="sender",
            sender_session_id="sender-session",
            recipient_user_id="recipient",
            recipient_session_id="recipient-session",
            body={"index": 1},
        )
        second = first.model_copy(update={"message_id": "second", "body": {"index": 2}})
        third = first.model_copy(update={"message_id": "third", "body": {"index": 3}})
        assert await store.send(first) == MAILBOX_SEND_DELIVERED
        assert await store.send(second) == MAILBOX_SEND_DELIVERED
        third_status = await store.send(third)
        messages = await store.receive(
            user_id="recipient",
            session_id="recipient-session",
            max_count=2,
            timeout_seconds=0,
        )
        return [message.message_id for message in messages], third_status

    assert asyncio.run(run_test()) == (
        ["first", "second"],
        MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
    )


def test_redis_session_mailbox_activate_writes_owner_index_and_ttl() -> None:
    """Verify activation atomically writes owner key, owner index, and index TTL."""

    redis_client = FakeRedisListClient()
    store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=2,
        owner_ttl_seconds=30,
    )

    async def run_test() -> tuple[str | None, bool, int]:
        """Activate one owner and inspect the fake Redis key state."""

        await store.activate(user_id="recipient", session_id="recipient-session")
        owner_key = store._owner_key("recipient", "recipient-session")  # noqa: SLF001
        owner_index_key = store._owner_index_key(  # noqa: SLF001
            "recipient",
            "recipient-session",
        )
        return (
            await redis_client.get(owner_key),
            owner_key in await redis_client.smembers(owner_index_key),
            await redis_client.ttl(owner_index_key),
        )

    owner, indexed, ttl = asyncio.run(run_test())
    assert owner == "gateway-1"
    assert indexed is True
    assert 0 < ttl <= 60


def test_redis_session_mailbox_receive_uses_blocking_client_for_blpop() -> None:
    """Verify blocking receives use the dedicated Redis client."""

    redis_client = FakeRedisListClient()
    blocking_client = FakeRedisListClient()
    store = RedisSessionMailboxStore(
        redis_client,
        blocking_client=blocking_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=2,
        owner_ttl_seconds=30,
    )

    async def run_test() -> tuple[int, int]:
        """Run one blocking receive and return BLPOP call counts per client."""

        await store.receive(
            user_id="recipient",
            session_id="recipient-session",
            max_count=1,
            timeout_seconds=0.001,
        )
        return len(redis_client.blpop_calls), len(blocking_client.blpop_calls)

    assert asyncio.run(run_test()) == (0, 1)


def test_redis_session_mailbox_send_rejects_inactive_recipient_without_orphan_queue() -> None:
    """Verify atomic send refuses inactive recipients without creating a queue."""

    redis_client = FakeRedisListClient()
    store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=2,
        owner_ttl_seconds=30,
    )

    async def run_test() -> tuple[str, int]:
        """Attempt delivery without an owner and return status plus queue count."""

        status = await store.send(
            SessionMail(
                sender_user_id="sender",
                sender_session_id="sender-session",
                recipient_user_id="recipient",
                recipient_session_id="recipient-session",
                body={"content": "hello"},
            )
        )
        queue_key = store._queue_key("recipient", "recipient-session")  # noqa: SLF001
        return status, await redis_client.llen(queue_key)

    assert asyncio.run(run_test()) == (MAILBOX_SEND_RECIPIENT_INACTIVE, 0)


def test_redis_session_mailbox_release_discards_queued_messages(caplog) -> None:  # noqa: ANN001
    """Verify release deletes queued messages and logs the discarded count."""

    redis_client = FakeRedisListClient()
    store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=5,
        owner_ttl_seconds=30,
    )

    async def run_test() -> int:
        """Activate a mailbox, queue one message, and release it."""

        await store.activate(user_id="recipient", session_id="recipient-session")
        await store.send(
            SessionMail(
                sender_user_id="sender",
                sender_session_id="sender-session",
                recipient_user_id="recipient",
                recipient_session_id="recipient-session",
                body={"content": "hello"},
            )
        )
        return await store.release(user_id="recipient", session_id="recipient-session")

    with caplog.at_level("WARNING", logger="orange_gateway.session_mailbox"):
        assert asyncio.run(run_test()) == 1
    assert "gateway.session_mailbox.discarded" in caplog.text
    assert "count=1" in caplog.text


def test_redis_session_mailbox_release_keeps_queue_until_last_owner() -> None:
    """Verify releasing one of multiple Gateway owners keeps the mailbox active."""

    redis_client = FakeRedisListClient()
    first_store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=5,
        owner_ttl_seconds=30,
    )
    second_store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-2",
        key_prefix="test:mailbox",
        queue_max_messages=5,
        owner_ttl_seconds=30,
    )

    async def run_test() -> tuple[int, bool, list[str], int, bool]:
        """Activate two owners, release them in order, and observe queue state."""

        await first_store.activate(user_id="recipient", session_id="recipient-session")
        await second_store.activate(user_id="recipient", session_id="recipient-session")
        await first_store.send(
            SessionMail(
                sender_user_id="sender",
                sender_session_id="sender-session",
                recipient_user_id="recipient",
                recipient_session_id="recipient-session",
                body={"content": "hello"},
            )
        )
        first_discarded = await first_store.release(
            user_id="recipient",
            session_id="recipient-session",
        )
        still_active = await second_store.has_owner(
            user_id="recipient",
            session_id="recipient-session",
        )
        messages = await second_store.receive(
            user_id="recipient",
            session_id="recipient-session",
            max_count=1,
            timeout_seconds=0,
        )
        await first_store.send(
            SessionMail(
                sender_user_id="sender",
                sender_session_id="sender-session",
                recipient_user_id="recipient",
                recipient_session_id="recipient-session",
                body={"content": "bye"},
            )
        )
        second_discarded = await second_store.release(
            user_id="recipient",
            session_id="recipient-session",
        )
        inactive = await first_store.has_owner(
            user_id="recipient",
            session_id="recipient-session",
        )
        return (
            first_discarded,
            still_active,
            [message.body["content"] for message in messages],
            second_discarded,
            inactive,
        )

    assert asyncio.run(run_test()) == (0, True, ["hello"], 1, False)


def test_redis_session_mailbox_refresh_only_extends_current_owner() -> None:
    """Verify refresh touches this store's owner lease without reviving another."""

    redis_client = FakeRedisListClient()
    first_store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=5,
        owner_ttl_seconds=30,
    )
    second_store = RedisSessionMailboxStore(
        redis_client,
        owner_id="gateway-2",
        key_prefix="test:mailbox",
        queue_max_messages=5,
        owner_ttl_seconds=30,
    )

    async def run_test() -> tuple[bool, bool, bool]:
        """Expire one owner lease, then refresh the remaining lease."""

        await first_store.activate(user_id="recipient", session_id="recipient-session")
        await second_store.activate(user_id="recipient", session_id="recipient-session")
        await redis_client.delete(
            first_store._owner_key("recipient", "recipient-session")  # noqa: SLF001
        )
        first_refreshed = await first_store.refresh(
            user_id="recipient",
            session_id="recipient-session",
        )
        second_refreshed = await second_store.refresh(
            user_id="recipient",
            session_id="recipient-session",
        )
        active = await first_store.has_owner(
            user_id="recipient",
            session_id="recipient-session",
        )
        return first_refreshed, second_refreshed, active

    assert asyncio.run(run_test()) == (False, True, True)


def test_mongo_session_mailbox_send_receive_and_ack() -> None:
    """Verify durable mailbox send, claim, and ack flow works end to end."""

    state = FakeMongoCollection()
    messages = FakeMongoCollection()
    store = MongoSessionMailboxStore(
        None,
        state,
        messages,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=2,
        owner_ttl_seconds=30,
        claim_visibility_timeout_seconds=60,
        acked_message_retention_seconds=120,
    )

    async def run_test() -> tuple[str, list[str], int, int]:
        """Send two messages, claim them, and acknowledge both claim tokens."""

        await store.activate(user_id="recipient", session_id="recipient-session")
        first = SessionMail(
            message_id="first",
            sender_user_id="sender",
            sender_session_id="sender-session",
            recipient_user_id="recipient",
            recipient_session_id="recipient-session",
            body={"index": 1},
        )
        second = first.model_copy(update={"message_id": "second", "body": {"index": 2}})
        third = first.model_copy(update={"message_id": "third", "body": {"index": 3}})
        first_status = await store.send(first)
        await store.send(second)
        third_status = await store.send(third)
        assert third_status == MAILBOX_SEND_RECIPIENT_QUEUE_FULL
        messages_batch = await store.receive(
            user_id="recipient",
            session_id="recipient-session",
            max_count=2,
            timeout_seconds=0,
        )
        ack = await store.ack(
            SessionMailboxAckRequest(
                user_id="recipient",
                session_id="recipient-session",
                claim_tokens=[message.claim_token or "" for message in messages_batch],
            )
        )
        return (
            first_status,
            [message.message_id for message in messages_batch],
            ack.acked_count,
            int(third_status == MAILBOX_SEND_RECIPIENT_QUEUE_FULL),
        )

    assert asyncio.run(run_test()) == (MAILBOX_SEND_DELIVERED, ["first", "second"], 2, 1)


def test_mongo_session_mailbox_receive_claims_unique_messages_under_concurrency() -> None:
    """Verify concurrent receive calls do not claim the same durable message twice."""

    state = FakeMongoCollection()
    messages = FakeMongoCollection()
    store = MongoSessionMailboxStore(
        None,
        state,
        messages,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=10,
        owner_ttl_seconds=30,
        claim_visibility_timeout_seconds=60,
        acked_message_retention_seconds=120,
    )

    async def run_test() -> list[list[str]]:
        """Queue one mailbox message and race two receives against it."""

        await store.activate(user_id="recipient", session_id="recipient-session")
        await store.send(
            SessionMail(
                sender_user_id="sender",
                sender_session_id="sender-session",
                recipient_user_id="recipient",
                recipient_session_id="recipient-session",
                body={"content": "hello"},
            )
        )

        async def receive_once() -> list[str]:
            """Claim a batch and return its claim token ids."""

            batch = await store.receive(
                user_id="recipient",
                session_id="recipient-session",
                max_count=1,
                timeout_seconds=0,
            )
            return [message.message_id for message in batch]

        return await asyncio.gather(receive_once(), receive_once())

    claimed_batches = asyncio.run(run_test())
    flattened = [message_id for batch in claimed_batches for message_id in batch]
    assert len(flattened) == 1
    assert len(set(flattened)) == 1


def test_mongo_session_mailbox_ack_is_idempotent() -> None:
    """Verify duplicate ack calls do not decrement queue capacity twice."""

    state = FakeMongoCollection()
    messages = FakeMongoCollection()
    store = MongoSessionMailboxStore(
        None,
        state,
        messages,
        owner_id="gateway-1",
        key_prefix="test:mailbox",
        queue_max_messages=2,
        owner_ttl_seconds=30,
        claim_visibility_timeout_seconds=60,
        acked_message_retention_seconds=120,
    )

    async def run_test() -> tuple[int, int, int]:
        """Send, claim, ack twice, and inspect queue counters."""

        await store.activate(user_id="recipient", session_id="recipient-session")
        await store.send(
            SessionMail(
                sender_user_id="sender",
                sender_session_id="sender-session",
                recipient_user_id="recipient",
                recipient_session_id="recipient-session",
                body={"content": "hello"},
            )
        )
        batch = await store.receive(
            user_id="recipient",
            session_id="recipient-session",
            max_count=1,
            timeout_seconds=0,
        )
        token = batch[0].claim_token or ""
        first = await store.ack(
            SessionMailboxAckRequest(
                user_id="recipient",
                session_id="recipient-session",
                claim_tokens=[token],
            )
        )
        second = await store.ack(
            SessionMailboxAckRequest(
                user_id="recipient",
                session_id="recipient-session",
                claim_tokens=[token],
            )
        )
        state_doc = state.find_one(
            {"doc_type": "state", "mailbox_key": 'test:mailbox:"recipient":"recipient-session"'}
        )
        return first.acked_count, second.acked_count, int(state_doc.get("queued_count") or 0)

    assert asyncio.run(run_test()) == (1, 0, 0)


def test_session_mailbox_http_delivery_and_receive() -> None:
    """Verify active sender can deliver mail to active recipient and receive it."""

    session_store = FakeSessionStore()
    session_store.sessions = {
        "sender-session": _active_session("sender", "sender-session"),
        "recipient-session": _active_session("recipient", "recipient-session"),
    }
    mailbox_store = FakeMailboxStore()
    mailbox_store.owners = {("sender", "sender-session"), ("recipient", "recipient-session")}
    client = TestClient(
        create_app(
            _enabled_config(),
            session_store=session_store,
            session_mailbox_store=mailbox_store,
        )
    )

    send_response = client.post(
        "/v1/session-mailbox/messages",
        json={
            "sender_user_id": "sender",
            "sender_session_id": "sender-session",
            "recipient_user_id": "recipient",
            "recipient_session_id": "recipient-session",
            "body": {"content": "hello"},
        },
    )
    receive_response = client.post(
        "/v1/session-mailbox/receive",
        json={"user_id": "recipient", "session_id": "recipient-session", "max_count": 5},
    )

    assert send_response.status_code == 200
    assert send_response.json()["status"] == "delivered"
    assert receive_response.status_code == 200
    messages = receive_response.json()["messages"]
    assert messages[0]["body"] == {"content": "hello"}
    assert messages[0]["message_type"] == "normal"


def test_session_mailbox_http_delivers_when_recipient_inactive() -> None:
    """Verify inactive recipients do not block durable mailbox delivery."""

    session_store = FakeSessionStore()
    session_store.sessions = {
        "sender-session": _active_session("sender", "sender-session"),
    }
    mailbox_store = FakeMailboxStore()
    client = TestClient(
        create_app(
            _enabled_config(),
            session_store=session_store,
            session_mailbox_store=mailbox_store,
        )
    )

    response = client.post(
        "/v1/session-mailbox/messages",
        json={
            "sender_user_id": "sender",
            "sender_session_id": "sender-session",
            "recipient_user_id": "recipient",
            "recipient_session_id": "recipient-session",
            "body": {"content": "hello"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "delivered"
    assert mailbox_store.queues.get(("recipient", "recipient-session")) is not None


def test_session_mailbox_http_notifies_sender_when_recipient_disconnects_during_send() -> None:
    """Verify durable mailbox delivery ignores a stale recipient owner check."""

    session_store = FakeSessionStore()
    session_store.sessions = {
        "sender-session": _active_session("sender", "sender-session"),
        "recipient-session": _active_session("recipient", "recipient-session"),
    }
    mailbox_store = FakeMailboxStore()
    mailbox_store.owners = {("sender", "sender-session"), ("recipient", "recipient-session")}
    client = TestClient(
        create_app(
            _enabled_config(),
            session_store=session_store,
            session_mailbox_store=mailbox_store,
        )
    )

    response = client.post(
        "/v1/session-mailbox/messages",
        json={
            "sender_user_id": "sender",
            "sender_session_id": "sender-session",
            "recipient_user_id": "recipient",
            "recipient_session_id": "recipient-session",
            "body": {"content": "hello"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "delivered"
    assert mailbox_store.queues.get(("sender", "sender-session")) is None


def test_session_mailbox_http_notifies_sender_when_recipient_queue_full() -> None:
    """Verify recipient full status is converted to an error notification."""

    session_store = FakeSessionStore()
    session_store.sessions = {
        "sender-session": _active_session("sender", "sender-session"),
        "recipient-session": _active_session("recipient", "recipient-session"),
    }
    mailbox_store = FakeMailboxStore(queue_max_messages=1)
    mailbox_store.owners = {("sender", "sender-session"), ("recipient", "recipient-session")}
    mailbox_store.queues[("recipient", "recipient-session")] = [
        SessionMail(
            sender_user_id="sender",
            sender_session_id="sender-session",
            recipient_user_id="recipient",
            recipient_session_id="recipient-session",
            body={"content": "existing"},
        )
    ]
    client = TestClient(
        create_app(
            _enabled_config(),
            session_store=session_store,
            session_mailbox_store=mailbox_store,
        )
    )

    response = client.post(
        "/v1/session-mailbox/messages",
        json={
            "sender_user_id": "sender",
            "sender_session_id": "sender-session",
            "recipient_user_id": "recipient",
            "recipient_session_id": "recipient-session",
            "body": {"content": "hello"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "error_notified"
    notification = mailbox_store.queues[("sender", "sender-session")][0]
    assert notification.message_type == ERROR_NOTIFICATION_MESSAGE_TYPE
    assert notification.body["reason"] == "recipient_queue_full"


def test_session_mailbox_http_rejects_inactive_sender_without_notification() -> None:
    """Verify inactive senders receive 409 and no sender notification is created."""

    client = TestClient(
        create_app(
            _enabled_config(),
            session_store=FakeSessionStore(),
            session_mailbox_store=FakeMailboxStore(),
        )
    )

    response = client.post(
        "/v1/session-mailbox/messages",
        json={
            "sender_user_id": "sender",
            "sender_session_id": "sender-session",
            "recipient_user_id": "recipient",
            "recipient_session_id": "recipient-session",
            "body": {"content": "hello"},
        },
    )

    assert response.status_code == 409


def test_session_mailbox_http_rejects_oversized_message_without_delivery() -> None:
    """Verify oversized messages return 413 without delivery or sender notification."""

    session_store = FakeSessionStore()
    session_store.sessions = {
        "sender-session": _active_session("sender", "sender-session"),
        "recipient-session": _active_session("recipient", "recipient-session"),
    }
    mailbox_store = FakeMailboxStore()
    mailbox_store.owners = {("sender", "sender-session"), ("recipient", "recipient-session")}
    client = TestClient(
        create_app(
            _enabled_mailbox_config(message_max_bytes=100),
            session_store=session_store,
            session_mailbox_store=mailbox_store,
        )
    )

    response = client.post(
        "/v1/session-mailbox/messages",
        json={
            "sender_user_id": "sender",
            "sender_session_id": "sender-session",
            "recipient_user_id": "recipient",
            "recipient_session_id": "recipient-session",
            "body": {"content": "x" * 500},
        },
    )

    assert response.status_code == 413
    assert mailbox_store.queues == {}


def test_session_mailbox_http_receive_concurrency_limit() -> None:
    """Verify receive requests beyond the configured long-poll cap return 429."""

    session_store = FakeSessionStore()
    session_store.sessions = {
        "recipient-session": _active_session("recipient", "recipient-session"),
    }
    mailbox_store = FakeMailboxStore()
    mailbox_store.owners = {("recipient", "recipient-session")}
    client = TestClient(
        create_app(
            _enabled_mailbox_config(receive_max_concurrency=1),
            session_store=session_store,
            session_mailbox_store=mailbox_store,
        )
    )
    service = client.app.state.session_mailbox_service
    service._receive_active_count = 1  # noqa: SLF001

    response = client.post(
        "/v1/session-mailbox/receive",
        json={"user_id": "recipient", "session_id": "recipient-session"},
    )

    assert response.status_code == 429


def test_connection_manager_register_reports_empty_previous_session() -> None:
    """Verify WebSocket re-registration reports the old session only when now empty."""

    manager = ConnectionManager()
    websocket = FakeWebSocket()

    async def run_test() -> tuple[tuple[str, str] | None, tuple[str, str] | None]:
        """Move one socket between sessions and inspect release candidates."""

        first = await manager.register("user-1", "old-session", websocket)  # type: ignore[arg-type]
        second = await manager.register("user-1", "new-session", websocket)  # type: ignore[arg-type]
        return first, second

    assert asyncio.run(run_test()) == (None, ("user-1", "old-session"))


def test_session_mailbox_lifecycle_releases_inactive_mongo_sessions() -> None:
    """Verify lifecycle refresh releases online sessions no longer active in Mongo."""

    manager = ConnectionManager()
    mailbox_store = FakeMailboxStore()
    session_store = FakeSessionStore()
    session_store.sessions = {
        "active-session": _active_session("user-1", "active-session"),
        "invalid-session": {
            "user_id": "user-2",
            "session_id": "invalid-session",
            "status": "invalid",
        },
    }
    runner = SessionMailboxLifecycleRunner(
        connection_manager=manager,
        mailbox_store=mailbox_store,
        session_store_provider=lambda: session_store,
        refresh_interval_seconds=1,
    )

    async def run_test() -> list[tuple[str, str]]:
        """Register two online sessions and run one lifecycle refresh."""

        await manager.register("user-1", "active-session", FakeWebSocket())  # type: ignore[arg-type]
        await manager.register("user-2", "invalid-session", FakeWebSocket())  # type: ignore[arg-type]
        await runner.refresh_once()
        return mailbox_store.releases

    assert asyncio.run(run_test()) == [("user-2", "invalid-session")]


def test_session_mailbox_lifecycle_refreshes_concurrently_and_records_stats() -> None:
    """Verify lifecycle refresh concurrency and last-stats reporting."""

    manager = ConnectionManager()
    mailbox_store = FakeMailboxStore()
    session_store = FakeSessionStore()
    session_count = 4
    session_store.sessions = {
        f"session-{index}": _active_session("user-1", f"session-{index}")
        for index in range(session_count)
    }
    mailbox_store.owners = {
        ("user-1", f"session-{index}") for index in range(session_count)
    }
    original_refresh = mailbox_store.refresh
    active_refreshes = 0
    max_active_refreshes = 0
    stats_seen: list[dict[str, object]] = []

    async def slow_refresh(*, user_id: str, session_id: str) -> bool:
        """Delay fake refreshes so the test can observe concurrent execution."""

        nonlocal active_refreshes, max_active_refreshes
        active_refreshes += 1
        max_active_refreshes = max(max_active_refreshes, active_refreshes)
        await asyncio.sleep(0.01)
        try:
            return await original_refresh(user_id=user_id, session_id=session_id)
        finally:
            active_refreshes -= 1

    mailbox_store.refresh = slow_refresh  # type: ignore[method-assign]
    runner = SessionMailboxLifecycleRunner(
        connection_manager=manager,
        mailbox_store=mailbox_store,
        session_store_provider=lambda: session_store,
        refresh_interval_seconds=1,
        refresh_concurrency=4,
        stats_callback=stats_seen.append,
    )

    async def run_test() -> tuple[int, dict[str, object], list[dict[str, object]]]:
        """Register active sessions and run one lifecycle refresh."""

        for index in range(session_count):
            await manager.register("user-1", f"session-{index}", FakeWebSocket())  # type: ignore[arg-type]
        stats = await runner.refresh_once()
        return max_active_refreshes, stats, stats_seen

    observed_concurrency, stats, callback_stats = asyncio.run(run_test())
    assert observed_concurrency > 1
    assert stats["total"] == session_count
    assert stats["refreshed"] == session_count
    assert runner.last_stats == stats
    assert callback_stats == [stats]
