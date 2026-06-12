"""Distributed scheduled task storage, sharding, and worker primitives."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

DEFAULT_SHARD_COUNT = 1024
DEFAULT_MAX_LIFETIME_DAYS = 90
DEFAULT_RETRY_POLICY = {
    "max_attempts": 3,
    "backoff_seconds": [30, 120, 600],
}

SCHEDULE_TYPE_ONCE = "once"
SCHEDULE_TYPE_RECURRING = "recurring"

TASK_STATUS_ACTIVE = "active"
TASK_STATUS_PAUSED = "paused"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_CANCELED = "canceled"
TASK_STATUS_EXPIRED = "expired"

RUN_STATUS_CLAIMED = "claimed"
RUN_STATUS_RUNNING = "running"
RUN_STATUS_SUCCEEDED = "succeeded"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_RETRYING = "retrying"
RUN_STATUS_DEAD_LETTER = "dead_letter"

logger = logging.getLogger("orange_gateway.scheduler")


class ScheduledTaskError(RuntimeError):
    """Raised when a scheduled task cannot be created or advanced safely."""


class TaskExecutor(Protocol):
    """Executor interface used by scheduler workers to trigger business work."""

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> None:
        """Execute one claimed scheduled task run."""


class NoopTaskExecutor:
    """Task executor that records successful trigger flow without side effects."""

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> None:
        """Return successfully without performing business-specific work."""


class ShardCoordinator(Protocol):
    """Coordinator interface that tells a worker which logical shards it owns."""

    def start(self) -> None:
        """Register this worker with the coordination backend."""

    def stop(self) -> None:
        """Release worker registration and shard leases."""

    def owned_shards(self) -> list[int]:
        """Return logical shard IDs currently owned by this worker."""


class StaticShardCoordinator:
    """Local coordinator for tests or single-worker deployments."""

    def __init__(self, shards: Iterable[int]) -> None:
        """Store the fixed shard set this worker should scan."""

        self._shards = sorted({int(shard) for shard in shards})

    def start(self) -> None:
        """No-op registration for static shard ownership."""

    def stop(self) -> None:
        """No-op release for static shard ownership."""

    def owned_shards(self) -> list[int]:
        """Return the configured static shard IDs."""

        return list(self._shards)


class ZooKeeperShardCoordinator:
    """ZooKeeper-backed worker registration and logical shard lease coordinator."""

    def __init__(
        self,
        *,
        hosts: str,
        namespace: str,
        worker_id: str,
        shard_count: int = DEFAULT_SHARD_COUNT,
    ) -> None:
        """Configure ZooKeeper paths and worker identity without opening a session."""

        self._hosts = hosts
        self._namespace = namespace.rstrip("/")
        self._worker_id = worker_id
        self._shard_count = shard_count
        self._client: Any | None = None
        self._owned_shards: set[int] = set()

    def start(self) -> None:
        """Open a ZooKeeper session and register the worker ephemeral node."""

        try:
            from kazoo.client import KazooClient
            from kazoo.exceptions import NodeExistsError
        except ImportError as exc:
            raise RuntimeError("kazoo is required for ZooKeeper scheduler coordination.") from exc

        client = KazooClient(hosts=self._hosts)
        client.start()
        workers_path = f"{self._namespace}/workers"
        shards_path = f"{self._namespace}/shards"
        client.ensure_path(workers_path)
        client.ensure_path(shards_path)
        worker_path = f"{workers_path}/{self._worker_id}"
        try:
            client.create(worker_path, self._worker_id.encode(), ephemeral=True)
        except NodeExistsError:
            client.delete(worker_path)
            client.create(worker_path, self._worker_id.encode(), ephemeral=True)
        self._client = client
        self._rebalance()

    def stop(self) -> None:
        """Release any shard leases held by this worker and close the session."""

        if self._client is None:
            return
        shards_path = f"{self._namespace}/shards"
        for shard_id in list(self._owned_shards):
            path = f"{shards_path}/{shard_id}"
            try:
                data, _ = self._client.get(path)
                if data.decode() == self._worker_id:
                    self._client.delete(path)
            except Exception:
                logger.debug("scheduler.zk.release_failed shard_id=%s", shard_id, exc_info=True)
        self._owned_shards.clear()
        self._client.stop()
        self._client.close()
        self._client = None

    def owned_shards(self) -> list[int]:
        """Refresh ZooKeeper membership and return currently leased shards."""

        self._rebalance()
        return sorted(self._owned_shards)

    def _rebalance(self) -> None:
        """Claim target shards for the current membership view and release extras."""

        if self._client is None:
            return
        try:
            from kazoo.exceptions import NodeExistsError, NoNodeError
        except ImportError as exc:
            raise RuntimeError("kazoo is required for ZooKeeper scheduler coordination.") from exc

        workers_path = f"{self._namespace}/workers"
        shards_path = f"{self._namespace}/shards"
        worker_ids = sorted(self._client.get_children(workers_path))
        assignments = assign_shards(worker_ids, self._shard_count)
        target = set(assignments.get(self._worker_id, []))

        for shard_id in sorted(self._owned_shards - target):
            path = f"{shards_path}/{shard_id}"
            try:
                data, _ = self._client.get(path)
                if data.decode() == self._worker_id:
                    self._client.delete(path)
            except NoNodeError:
                pass
            self._owned_shards.discard(shard_id)

        for shard_id in sorted(target):
            path = f"{shards_path}/{shard_id}"
            try:
                self._client.create(path, self._worker_id.encode(), ephemeral=True)
                self._owned_shards.add(shard_id)
            except NodeExistsError:
                data, _ = self._client.get(path)
                if data.decode() == self._worker_id:
                    self._owned_shards.add(shard_id)


class MongoScheduledTaskStore:
    """Persist scheduled task definitions and per-trigger run history in MongoDB."""

    def __init__(
        self,
        tasks_collection: Any,
        runs_collection: Any,
        *,
        shard_count: int = DEFAULT_SHARD_COUNT,
        default_max_lifetime_days: int = DEFAULT_MAX_LIFETIME_DAYS,
    ) -> None:
        """Store Mongo collections and create indexes required by scheduler queries."""

        if shard_count < 1:
            raise ValueError("shard_count must be at least 1.")
        if default_max_lifetime_days < 1:
            raise ValueError("default_max_lifetime_days must be at least 1.")
        self._tasks = tasks_collection
        self._runs = runs_collection
        self._shard_count = shard_count
        self._default_max_lifetime_days = default_max_lifetime_days
        self._ensure_indexes()

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        shard_count: int = DEFAULT_SHARD_COUNT,
        default_max_lifetime_days: int = DEFAULT_MAX_LIFETIME_DAYS,
    ) -> MongoScheduledTaskStore:
        """Build a scheduled task store from gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for MongoDB scheduled tasks.") from exc

        kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "authSource": config.auth_source,
        }
        if config.username is not None:
            kwargs["username"] = config.username
        if config.password is not None:
            kwargs["password"] = config.password.get_secret_value()

        client = MongoClient(**kwargs)
        database = client[config.database]
        return cls(
            database[config.scheduled_tasks_collection],
            database[config.scheduled_task_runs_collection],
            shard_count=shard_count,
            default_max_lifetime_days=default_max_lifetime_days,
        )

    def _ensure_indexes(self) -> None:
        """Create lookup, scan, and idempotency indexes for scheduled tasks."""

        self._tasks.create_index([("task_id", 1)], unique=True, name="task_id_unique")
        self._tasks.create_index(
            [("shard_id", 1), ("status", 1), ("next_fire_at", 1)],
            name="shard_status_next_fire_at",
        )
        self._tasks.create_index(
            [("user_id", 1), ("status", 1), ("created_at", -1)],
            name="user_status_created_at",
        )
        self._tasks.create_index([("locked_until", 1)], name="locked_until")
        self._runs.create_index([("run_id", 1)], unique=True, name="run_id_unique")
        self._runs.create_index(
            [("task_id", 1), ("scheduled_fire_at", 1), ("attempt", 1)],
            unique=True,
            name="task_fire_attempt_unique",
        )
        self._runs.create_index(
            [("user_id", 1), ("started_at", -1)],
            name="user_started_at",
        )
        self._runs.create_index(
            [("status", 1), ("next_retry_at", 1)],
            name="status_next_retry_at",
        )

    def create_task(
        self,
        *,
        user_id: str,
        task_type: str,
        payload: dict[str, Any],
        schedule_type: str,
        first_fire_at: datetime,
        timezone: str = "UTC",
        recurrence_rule: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        max_lifetime_days: int | None = None,
        retry_policy: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate and insert a scheduled task definition."""

        now = utc_now()
        resolved_task_id = task_id or str(uuid.uuid4())
        resolved_schedule_type = _required_text(schedule_type)
        if resolved_schedule_type not in {SCHEDULE_TYPE_ONCE, SCHEDULE_TYPE_RECURRING}:
            raise ScheduledTaskError("schedule_type must be 'once' or 'recurring'.")

        first_fire_at = normalize_utc(first_fire_at, field_name="first_fire_at")
        resolved_max_lifetime_days = max_lifetime_days or self._default_max_lifetime_days
        if resolved_max_lifetime_days < 1:
            raise ScheduledTaskError("max_lifetime_days must be at least 1.")
        if resolved_schedule_type == SCHEDULE_TYPE_RECURRING:
            if not isinstance(recurrence_rule, dict) or not recurrence_rule:
                raise ScheduledTaskError("recurrence_rule is required for recurring tasks.")
            validate_recurrence_rule(recurrence_rule)
            lifetime_limit = now + timedelta(days=resolved_max_lifetime_days)
            resolved_expires_at = (
                normalize_utc(expires_at, field_name="expires_at")
                if expires_at is not None
                else lifetime_limit
            )
            if resolved_expires_at > lifetime_limit:
                raise ScheduledTaskError("expires_at exceeds max_lifetime_days.")
        else:
            resolved_expires_at = (
                normalize_utc(expires_at, field_name="expires_at")
                if expires_at is not None
                else None
            )
            recurrence_rule = None

        retry_policy = normalize_retry_policy(retry_policy)
        document = {
            "task_id": resolved_task_id,
            "user_id": _required_text(user_id),
            "task_type": _required_text(task_type),
            "payload": dict(payload),
            "schedule_type": resolved_schedule_type,
            "timezone": _required_text(timezone),
            "first_fire_at": first_fire_at,
            "next_fire_at": first_fire_at,
            "recurrence_rule": recurrence_rule,
            "expires_at": resolved_expires_at,
            "max_lifetime_days": resolved_max_lifetime_days,
            "shard_id": stable_task_shard(resolved_task_id, self._shard_count),
            "status": TASK_STATUS_ACTIVE,
            "locked_by": None,
            "locked_until": None,
            "retry_policy": retry_policy,
            "attempt_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        self._tasks.insert_one(document)
        return dict(document)

    def get_task(self, *, user_id: str, task_id: str) -> dict[str, Any] | None:
        """Return one task belonging to a user, or None when it does not exist."""

        return self._tasks.find_one({"user_id": user_id, "task_id": task_id})

    def list_tasks(self, *, user_id: str, status: str | None = None) -> list[dict[str, Any]]:
        """Return a user's scheduled tasks, optionally filtered by status."""

        query: dict[str, Any] = {"user_id": user_id}
        if status is not None:
            query["status"] = status
        cursor = self._tasks.find(query).sort("created_at", -1)
        return list(cursor)

    def cancel_task(self, *, user_id: str, task_id: str) -> dict[str, Any] | None:
        """Mark an active or paused task canceled and clear any expired lock fields."""

        now = utc_now()
        document = self._tasks.find_one_and_update(
            {
                "user_id": user_id,
                "task_id": task_id,
                "status": {"$in": [TASK_STATUS_ACTIVE, TASK_STATUS_PAUSED]},
            },
            {
                "$set": {
                    "status": TASK_STATUS_CANCELED,
                    "locked_by": None,
                    "locked_until": None,
                    "updated_at": now,
                }
            },
            return_document=_return_document_after(),
        )
        return document

    def claim_due_task(
        self,
        *,
        worker_id: str,
        owned_shards: Iterable[int],
        now: datetime | None = None,
        lease_seconds: int = 30,
    ) -> dict[str, Any] | None:
        """Atomically claim the next due task in one of the worker's shards."""

        shard_ids = sorted({int(shard_id) for shard_id in owned_shards})
        if not shard_ids:
            return None
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be at least 1.")
        now = now or utc_now()
        locked_until = now + timedelta(seconds=lease_seconds)
        return self._tasks.find_one_and_update(
            {
                "shard_id": {"$in": shard_ids},
                "status": TASK_STATUS_ACTIVE,
                "next_fire_at": {"$lte": now},
                "$or": [
                    {"locked_until": None},
                    {"locked_until": {"$lt": now}},
                ],
            },
            {
                "$set": {
                    "locked_by": worker_id,
                    "locked_until": locked_until,
                    "updated_at": now,
                },
                "$inc": {"attempt_count": 1},
            },
            sort=[("next_fire_at", 1), ("created_at", 1)],
            return_document=_return_document_after(),
        )

    def create_run_for_claim(
        self,
        *,
        task: dict[str, Any],
        worker_id: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Insert a claimed run record for an already locked task."""

        now = now or utc_now()
        run = {
            "run_id": str(uuid.uuid4()),
            "task_id": task["task_id"],
            "user_id": task["user_id"],
            "scheduled_fire_at": task["next_fire_at"],
            "actual_fire_at": now,
            "status": RUN_STATUS_CLAIMED,
            "attempt": int(task.get("attempt_count") or 1),
            "worker_id": worker_id,
            "error_message": "",
            "started_at": now,
            "finished_at": None,
            "duration_ms": None,
            "next_retry_at": None,
        }
        self._runs.insert_one(run)
        return dict(run)

    def mark_run_running(self, *, run_id: str, now: datetime | None = None) -> None:
        """Mark a claimed run as running before invoking business execution."""

        now = now or utc_now()
        self._runs.update_one(
            {"run_id": run_id},
            {"$set": {"status": RUN_STATUS_RUNNING, "started_at": now}},
            upsert=False,
        )

    def complete_success(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Mark a run succeeded and advance or finish its scheduled task."""

        now = now or utc_now()
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": RUN_STATUS_SUCCEEDED,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                }
            },
            upsert=False,
        )
        if task["schedule_type"] == SCHEDULE_TYPE_ONCE:
            updates = {"status": TASK_STATUS_COMPLETED, "next_fire_at": None}
        else:
            next_fire_at = next_recurring_fire_at(task)
            expires_at = task.get("expires_at")
            if expires_at is not None and next_fire_at > expires_at:
                updates = {"status": TASK_STATUS_EXPIRED, "next_fire_at": None}
            else:
                updates = {"status": TASK_STATUS_ACTIVE, "next_fire_at": next_fire_at}
        updates.update(
            {
                "locked_by": None,
                "locked_until": None,
                "attempt_count": 0,
                "updated_at": now,
            }
        )
        return self._tasks.find_one_and_update(
            {"task_id": task["task_id"], "locked_by": task.get("locked_by")},
            {"$set": updates},
            return_document=_return_document_after(),
        )

    def complete_failure(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        error_message: str,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Record a failed run and either schedule a retry or pause the task."""

        now = now or utc_now()
        attempt = int(run["attempt"])
        retry_policy = normalize_retry_policy(task.get("retry_policy"))
        max_attempts = int(retry_policy["max_attempts"])
        if attempt < max_attempts:
            next_retry_at = now + timedelta(seconds=retry_backoff_seconds(retry_policy, attempt))
            run_status = RUN_STATUS_RETRYING
            task_updates = {
                "status": TASK_STATUS_ACTIVE,
                "next_fire_at": next_retry_at,
                "locked_by": None,
                "locked_until": None,
                "updated_at": now,
            }
        else:
            next_retry_at = None
            run_status = RUN_STATUS_DEAD_LETTER
            task_updates = {
                "status": TASK_STATUS_PAUSED,
                "locked_by": None,
                "locked_until": None,
                "updated_at": now,
                "last_error_message": error_message,
            }
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": run_status,
                    "error_message": error_message,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                    "next_retry_at": next_retry_at,
                }
            },
            upsert=False,
        )
        return self._tasks.find_one_and_update(
            {"task_id": task["task_id"], "locked_by": task.get("locked_by")},
            {"$set": task_updates},
            return_document=_return_document_after(),
        )


class GatewaySchedulerWorker:
    """Poll owned logical shards, claim due tasks, and execute them."""

    def __init__(
        self,
        *,
        store: MongoScheduledTaskStore,
        coordinator: ShardCoordinator,
        executor: TaskExecutor | None = None,
        worker_id: str | None = None,
        poll_interval_seconds: float = 1.0,
        lease_seconds: int = 30,
        batch_size: int = 10,
    ) -> None:
        """Configure scheduler worker dependencies and polling limits."""

        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be greater than 0.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self.store = store
        self.coordinator = coordinator
        self.executor = executor or NoopTaskExecutor()
        self.worker_id = worker_id or f"gateway-scheduler-{uuid.uuid4()}"
        self.poll_interval_seconds = poll_interval_seconds
        self.lease_seconds = lease_seconds
        self.batch_size = batch_size

    async def run_forever(self) -> None:
        """Run the worker polling loop until the surrounding task is canceled."""

        self.coordinator.start()
        try:
            while True:
                await self.tick()
                await asyncio.sleep(self.poll_interval_seconds)
        finally:
            self.coordinator.stop()

    async def tick(self) -> int:
        """Process one polling batch and return the number of claimed tasks."""

        processed = 0
        owned_shards = self.coordinator.owned_shards()
        for _ in range(self.batch_size):
            task = self.store.claim_due_task(
                worker_id=self.worker_id,
                owned_shards=owned_shards,
                lease_seconds=self.lease_seconds,
            )
            if task is None:
                break
            processed += 1
            await self._execute_claimed_task(task)
        return processed

    async def _execute_claimed_task(self, task: dict[str, Any]) -> None:
        """Create a run record, invoke the executor, and update task state."""

        run = self.store.create_run_for_claim(task=task, worker_id=self.worker_id)
        self.store.mark_run_running(run_id=run["run_id"])
        try:
            await self.executor.execute(task, run)
        except Exception as exc:
            logger.exception(
                "scheduler.task.failed task_id=%s run_id=%s worker_id=%s",
                task.get("task_id"),
                run.get("run_id"),
                self.worker_id,
            )
            self.store.complete_failure(task=task, run=run, error_message=str(exc))
            return
        self.store.complete_success(task=task, run=run)


def assign_shards(worker_ids: Iterable[str], shard_count: int) -> dict[str, list[int]]:
    """Assign fixed logical shards evenly across sorted worker IDs."""

    if shard_count < 1:
        raise ValueError("shard_count must be at least 1.")
    workers = sorted({worker_id for worker_id in worker_ids if worker_id})
    assignments = {worker_id: [] for worker_id in workers}
    if not workers:
        return assignments
    for shard_id in range(shard_count):
        worker_id = workers[shard_id % len(workers)]
        assignments[worker_id].append(shard_id)
    return assignments


def stable_task_shard(task_id: str, shard_count: int = DEFAULT_SHARD_COUNT) -> int:
    """Return a deterministic shard ID for a task ID."""

    if shard_count < 1:
        raise ValueError("shard_count must be at least 1.")
    digest = hashlib.sha256(task_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def validate_recurrence_rule(rule: dict[str, Any]) -> None:
    """Validate the v1 controlled recurrence rule shape."""

    interval_seconds = rule.get("interval_seconds")
    if not isinstance(interval_seconds, int) or interval_seconds < 1:
        raise ScheduledTaskError("recurrence_rule.interval_seconds must be a positive integer.")


def next_recurring_fire_at(task: dict[str, Any]) -> datetime:
    """Return the next fire time for a recurring task using the v1 interval DSL."""

    rule = task.get("recurrence_rule")
    if not isinstance(rule, dict):
        raise ScheduledTaskError("recurrence_rule is required for recurring tasks.")
    validate_recurrence_rule(rule)
    current_fire_at = normalize_utc(task["next_fire_at"], field_name="next_fire_at")
    return current_fire_at + timedelta(seconds=int(rule["interval_seconds"]))


def normalize_retry_policy(policy: dict[str, Any] | None) -> dict[str, Any]:
    """Return a validated retry policy with defaults filled in."""

    if policy is None:
        return {
            "max_attempts": DEFAULT_RETRY_POLICY["max_attempts"],
            "backoff_seconds": list(DEFAULT_RETRY_POLICY["backoff_seconds"]),
        }
    max_attempts = policy.get("max_attempts", DEFAULT_RETRY_POLICY["max_attempts"])
    backoff_seconds = policy.get("backoff_seconds", DEFAULT_RETRY_POLICY["backoff_seconds"])
    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise ScheduledTaskError("retry_policy.max_attempts must be a positive integer.")
    if not isinstance(backoff_seconds, list) or not backoff_seconds:
        raise ScheduledTaskError("retry_policy.backoff_seconds must be a non-empty list.")
    if any(not isinstance(value, int) or value < 1 for value in backoff_seconds):
        raise ScheduledTaskError("retry_policy.backoff_seconds must contain positive integers.")
    return {"max_attempts": max_attempts, "backoff_seconds": list(backoff_seconds)}


def retry_backoff_seconds(policy: dict[str, Any], attempt: int) -> int:
    """Return the retry backoff for an already-failed attempt number."""

    backoff_seconds = policy["backoff_seconds"]
    index = min(max(attempt - 1, 0), len(backoff_seconds) - 1)
    return int(backoff_seconds[index])


def normalize_utc(value: datetime, *, field_name: str) -> datetime:
    """Return a timezone-aware UTC datetime or raise for naive values."""

    if value.tzinfo is None:
        raise ScheduledTaskError(f"{field_name} must include timezone information.")
    return value.astimezone(UTC)


def duration_ms(started_at: datetime, finished_at: datetime) -> int:
    """Return non-negative whole milliseconds between two datetimes."""

    return max(0, int((finished_at - started_at).total_seconds() * 1000))


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


def _required_text(value: str) -> str:
    """Return stripped non-empty text or raise a scheduler validation error."""

    value = value.strip()
    if not value:
        raise ScheduledTaskError("Required text fields must not be empty.")
    return value


def _return_document_after() -> Any:
    """Return PyMongo's AFTER sentinel without importing pymongo at module import time."""

    from pymongo import ReturnDocument

    return ReturnDocument.AFTER
