import asyncio
import sys
import types
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from orange_gateway import GatewayConfig, create_app
from orange_gateway.scheduler import (
    RECURRENCE_KIND_DAILY,
    RECURRENCE_KIND_HOURLY,
    RECURRENCE_KIND_MONTHLY,
    RECURRENCE_KIND_WEEKLY,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_PAUSED,
    AgentTaskExecutor,
    GatewaySchedulerWorker,
    MongoScheduledTaskStore,
    ScheduledTaskError,
    StaticShardCoordinator,
    ZooKeeperShardCoordinator,
    assign_shards,
    is_recoverable_infrastructure_error,
    next_recurring_fire_at,
    stable_task_shard,
)
from orange_gateway.scheduler_notifications import (
    RedisSchedulerNotificationPublisher,
    build_completed_notification,
)
from orange_gateway.system_tasks import (
    ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
    ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
    MongoSystemTaskStore,
    OnboardingPendingNormalizationExecutor,
    SystemTaskRegistry,
    SystemTaskResult,
)


class FakeInsertResult:
    def __init__(self, inserted_id: str) -> None:
        self.inserted_id = inserted_id


class FakeUpdateResult:
    """Minimal PyMongo update result test double."""

    def __init__(self, modified_count: int) -> None:
        """Store how many fake documents were modified."""

        self.modified_count = modified_count


class FakeCursor:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents

    def sort(self, field_name: str, direction: int) -> "FakeCursor":
        reverse = direction < 0
        self._documents.sort(key=lambda document: document.get(field_name), reverse=reverse)
        return self

    def limit(self, count: int) -> "FakeCursor":
        if count > 0:
            self._documents = self._documents[:count]
        return self

    def __iter__(self):  # noqa: ANN204
        return iter(deepcopy(self._documents))


class FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        self.indexes.append({"keys": keys, **kwargs})
        return str(kwargs.get("name", len(self.indexes)))

    def insert_one(self, document: dict[str, Any]) -> FakeInsertResult:
        self.documents.append(deepcopy(document))
        return FakeInsertResult(str(len(self.documents)))

    def find_one(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        for document in self.documents:
            if _matches(document, filter_query):
                return deepcopy(document)
        return None

    def find(self, filter_query: dict[str, Any]) -> FakeCursor:
        return FakeCursor(
            [document for document in self.documents if _matches(document, filter_query)]
        )

    def update_one(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> FakeUpdateResult:
        document = self._stored_match(filter_query)
        if document is not None:
            _apply_update(document, update)
            return FakeUpdateResult(1)
        elif upsert:
            new_document = dict(filter_query)
            _apply_update(new_document, update)
            self.documents.append(new_document)
            return FakeUpdateResult(1)
        return FakeUpdateResult(0)

    def find_one_and_update(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        sort: list[tuple[str, int]] | None = None,
        return_document: Any = None,
    ) -> dict[str, Any] | None:
        matches = [document for document in self.documents if _matches(document, filter_query)]
        if not matches:
            return None
        if sort:
            for field_name, direction in reversed(sort):
                matches.sort(
                    key=lambda document: document.get(field_name),
                    reverse=direction < 0,
                )
        document = matches[0]
        _apply_update(document, update)
        return deepcopy(document)

    def _stored_match(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        for document in self.documents:
            if _matches(document, filter_query):
                return document
        return None

    def update_many(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
    ) -> FakeUpdateResult:
        modified = 0
        for document in self.documents:
            if _matches(document, filter_query):
                _apply_update(document, update)
                modified += 1
        return FakeUpdateResult(modified)


class FakeNodeExistsError(Exception):
    """Kazoo-compatible test exception for existing ZooKeeper nodes."""


class FakeNoNodeError(Exception):
    """Kazoo-compatible test exception for missing ZooKeeper nodes."""


class FakeConnectionLoss(Exception):
    """Kazoo-compatible test exception for temporary ZooKeeper connection loss."""


class FakePermissionError(Exception):
    """Kazoo-compatible test exception for non-connection ZooKeeper failures."""


class FakeKazooState:
    """KazooState-compatible constants used by coordinator connection tests."""

    CONNECTED = "CONNECTED"
    SUSPENDED = "SUSPENDED"
    LOST = "LOST"


class FakeShardLeaseClient:
    """Kazoo client test double for shard lease rebalance scenarios."""

    def __init__(
        self,
        *,
        create_error: Exception | None = None,
        get_data: bytes = b"worker-1",
        get_error: Exception | None = None,
        get_children_error: Exception | None = None,
    ) -> None:
        """Store scripted create/get behavior used by coordinator tests."""

        self.create_error = create_error
        self.get_data = get_data
        self.get_error = get_error
        self.get_children_error = get_children_error
        self.create_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []
        self.delete_calls: list[str] = []

    def get_children(self, path: str) -> list[str]:
        """Return a stable single-worker membership view."""

        assert path == "/scheduler/workers"
        if self.get_children_error is not None:
            raise self.get_children_error
        return ["worker-1"]

    def create(self, path: str, data: bytes, *, ephemeral: bool = False) -> None:
        """Record a shard lease create attempt and raise scripted failures."""

        self.create_calls.append({"path": path, "data": data, "ephemeral": ephemeral})
        if self.create_error is not None:
            raise self.create_error

    def get(self, path: str) -> tuple[bytes, None]:
        """Return or raise the scripted owner read response."""

        self.get_calls.append(path)
        if self.get_error is not None:
            raise self.get_error
        return self.get_data, None

    def delete(self, path: str) -> None:
        """Record a node deletion request."""

        self.delete_calls.append(path)


class FailingExecutor:
    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> None:
        """Raise a deterministic executor error for retry policy tests."""

        raise RuntimeError("executor failed")


class InfraFailingExecutor:
    """Executor double that fails with a transient infrastructure (gateway) error."""

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> None:
        """Raise a recoverable httpx transport error as if the Gateway were unreachable."""

        import httpx

        raise httpx.ConnectError("gateway unreachable")


class MetadataExecutor:
    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        """Return agent-like metadata so run completion stores execution results."""

        return {
            "target_session_id": "session-1",
            "agent_trace_id": "trace-1",
            "agent_final_event": "done",
            "agent_output_preview": "ok",
        }


class ConcurrencyTrackingExecutor:
    """Executor double that records the peak number of simultaneous executions."""

    def __init__(self, *, delay_seconds: float = 0.02) -> None:
        """Store the per-task delay used to overlap concurrent executions."""

        self.delay_seconds = delay_seconds
        self.active = 0
        self.max_concurrent = 0

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        """Track concurrency while sleeping so overlapping executions are observable."""

        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            await asyncio.sleep(self.delay_seconds)
        finally:
            self.active -= 1
        return {"agent_final_event": "done"}


class SleepExecutor:
    """Executor test double that runs long enough for lease renewal."""

    def __init__(self, *, delay_seconds: float = 0.03) -> None:
        """Store the delay used to let the renewal loop tick."""

        self.delay_seconds = delay_seconds

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        """Sleep once and return successful agent-like metadata."""

        await asyncio.sleep(self.delay_seconds)
        return {"agent_final_event": "done"}


class StealingExecutor:
    """Executor test double that simulates another worker taking the task lock."""

    def __init__(self, store: MongoScheduledTaskStore, *, delay_seconds: float = 0.03) -> None:
        """Store the backing fake store and delay for renewal failure."""

        self.store = store
        self.delay_seconds = delay_seconds

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        """Replace the task lock owner before the worker can renew or complete."""

        self.store._tasks.documents[0]["locked_by"] = "worker-2"
        await asyncio.sleep(self.delay_seconds)
        return {"agent_final_event": "done"}


class RecordingSystemTaskExecutor:
    """System task executor test double that returns configured counters."""

    def __init__(self, result: SystemTaskResult | None = None) -> None:
        """Store the result and initialize call capture."""

        self.result = result or SystemTaskResult(scanned_count=1, succeeded_count=1)
        self.calls: list[dict[str, Any]] = []

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> SystemTaskResult:
        """Record the task/run pair and return the configured result."""

        self.calls.append({"task": deepcopy(task), "run": deepcopy(run)})
        return self.result


class PendingOnboardingSessionStore:
    """Session store test double for onboarding pending normalization scans."""

    def __init__(self, users: list[dict[str, Any]]) -> None:
        """Store users and initialize completion capture."""

        self.users = users
        self.completed: list[dict[str, Any]] = []

    def list_pending_onboarding_normalization_users(self, *, limit: int) -> list[dict[str, Any]]:
        """Return the configured pending users up to the scan limit."""

        return deepcopy(self.users[:limit])

    def complete_pending_onboarding_normalization(
        self,
        *,
        user_id: str,
        onboarding_data: dict[str, Any],
    ) -> bool:
        """Record completed users and normalized data."""

        self.completed.append({"user_id": user_id, "onboarding_data": deepcopy(onboarding_data)})
        return True


class RecordingCompletionPublisher:
    """Completion publisher test double that records successful run notifications."""

    def __init__(self) -> None:
        """Initialize an empty published call list."""

        self.calls: list[dict[str, Any]] = []

    async def publish_completed(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Record the task, run, and metadata passed by the worker."""

        self.calls.append(
            {
                "task": deepcopy(task),
                "run": deepcopy(run),
                "run_metadata": deepcopy(run_metadata),
            }
        )


class FailingCompletionPublisher:
    """Completion publisher test double that raises on every publish attempt."""

    async def publish_completed(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Raise a deterministic publish failure."""

        raise RuntimeError("redis publish failed")


class RecordingSessionStore:
    """Session store test double that records active-session scan calls."""

    def __init__(self, sessions: list[dict[str, Any]]) -> None:
        """Store active sessions returned to heartbeat tests."""

        self.sessions = sessions
        self.calls = 0

    def list_active_sessions(self) -> list[dict[str, Any]]:
        """Return configured active sessions and record the scan."""

        self.calls += 1
        return deepcopy(self.sessions)


class RecordingRedisClient:
    """Redis publisher test double that records publish calls and subscriber counts."""

    def __init__(self, subscriber_count: int) -> None:
        """Store the scripted publish return value."""

        self.subscriber_count = subscriber_count
        self.publish_calls: list[dict[str, Any]] = []

    async def publish(self, channel: str, message: str) -> int:
        """Record the publish request and return the configured subscriber count."""

        self.publish_calls.append({"channel": channel, "message": message})
        return self.subscriber_count


class RecordingCoordinator:
    """Shard coordinator test double that records lifecycle calls."""

    def __init__(self, shards: list[int]) -> None:
        """Store shards and initialize lifecycle counters."""

        self.shards = shards
        self.started = 0
        self.stopped = 0

    def start(self) -> None:
        """Record worker startup."""

        self.started += 1

    def stop(self) -> None:
        """Record worker shutdown."""

        self.stopped += 1

    def owned_shards(self) -> list[int]:
        """Return configured shard ownership."""

        return list(self.shards)


class FlakyClaimStore:
    """Store test double that raises one Mongo-style transient claim failure."""

    def __init__(self, exc: Exception) -> None:
        """Store the scripted transient failure and initialize the claim counter."""

        self.exc = exc
        self.claim_calls = 0

    def claim_due_task(self, **kwargs: Any) -> dict[str, Any] | None:  # noqa: ARG002
        """Raise once, then report no due task on later polling attempts."""

        self.claim_calls += 1
        if self.claim_calls == 1:
            raise self.exc
        return None


class FlakyStartCoordinator:
    """Coordinator test double that raises one ZooKeeper-style startup failure."""

    def __init__(self, exc: Exception) -> None:
        """Store the scripted startup failure and initialize lifecycle counters."""

        self.exc = exc
        self.started = 0
        self.stopped = 0

    def start(self) -> None:
        """Raise once, then start normally on later attempts."""

        self.started += 1
        if self.started == 1:
            raise self.exc

    def stop(self) -> None:
        """Record worker shutdown."""

        self.stopped += 1

    def owned_shards(self) -> list[int]:
        """Return no owned shards after startup recovers."""

        return []


def _store(shard_count: int = 16) -> MongoScheduledTaskStore:
    return MongoScheduledTaskStore(FakeCollection(), FakeCollection(), shard_count=shard_count)


def _install_fake_kazoo_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install fake kazoo.exceptions modules for private coordinator rebalances."""

    kazoo_module = types.ModuleType("kazoo")
    exceptions_module = types.ModuleType("kazoo.exceptions")
    protocol_module = types.ModuleType("kazoo.protocol")
    states_module = types.ModuleType("kazoo.protocol.states")
    exceptions_module.NodeExistsError = FakeNodeExistsError
    exceptions_module.NoNodeError = FakeNoNodeError
    exceptions_module.ConnectionLoss = FakeConnectionLoss
    states_module.KazooState = FakeKazooState
    kazoo_module.exceptions = exceptions_module
    protocol_module.states = states_module
    monkeypatch.setitem(sys.modules, "kazoo", kazoo_module)
    monkeypatch.setitem(sys.modules, "kazoo.exceptions", exceptions_module)
    monkeypatch.setitem(sys.modules, "kazoo.protocol", protocol_module)
    monkeypatch.setitem(sys.modules, "kazoo.protocol.states", states_module)


def _zookeeper_coordinator(client: FakeShardLeaseClient) -> ZooKeeperShardCoordinator:
    """Build a coordinator with an injected fake Kazoo client."""

    coordinator = ZooKeeperShardCoordinator(
        hosts="127.0.0.1:2181",
        namespace="/scheduler",
        worker_id="worker-1",
        shard_count=1,
    )
    coordinator._client = client
    coordinator._zk_state = FakeKazooState.CONNECTED
    coordinator._worker_registered = True
    return coordinator


def _make_due(task: dict[str, Any], store: MongoScheduledTaskStore) -> dict[str, Any]:
    """Move a created task into the past so worker tests can exercise claiming."""

    due_at = datetime.now(UTC) - timedelta(minutes=1)
    store._tasks.documents[0]["first_fire_at"] = due_at
    store._tasks.documents[0]["next_fire_at"] = due_at
    task["first_fire_at"] = due_at
    task["next_fire_at"] = due_at
    return task


def test_store_creates_required_indexes() -> None:
    tasks = FakeCollection()
    runs = FakeCollection()

    MongoScheduledTaskStore(tasks, runs)

    assert tasks.indexes == [
        {"keys": [("task_id", 1)], "unique": True, "name": "task_id_unique"},
        {
            "keys": [("shard_id", 1), ("status", 1), ("next_fire_at", 1), ("created_at", 1)],
            "name": "shard_status_next_fire_created",
        },
        {
            "keys": [("user_id", 1), ("status", 1), ("created_at", -1)],
            "name": "user_status_created_at",
        },
        {"keys": [("locked_until", 1)], "name": "locked_until"},
    ]
    assert runs.indexes == [
        {"keys": [("run_id", 1)], "unique": True, "name": "run_id_unique"},
        {
            "keys": [("task_id", 1), ("scheduled_fire_at", 1), ("attempt", 1)],
            "unique": True,
            "name": "task_fire_attempt_unique",
        },
        {"keys": [("user_id", 1), ("started_at", -1)], "name": "user_started_at"},
        {"keys": [("status", 1), ("next_retry_at", 1)], "name": "status_next_retry_at"},
        {"keys": [("status", 1), ("started_at", 1)], "name": "status_started_at"},
        {
            "keys": [("finished_at", 1)],
            "name": "runs_ttl",
            "expireAfterSeconds": 30 * 24 * 60 * 60,
        },
    ]


def test_system_task_store_creates_required_indexes() -> None:
    """Verify system task collections create lookup and scan indexes."""

    tasks = FakeCollection()
    runs = FakeCollection()

    MongoSystemTaskStore(tasks, runs)

    assert tasks.indexes == [
        {"keys": [("task_id", 1)], "unique": True, "name": "task_id_unique"},
        {"keys": [("status", 1), ("next_run_at", 1)], "name": "status_next_run_at"},
        {"keys": [("locked_until", 1)], "name": "locked_until"},
    ]
    assert runs.indexes == [
        {"keys": [("run_id", 1)], "unique": True, "name": "run_id_unique"},
        {"keys": [("task_id", 1), ("started_at", -1)], "name": "task_started_at"},
        {"keys": [("status", 1), ("started_at", -1)], "name": "status_started_at"},
    ]


def test_system_task_store_registers_and_repairs_default_task() -> None:
    """Verify default system task upsert preserves runtime lock fields."""

    tasks = FakeCollection()
    store = MongoSystemTaskStore(tasks, FakeCollection())
    now = datetime(2026, 1, 1, tzinfo=UTC)

    created = store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=900,
        now=now,
    )
    tasks.documents[0].pop("payload")
    tasks.documents[0]["locked_by"] = "worker-1"
    tasks.documents[0]["locked_until"] = now + timedelta(minutes=5)
    repaired = store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=900,
        now=now + timedelta(seconds=1),
    )

    assert created["task_id"] == ONBOARDING_PENDING_NORMALIZATION_TASK_ID
    assert tasks.documents[0]["payload"] == {}
    assert repaired["locked_by"] == "worker-1"
    assert tasks.documents[0]["locked_by"] == "worker-1"


def test_system_task_store_claims_due_task_once_until_lock_expires() -> None:
    """Verify one worker claim prevents duplicate system task claims."""

    tasks = FakeCollection()
    store = MongoSystemTaskStore(tasks, FakeCollection())
    now = datetime(2026, 1, 1, tzinfo=UTC)
    store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=900,
        now=now,
    )

    claimed = store.claim_due_task(worker_id="worker-1", now=now, lease_seconds=30)
    duplicate = store.claim_due_task(worker_id="worker-2", now=now, lease_seconds=30)

    assert claimed is not None
    assert claimed["locked_by"] == "worker-1"
    assert duplicate is None


def test_system_task_store_success_and_failure_advance_next_run_and_clear_lock() -> None:
    """Verify system task run completion records counters and schedules retry cadence."""

    tasks = FakeCollection()
    runs = FakeCollection()
    store = MongoSystemTaskStore(tasks, runs)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=60,
        now=now,
    )
    task = store.claim_due_task(worker_id="worker-1", now=now, lease_seconds=30)
    assert task is not None
    run = store.create_run_for_claim(task=task, worker_id="worker-1", now=now)

    store.complete_success(
        task=task,
        run=run,
        result=SystemTaskResult(scanned_count=2, succeeded_count=2),
        now=now + timedelta(seconds=1),
    )

    assert runs.documents[0]["status"] == "succeeded"
    assert runs.documents[0]["scanned_count"] == 2
    assert tasks.documents[0]["locked_by"] is None
    assert tasks.documents[0]["next_run_at"] == now + timedelta(seconds=61)

    tasks.documents[0]["next_run_at"] = now
    task = store.claim_due_task(worker_id="worker-1", now=now, lease_seconds=30)
    assert task is not None
    run = store.create_run_for_claim(task=task, worker_id="worker-1", now=now)
    store.complete_failure(
        task=task,
        run=run,
        error_message="one item failed",
        result=SystemTaskResult(scanned_count=2, succeeded_count=1, failed_count=1),
        now=now + timedelta(seconds=2),
    )

    assert runs.documents[1]["status"] == "failed"
    assert runs.documents[1]["failed_count"] == 1
    assert tasks.documents[0]["locked_by"] is None
    assert tasks.documents[0]["last_error_message"] == "one item failed"


def test_create_once_task_sets_shard_and_active_status() -> None:
    store = _store(shard_count=8)
    first_fire_at = datetime.now(UTC) + timedelta(minutes=10, seconds=3)

    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={"subject": "hello"},
        schedule_type="once",
        first_fire_at=first_fire_at,
    )

    assert task["task_id"] == "task-1"
    assert task["status"] == "active"
    assert task["next_fire_at"].second == 0
    assert task["next_fire_at"] >= first_fire_at
    assert task["shard_id"] == stable_task_shard("task-1", 8)
    assert task["max_lifetime_days"] == 90


def test_create_recurring_task_defaults_expires_at_and_rejects_over_limit() -> None:
    store = _store()
    first_fire_at = datetime.now(UTC) + timedelta(seconds=10)

    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="recurring",
        first_fire_at=first_fire_at,
        recurrence_rule={"kind": "daily", "hour": 9, "minute": 30},
    )

    assert task["expires_at"] <= task["created_at"] + timedelta(days=90)
    assert task["recurrence_kind"] == RECURRENCE_KIND_DAILY

    with pytest.raises(ScheduledTaskError, match="expires_at exceeds"):
        store.create_task(
            task_id="task-2",
            user_id="user-1",
            task_type="email_reminder",
            payload={},
            schedule_type="recurring",
            first_fire_at=first_fire_at,
            recurrence_rule={"kind": "daily", "hour": 9, "minute": 30},
            expires_at=datetime.now(UTC) + timedelta(days=91),
        )


def test_create_recurring_hourly_task_stores_public_rule() -> None:
    store = _store()
    first_fire_at = datetime.now(UTC) + timedelta(minutes=10)

    task = store.create_task(
        task_id="task-hourly",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="recurring",
        first_fire_at=first_fire_at,
        recurrence_kind="hourly",
        recurrence_rule={"kind": "hourly", "interval_hours": 2},
    )

    assert task["recurrence_kind"] == RECURRENCE_KIND_HOURLY
    assert task["recurrence_rule"] == {"kind": "hourly", "interval_hours": 2}


def test_create_task_rejects_past_fire_time() -> None:
    store = _store()

    with pytest.raises(ScheduledTaskError, match="first_fire_at must be in the future"):
        store.create_task(
            user_id="user-1",
            task_type="email_reminder",
            payload={},
            schedule_type="once",
            first_fire_at=datetime.now(UTC) - timedelta(minutes=1),
        )


def test_update_active_task_changes_content_and_next_fire_time() -> None:
    store = _store()
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={"task_content": "old"},
        task_content="old",
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    )
    new_fire_at = datetime.now(UTC) + timedelta(minutes=30, seconds=3)

    updated = store.update_task(
        user_id="user-1",
        task_id=task["task_id"],
        updates={"task_content": "new", "first_fire_at": new_fire_at},
    )

    assert updated is not None
    assert updated["task_content"] == "new"
    assert updated["payload"]["task_content"] == "new"
    assert updated["next_fire_at"].second == 0
    assert updated["next_fire_at"] >= new_fire_at
    assert updated["locked_by"] is None


def test_update_task_preconditions_must_match_current_task() -> None:
    store = _store()
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={"task_content": "old"},
        task_content="old",
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    )

    updated = store.update_task(
        user_id="user-1",
        task_id=task["task_id"],
        updates={"task_content": "new"},
        expected_next_fire_at=task["next_fire_at"],
        expected_task_content="old",
    )

    assert updated is not None
    assert updated["task_content"] == "new"

    with pytest.raises(ScheduledTaskError, match="precondition failed"):
        store.update_task(
            user_id="user-1",
            task_id=task["task_id"],
            updates={"task_content": "wrong fire"},
            expected_next_fire_at=task["next_fire_at"] + timedelta(minutes=1),
        )
    with pytest.raises(ScheduledTaskError, match="precondition failed"):
        store.update_task(
            user_id="user-1",
            task_id=task["task_id"],
            updates={"task_content": "wrong content"},
            expected_task_content="old",
        )
    stored = store.get_task(user_id="user-1", task_id=task["task_id"])
    assert stored is not None
    assert stored["task_content"] == "new"


def test_update_recurring_task_changes_rule_and_recomputes_next_fire() -> None:
    store = _store()
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="recurring",
        timezone="Asia/Shanghai",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
        recurrence_rule={"kind": "daily", "hour": 9, "minute": 30},
    )
    new_fire_at = datetime.now(UTC) + timedelta(hours=2)

    updated = store.update_task(
        user_id="user-1",
        task_id=task["task_id"],
        updates={
            "first_fire_at": new_fire_at,
            "recurrence_kind": "weekly",
            "recurrence_rule": {
                "kind": "weekly",
                "days_of_week": [2, 4],
                "hour": 10,
                "minute": 0,
            },
        },
    )

    assert updated is not None
    assert updated["recurrence_kind"] == RECURRENCE_KIND_WEEKLY
    assert updated["recurrence_rule"]["days_of_week"] == [2, 4]
    assert updated["next_fire_at"] >= new_fire_at


def test_update_recurring_task_can_switch_to_hourly_rule() -> None:
    store = _store()
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="recurring",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
        recurrence_rule={"kind": "daily", "hour": 9, "minute": 30},
    )
    new_fire_at = datetime.now(UTC) + timedelta(hours=2)

    updated = store.update_task(
        user_id="user-1",
        task_id=task["task_id"],
        updates={
            "first_fire_at": new_fire_at,
            "recurrence_kind": "hourly",
            "recurrence_rule": {"kind": "hourly", "interval_hours": 3},
        },
    )

    assert updated is not None
    assert updated["recurrence_kind"] == RECURRENCE_KIND_HOURLY
    assert updated["recurrence_rule"] == {"kind": "hourly", "interval_hours": 3}
    assert updated["next_fire_at"] >= new_fire_at


def test_update_switches_between_once_and_recurring_shapes() -> None:
    store = _store()
    recurring = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="recurring",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
        recurrence_rule={"kind": "daily", "hour": 9, "minute": 30},
    )

    once = store.update_task(
        user_id="user-1",
        task_id=recurring["task_id"],
        updates={"schedule_type": "once", "first_fire_at": datetime.now(UTC) + timedelta(hours=1)},
    )

    assert once is not None
    assert once["schedule_type"] == "once"
    assert once["recurrence_kind"] is None
    assert once["recurrence_rule"] is None
    assert once["expires_at"] is None

    recurring_again = store.update_task(
        user_id="user-1",
        task_id=recurring["task_id"],
        updates={
            "schedule_type": "recurring",
            "recurrence_kind": "daily",
            "recurrence_rule": {"kind": "daily", "hour": 8, "minute": 0},
            "expires_at": datetime.now(UTC) + timedelta(days=1),
        },
    )

    assert recurring_again is not None
    assert recurring_again["schedule_type"] == "recurring"
    assert recurring_again["recurrence_kind"] == RECURRENCE_KIND_DAILY
    assert recurring_again["recurrence_rule"]["hour"] == 8


def test_update_non_editable_status_returns_none_and_invalid_values_raise() -> None:
    store = _store()
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    )
    store.cancel_task(user_id="user-1", task_id=task["task_id"])

    assert (
        store.update_task(
            user_id="user-1",
            task_id=task["task_id"],
            updates={"task_content": "new"},
        )
        is None
    )

    active = store.create_task(
        task_id="task-2",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    )
    with pytest.raises(ScheduledTaskError, match="first_fire_at must be in the future"):
        store.update_task(
            user_id="user-1",
            task_id=active["task_id"],
            updates={"first_fire_at": datetime.now(UTC) - timedelta(minutes=1)},
        )
    with pytest.raises(ScheduledTaskError, match="Unknown timezone"):
        store.update_task(
            user_id="user-1",
            task_id=active["task_id"],
            updates={"timezone": "Mars/Olympus"},
        )
    with pytest.raises(ScheduledTaskError, match="recurrence_rule"):
        store.update_task(
            user_id="user-1",
            task_id=active["task_id"],
            updates={"schedule_type": "recurring", "recurrence_rule": {"kind": "daily"}},
        )


def test_cancel_task_preconditions_must_match_current_task() -> None:
    store = _store()
    first = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={"task_content": "drink water"},
        task_content="drink water",
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    )
    canceled = store.cancel_task(
        user_id="user-1",
        task_id=first["task_id"],
        expected_next_fire_at=first["next_fire_at"],
        expected_task_content="drink water",
    )
    assert canceled is not None
    assert canceled["status"] == "canceled"

    second = store.create_task(
        task_id="task-2",
        user_id="user-1",
        task_type="email_reminder",
        payload={"task_content": "stand up"},
        task_content="stand up",
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=20),
    )
    with pytest.raises(ScheduledTaskError, match="precondition failed"):
        store.cancel_task(
            user_id="user-1",
            task_id=second["task_id"],
            expected_next_fire_at=second["next_fire_at"] + timedelta(minutes=1),
        )
    with pytest.raises(ScheduledTaskError, match="precondition failed"):
        store.cancel_task(
            user_id="user-1",
            task_id=second["task_id"],
            expected_task_content="drink water",
        )
    stored = store.get_task(user_id="user-1", task_id=second["task_id"])
    assert stored is not None
    assert stored["status"] == "active"


def test_recurring_next_fire_uses_daily_weekly_and_monthly_rules() -> None:
    daily = {
        "next_fire_at": datetime(2026, 6, 8, 1, 30, tzinfo=UTC),
        "recurrence_rule": {"kind": "daily", "hour": 9, "minute": 30},
        "recurrence_kind": RECURRENCE_KIND_DAILY,
        "timezone": "Asia/Shanghai",
    }
    weekly = {
        "next_fire_at": datetime(2026, 6, 8, 1, 30, tzinfo=UTC),
        "recurrence_rule": {"kind": "weekly", "days_of_week": [1, 3], "hour": 9, "minute": 30},
        "recurrence_kind": RECURRENCE_KIND_WEEKLY,
        "timezone": "Asia/Shanghai",
    }
    monthly = {
        "next_fire_at": datetime(2026, 1, 31, 1, 30, tzinfo=UTC),
        "recurrence_rule": {"kind": "monthly", "days_of_month": [31], "hour": 9, "minute": 30},
        "recurrence_kind": RECURRENCE_KIND_MONTHLY,
        "timezone": "Asia/Shanghai",
    }

    # Pass now = the scheduled fire moment so the result is the deterministic "fired on time"
    # next slot, independent of wall-clock. next_recurring_fire_at now clamps to now to skip
    # windows missed during an outage (see the catch-up test below).
    assert next_recurring_fire_at(daily, now=daily["next_fire_at"]) == datetime(
        2026, 6, 9, 1, 30, tzinfo=UTC
    )
    assert next_recurring_fire_at(weekly, now=weekly["next_fire_at"]) == datetime(
        2026, 6, 10, 1, 30, tzinfo=UTC
    )
    assert next_recurring_fire_at(monthly, now=monthly["next_fire_at"]) == datetime(
        2026, 3, 31, 1, 30, tzinfo=UTC
    )


def test_recurring_next_fire_skips_windows_missed_during_outage() -> None:
    daily = {
        "next_fire_at": datetime(2026, 6, 8, 1, 30, tzinfo=UTC),
        "recurrence_rule": {"kind": "daily", "hour": 9, "minute": 30},
        "recurrence_kind": RECURRENCE_KIND_DAILY,
        "timezone": "Asia/Shanghai",
    }
    hourly = {
        "next_fire_at": datetime(2026, 6, 8, 1, 30, tzinfo=UTC),
        "recurrence_rule": {"kind": "hourly", "interval_hours": 4},
        "recurrence_kind": RECURRENCE_KIND_HOURLY,
        "timezone": "Asia/Shanghai",
    }

    # Worker was down ~5 days; the next fire is the first FUTURE slot, not a replay of each
    # missed day, and the hourly grid phase is preserved (…01:30, 05:30, 09:30, …).
    assert next_recurring_fire_at(daily, now=datetime(2026, 6, 13, 4, 0, tzinfo=UTC)) == datetime(
        2026, 6, 14, 1, 30, tzinfo=UTC
    )
    assert next_recurring_fire_at(hourly, now=datetime(2026, 6, 13, 4, 0, tzinfo=UTC)) == datetime(
        2026, 6, 13, 5, 30, tzinfo=UTC
    )


def test_recurring_next_fire_uses_hourly_interval_rule() -> None:
    hourly = {
        "next_fire_at": datetime(2026, 6, 8, 1, 30, tzinfo=UTC),
        "recurrence_rule": {"kind": "hourly", "interval_hours": 4},
        "recurrence_kind": RECURRENCE_KIND_HOURLY,
        "timezone": "Asia/Shanghai",
    }

    assert next_recurring_fire_at(hourly, now=hourly["next_fire_at"]) == datetime(
        2026, 6, 8, 5, 30, tzinfo=UTC
    )


def test_create_recurring_task_rejects_invalid_weekly_rule() -> None:
    store = _store()

    with pytest.raises(ScheduledTaskError, match="days_of_week"):
        store.create_task(
            user_id="user-1",
            task_type="email_reminder",
            payload={},
            schedule_type="recurring",
            first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
            recurrence_kind="weekly",
            recurrence_rule={"kind": "weekly", "days_of_week": [0], "hour": 9, "minute": 0},
        )


@pytest.mark.parametrize(
    "rule",
    [
        {"kind": "hourly"},
        {"kind": "hourly", "interval_hours": "2"},
        {"kind": "hourly", "interval_hours": True},
        {"kind": "hourly", "interval_hours": 0},
        {"kind": "hourly", "interval_hours": -1},
    ],
)
def test_create_recurring_task_rejects_invalid_hourly_rule(rule: dict[str, Any]) -> None:
    store = _store()

    with pytest.raises(ScheduledTaskError, match="interval_hours"):
        store.create_task(
            user_id="user-1",
            task_type="email_reminder",
            payload={},
            schedule_type="recurring",
            first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
            recurrence_kind="hourly",
            recurrence_rule=rule,
        )


def test_assign_shards_is_even_and_unique() -> None:
    assignments = assign_shards(["worker-c", "worker-a", "worker-b"], 10)

    assert assignments == {
        "worker-a": [0, 3, 6, 9],
        "worker-b": [1, 4, 7],
        "worker-c": [2, 5, 8],
    }
    assert sorted(shard for shards in assignments.values() for shard in shards) == list(range(10))


def test_zookeeper_rebalance_claims_shard_after_successful_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient()
    coordinator = _zookeeper_coordinator(client)

    assert coordinator.owned_shards() == [0]

    assert client.create_calls == [
        {"path": "/scheduler/shards/0", "data": b"worker-1", "ephemeral": True}
    ]


def test_zookeeper_rebalance_keeps_shard_when_existing_owner_is_current_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient(create_error=FakeNodeExistsError())
    coordinator = _zookeeper_coordinator(client)

    assert coordinator.owned_shards() == [0]

    assert client.get_calls == ["/scheduler/shards/0"]


def test_zookeeper_rebalance_ignores_claim_race_when_existing_node_disappears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient(
        create_error=FakeNodeExistsError(),
        get_error=FakeNoNodeError(),
    )
    coordinator = _zookeeper_coordinator(client)

    assert coordinator.owned_shards() == []

    assert client.get_calls == ["/scheduler/shards/0"]


def test_zookeeper_rebalance_returns_empty_when_claim_owner_read_loses_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify shard ownership refresh does not raise during transient claim races."""

    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient(
        create_error=FakeNodeExistsError(),
        get_error=FakeConnectionLoss(),
    )
    coordinator = _zookeeper_coordinator(client)

    assert coordinator.owned_shards() == []

    assert client.get_calls == ["/scheduler/shards/0"]


def test_zookeeper_rebalance_returns_empty_when_membership_read_loses_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify membership reads lost during reconnect do not escape the coordinator."""

    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient(get_children_error=FakeConnectionLoss())
    coordinator = _zookeeper_coordinator(client)
    coordinator._owned_shards = {0}

    assert coordinator.owned_shards() == []
    assert coordinator._owned_shards == set()


def test_zookeeper_state_change_clears_owned_shards_when_disconnected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Kazoo suspended/lost states invalidate local shard ownership."""

    _install_fake_kazoo_exceptions(monkeypatch)
    coordinator = _zookeeper_coordinator(FakeShardLeaseClient())
    coordinator._owned_shards = {0}

    coordinator._handle_state_change(FakeKazooState.SUSPENDED)

    assert coordinator.owned_shards() == []
    assert coordinator._owned_shards == set()

    coordinator._owned_shards = {0}
    coordinator._handle_state_change(FakeKazooState.LOST)

    assert coordinator.owned_shards() == []
    assert coordinator._owned_shards == set()


def test_zookeeper_state_change_reclaims_shard_after_connection_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a connected state allows the next ownership refresh to claim shards."""

    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient()
    coordinator = _zookeeper_coordinator(client)
    coordinator._handle_state_change(FakeKazooState.SUSPENDED)
    coordinator._handle_state_change(FakeKazooState.CONNECTED)
    coordinator._worker_registered = True

    assert coordinator.owned_shards() == [0]


def test_zookeeper_rebalance_reraises_non_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-transient ZooKeeper failures stay visible to the worker loop."""

    _install_fake_kazoo_exceptions(monkeypatch)
    client = FakeShardLeaseClient(get_children_error=FakePermissionError("denied"))
    coordinator = _zookeeper_coordinator(client)

    with pytest.raises(FakePermissionError, match="denied"):
        coordinator.owned_shards()


def test_claim_due_task_is_atomic_and_respects_shards() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now + timedelta(minutes=10),
    ), store)

    wrong_shard_claim = store.claim_due_task(
        worker_id="worker-1",
        owned_shards=[(task["shard_id"] + 1) % 8],
        now=now,
    )
    first_claim = store.claim_due_task(
        worker_id="worker-1",
        owned_shards=[task["shard_id"]],
        now=now,
    )
    second_claim = store.claim_due_task(
        worker_id="worker-2",
        owned_shards=[task["shard_id"]],
        now=now,
    )

    assert wrong_shard_claim is None
    assert first_claim is not None
    assert first_claim["locked_by"] == "worker-1"
    assert first_claim["attempt_count"] == 1
    assert second_claim is None


def test_worker_success_completes_once_task_and_writes_run() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        worker_id="worker-1",
    )

    processed = asyncio.run(worker.tick())

    assert processed == 1
    assert store.get_task(user_id="user-1", task_id="task-1")["status"] == TASK_STATUS_COMPLETED
    assert store._runs.documents[0]["status"] == "succeeded"


def test_worker_success_stores_executor_run_metadata() -> None:
    store = _store(shard_count=8)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=MetadataExecutor(),
        worker_id="worker-1",
    )

    asyncio.run(worker.tick())

    run = store._runs.documents[0]
    assert run["target_session_id"] == "session-1"
    assert run["agent_trace_id"] == "trace-1"
    assert run["agent_output_preview"] == "ok"


def test_worker_success_publishes_completion_notification() -> None:
    store = _store(shard_count=8)
    publisher = RecordingCompletionPublisher()
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
        source_session_id="session-1",
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=MetadataExecutor(),
        completion_publisher=publisher,
        worker_id="worker-1",
    )

    asyncio.run(worker.tick())

    assert len(publisher.calls) == 1
    notification = build_completed_notification(**publisher.calls[0])
    assert notification["type"] == "scheduled_task.completed"
    assert notification["task_id"] == "task-1"
    assert notification["user_id"] == "user-1"
    assert notification["session_id"] == "session-1"
    assert notification["trace_id"] == "trace-1"
    assert notification["content"] == "ok"
    assert notification["status"] == "succeeded"


def test_redis_completion_publisher_logs_subscriber_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify Redis completion publishing records route metadata and subscribers."""

    redis_client = RecordingRedisClient(subscriber_count=2)
    publisher = RedisSchedulerNotificationPublisher(redis_client, channel="events")
    task = {
        "task_id": "task-1",
        "user_id": "user-1",
        "source_session_id": "session-1",
    }
    run = {
        "run_id": "run-1",
        "scheduled_fire_at": datetime.now(UTC),
        "actual_fire_at": datetime.now(UTC),
    }

    with caplog.at_level("INFO", logger="orange_gateway.scheduler"):
        asyncio.run(
            publisher.publish_completed(
                task=task,
                run=run,
                run_metadata={
                    "target_session_id": "session-1",
                    "agent_trace_id": "trace-1",
                    "agent_output_preview": "ok",
                },
            )
        )

    assert redis_client.publish_calls[0]["channel"] == "events"
    assert '"type": "scheduled_task.completed"' in redis_client.publish_calls[0]["message"]
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "scheduler.notifications.published task_id=task-1" in message
        for message in messages
    )
    assert any("run_id=run-1" in message for message in messages)
    assert any("subscribers=2" in message for message in messages)


def test_redis_completion_publisher_warns_when_no_subscribers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify zero Redis subscribers is observable without failing the run."""

    redis_client = RecordingRedisClient(subscriber_count=0)
    publisher = RedisSchedulerNotificationPublisher(redis_client, channel="events")

    with caplog.at_level("WARNING", logger="orange_gateway.scheduler"):
        asyncio.run(
            publisher.publish_completed(
                task={"task_id": "task-1", "user_id": "user-1"},
                run={"run_id": "run-1"},
                run_metadata={"target_session_id": "session-1"},
            )
        )

    assert len(redis_client.publish_calls) == 1
    assert any(
        "scheduler.notifications.published task_id=task-1" in record.getMessage()
        and "subscribers=0" in record.getMessage()
        for record in caplog.records
    )


def test_worker_completion_publish_failure_keeps_run_successful() -> None:
    store = _store(shard_count=8)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=MetadataExecutor(),
        completion_publisher=FailingCompletionPublisher(),
        worker_id="worker-1",
    )

    asyncio.run(worker.tick())

    assert store.get_task(user_id="user-1", task_id="task-1")["status"] == TASK_STATUS_COMPLETED
    assert store._runs.documents[0]["status"] == "succeeded"


def test_worker_heartbeat_logs_active_sessions(caplog: pytest.LogCaptureFixture) -> None:
    session_store = RecordingSessionStore(
        [
            {
                "user_id": "user-1",
                "session_id": "session-1",
                "updated_at": datetime.now(UTC),
            }
        ]
    )
    worker = GatewaySchedulerWorker(
        store=_store(shard_count=8),
        coordinator=StaticShardCoordinator([0]),
        session_store=session_store,
        worker_id="worker-1",
    )

    with caplog.at_level("INFO", logger="orange_gateway.scheduler"):
        processed = asyncio.run(worker.heartbeat_once())

    assert processed == 1
    assert session_store.calls == 1
    assert len(caplog.records) == 1
    assert caplog.records[0].name == "orange_gateway.scheduler"
    assert "scheduler.heartbeat task_type=HEARTBEAT" in caplog.records[0].getMessage()
    assert "user_id=user-1" in caplog.records[0].getMessage()
    assert "session_id=session-1" in caplog.records[0].getMessage()
    assert "executed_at=" in caplog.records[0].getMessage()


def test_worker_heartbeat_disabled_does_not_scan_or_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session_store = RecordingSessionStore(
        [{"user_id": "user-1", "session_id": "session-1", "updated_at": datetime.now(UTC)}]
    )
    worker = GatewaySchedulerWorker(
        store=_store(shard_count=8),
        coordinator=StaticShardCoordinator([0]),
        session_store=session_store,
        worker_id="worker-1",
        heartbeat_enabled=False,
    )

    with caplog.at_level("INFO", logger="orange_gateway.scheduler"):
        processed = asyncio.run(worker.heartbeat_once())

    assert processed == 0
    assert session_store.calls == 0
    assert caplog.records == []


def test_worker_heartbeat_skips_without_owned_shards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session_store = RecordingSessionStore(
        [{"user_id": "user-1", "session_id": "session-1", "updated_at": datetime.now(UTC)}]
    )
    worker = GatewaySchedulerWorker(
        store=_store(shard_count=8),
        coordinator=StaticShardCoordinator([]),
        session_store=session_store,
        worker_id="worker-1",
    )

    with caplog.at_level("DEBUG", logger="orange_gateway.scheduler"):
        processed = asyncio.run(worker.heartbeat_once())

    assert processed == 0
    assert session_store.calls == 0
    assert "scheduler.heartbeat.skipped worker_id=worker-1 reason=no_owned_shards" in [
        record.getMessage() for record in caplog.records
    ]


def test_worker_heartbeat_empty_sessions_logs_debug_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session_store = RecordingSessionStore([])
    worker = GatewaySchedulerWorker(
        store=_store(shard_count=8),
        coordinator=StaticShardCoordinator([0]),
        session_store=session_store,
        worker_id="worker-1",
    )

    with caplog.at_level("DEBUG", logger="orange_gateway.scheduler"):
        processed = asyncio.run(worker.heartbeat_once())

    assert processed == 0
    assert session_store.calls == 1
    assert "scheduler.heartbeat.empty worker_id=worker-1 owned_shards=1" in [
        record.getMessage() for record in caplog.records
    ]


def test_worker_system_task_executes_registered_due_task() -> None:
    """Verify worker system loop claims due tasks and dispatches by task type."""

    system_store = MongoSystemTaskStore(FakeCollection(), FakeCollection())
    now = datetime.now(UTC) - timedelta(minutes=1)
    system_store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=60,
        now=now,
    )
    executor = RecordingSystemTaskExecutor()
    registry = SystemTaskRegistry()
    registry.register(ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE, executor)
    worker = GatewaySchedulerWorker(
        store=_store(),
        coordinator=RecordingCoordinator([0]),
        system_task_store=system_store,
        system_task_registry=registry,
        system_tasks_enabled=True,
        heartbeat_enabled=False,
        worker_id="worker-1",
    )

    processed = asyncio.run(worker.system_tasks_once())

    assert processed == 1
    assert len(executor.calls) == 1
    assert system_store._runs.documents[0]["status"] == "succeeded"


def test_worker_system_task_records_failure_when_executor_reports_item_failures() -> None:
    """Verify per-item failures produce a failed run and leave retry to next interval."""

    system_store = MongoSystemTaskStore(FakeCollection(), FakeCollection())
    now = datetime.now(UTC) - timedelta(minutes=1)
    system_store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=60,
        now=now,
    )
    registry = SystemTaskRegistry()
    registry.register(
        ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        RecordingSystemTaskExecutor(
            SystemTaskResult(scanned_count=2, succeeded_count=1, failed_count=1)
        ),
    )
    worker = GatewaySchedulerWorker(
        store=_store(),
        coordinator=RecordingCoordinator([0]),
        system_task_store=system_store,
        system_task_registry=registry,
        system_tasks_enabled=True,
        heartbeat_enabled=False,
        worker_id="worker-1",
    )

    processed = asyncio.run(worker.system_tasks_once())

    assert processed == 1
    assert system_store._runs.documents[0]["status"] == "failed"
    assert system_store._runs.documents[0]["failed_count"] == 1


def test_worker_system_task_disabled_does_not_require_dependencies() -> None:
    """Verify disabled system task scans do not need store or registry wiring."""

    worker = GatewaySchedulerWorker(
        store=_store(),
        coordinator=RecordingCoordinator([0]),
        system_tasks_enabled=False,
        heartbeat_enabled=False,
        worker_id="worker-1",
    )

    assert asyncio.run(worker.system_tasks_once()) == 0
    assert worker._create_system_task() is None


def test_worker_system_task_skips_without_owned_shards() -> None:
    """Verify system task loop does not scan when coordination owns no shards."""

    system_store = MongoSystemTaskStore(FakeCollection(), FakeCollection())
    registry = SystemTaskRegistry()
    worker = GatewaySchedulerWorker(
        store=_store(),
        coordinator=RecordingCoordinator([]),
        system_task_store=system_store,
        system_task_registry=registry,
        system_tasks_enabled=True,
        heartbeat_enabled=False,
        worker_id="worker-1",
    )

    assert asyncio.run(worker.system_tasks_once()) == 0


def test_onboarding_system_task_completes_successful_pending_users(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pending onboarding users are normalized through Gateway and completed."""

    calls: list[dict[str, Any]] = []

    async def fake_normalize_and_write(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Record Agent requests and return cleaned onboarding data."""

        calls.append({"agent_url": agent_url, "payload": deepcopy(payload)})
        return {
            "assistant_identity": "智能助手",
            "user_name": "李雷",
        }

    monkeypatch.setattr(
        "orange_gateway.system_tasks.normalize_and_write_onboarding_memory",
        fake_normalize_and_write,
    )
    session_store = PendingOnboardingSessionStore(
        [
            {
                "user_id": "user-1",
                "onboarding_data": {"user_name": "我的名字是李雷"},
                "onboarding_session_id": "session-1",
            }
        ]
    )
    executor = OnboardingPendingNormalizationExecutor(
        session_store=session_store,
        gateway_url="http://gateway.test",
        batch_size=10,
    )

    result = asyncio.run(executor.execute({"task_id": "task-1"}, {"run_id": "run-1"}))

    assert result.scanned_count == 1
    assert result.succeeded_count == 1
    assert result.failed_count == 0
    assert calls[0]["agent_url"] == "http://gateway.test"
    assert calls[0]["payload"]["session_id"] == "session-1"
    assert calls[0]["payload"]["onboarding_id"] == "onboarding:user-1"
    assert calls[0]["payload"]["onboarding_data"] == {"user_name": "我的名字是李雷"}
    assert session_store.completed == [
        {
            "user_id": "user-1",
            "onboarding_data": {
                "assistant_identity": "智能助手",
                "user_name": "李雷",
                "user_address": "主人",
            },
        }
    ]


def test_onboarding_system_task_continues_after_single_user_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify one failed pending user does not block other users in the batch."""

    async def fake_normalize_and_write(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Fail one user and clean the other user."""

        if payload["user_id"] == "user-1":
            raise RuntimeError("agent failed")
        return {"assistant_identity": "智能助手", "user_name": "韩梅梅"}

    monkeypatch.setattr(
        "orange_gateway.system_tasks.normalize_and_write_onboarding_memory",
        fake_normalize_and_write,
    )
    session_store = PendingOnboardingSessionStore(
        [
            {"user_id": "user-1", "onboarding_data": {"user_name": "bad"}},
            {"user_id": "user-2", "onboarding_data": {"user_name": "good"}},
        ]
    )
    executor = OnboardingPendingNormalizationExecutor(
        session_store=session_store,
        gateway_url="http://gateway.test",
        batch_size=10,
    )

    result = asyncio.run(executor.execute({"task_id": "task-1"}, {"run_id": "run-1"}))

    assert result.scanned_count == 2
    assert result.succeeded_count == 1
    assert result.failed_count == 1
    assert session_store.completed[0]["user_id"] == "user-2"
    assert result.metadata == {
        "failures": [{"user_id": "user-1", "error_message": "agent failed"}]
    }


def test_onboarding_system_task_uses_default_session_for_legacy_pending_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify legacy pending users without session metadata use default session."""

    calls: list[dict[str, Any]] = []

    async def fake_normalize_and_write(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Record the payload and return minimal normalized data."""

        calls.append(deepcopy(payload))
        return {"assistant_identity": "智能助手", "user_name": "李雷"}

    monkeypatch.setattr(
        "orange_gateway.system_tasks.normalize_and_write_onboarding_memory",
        fake_normalize_and_write,
    )
    executor = OnboardingPendingNormalizationExecutor(
        session_store=PendingOnboardingSessionStore(
            [{"user_id": "user-1", "onboarding_data": {"user_name": "李雷"}}]
        ),
        gateway_url="http://gateway.test",
        batch_size=10,
    )

    asyncio.run(executor.execute({"task_id": "task-1"}, {"run_id": "run-1"}))

    assert calls[0]["session_id"] == "default"


def test_worker_cancels_heartbeat_loop_on_shutdown() -> None:
    async def run_and_cancel() -> tuple[RecordingCoordinator, RecordingSessionStore]:
        """Start the worker briefly, cancel it, and return lifecycle test doubles."""

        coordinator = RecordingCoordinator([0])
        session_store = RecordingSessionStore([])
        worker = GatewaySchedulerWorker(
            store=_store(shard_count=8),
            coordinator=coordinator,
            session_store=session_store,
            worker_id="worker-1",
            heartbeat_interval_seconds=60,
        )
        task = asyncio.create_task(worker.run_forever())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return coordinator, session_store

    coordinator, session_store = asyncio.run(run_and_cancel())

    assert coordinator.started == 1
    assert coordinator.stopped == 1
    assert session_store.calls >= 1


def test_worker_retries_after_transient_mongo_claim_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify a temporary Mongo claim failure logs and retries instead of exiting."""

    from pymongo.errors import AutoReconnect

    async def run_and_cancel() -> FlakyClaimStore:
        """Run until the second polling attempt proves the loop recovered."""

        store = FlakyClaimStore(AutoReconnect("temporary mongo disconnect"))
        worker = GatewaySchedulerWorker(
            store=store,  # type: ignore[arg-type]
            coordinator=RecordingCoordinator([0]),
            worker_id="worker-1",
            poll_interval_seconds=0.01,
            heartbeat_enabled=False,
            reaper_enabled=False,
        )
        task = asyncio.create_task(worker.run_forever())
        while store.claim_calls < 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return store

    with caplog.at_level("WARNING", logger="orange_gateway.scheduler"):
        store = asyncio.run(run_and_cancel())

    assert store.claim_calls == 2
    assert any(
        "scheduler.worker.infrastructure_unavailable worker_id=worker-1 phase=tick" in (
            record.getMessage()
        )
        and "AutoReconnect" in record.getMessage()
        for record in caplog.records
    )


def test_worker_retries_after_transient_zookeeper_start_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify a temporary ZooKeeper startup failure is retried by the worker loop."""

    _install_fake_kazoo_exceptions(monkeypatch)

    async def run_and_cancel() -> FlakyStartCoordinator:
        """Run until coordinator startup succeeds after a transient failure."""

        coordinator = FlakyStartCoordinator(FakeConnectionLoss("zk unavailable"))
        worker = GatewaySchedulerWorker(
            store=_store(shard_count=8),
            coordinator=coordinator,
            worker_id="worker-1",
            poll_interval_seconds=0.01,
            heartbeat_enabled=False,
        )
        task = asyncio.create_task(worker.run_forever())
        while coordinator.started < 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return coordinator

    with caplog.at_level("WARNING", logger="orange_gateway.scheduler"):
        coordinator = asyncio.run(run_and_cancel())

    assert coordinator.started == 2
    assert coordinator.stopped == 1
    assert any(
        "scheduler.worker.infrastructure_unavailable worker_id=worker-1 phase=startup" in (
            record.getMessage()
        )
        and "FakeConnectionLoss" in record.getMessage()
        for record in caplog.records
    )


def test_worker_failure_retries_then_pauses_after_retry_limit() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now + timedelta(minutes=10),
        retry_policy={"max_attempts": 1, "backoff_seconds": [1]},
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=FailingExecutor(),
        worker_id="worker-1",
    )

    processed = asyncio.run(worker.tick())

    stored_task = store.get_task(user_id="user-1", task_id="task-1")
    assert processed == 1
    assert stored_task["status"] == TASK_STATUS_PAUSED
    assert store._runs.documents[0]["status"] == "dead_letter"


def test_worker_infra_error_releases_without_consuming_retry_budget() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now + timedelta(minutes=10),
        retry_policy={"max_attempts": 1, "backoff_seconds": [1]},
    ), store)
    next_fire_before = store.get_task(user_id="user-1", task_id="task-1")["next_fire_at"]
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=InfraFailingExecutor(),
        worker_id="worker-1",
        lease_renewal_enabled=False,
    )

    processed = asyncio.run(worker.tick())

    stored_task = store.get_task(user_id="user-1", task_id="task-1")
    assert processed == 1
    # A transient Gateway outage must NOT pause/dead-letter the task; it stays active and is
    # rescheduled a short backoff into the future (not re-claimed within the same tick) so it
    # retries once the Gateway recovers.
    assert stored_task["status"] == "active"
    assert stored_task["next_fire_at"] > next_fire_before
    assert stored_task["locked_by"] is None
    assert len(store._runs.documents) == 1
    assert store._runs.documents[0]["status"] == "retrying"


def test_reap_orphaned_runs_fails_only_stale_nonterminal_runs() -> None:
    store = _store()
    now = datetime.now(UTC)
    store._runs.documents.extend([
        {"run_id": "r-old-running", "status": "running", "started_at": now - timedelta(hours=1)},
        {"run_id": "r-old-claimed", "status": "claimed", "started_at": now - timedelta(hours=1)},
        {
            "run_id": "r-recent-running",
            "status": "running",
            "started_at": now - timedelta(seconds=5),
        },
        {"run_id": "r-old-done", "status": "succeeded", "started_at": now - timedelta(hours=1)},
    ])

    reaped = store.reap_orphaned_runs(orphan_after_seconds=900, now=now)

    statuses = {doc["run_id"]: doc["status"] for doc in store._runs.documents}
    assert reaped == 2
    assert statuses["r-old-running"] == "failed"
    assert statuses["r-old-claimed"] == "failed"
    # A still-fresh run and an already-terminal run must not be reaped.
    assert statuses["r-recent-running"] == "running"
    assert statuses["r-old-done"] == "succeeded"


def test_worker_reap_once_runs_only_when_owning_shards() -> None:
    store = _store()
    now = datetime.now(UTC)
    store._runs.documents.append(
        {"run_id": "r1", "status": "running", "started_at": now - timedelta(hours=1)}
    )
    unowned = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([]),
        worker_id="worker-idle",
        reaper_orphan_after_seconds=60,
    )
    owned = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([1]),
        worker_id="worker-busy",
        reaper_orphan_after_seconds=60,
    )

    assert asyncio.run(unowned.reap_once()) == 0
    assert store._runs.documents[0]["status"] == "running"
    assert asyncio.run(owned.reap_once()) == 1
    assert store._runs.documents[0]["status"] == "failed"


def test_worker_tick_executes_batch_concurrently() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC)
    shard_ids: set[int] = set()
    for index in range(3):
        created = store.create_task(
            task_id=f"task-{index}",
            user_id="user-1",
            task_type="email_reminder",
            payload={},
            schedule_type="once",
            first_fire_at=now + timedelta(minutes=10),
        )
        shard_ids.add(created["shard_id"])
    for doc in store._tasks.documents:
        doc["first_fire_at"] = now - timedelta(minutes=1)
        doc["next_fire_at"] = now - timedelta(minutes=1)
    tracker = ConcurrencyTrackingExecutor()
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator(sorted(shard_ids)),
        executor=tracker,
        worker_id="worker-1",
        max_concurrency=3,
        batch_size=10,
    )

    processed = asyncio.run(worker.tick())

    assert processed == 3
    # With max_concurrency=3 the batch overlaps instead of running strictly one-at-a-time.
    assert tracker.max_concurrent >= 2


def test_agent_task_executor_reuses_and_closes_http_client() -> None:
    executor = AgentTaskExecutor(gateway_url="http://gateway.test")

    async def run() -> None:
        first = await executor._get_client()
        second = await executor._get_client()
        assert first is second
        await executor.aclose()
        assert first.is_closed

    asyncio.run(run())


def test_sanitize_run_metadata_caps_free_text_fields() -> None:
    from orange_gateway.scheduler import sanitize_run_metadata

    long_text = "x" * 5000
    result = sanitize_run_metadata(
        {
            "agent_output_preview": long_text,
            "agent_error_message": long_text,
            "agent_trace_id": "trace-1",
        }
    )

    assert len(result["agent_output_preview"]) == 500
    assert len(result["agent_error_message"]) == 500
    # Identifier fields are not text blobs and are kept intact.
    assert result["agent_trace_id"] == "trace-1"


def test_worker_tick_stops_claiming_after_shutdown_requested() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        worker_id="worker-1",
    )
    worker.request_shutdown()

    processed = asyncio.run(worker.tick())

    assert processed == 0
    assert store.get_task(user_id="user-1", task_id="task-1")["status"] == "active"


def test_recoverable_infrastructure_error_classifies_gateway_http_failures() -> None:
    import httpx

    request = httpx.Request("POST", "http://gateway.test")
    server_error = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(503, request=request)
    )
    client_error = httpx.HTTPStatusError(
        "bad", request=request, response=httpx.Response(400, request=request)
    )

    assert is_recoverable_infrastructure_error(httpx.ConnectError("down")) is True
    assert is_recoverable_infrastructure_error(httpx.ReadTimeout("slow")) is True
    assert is_recoverable_infrastructure_error(server_error) is True
    # A 4xx is a genuine, non-retryable request error, not transient infrastructure.
    assert is_recoverable_infrastructure_error(client_error) is False
    assert is_recoverable_infrastructure_error(ValueError("nope")) is False


def test_agent_task_executor_posts_gateway_ingress_payload() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    async def poster(url: str, payload: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN202
        calls.append((url, deepcopy(payload)))
        return {"status": "accepted"}

    executor = AgentTaskExecutor(gateway_url="http://gateway.test", ingress_poster=poster)

    result = asyncio.run(
        executor.execute(
            {
                "task_id": "task-1",
                "user_id": "user-1",
                "task_type": "agent_reminder",
                "task_content": "提醒我面试",
                "source_session_id": "session-1",
                "timezone": "Asia/Shanghai",
            },
            {
                "run_id": "run-1",
                "scheduled_fire_at": datetime(2026, 6, 8, 8, 0, tzinfo=UTC),
            },
        )
    )

    assert result["agent_final_event"] == "delivered"
    assert result["target_session_id"] == "session-1"
    assert calls[0][0] == "http://gateway.test/v1/internal/channels/messages"
    assert calls[0][1]["type"] == "chat.message"
    assert calls[0][1]["source"] == "tui"


def test_agent_task_executor_treats_naive_mongo_fire_time_as_utc() -> None:
    async def poster(url: str, payload: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN202
        """Verify the scheduler message renders PyMongo UTC-naive datetimes safely."""

        assert url == "http://gateway.test/v1/internal/channels/messages"
        assert "计划触发时间(UTC)：2026-06-08T08:00:00+00:00" in payload["message"]
        return {"status": "accepted"}

    executor = AgentTaskExecutor(gateway_url="http://gateway.test", ingress_poster=poster)

    result = asyncio.run(
        executor.execute(
            {
                "task_id": "task-1",
                "user_id": "user-1",
                "task_type": "agent_reminder",
                "task_content": "提醒我面试",
                "source_session_id": "session-1",
                "timezone": "Asia/Shanghai",
            },
            {
                "run_id": "run-1",
                "scheduled_fire_at": datetime(2026, 6, 8, 8, 0),
            },
        )
    )

    assert result["agent_final_event"] == "delivered"


def test_api_creates_lists_gets_and_cancels_scheduled_tasks() -> None:
    store = _store(shard_count=8)
    client = TestClient(
        create_app(GatewayConfig(agent_url="http://agent.test"), scheduled_task_store=store)
    )

    response = client.post(
        "/v1/scheduled-tasks",
        json={
            "user_id": "user-1",
            "task_type": "email_reminder",
            "payload": {"subject": "hello"},
            "schedule_type": "once",
            "first_fire_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
        },
    )

    assert response.status_code == 200
    task = response.json()
    task_id = task["task_id"]
    assert task["status"] == "active"

    list_response = client.get("/v1/scheduled-tasks", params={"user_id": "user-1"})
    get_response = client.get(f"/v1/scheduled-tasks/{task_id}", params={"user_id": "user-1"})
    patch_response = client.patch(
        f"/v1/scheduled-tasks/{task_id}",
        params={
            "user_id": "user-1",
            "expected_next_fire_at": task["next_fire_at"],
        },
        json={
            "task_content": "updated reminder",
            "first_fire_at": (datetime.now(UTC) + timedelta(minutes=20)).isoformat(),
        },
    )
    patched_task = patch_response.json()
    conflict_patch_response = client.patch(
        f"/v1/scheduled-tasks/{task_id}",
        params={
            "user_id": "user-1",
            "expected_task_content": "wrong reminder",
        },
        json={"task_content": "should not apply"},
    )
    conflict_cancel_response = client.delete(
        f"/v1/scheduled-tasks/{task_id}",
        params={
            "user_id": "user-1",
            "expected_next_fire_at": task["next_fire_at"],
        },
    )
    cancel_response = client.delete(
        f"/v1/scheduled-tasks/{task_id}",
        params={
            "user_id": "user-1",
            "expected_next_fire_at": patched_task["next_fire_at"],
            "expected_task_content": "updated reminder",
        },
    )

    assert list_response.status_code == 200
    assert len(list_response.json()["tasks"]) == 1
    assert get_response.status_code == 200
    assert get_response.json()["task_id"] == task_id
    assert patch_response.status_code == 200
    assert patched_task["task_content"] == "updated reminder"
    assert patched_task["payload"]["task_content"] == "updated reminder"
    assert conflict_patch_response.status_code == 409
    assert conflict_patch_response.json()["detail"] == "Scheduled task precondition failed."
    assert conflict_cancel_response.status_code == 409
    assert conflict_cancel_response.json()["detail"] == "Scheduled task precondition failed."
    assert cancel_response.status_code == 200
    assert cancel_response.json() == {
        "status": "canceled",
        "task_id": task_id,
        "user_id": "user-1",
    }


def test_api_lists_scheduled_task_runs() -> None:
    store = _store(shard_count=8)
    client = TestClient(
        create_app(GatewayConfig(agent_url="http://agent.test"), scheduled_task_store=store)
    )
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=MetadataExecutor(),
        worker_id="worker-1",
    )
    asyncio.run(worker.tick())

    response = client.get(
        "/v1/scheduled-tasks/task-1/runs",
        params={"user_id": "user-1"},
    )

    assert response.status_code == 200
    assert response.json()["runs"][0]["agent_output_preview"] == "ok"

    cancel_response = client.delete(
        "/v1/scheduled-tasks/task-1",
        params={"user_id": "user-1"},
    )
    rerun_response = client.get(
        "/v1/scheduled-tasks/task-1/runs",
        params={"user_id": "user-1"},
    )

    assert cancel_response.status_code == 404
    assert rerun_response.status_code == 200
    assert rerun_response.json()["runs"][0]["run_id"] == response.json()["runs"][0]["run_id"]


def test_worker_renews_task_lock_during_long_execution() -> None:
    """Verify long scheduled task execution extends the claim lease."""

    store = _store(shard_count=8)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="recurring",
        recurrence_kind="hourly",
        recurrence_rule={"kind": "hourly", "interval_hours": 1},
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=SleepExecutor(),
        worker_id="worker-1",
        lease_seconds=30,
        lease_renewal_interval_seconds=0.01,
    )

    asyncio.run(worker.tick())

    assert store._runs.documents[0]["status"] == "succeeded"
    assert store._runs.documents[0]["execution_id"] == store._runs.documents[0]["run_id"]
    assert store._tasks.documents[0]["locked_until"] is None


def test_worker_marks_run_failed_when_lock_is_lost_before_success() -> None:
    """Verify lost locks do not allow a worker to complete another worker's task."""

    store = _store(shard_count=8)
    publisher = RecordingCompletionPublisher()
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=StealingExecutor(store),
        completion_publisher=publisher,
        worker_id="worker-1",
        lease_renewal_interval_seconds=0.01,
    )

    asyncio.run(worker.tick())

    assert store._runs.documents[0]["status"] == "failed"
    assert store._runs.documents[0]["error_message"] == (
        "Scheduled task lock was lost before completion."
    )
    assert store._tasks.documents[0]["locked_by"] == "worker-2"
    assert store._tasks.documents[0]["status"] == "active"
    assert publisher.calls == []


def test_worker_lease_renewal_disabled_uses_completion_guard_only() -> None:
    """Verify the renewal switch can be disabled while preserving success behavior."""

    store = _store(shard_count=8)
    task = _make_due(store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=datetime.now(UTC) + timedelta(minutes=10),
    ), store)
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        executor=SleepExecutor(delay_seconds=0.01),
        worker_id="worker-1",
        lease_renewal_enabled=False,
    )

    asyncio.run(worker.tick())

    assert store._runs.documents[0]["status"] == "succeeded"
    assert store._tasks.documents[0]["status"] == TASK_STATUS_COMPLETED


def test_worker_system_task_renews_lock_and_fails_run_after_lock_loss() -> None:
    """Verify system tasks renew leases and do not advance success after lock loss."""

    system_store = MongoSystemTaskStore(FakeCollection(), FakeCollection())
    now = datetime.now(UTC) - timedelta(minutes=1)
    system_store.register_default_task(
        task_id=ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
        task_type=ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        interval_seconds=60,
        now=now,
    )

    class StealingSystemExecutor:
        """System executor that steals the task lock before returning success."""

        async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> SystemTaskResult:
            """Replace the lock owner and wait for renewal to observe the loss."""

            system_store._tasks.documents[0]["locked_by"] = "worker-2"
            await asyncio.sleep(0.03)
            return SystemTaskResult(scanned_count=1, succeeded_count=1)

    registry = SystemTaskRegistry()
    registry.register(ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE, StealingSystemExecutor())
    worker = GatewaySchedulerWorker(
        store=_store(),
        coordinator=RecordingCoordinator([0]),
        system_task_store=system_store,
        system_task_registry=registry,
        system_tasks_enabled=True,
        heartbeat_enabled=False,
        worker_id="worker-1",
        lease_renewal_interval_seconds=0.01,
    )

    processed = asyncio.run(worker.system_tasks_once())

    assert processed == 1
    assert system_store._runs.documents[0]["status"] == "failed"
    assert system_store._tasks.documents[0]["locked_by"] == "worker-2"
    assert system_store._tasks.documents[0]["next_run_at"] == now


def _matches(document: dict[str, Any], filter_query: dict[str, Any]) -> bool:
    for key, expected in filter_query.items():
        if key == "$or":
            if not any(_matches(document, branch) for branch in expected):
                return False
            continue
        actual = document.get(key)
        if isinstance(expected, dict):
            for operator, value in expected.items():
                if operator == "$in" and actual not in value:
                    return False
                if operator == "$lte" and not actual <= value:
                    return False
                if operator == "$lt" and not actual < value:
                    return False
        elif actual != expected:
            return False
    return True


def _apply_update(document: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.get("$setOnInsert", {}).items():
        document.setdefault(key, value)
    for key, value in update.get("$set", {}).items():
        document[key] = value
    for key, value in update.get("$inc", {}).items():
        document[key] = document.get(key, 0) + value
