import asyncio
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from orange_gateway import GatewayConfig, create_app
from orange_gateway.scheduler import (
    TASK_STATUS_COMPLETED,
    TASK_STATUS_PAUSED,
    GatewaySchedulerWorker,
    MongoScheduledTaskStore,
    ScheduledTaskError,
    StaticShardCoordinator,
    assign_shards,
    stable_task_shard,
)


class FakeInsertResult:
    def __init__(self, inserted_id: str) -> None:
        self.inserted_id = inserted_id


class FakeCursor:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents

    def sort(self, field_name: str, direction: int) -> "FakeCursor":
        reverse = direction < 0
        self._documents.sort(key=lambda document: document.get(field_name), reverse=reverse)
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
    ) -> None:
        document = self._stored_match(filter_query)
        if document is not None:
            _apply_update(document, update)
        elif upsert:
            new_document = dict(filter_query)
            _apply_update(new_document, update)
            self.documents.append(new_document)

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


class FailingExecutor:
    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> None:
        raise RuntimeError("executor failed")


def _store(shard_count: int = 16) -> MongoScheduledTaskStore:
    return MongoScheduledTaskStore(FakeCollection(), FakeCollection(), shard_count=shard_count)


def test_store_creates_required_indexes() -> None:
    tasks = FakeCollection()
    runs = FakeCollection()

    MongoScheduledTaskStore(tasks, runs)

    assert tasks.indexes == [
        {"keys": [("task_id", 1)], "unique": True, "name": "task_id_unique"},
        {
            "keys": [("shard_id", 1), ("status", 1), ("next_fire_at", 1)],
            "name": "shard_status_next_fire_at",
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
    ]


def test_create_once_task_sets_shard_and_active_status() -> None:
    store = _store(shard_count=8)
    first_fire_at = datetime(2026, 6, 8, 1, 2, 3, tzinfo=UTC)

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
    assert task["next_fire_at"] == first_fire_at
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
        recurrence_rule={"interval_seconds": 3600},
    )

    assert task["expires_at"] <= task["created_at"] + timedelta(days=90)

    with pytest.raises(ScheduledTaskError, match="expires_at exceeds"):
        store.create_task(
            task_id="task-2",
            user_id="user-1",
            task_type="email_reminder",
            payload={},
            schedule_type="recurring",
            first_fire_at=first_fire_at,
            recurrence_rule={"interval_seconds": 3600},
            expires_at=datetime.now(UTC) + timedelta(days=91),
        )


def test_assign_shards_is_even_and_unique() -> None:
    assignments = assign_shards(["worker-c", "worker-a", "worker-b"], 10)

    assert assignments == {
        "worker-a": [0, 3, 6, 9],
        "worker-b": [1, 4, 7],
        "worker-c": [2, 5, 8],
    }
    assert sorted(shard for shards in assignments.values() for shard in shards) == list(range(10))


def test_claim_due_task_is_atomic_and_respects_shards() -> None:
    store = _store(shard_count=8)
    now = datetime(2026, 6, 8, 1, 0, tzinfo=UTC)
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now - timedelta(seconds=1),
    )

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
    now = datetime.now(UTC) - timedelta(seconds=1)
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now,
    )
    worker = GatewaySchedulerWorker(
        store=store,
        coordinator=StaticShardCoordinator([task["shard_id"]]),
        worker_id="worker-1",
    )

    processed = asyncio.run(worker.tick())

    assert processed == 1
    assert store.get_task(user_id="user-1", task_id="task-1")["status"] == TASK_STATUS_COMPLETED
    assert store._runs.documents[0]["status"] == "succeeded"


def test_worker_failure_retries_then_pauses_after_retry_limit() -> None:
    store = _store(shard_count=8)
    now = datetime.now(UTC) - timedelta(seconds=1)
    task = store.create_task(
        task_id="task-1",
        user_id="user-1",
        task_type="email_reminder",
        payload={},
        schedule_type="once",
        first_fire_at=now,
        retry_policy={"max_attempts": 1, "backoff_seconds": [1]},
    )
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
            "first_fire_at": "2026-06-08T01:02:03Z",
        },
    )

    assert response.status_code == 200
    task = response.json()
    task_id = task["task_id"]
    assert task["status"] == "active"

    list_response = client.get("/v1/scheduled-tasks", params={"user_id": "user-1"})
    get_response = client.get(f"/v1/scheduled-tasks/{task_id}", params={"user_id": "user-1"})
    cancel_response = client.delete(f"/v1/scheduled-tasks/{task_id}", params={"user_id": "user-1"})

    assert list_response.status_code == 200
    assert len(list_response.json()["tasks"]) == 1
    assert get_response.status_code == 200
    assert get_response.json()["task_id"] == task_id
    assert cancel_response.status_code == 200
    assert cancel_response.json() == {
        "status": "canceled",
        "task_id": task_id,
        "user_id": "user-1",
    }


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
    for key, value in update.get("$set", {}).items():
        document[key] = value
    for key, value in update.get("$inc", {}).items():
        document[key] = document.get(key, 0) + value
