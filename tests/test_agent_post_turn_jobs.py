from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from typing import Any

from orange_agent.post_turn_jobs import (
    DEFAULT_JOB_TYPES,
    JOB_STATUS_DEAD_LETTER,
    JOB_STATUS_PENDING,
    JOB_STATUS_RETRYING,
    JOB_STATUS_RUNNING,
    JOB_STATUS_SUCCEEDED,
    JOB_TYPE_LONG_TERM_MEMORY,
    JOB_TYPE_MEMORY_PREDICTION,
    JOB_TYPE_REFLECTION,
    MongoPostTurnJobStore,
    PostTurnRecord,
    utc_now,
)


class FakeUpdateResult:
    """Minimal pymongo update result used by the post-turn store tests."""

    def __init__(self, modified_count: int) -> None:
        """Store the number of documents changed by the fake update."""

        self.modified_count = modified_count


def _matches(document: dict[str, Any], filter_query: dict[str, Any]) -> bool:
    """Return whether a fake Mongo document satisfies supported filters."""

    for key, expected in filter_query.items():
        if key == "$or":
            if not any(_matches(document, item) for item in expected):
                return False
            continue
        if isinstance(expected, dict):
            value = document.get(key)
            if "$in" in expected and value not in expected["$in"]:
                return False
            if "$lte" in expected and not (value is not None and value <= expected["$lte"]):
                return False
            if "$exists" in expected and (key in document) is not bool(expected["$exists"]):
                return False
            continue
        if document.get(key) != expected:
            return False
    return True


def _apply_update(document: dict[str, Any], update: dict[str, Any], *, inserting: bool) -> None:
    """Apply the subset of Mongo update operators needed by these tests."""

    for key, values in update.items():
        if key == "$set":
            document.update(deepcopy(values))
        elif key == "$setOnInsert" and inserting:
            document.update(deepcopy(values))
        elif key == "$inc":
            for field, amount in values.items():
                document[field] = int(document.get(field) or 0) + int(amount)


class FakeCollection:
    """Tiny in-memory Mongo collection fake for durable job store tests."""

    def __init__(self) -> None:
        """Initialize empty documents and captured indexes."""

        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        """Record requested indexes without enforcing them."""

        self.indexes.append({"keys": keys, **kwargs})
        return str(kwargs.get("name", len(self.indexes)))

    def update_one(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> FakeUpdateResult:
        """Apply one fake update, inserting on upsert when no document matches."""

        for document in self.documents:
            if _matches(document, filter_query):
                _apply_update(document, update, inserting=False)
                return FakeUpdateResult(1)
        if not upsert:
            return FakeUpdateResult(0)
        document = {
            key: deepcopy(value)
            for key, value in filter_query.items()
            if not key.startswith("$") and not isinstance(value, dict)
        }
        _apply_update(document, update, inserting=True)
        self.documents.append(document)
        return FakeUpdateResult(1)

    def find_one(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        """Return the first matching fake document."""

        for document in self.documents:
            if _matches(document, filter_query):
                return deepcopy(document)
        return None

    def find(
        self,
        filter_query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Return all matching fake documents with optional field projection."""

        matches = [
            deepcopy(document)
            for document in self.documents
            if _matches(document, filter_query)
        ]
        if projection is None:
            return matches
        fields = {field for field, enabled in projection.items() if enabled}
        return [
            {field: document[field] for field in fields if field in document}
            for document in matches
        ]

    def count_documents(self, filter_query: dict[str, Any]) -> int:
        """Count fake documents matching a Mongo-style filter subset."""

        return sum(1 for document in self.documents if _matches(document, filter_query))

    def find_one_and_update(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        sort: list[tuple[str, int]] | None = None,
        return_document: Any = None,
    ) -> dict[str, Any] | None:
        """Find, update, and return one matching fake document."""

        _ = return_document
        documents = list(self.documents)
        if sort:
            documents.sort(key=lambda document: tuple(document.get(key) for key, _order in sort))
        for candidate in documents:
            if not _matches(candidate, filter_query):
                continue
            index = self.documents.index(candidate)
            _apply_update(self.documents[index], update, inserting=False)
            return deepcopy(self.documents[index])
        return None


def _turn() -> PostTurnRecord:
    """Build one durable post-turn fact record for store tests."""

    return PostTurnRecord.create(
        trace_id="trace-1",
        user_id="user-1",
        session_id="session-1",
        source="tui",
        user_message="hello",
        agent_output="done",
        tool_calls=[],
        runtime_events=[],
        mentioned_at=utc_now().isoformat(),
        recent_history=[],
    )


def test_post_turn_store_creates_fact_and_idempotent_jobs() -> None:
    """Verify turn facts and job records are created once per turn/job type."""

    turns = FakeCollection()
    jobs = FakeCollection()
    store = MongoPostTurnJobStore(turns, jobs)
    turn = _turn()

    first = store.create_turn_and_jobs(turn, job_types=[JOB_TYPE_LONG_TERM_MEMORY])
    second = store.create_turn_and_jobs(turn, job_types=[JOB_TYPE_LONG_TERM_MEMORY])

    assert first == second == [f"{turn.turn_id}:{JOB_TYPE_LONG_TERM_MEMORY}"]
    assert len(turns.documents) == 1
    assert len(jobs.documents) == 1
    assert jobs.documents[0]["status"] == JOB_STATUS_PENDING
    assert jobs.documents[0]["attempts"] == 0


def test_default_post_turn_jobs_exclude_prediction_marker() -> None:
    """Verify default durable jobs do not create no-op prediction marker work."""

    assert JOB_TYPE_MEMORY_PREDICTION not in DEFAULT_JOB_TYPES


def test_default_post_turn_jobs_include_reflection_jobs() -> None:
    """Verify reflection is scheduled as a first-class durable post-turn job."""

    assert JOB_TYPE_REFLECTION in DEFAULT_JOB_TYPES


def test_post_turn_store_reports_queue_stats() -> None:
    """Verify queue diagnostics expose status depths and oldest pending age."""

    turns = FakeCollection()
    jobs = FakeCollection()
    store = MongoPostTurnJobStore(turns, jobs)
    turn = _turn()
    store.create_turn_and_jobs(turn, job_types=[JOB_TYPE_LONG_TERM_MEMORY])
    jobs.documents[0]["created_at"] = utc_now() - timedelta(seconds=5)
    jobs.documents[0]["next_run_at"] = utc_now() - timedelta(seconds=5)

    stats = store.queue_stats()

    assert stats["pending"] == 1
    assert stats["retrying"] == 0
    assert stats["dead_letter"] == 0
    assert stats["oldest_pending_age_seconds"] >= 0


def test_post_turn_store_claim_success_retry_and_dead_letter() -> None:
    """Verify claim locking, success, retry, and dead-letter state transitions."""

    turns = FakeCollection()
    jobs = FakeCollection()
    store = MongoPostTurnJobStore(turns, jobs)
    turn = _turn()
    store.create_turn_and_jobs(turn, job_types=[JOB_TYPE_LONG_TERM_MEMORY])

    claimed = store.claim_due_jobs(worker_id="worker-1", lease_seconds=30, limit=1)

    assert len(claimed) == 1
    assert claimed[0]["status"] == JOB_STATUS_RUNNING
    assert claimed[0]["attempts"] == 1
    assert store.claim_due_jobs(worker_id="worker-2", lease_seconds=30, limit=1) == []

    store.mark_failed(
        claimed[0],
        worker_id="worker-1",
        error="boom",
        retry_backoff_seconds=1,
        max_attempts=3,
    )
    assert jobs.documents[0]["status"] == JOB_STATUS_RETRYING
    assert jobs.documents[0]["last_error"] == "boom"

    jobs.documents[0]["next_run_at"] = utc_now() - timedelta(seconds=1)
    claimed_again = store.claim_due_jobs(worker_id="worker-2", lease_seconds=30, limit=1)
    store.mark_succeeded(str(claimed_again[0]["job_id"]), worker_id="worker-2")
    assert jobs.documents[0]["status"] == JOB_STATUS_SUCCEEDED

    jobs.documents[0]["status"] = JOB_STATUS_RUNNING
    jobs.documents[0]["locked_by"] = "worker-3"
    jobs.documents[0]["attempts"] = 3
    store.mark_failed(
        jobs.documents[0],
        worker_id="worker-3",
        error="fatal",
        retry_backoff_seconds=1,
        max_attempts=3,
    )
    assert jobs.documents[0]["status"] == JOB_STATUS_DEAD_LETTER
