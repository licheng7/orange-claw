"""MongoDB scheduled task and run persistence."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from orange_gateway.scheduling.constants import (
    DEFAULT_MAX_LIFETIME_DAYS,
    DEFAULT_RUNS_RETENTION_DAYS,
    DEFAULT_SHARD_COUNT,
    INFRA_RETRY_BACKOFF_SECONDS,
    LOST_LOCK_ERROR_MESSAGE,
    ORPHANED_RUN_ERROR_MESSAGE,
    RUN_STATUS_CLAIMED,
    RUN_STATUS_DEAD_LETTER,
    RUN_STATUS_FAILED,
    RUN_STATUS_RETRYING,
    RUN_STATUS_RUNNING,
    RUN_STATUS_SUCCEEDED,
    SCHEDULE_TYPE_ONCE,
    SCHEDULE_TYPE_RECURRING,
    SCHEDULED_TASK_PRECONDITION_FAILED,
    TASK_STATUS_ACTIVE,
    TASK_STATUS_CANCELED,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_EXPIRED,
    TASK_STATUS_PAUSED,
)
from orange_gateway.scheduling.coordinator import stable_task_shard
from orange_gateway.scheduling.errors import ScheduledTaskError
from orange_gateway.scheduling.recurrence import next_recurring_fire_at, validate_recurrence_rule
from orange_gateway.scheduling.utils import (
    _modified_count,
    _optional_text,
    _required_text,
    _return_document_after,
    ceil_to_next_minute,
    duration_ms,
    normalize_retry_policy,
    normalize_utc,
    retry_backoff_seconds,
    sanitize_run_metadata,
    utc_now,
    validate_timezone,
)

logger = logging.getLogger("orange_gateway.scheduler")

class MongoScheduledTaskStore:
    """Persist scheduled task definitions and per-trigger run history in MongoDB."""

    def __init__(
        self,
        tasks_collection: Any,
        runs_collection: Any,
        *,
        shard_count: int = DEFAULT_SHARD_COUNT,
        default_max_lifetime_days: int = DEFAULT_MAX_LIFETIME_DAYS,
        runs_retention_days: int = DEFAULT_RUNS_RETENTION_DAYS,
    ) -> None:
        """Store Mongo collections and create indexes required by scheduler queries."""

        if shard_count < 1:
            raise ValueError("shard_count must be at least 1.")
        if default_max_lifetime_days < 1:
            raise ValueError("default_max_lifetime_days must be at least 1.")
        if runs_retention_days < 1:
            raise ValueError("runs_retention_days must be at least 1.")
        self._tasks = tasks_collection
        self._runs = runs_collection
        self._shard_count = shard_count
        self._default_max_lifetime_days = default_max_lifetime_days
        self._runs_retention_days = runs_retention_days
        self._ensure_indexes()

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        shard_count: int = DEFAULT_SHARD_COUNT,
        default_max_lifetime_days: int = DEFAULT_MAX_LIFETIME_DAYS,
        runs_retention_days: int = DEFAULT_RUNS_RETENTION_DAYS,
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
            **config.client_timeout_kwargs(),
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
            runs_retention_days=runs_retention_days,
        )

    def _ensure_indexes(self) -> None:
        """Create lookup, scan, and idempotency indexes for scheduled tasks."""

        self._tasks.create_index([("task_id", 1)], unique=True, name="task_id_unique")
        self._tasks.create_index(
            [("shard_id", 1), ("status", 1), ("next_fire_at", 1), ("created_at", 1)],
            name="shard_status_next_fire_created",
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
        self._runs.create_index(
            [("status", 1), ("started_at", 1)],
            name="status_started_at",
        )
        # TTL index: terminal runs (finished_at is a date) are purged after the retention window so
        # the runs collection cannot grow without bound. In-flight runs (finished_at is null) carry
        # no date value and are never expired by the TTL monitor. NOTE: expireAfterSeconds is fixed
        # at creation; changing runs_retention_days requires dropping/recreating this index.
        self._runs.create_index(
            [("finished_at", 1)],
            name="runs_ttl",
            expireAfterSeconds=self._runs_retention_days * 24 * 60 * 60,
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
        task_content: str | None = None,
        source_session_id: str | None = None,
        source_channel: str = "tui",
        created_by: str = "api",
        recurrence_kind: str | None = None,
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

        resolved_timezone = validate_timezone(timezone)
        first_fire_at = ceil_to_next_minute(
            normalize_utc(first_fire_at, field_name="first_fire_at")
        )
        if first_fire_at <= now:
            raise ScheduledTaskError("first_fire_at must be in the future.")
        resolved_max_lifetime_days = max_lifetime_days or self._default_max_lifetime_days
        if resolved_max_lifetime_days < 1:
            raise ScheduledTaskError("max_lifetime_days must be at least 1.")
        if resolved_max_lifetime_days > self._default_max_lifetime_days:
            raise ScheduledTaskError("max_lifetime_days exceeds scheduler limit.")
        if resolved_schedule_type == SCHEDULE_TYPE_RECURRING:
            if not isinstance(recurrence_rule, dict) or not recurrence_rule:
                raise ScheduledTaskError("recurrence_rule is required for recurring tasks.")
            resolved_recurrence_kind = validate_recurrence_rule(
                recurrence_rule,
                recurrence_kind=recurrence_kind,
            )
            lifetime_limit = now + timedelta(days=resolved_max_lifetime_days)
            resolved_expires_at = (
                ceil_to_next_minute(normalize_utc(expires_at, field_name="expires_at"))
                if expires_at is not None
                else lifetime_limit
            )
            if resolved_expires_at > lifetime_limit:
                raise ScheduledTaskError("expires_at exceeds max_lifetime_days.")
            if resolved_expires_at <= first_fire_at:
                raise ScheduledTaskError("expires_at must be after first_fire_at.")
        else:
            resolved_recurrence_kind = None
            resolved_expires_at = (
                ceil_to_next_minute(normalize_utc(expires_at, field_name="expires_at"))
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
            "recurrence_kind": resolved_recurrence_kind,
            "timezone": resolved_timezone,
            "task_content": _optional_text(task_content),
            "source_session_id": _optional_text(source_session_id),
            "source_channel": _required_text(source_channel),
            "created_by": _required_text(created_by),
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

    def update_task(
        self,
        *,
        user_id: str,
        task_id: str,
        updates: dict[str, Any],
        expected_next_fire_at: datetime | None = None,
        expected_task_content: str | None = None,
    ) -> dict[str, Any] | None:
        """Validate preconditions and editable changes before updating one active task."""

        resolved_user_id = _required_text(user_id)
        resolved_task_id = _required_text(task_id)
        task_filter = {
            "user_id": resolved_user_id,
            "task_id": resolved_task_id,
            "status": {"$in": [TASK_STATUS_ACTIVE, TASK_STATUS_PAUSED]},
        }
        current = self._tasks.find_one(task_filter)
        if current is None:
            return None
        self._validate_task_preconditions(
            current,
            expected_next_fire_at=expected_next_fire_at,
            expected_task_content=expected_task_content,
        )
        if not updates:
            raise ScheduledTaskError("At least one scheduled task field must be updated.")

        normalized = self._normalize_task_update(current, updates)
        document = self._tasks.find_one_and_update(
            self._task_filter_with_preconditions(
                task_filter,
                expected_next_fire_at=expected_next_fire_at,
                expected_task_content=expected_task_content,
            ),
            {"$set": normalized},
            return_document=_return_document_after(),
        )
        if document is None:
            raise ScheduledTaskError(SCHEDULED_TASK_PRECONDITION_FAILED)
        return document

    def _normalize_task_update(
        self,
        current: dict[str, Any],
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        """Return validated Mongo update fields for an editable scheduled task change."""

        allowed_fields = {
            "task_content",
            "first_fire_at",
            "timezone",
            "schedule_type",
            "recurrence_kind",
            "recurrence_rule",
            "expires_at",
        }
        unsupported = sorted(set(updates) - allowed_fields)
        if unsupported:
            raise ScheduledTaskError(f"Unsupported scheduled task update fields: {unsupported}.")

        now = utc_now()
        schedule_type = _required_text(updates.get("schedule_type", current["schedule_type"]))
        if schedule_type not in {SCHEDULE_TYPE_ONCE, SCHEDULE_TYPE_RECURRING}:
            raise ScheduledTaskError("schedule_type must be 'once' or 'recurring'.")

        timezone = validate_timezone(updates.get("timezone", current["timezone"]))
        update_fire_at = updates.get(
            "first_fire_at",
            current.get("next_fire_at") or current["first_fire_at"],
        )
        next_fire_at = ceil_to_next_minute(
            normalize_utc(
                update_fire_at,
                field_name="first_fire_at",
            )
        )
        if next_fire_at <= now:
            raise ScheduledTaskError("first_fire_at must be in the future.")

        normalized: dict[str, Any] = {
            "schedule_type": schedule_type,
            "timezone": timezone,
            "next_fire_at": next_fire_at,
            "locked_by": None,
            "locked_until": None,
            "updated_at": now,
        }
        if "first_fire_at" in updates:
            normalized["first_fire_at"] = next_fire_at

        if "task_content" in updates:
            task_content = _optional_text(updates["task_content"])
            payload = dict(current.get("payload") or {})
            payload["task_content"] = task_content
            normalized["task_content"] = task_content
            normalized["payload"] = payload

        if schedule_type == SCHEDULE_TYPE_ONCE:
            normalized["recurrence_kind"] = None
            normalized["recurrence_rule"] = None
            normalized["expires_at"] = (
                ceil_to_next_minute(
                    normalize_utc(updates["expires_at"], field_name="expires_at")
                )
                if "expires_at" in updates and updates["expires_at"] is not None
                else None
            )
            return normalized

        recurrence_rule = updates.get("recurrence_rule", current.get("recurrence_rule"))
        if not isinstance(recurrence_rule, dict) or not recurrence_rule:
            raise ScheduledTaskError("recurrence_rule is required for recurring tasks.")
        recurrence_kind = validate_recurrence_rule(
            recurrence_rule,
            recurrence_kind=updates.get("recurrence_kind", current.get("recurrence_kind")),
        )
        expires_at = (
            ceil_to_next_minute(normalize_utc(updates["expires_at"], field_name="expires_at"))
            if "expires_at" in updates and updates["expires_at"] is not None
            else current.get("expires_at")
        )
        if expires_at is None:
            expires_at = now + timedelta(days=int(current["max_lifetime_days"]))
        else:
            expires_at = ceil_to_next_minute(normalize_utc(expires_at, field_name="expires_at"))
        lifetime_limit = now + timedelta(days=int(current["max_lifetime_days"]))
        if "expires_at" in updates and expires_at > lifetime_limit:
            raise ScheduledTaskError("expires_at exceeds max_lifetime_days.")
        if expires_at <= next_fire_at:
            raise ScheduledTaskError("expires_at must be after first_fire_at.")

        normalized["recurrence_kind"] = recurrence_kind
        normalized["recurrence_rule"] = dict(recurrence_rule)
        normalized["expires_at"] = expires_at
        return normalized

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

    def cancel_task(
        self,
        *,
        user_id: str,
        task_id: str,
        expected_next_fire_at: datetime | None = None,
        expected_task_content: str | None = None,
    ) -> dict[str, Any] | None:
        """Validate optional preconditions before soft-canceling one active task."""

        now = utc_now()
        resolved_user_id = _required_text(user_id)
        resolved_task_id = _required_text(task_id)
        task_filter = {
            "user_id": resolved_user_id,
            "task_id": resolved_task_id,
            "status": {"$in": [TASK_STATUS_ACTIVE, TASK_STATUS_PAUSED]},
        }
        current = self._tasks.find_one(task_filter)
        if current is None:
            return None
        self._validate_task_preconditions(
            current,
            expected_next_fire_at=expected_next_fire_at,
            expected_task_content=expected_task_content,
        )
        document = self._tasks.find_one_and_update(
            self._task_filter_with_preconditions(
                task_filter,
                expected_next_fire_at=expected_next_fire_at,
                expected_task_content=expected_task_content,
            ),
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
        if document is None:
            raise ScheduledTaskError(SCHEDULED_TASK_PRECONDITION_FAILED)
        return document

    def _validate_task_preconditions(
        self,
        current: dict[str, Any],
        *,
        expected_next_fire_at: datetime | None,
        expected_task_content: str | None,
    ) -> None:
        """Raise when caller-supplied task identity checks do not match current state."""

        if expected_next_fire_at is not None:
            expected_fire_at = normalize_utc(
                expected_next_fire_at,
                field_name="expected_next_fire_at",
            )
            current_next_fire_at = current.get("next_fire_at")
            if current_next_fire_at is None:
                raise ScheduledTaskError(SCHEDULED_TASK_PRECONDITION_FAILED)
            actual_fire_at = normalize_utc(current_next_fire_at, field_name="next_fire_at")
            if actual_fire_at != expected_fire_at:
                raise ScheduledTaskError(SCHEDULED_TASK_PRECONDITION_FAILED)
        if expected_task_content is not None:
            expected_content = _optional_text(expected_task_content)
            if expected_content is not None and current.get("task_content") != expected_content:
                raise ScheduledTaskError(SCHEDULED_TASK_PRECONDITION_FAILED)

    def _task_filter_with_preconditions(
        self,
        task_filter: dict[str, Any],
        *,
        expected_next_fire_at: datetime | None,
        expected_task_content: str | None,
    ) -> dict[str, Any]:
        """Return an atomic update filter that repeats any validated preconditions."""

        guarded_filter = dict(task_filter)
        if expected_next_fire_at is not None:
            guarded_filter["next_fire_at"] = normalize_utc(
                expected_next_fire_at,
                field_name="expected_next_fire_at",
            )
        if expected_task_content is not None:
            expected_content = _optional_text(expected_task_content)
            if expected_content is not None:
                guarded_filter["task_content"] = expected_content
        return guarded_filter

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
            "target_session_id": task.get("source_session_id"),
            "agent_trace_id": "",
            "agent_final_event": "",
            "agent_output_preview": "",
            "agent_error_message": "",
            "error_message": "",
            "started_at": now,
            "finished_at": None,
            "duration_ms": None,
            "next_retry_at": None,
        }
        run["execution_id"] = run["run_id"]
        self._runs.insert_one(run)
        return dict(run)

    def mark_run_running(
        self,
        *,
        task: dict[str, Any],
        run_id: str,
        now: datetime | None = None,
    ) -> bool:
        """Mark a claimed run as running only while the worker still owns the task lock."""

        now = now or utc_now()
        if not self.task_lock_owned(task=task):
            return False
        result = self._runs.update_one(
            {"run_id": run_id},
            {"$set": {"status": RUN_STATUS_RUNNING, "started_at": now}},
            upsert=False,
        )
        return _modified_count(result) > 0

    def renew_task_lock(
        self,
        *,
        task: dict[str, Any],
        lease_seconds: int,
        now: datetime | None = None,
    ) -> bool:
        """Extend the lock for an active task if the current worker still owns it."""

        if lease_seconds < 1:
            raise ValueError("lease_seconds must be at least 1.")
        now = now or utc_now()
        result = self._tasks.update_one(
            self._task_lock_filter(task),
            {
                "$set": {
                    "locked_until": now + timedelta(seconds=lease_seconds),
                    "updated_at": now,
                }
            },
            upsert=False,
        )
        return _modified_count(result) > 0

    def task_lock_owned(self, *, task: dict[str, Any]) -> bool:
        """Return whether the claimed task is still active and locked by this worker."""

        return self._tasks.find_one(self._task_lock_filter(task)) is not None

    def complete_success(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Mark a run succeeded and advance or finish its scheduled task."""

        now = now or utc_now()
        run_updates = {
            "status": RUN_STATUS_SUCCEEDED,
            "finished_at": now,
            "duration_ms": duration_ms(run["started_at"], now),
        }
        run_updates.update(sanitize_run_metadata(run_metadata))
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
        updated_task = self._tasks.find_one_and_update(
            self._task_lock_filter(task),
            {"$set": updates},
            return_document=_return_document_after(),
        )
        if updated_task is None:
            self.mark_run_lost_lock(
                task=task,
                run=run,
                error_message=LOST_LOCK_ERROR_MESSAGE,
                run_metadata=run_metadata,
                now=now,
            )
            return None
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {"$set": run_updates},
            upsert=False,
        )
        return updated_task

    def complete_failure(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        error_message: str,
        run_metadata: dict[str, Any] | None = None,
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
        run_updates = {
            "status": run_status,
            "error_message": error_message,
            "finished_at": now,
            "duration_ms": duration_ms(run["started_at"], now),
            "next_retry_at": next_retry_at,
        }
        metadata_updates = sanitize_run_metadata(run_metadata)
        if not metadata_updates.get("agent_error_message"):
            metadata_updates["agent_error_message"] = error_message
        run_updates.update(metadata_updates)
        updated_task = self._tasks.find_one_and_update(
            self._task_lock_filter(task),
            {"$set": task_updates},
            return_document=_return_document_after(),
        )
        if updated_task is None:
            self.mark_run_lost_lock(
                task=task,
                run=run,
                error_message=LOST_LOCK_ERROR_MESSAGE,
                run_metadata=run_metadata,
                now=now,
            )
            return None
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {"$set": run_updates},
            upsert=False,
        )
        return updated_task

    def release_for_infra_retry(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        error_message: str,
        now: datetime | None = None,
    ) -> None:
        """Release a claim after a transient infrastructure outage without spending retry budget.

        Unlike complete_failure, this does NOT advance the attempt counter toward dead-letter.
        It pushes next_fire_at a short fixed backoff into the future (INFRA_RETRY_BACKOFF_SECONDS)
        so the task is not re-claimed within the same poll batch (a within-tick retry storm) yet
        still retries on a later tick until the dependency (e.g. the Gateway) recovers. The run is
        recorded as RETRYING. If the lock was lost in the meantime, the run is marked lost-lock.
        """

        now = now or utc_now()
        next_fire_at = now + timedelta(seconds=INFRA_RETRY_BACKOFF_SECONDS)
        updated_task = self._tasks.find_one_and_update(
            self._task_lock_filter(task),
            {
                "$set": {
                    "locked_by": None,
                    "locked_until": None,
                    "next_fire_at": next_fire_at,
                    "updated_at": now,
                }
            },
            return_document=_return_document_after(),
        )
        if updated_task is None:
            self.mark_run_lost_lock(
                task=task,
                run=run,
                error_message=LOST_LOCK_ERROR_MESSAGE,
                now=now,
            )
            return
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": RUN_STATUS_RETRYING,
                    "error_message": error_message,
                    "agent_error_message": error_message,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                    "next_retry_at": next_fire_at,
                }
            },
            upsert=False,
        )

    def mark_run_lost_lock(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        error_message: str,
        run_metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        """Mark a run failed when completion cannot safely mutate the task document."""

        now = now or utc_now()
        metadata_updates = sanitize_run_metadata(run_metadata)
        if not metadata_updates.get("agent_error_message"):
            metadata_updates["agent_error_message"] = error_message
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": RUN_STATUS_FAILED,
                    "error_message": error_message,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                    "next_retry_at": None,
                    **metadata_updates,
                }
            },
            upsert=False,
        )
        logger.warning(
            "scheduler.task.lost_lock task_id=%s run_id=%s locked_by=%s",
            task.get("task_id"),
            run.get("run_id"),
            task.get("locked_by"),
        )

    def reap_orphaned_runs(
        self,
        *,
        orphan_after_seconds: float,
        now: datetime | None = None,
    ) -> int:
        """Fail runs left in claimed/running long past any lease and return how many were reaped.

        A worker that dies mid-execution leaves its run non-terminal forever: the task itself is
        re-claimed once its lease expires, but the abandoned run is never reconciled, so run
        history and dashboards keep showing a phantom 'running' attempt. This periodic sweep marks
        such stale runs FAILED. orphan_after_seconds must exceed the longest expected execution so a
        still-running run is never reaped prematurely; even if it were, a later completion for that
        run id overwrites the status with the true outcome, so the sweep is safe and idempotent.
        """

        if orphan_after_seconds <= 0:
            raise ValueError("orphan_after_seconds must be greater than 0.")
        now = now or utc_now()
        cutoff = now - timedelta(seconds=orphan_after_seconds)
        result = self._runs.update_many(
            {
                "status": {"$in": [RUN_STATUS_CLAIMED, RUN_STATUS_RUNNING]},
                "started_at": {"$lt": cutoff},
            },
            {
                "$set": {
                    "status": RUN_STATUS_FAILED,
                    "error_message": ORPHANED_RUN_ERROR_MESSAGE,
                    "agent_error_message": ORPHANED_RUN_ERROR_MESSAGE,
                    "finished_at": now,
                    "next_retry_at": None,
                }
            },
        )
        reaped = _modified_count(result)
        if reaped:
            logger.warning("scheduler.runs.reaped count=%s cutoff=%s", reaped, cutoff.isoformat())
        return reaped

    def _task_lock_filter(self, task: dict[str, Any]) -> dict[str, Any]:
        """Return the Mongo filter proving the claimed task lock is still current."""

        return {
            "task_id": task["task_id"],
            "status": TASK_STATUS_ACTIVE,
            "locked_by": task.get("locked_by"),
        }

    def list_runs(
        self,
        *,
        user_id: str,
        task_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return recent run history for one user, optionally scoped to one task."""

        if limit < 1:
            raise ScheduledTaskError("limit must be at least 1.")
        query: dict[str, Any] = {"user_id": _required_text(user_id)}
        if task_id is not None:
            query["task_id"] = _required_text(task_id)
        cursor = self._runs.find(query).sort("started_at", -1).limit(limit)
        return list(cursor)
