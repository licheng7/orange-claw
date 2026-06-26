"""MongoDB persistence for Gateway maintenance system tasks."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any

from orange_gateway.maintenance.constants import (
    SYSTEM_TASK_LOST_LOCK_ERROR_MESSAGE,
    SYSTEM_TASK_RUN_STATUS_FAILED,
    SYSTEM_TASK_RUN_STATUS_RUNNING,
    SYSTEM_TASK_RUN_STATUS_SUCCEEDED,
    SYSTEM_TASK_STATUS_ACTIVE,
)
from orange_gateway.maintenance.registry import SystemTaskResult
from orange_gateway.maintenance.utils import (
    _modified_count,
    _required_text,
    _return_document_after,
    duration_ms,
    utc_now,
)

logger = logging.getLogger("orange_gateway.system_tasks")


class MongoSystemTaskStore:
    """Persist system task definitions and maintenance run history in MongoDB."""

    def __init__(self, tasks_collection: Any, runs_collection: Any) -> None:
        """Store Mongo collections and create indexes used by system task workers."""

        self._tasks = tasks_collection
        self._runs = runs_collection
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: Any) -> MongoSystemTaskStore:
        """Build a system task store from gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for MongoDB system tasks.") from exc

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
            database[config.system_tasks_collection],
            database[config.system_task_runs_collection],
        )

    def _ensure_indexes(self) -> None:
        """Create lookup and due-scan indexes for system maintenance tasks."""

        self._tasks.create_index([("task_id", 1)], unique=True, name="task_id_unique")
        self._tasks.create_index(
            [("status", 1), ("next_run_at", 1)],
            name="status_next_run_at",
        )
        self._tasks.create_index([("locked_until", 1)], name="locked_until")
        self._runs.create_index([("run_id", 1)], unique=True, name="run_id_unique")
        self._runs.create_index(
            [("task_id", 1), ("started_at", -1)],
            name="task_started_at",
        )
        self._runs.create_index([("status", 1), ("started_at", -1)], name="status_started_at")

    def register_default_task(
        self,
        *,
        task_id: str,
        task_type: str,
        interval_seconds: float,
        payload: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Upsert a default system task while preserving locks and run statistics."""

        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than 0.")
        now = now or utc_now()
        resolved_task_id = _required_text(task_id)
        resolved_task_type = _required_text(task_type)
        existing = self._tasks.find_one({"task_id": resolved_task_id})
        defaults = {
            "task_id": resolved_task_id,
            "task_type": resolved_task_type,
            "status": SYSTEM_TASK_STATUS_ACTIVE,
            "interval_seconds": float(interval_seconds),
            "next_run_at": now,
            "locked_by": None,
            "locked_until": None,
            "payload": dict(payload or {}),
            "created_at": now,
            "updated_at": now,
            "last_success_at": None,
            "last_error_message": "",
        }
        if existing is None:
            self._tasks.update_one(
                {"task_id": resolved_task_id},
                {"$setOnInsert": defaults},
                upsert=True,
            )
            return dict(defaults)

        repairs = {
            key: value
            for key, value in defaults.items()
            if key not in existing and key not in {"locked_by", "locked_until", "created_at"}
        }
        if repairs:
            repairs["updated_at"] = now
            self._tasks.update_one({"task_id": resolved_task_id}, {"$set": repairs}, upsert=False)
            existing.update(repairs)
        return dict(existing)

    def claim_due_task(
        self,
        *,
        worker_id: str,
        now: datetime | None = None,
        lease_seconds: int = 300,
    ) -> dict[str, Any] | None:
        """Atomically claim the next due active system task."""

        if lease_seconds < 1:
            raise ValueError("lease_seconds must be at least 1.")
        now = now or utc_now()
        locked_until = now + timedelta(seconds=lease_seconds)
        return self._tasks.find_one_and_update(
            {
                "status": SYSTEM_TASK_STATUS_ACTIVE,
                "next_run_at": {"$lte": now},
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
                }
            },
            sort=[("next_run_at", 1), ("created_at", 1)],
            return_document=_return_document_after(),
        )

    def create_run_for_claim(
        self,
        *,
        task: dict[str, Any],
        worker_id: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Insert a running run document for an already claimed system task."""

        now = now or utc_now()
        run = {
            "run_id": str(uuid.uuid4()),
            "task_id": task["task_id"],
            "task_type": task["task_type"],
            "status": SYSTEM_TASK_RUN_STATUS_RUNNING,
            "worker_id": worker_id,
            "started_at": now,
            "finished_at": None,
            "duration_ms": None,
            "scanned_count": 0,
            "succeeded_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "error_message": "",
            "metadata": {},
        }
        self._runs.insert_one(run)
        return dict(run)

    def complete_success(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        result: SystemTaskResult,
        now: datetime | None = None,
    ) -> bool:
        """Record success and schedule the next scan only while this worker owns the lock."""

        now = now or utc_now()
        updated_task = self._tasks.update_one(
            self._task_lock_filter(task),
            {
                "$set": {
                    "locked_by": None,
                    "locked_until": None,
                    "next_run_at": now + timedelta(seconds=float(task["interval_seconds"])),
                    "updated_at": now,
                    "last_success_at": now,
                    "last_error_message": "",
                }
            },
            upsert=False,
        )
        if _modified_count(updated_task) == 0:
            self.mark_run_lost_lock(
                task=task,
                run=run,
                error_message=SYSTEM_TASK_LOST_LOCK_ERROR_MESSAGE,
                result=result,
                now=now,
            )
            return False
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": SYSTEM_TASK_RUN_STATUS_SUCCEEDED,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                    "scanned_count": result.scanned_count,
                    "succeeded_count": result.succeeded_count,
                    "failed_count": result.failed_count,
                    "skipped_count": result.skipped_count,
                    "error_message": "",
                    "metadata": dict(result.metadata or {}),
                }
            },
            upsert=False,
        )
        return True

    def complete_failure(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        error_message: str,
        result: SystemTaskResult | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Record failure and schedule retry only while this worker owns the lock."""

        now = now or utc_now()
        result = result or SystemTaskResult()
        safe_error = str(error_message)[:1000]
        updated_task = self._tasks.update_one(
            self._task_lock_filter(task),
            {
                "$set": {
                    "locked_by": None,
                    "locked_until": None,
                    "next_run_at": now + timedelta(seconds=float(task["interval_seconds"])),
                    "updated_at": now,
                    "last_error_message": safe_error,
                }
            },
            upsert=False,
        )
        if _modified_count(updated_task) == 0:
            self.mark_run_lost_lock(
                task=task,
                run=run,
                error_message=SYSTEM_TASK_LOST_LOCK_ERROR_MESSAGE,
                result=result,
                now=now,
            )
            return False
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": SYSTEM_TASK_RUN_STATUS_FAILED,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                    "scanned_count": result.scanned_count,
                    "succeeded_count": result.succeeded_count,
                    "failed_count": result.failed_count,
                    "skipped_count": result.skipped_count,
                    "error_message": safe_error,
                    "metadata": dict(result.metadata or {}),
                }
            },
            upsert=False,
        )
        return True

    def renew_task_lock(
        self,
        *,
        task: dict[str, Any],
        lease_seconds: int,
        now: datetime | None = None,
    ) -> bool:
        """Extend a system task lock if the current worker still owns it."""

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

    def mark_run_lost_lock(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        error_message: str,
        result: SystemTaskResult | None = None,
        now: datetime | None = None,
    ) -> None:
        """Mark a system run failed without changing the task after lock loss."""

        now = now or utc_now()
        result = result or SystemTaskResult()
        safe_error = str(error_message)[:1000]
        self._runs.update_one(
            {"run_id": run["run_id"]},
            {
                "$set": {
                    "status": SYSTEM_TASK_RUN_STATUS_FAILED,
                    "finished_at": now,
                    "duration_ms": duration_ms(run["started_at"], now),
                    "scanned_count": result.scanned_count,
                    "succeeded_count": result.succeeded_count,
                    "failed_count": result.failed_count,
                    "skipped_count": result.skipped_count,
                    "error_message": safe_error,
                    "metadata": dict(result.metadata or {}),
                }
            },
            upsert=False,
        )
        logger.warning(
            "gateway.system_task.lost_lock task_id=%s run_id=%s locked_by=%s",
            task.get("task_id"),
            run.get("run_id"),
            task.get("locked_by"),
        )

    def _task_lock_filter(self, task: dict[str, Any]) -> dict[str, Any]:
        """Return the Mongo filter proving the claimed system task lock is current."""

        return {
            "task_id": task["task_id"],
            "status": SYSTEM_TASK_STATUS_ACTIVE,
            "locked_by": task.get("locked_by"),
        }

