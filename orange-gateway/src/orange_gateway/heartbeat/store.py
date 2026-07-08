"""MongoDB persistence for Gateway online heartbeat run history."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from orange_gateway.maintenance.utils import duration_ms

HEARTBEAT_RUN_STATUS_RUNNING = "running"
HEARTBEAT_RUN_STATUS_SKIPPED = "skipped"
HEARTBEAT_RUN_STATUS_SUCCEEDED = "succeeded"
HEARTBEAT_RUN_STATUS_FAILED = "failed"
AGENT_OUTPUT_PREVIEW_CHARS = 500


class MongoHeartbeatRunStore:
    """Persist one record for each Gateway online heartbeat round."""

    def __init__(self, collection: Any) -> None:
        """Store the Mongo collection and create indexes for heartbeat lookups."""

        self._collection = collection
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: Any) -> MongoHeartbeatRunStore:
        """Build a heartbeat run store from gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for MongoDB heartbeat runs.") from exc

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
        return cls(database[config.heartbeat_runs_collection])

    def _ensure_indexes(self) -> None:
        """Create idempotency and query indexes used by the Gateway heartbeat API."""

        self._collection.create_index([("run_id", 1)], unique=True, name="run_id_unique")
        self._collection.create_index(
            [("user_id", 1), ("session_id", 1), ("started_at", -1)],
            name="user_session_started_at",
        )
        self._collection.create_index([("trace_id", 1)], name="trace_id")

    def create_run(
        self,
        *,
        run_id: str,
        user_id: str,
        session_id: str,
        trace_id: str,
        timezone: str,
        triggered_at: str,
        prepare_request: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Insert a running heartbeat record before prepare work begins."""

        started_at = now or utc_now()
        document = {
            "run_id": _required_text(run_id),
            "user_id": _required_text(user_id),
            "session_id": _required_text(session_id),
            "trace_id": _required_text(trace_id),
            "timezone": _required_text(timezone),
            "triggered_at": _required_text(triggered_at),
            "status": HEARTBEAT_RUN_STATUS_RUNNING,
            "prepare_request": dict(prepare_request),
            "prepare_response": None,
            "agent_input": "",
            "agent_output": "",
            "agent_output_preview": "",
            "selected_entries": [],
            "skipped_reason": "",
            "error_message": "",
            "started_at": started_at,
            "finished_at": None,
            "duration_ms": None,
            "updated_at": started_at,
        }
        self._collection.insert_one(document)
        return dict(document)

    def complete_skipped(
        self,
        *,
        run_id: str,
        skipped_reason: str,
        prepare_response: dict[str, Any] | None = None,
        agent_input: str = "",
        agent_output: str = "",
        selected_entries: list[Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        """Mark a heartbeat run skipped after prepare, empty input, or empty output."""

        self._complete(
            run_id=run_id,
            status=HEARTBEAT_RUN_STATUS_SKIPPED,
            now=now,
            updates={
                "prepare_response": (
                    dict(prepare_response) if prepare_response is not None else None
                ),
                "agent_input": agent_input,
                "agent_output": agent_output,
                "agent_output_preview": preview_text(agent_output, AGENT_OUTPUT_PREVIEW_CHARS),
                "selected_entries": list(selected_entries or []),
                "skipped_reason": _required_text(skipped_reason),
                "error_message": "",
            },
        )

    def complete_success(
        self,
        *,
        run_id: str,
        prepare_response: dict[str, Any],
        agent_input: str,
        agent_output: str,
        selected_entries: list[Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        """Mark a heartbeat run succeeded after Agent output is pushed to the session."""

        self._complete(
            run_id=run_id,
            status=HEARTBEAT_RUN_STATUS_SUCCEEDED,
            now=now,
            updates={
                "prepare_response": dict(prepare_response),
                "agent_input": agent_input,
                "agent_output": agent_output,
                "agent_output_preview": preview_text(agent_output, AGENT_OUTPUT_PREVIEW_CHARS),
                "selected_entries": list(selected_entries or []),
                "skipped_reason": "",
                "error_message": "",
            },
        )

    def complete_failure(
        self,
        *,
        run_id: str,
        error_message: str,
        prepare_response: dict[str, Any] | None = None,
        agent_input: str = "",
        agent_output: str = "",
        selected_entries: list[Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        """Mark a heartbeat run failed with a concise error summary."""

        self._complete(
            run_id=run_id,
            status=HEARTBEAT_RUN_STATUS_FAILED,
            now=now,
            updates={
                "prepare_response": (
                    dict(prepare_response) if prepare_response is not None else None
                ),
                "agent_input": agent_input,
                "agent_output": agent_output,
                "agent_output_preview": preview_text(agent_output, AGENT_OUTPUT_PREVIEW_CHARS),
                "selected_entries": list(selected_entries or []),
                "skipped_reason": "",
                "error_message": compact_error_message(error_message),
            },
        )

    def has_running_session(self, *, user_id: str, session_id: str) -> bool:
        """Return whether a user session already has an unfinished heartbeat run."""

        return (
            self._collection.find_one(
                {
                    "user_id": _required_text(user_id),
                    "session_id": _required_text(session_id),
                    "status": HEARTBEAT_RUN_STATUS_RUNNING,
                }
            )
            is not None
        )

    def _complete(
        self,
        *,
        run_id: str,
        status: str,
        updates: dict[str, Any],
        now: datetime | None,
    ) -> None:
        """Apply terminal status fields and duration to one heartbeat run."""

        finished_at = now or utc_now()
        current = self._collection.find_one({"run_id": _required_text(run_id)})
        started_at = current.get("started_at") if isinstance(current, dict) else finished_at
        if not isinstance(started_at, datetime):
            started_at = finished_at
        update_fields = {
            "status": status,
            "finished_at": finished_at,
            "duration_ms": duration_ms(started_at, finished_at),
            "updated_at": finished_at,
        }
        update_fields.update(updates)
        self._collection.update_one(
            {"run_id": _required_text(run_id)},
            {"$set": update_fields},
            upsert=False,
        )

    def list_runs(self, *, user_id: str, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent heartbeat runs for one user session, newest first."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")
        cursor = self._collection.find(
            {
                "user_id": _required_text(user_id),
                "session_id": _required_text(session_id),
            }
        ).sort("started_at", -1)
        return list(cursor)[:limit]


def preview_text(value: str, limit: int) -> str:
    """Return a compact text preview limited to the requested number of characters."""

    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 3)] + "..."


def compact_error_message(value: object, limit: int = 500) -> str:
    """Return a one-line error summary suitable for persisted observability records."""

    message = " ".join(str(value).split())
    if not message:
        message = "Heartbeat run failed."
    if len(message) <= limit:
        return message
    return message[: max(0, limit - 3)] + "..."


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


def _required_text(value: object) -> str:
    """Return stripped non-empty text or raise a validation error."""

    text = str(value).strip()
    if not text:
        raise ValueError("Required text fields must not be empty.")
    return text
