"""Agent execution observation records for production and eval requests."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from orange_agent.config import AgentConfig

RUN_STATUS_CANCELED = "canceled"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_INTERRUPTED = "interrupted"
RUN_STATUS_SUCCEEDED = "succeeded"

_SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[^'\"\s,}]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{12,}"),
]


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp for observation documents."""

    return datetime.now(UTC)


def elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start timestamp."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


def sanitize_text(value: Any, *, limit: int = 500) -> str:
    """Return a redacted and bounded one-line representation for persisted diagnostics."""

    text = " ".join(str(value).split())
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_redact_match, text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def sanitize_json(value: Any, *, limit: int = 500) -> Any:
    """Recursively redact secret-looking fields and truncate long scalar values."""

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _is_secret_key(key_text):
                sanitized[key_text] = "[redacted]"
            else:
                sanitized[key_text] = sanitize_json(item, limit=limit)
        return sanitized
    if isinstance(value, list):
        return [sanitize_json(item, limit=limit) for item in value[:50]]
    if isinstance(value, str):
        return sanitize_text(value, limit=limit)
    if isinstance(value, int | float | bool) or value is None:
        return value
    return sanitize_text(value, limit=limit)


def _is_secret_key(key: str) -> bool:
    """Return whether a JSON key name should never have its raw value persisted."""

    lowered = key.lower()
    return any(part in lowered for part in ("api_key", "apikey", "token", "secret", "password"))


def _redact_match(match: re.Match[str]) -> str:
    """Return a stable replacement for supported secret text patterns."""

    if match.lastindex:
        return f"{match.group(1)}=[redacted]"
    return "[redacted]"


@dataclass(slots=True)
class AgentObservationRun:
    """Mutable in-flight observation state for one Agent chat stream."""

    run_id: str
    trace_id: str
    execution_id: str
    user_id: str
    session_id: str
    source: str
    status: str = "running"
    started_at: datetime = field(default_factory=utc_now)
    perf_started_at: float = field(default_factory=time.perf_counter)
    ended_at: datetime | None = None
    elapsed_ms: int | None = None
    model: str = ""
    provider: str = ""
    route_mode: str = ""
    error_type: str | None = None
    error_message: str | None = None
    event_count: int = 0
    artifact_count: int = 0
    output_chars: int = 0
    output_preview: str = ""
    truncated: bool = False


class AgentObservationStore:
    """Persist sanitized Agent run, event, and artifact observation documents."""

    def __init__(
        self,
        runs_collection: Any,
        events_collection: Any,
        artifacts_collection: Any,
    ) -> None:
        """Store Mongo collections and create lookup indexes when available."""

        self._runs = runs_collection
        self._events = events_collection
        self._artifacts = artifacts_collection
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: AgentConfig) -> AgentObservationStore:
        """Build a Mongo-backed observation store from Agent configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for Agent observability.") from exc
        mongo = config.memory.mongodb
        kwargs: dict[str, Any] = {
            "host": mongo.host,
            "port": mongo.port,
            "authSource": mongo.auth_source,
        }
        if mongo.username is not None:
            kwargs["username"] = mongo.username
        if mongo.password is not None:
            kwargs["password"] = mongo.password.get_secret_value()
        client = MongoClient(**kwargs)
        database = client[mongo.database]
        observation = config.observability
        return cls(
            database[observation.runs_collection],
            database[observation.events_collection],
            database[observation.artifacts_collection],
        )

    def _ensure_indexes(self) -> None:
        """Create best-effort indexes for trace lookup and run drill-down."""

        for collection, specs in (
            (self._runs, [([("run_id", 1)], True), ([("trace_id", 1)], False)]),
            (self._events, [([("run_id", 1), ("sequence", 1)], False)]),
            (self._artifacts, [([("run_id", 1), ("kind", 1)], False)]),
        ):
            create_index = getattr(collection, "create_index", None)
            if create_index is None:
                continue
            for keys, unique in specs:
                try:
                    create_index(keys, unique=unique)
                except Exception:
                    continue

    def start_run(self, run: AgentObservationRun) -> None:
        """Insert or upsert the initial running state for one Agent execution."""

        document = {
            "run_id": run.run_id,
            "trace_id": run.trace_id,
            "execution_id": run.execution_id,
            "user_id": run.user_id,
            "session_id": run.session_id,
            "source": run.source,
            "status": run.status,
            "started_at": run.started_at,
            "ended_at": None,
            "elapsed_ms": None,
            "model": run.model,
            "provider": run.provider,
            "route_mode": run.route_mode,
            "error_type": None,
            "error_message": None,
            "event_count": 0,
            "artifact_count": 0,
            "truncated": False,
        }
        self._runs.update_one({"run_id": run.run_id}, {"$setOnInsert": document}, upsert=True)

    def record_event(
        self,
        run: AgentObservationRun,
        *,
        kind: str,
        payload: dict[str, Any],
        max_events: int,
        preview_chars: int,
    ) -> None:
        """Persist one sanitized event unless the configured per-run cap is exceeded."""

        if run.event_count >= max_events:
            run.truncated = True
            return
        run.event_count += 1
        self._events.insert_one(
            {
                "event_id": str(uuid4()),
                "run_id": run.run_id,
                "trace_id": run.trace_id,
                "sequence": run.event_count,
                "kind": sanitize_text(kind, limit=120),
                "payload": sanitize_json(payload, limit=preview_chars),
                "created_at": utc_now(),
            }
        )

    def record_artifact(
        self,
        run: AgentObservationRun,
        *,
        kind: str,
        payload: dict[str, Any],
        preview_chars: int,
        max_artifacts: int | None = None,
    ) -> None:
        """Persist one sanitized diagnostic artifact for a run within an optional cap."""

        if max_artifacts is not None and run.artifact_count >= max_artifacts:
            run.truncated = True
            return
        run.artifact_count += 1
        self._artifacts.insert_one(
            {
                "artifact_id": str(uuid4()),
                "run_id": run.run_id,
                "trace_id": run.trace_id,
                "kind": sanitize_text(kind, limit=120),
                "payload": sanitize_json(payload, limit=preview_chars),
                "created_at": utc_now(),
            }
        )

    def finish_run(
        self,
        run: AgentObservationRun,
        *,
        status: str,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Mark a run terminal with elapsed time and sanitized error details."""

        run.status = status
        run.ended_at = utc_now()
        run.elapsed_ms = elapsed_ms(run.perf_started_at)
        run.error_type = error_type
        run.error_message = sanitize_text(error_message or "", limit=500) or None
        self._runs.update_one(
            {"run_id": run.run_id},
            {
                "$set": {
                    "status": run.status,
                    "ended_at": run.ended_at,
                    "elapsed_ms": run.elapsed_ms,
                    "route_mode": run.route_mode,
                    "error_type": run.error_type,
                    "error_message": run.error_message,
                    "event_count": run.event_count,
                    "artifact_count": run.artifact_count,
                    "truncated": run.truncated,
                }
            },
            upsert=True,
        )

    def capture_output_delta(
        self,
        run: AgentObservationRun,
        content: Any,
        *,
        preview_chars: int,
    ) -> None:
        """Aggregate assistant output text locally for a single terminal artifact write."""

        text = str(content or "")
        if not text:
            return
        run.output_chars += len(text)
        remaining = preview_chars - len(run.output_preview)
        if remaining <= 0:
            run.truncated = True
            return
        run.output_preview += text[:remaining]
        if len(text) > remaining:
            run.truncated = True

    def record_output_summary(
        self,
        run: AgentObservationRun,
        *,
        preview_chars: int,
        max_artifacts: int | None = None,
    ) -> None:
        """Persist the aggregated assistant output preview once at stream completion."""

        if run.output_chars <= 0:
            return
        self.record_artifact(
            run,
            kind="output_summary",
            payload={
                "content_chars": run.output_chars,
                "content_preview": run.output_preview,
            },
            preview_chars=preview_chars,
            max_artifacts=max_artifacts,
        )


def new_observation_run(request: Any, config: AgentConfig) -> AgentObservationRun:
    """Create an initialized observation run from a chat request and Agent config."""

    trace_id = str(request.trace_id or "").strip()
    execution_id = str(request.execution_id or trace_id).strip()
    return AgentObservationRun(
        run_id=f"agent-run-{uuid4()}",
        trace_id=trace_id,
        execution_id=execution_id,
        user_id=str(request.user_id),
        session_id=str(request.session_id),
        source=str(request.source),
        model=config.model,
        provider=config.provider_name,
    )
