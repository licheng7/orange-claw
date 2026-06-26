"""Small validation and Mongo helper functions for scheduled tasks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from orange_gateway.scheduling.constants import AGENT_OUTPUT_PREVIEW_CHARS, DEFAULT_RETRY_POLICY
from orange_gateway.scheduling.errors import ScheduledTaskError


def sanitize_run_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return only supported run result fields with string values normalized and length-capped.

    Free-form text fields (agent output preview and error message) are truncated to
    AGENT_OUTPUT_PREVIEW_CHARS so a large agent output or error blob cannot bloat the run document,
    its indexes, or list_runs payloads (and never approaches the 16 MB document ceiling).
    """

    if not metadata:
        return {}
    allowed_fields = {
        "target_session_id",
        "agent_trace_id",
        "agent_final_event",
        "agent_output_preview",
        "agent_error_message",
    }
    capped_fields = {"agent_output_preview", "agent_error_message"}
    sanitized: dict[str, Any] = {}
    for field_name in allowed_fields:
        value = metadata.get(field_name)
        if value is None:
            continue
        text = str(value)
        if field_name in capped_fields and len(text) > AGENT_OUTPUT_PREVIEW_CHARS:
            text = text[:AGENT_OUTPUT_PREVIEW_CHARS]
        sanitized[field_name] = text
    return sanitized


def ceil_to_next_minute(value: datetime) -> datetime:
    """Round a datetime up to minute precision without moving exact minutes."""

    if value.second == 0 and value.microsecond == 0:
        return value
    return (value + timedelta(minutes=1)).replace(second=0, microsecond=0)


def validate_timezone(value: str) -> str:
    """Return a valid IANA timezone name or raise a scheduler validation error."""

    timezone = _required_text(value)
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ScheduledTaskError(f"Unknown timezone: {timezone}") from exc
    return timezone


def _preview_text(value: str, limit: int) -> str:
    """Return a compact text preview limited to the requested number of characters."""

    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 3)] + "..."


def _next_month(year: int, month: int) -> tuple[int, int]:
    """Return the year and month immediately after the provided local month."""

    if month == 12:
        return year + 1, 1
    return year, month + 1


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
    """Return a timezone-aware UTC datetime, treating MongoDB naive values as UTC."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def duration_ms(started_at: datetime, finished_at: datetime) -> int:
    """Return non-negative whole milliseconds between two datetimes."""

    started = normalize_utc(started_at, field_name="started_at")
    finished = normalize_utc(finished_at, field_name="finished_at")
    return max(0, int((finished - started).total_seconds() * 1000))


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


def _required_text(value: str) -> str:
    """Return stripped non-empty text or raise a scheduler validation error."""

    value = str(value).strip()
    if not value:
        raise ScheduledTaskError("Required text fields must not be empty.")
    return value


def _optional_text(value: Any) -> str | None:
    """Return stripped optional text, preserving None and rejecting blank strings."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise ScheduledTaskError("Optional text fields must not be blank when supplied.")
    return text


def _return_document_after() -> Any:
    """Return PyMongo's AFTER sentinel without importing pymongo at module import time."""

    from pymongo import ReturnDocument

    return ReturnDocument.AFTER


def _modified_count(result: Any) -> int:
    """Return an update result's modified count, treating legacy test doubles as changed."""

    value = getattr(result, "modified_count", None)
    if value is None:
        return 1
    return int(value)
