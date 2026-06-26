"""Utility helpers for Gateway maintenance task persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from typing import Any


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""

    return datetime.now(UTC)


def duration_ms(started_at: datetime, finished_at: datetime) -> int:
    """Return non-negative elapsed milliseconds between two timestamps."""

    started = normalize_utc(started_at)
    finished = normalize_utc(finished_at)
    return max(0, int((finished - started).total_seconds() * 1000))


def execution_duration_ms(started_at: float) -> int:
    """Return non-negative elapsed milliseconds from a monotonic start."""

    return max(0, int((perf_counter() - started_at) * 1000))


def _required_text(value: str) -> str:
    """Return stripped non-empty text or raise a value error."""

    resolved = value.strip()
    if not resolved:
        raise ValueError("Value must not be empty.")
    return resolved


def _return_document_after() -> Any:
    """Return PyMongo's AFTER constant when installed, with a test-friendly fallback."""

    try:
        from pymongo import ReturnDocument
    except ImportError:
        return True
    return ReturnDocument.AFTER


def _modified_count(result: Any) -> int:
    """Return an update result's modified count, treating test doubles as one change."""

    value = getattr(result, "modified_count", None)
    if value is None:
        return 1
    return int(value)


def normalize_utc(value: datetime) -> datetime:
    """Return a UTC-aware datetime, treating naive Mongo values as UTC."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
