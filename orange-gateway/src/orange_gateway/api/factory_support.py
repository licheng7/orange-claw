"""Shared Gateway API factory and route helpers."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Query

EXPECTED_NEXT_FIRE_AT_QUERY = Query(default=None)
EXPECTED_TASK_CONTENT_QUERY = Query(default=None, min_length=1)


class _LazyHeartbeatRunStore:
    """Defer Mongo heartbeat run store construction until a run is persisted."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        """Store the factory used for the first heartbeat persistence call."""

        self._factory = factory
        self._store: Any | None = None

    def create_run(self, **kwargs: Any) -> Any:
        """Forward create_run to the underlying store after lazy construction."""

        return self._get_store().create_run(**kwargs)

    def complete_skipped(self, **kwargs: Any) -> Any:
        """Forward skipped completion to the underlying store after lazy construction."""

        return self._get_store().complete_skipped(**kwargs)

    def complete_success(self, **kwargs: Any) -> Any:
        """Forward success completion to the underlying store after lazy construction."""

        return self._get_store().complete_success(**kwargs)

    def complete_failure(self, **kwargs: Any) -> Any:
        """Forward failure completion to the underlying store after lazy construction."""

        return self._get_store().complete_failure(**kwargs)

    def has_running_session(self, **kwargs: Any) -> Any:
        """Forward running-session checks to the underlying store after lazy construction."""

        return self._get_store().has_running_session(**kwargs)

    def _get_store(self) -> Any:
        """Return the constructed heartbeat run store, creating it once."""

        if self._store is None:
            self._store = self._factory()
        return self._store



def _new_trace_id() -> str:
    """Return a diagnostic trace ID for external clients that omit one."""

    return f"oc-{uuid.uuid4()}"


def _preview(value: str, limit: int = 120) -> str:
    """Return a compact log preview without changing the stored input text."""

    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."



def _get_session_store(app: FastAPI) -> Any:
    """Return the app session store, creating the Mongo store on first use."""

    if app.state.session_store is None:
        app.state.session_store = app.state.session_store_factory()
    return app.state.session_store


def _get_scheduled_task_store(app: FastAPI) -> Any:
    """Return the app scheduled task store, creating the Mongo store on first use."""

    if app.state.scheduled_task_store is None:
        app.state.scheduled_task_store = app.state.scheduled_task_store_factory()
    return app.state.scheduled_task_store


def _get_heartbeat_run_store(app: FastAPI) -> Any:
    """Return the app heartbeat run store, creating the Mongo store on first use."""

    if app.state.heartbeat_run_store is None:
        app.state.heartbeat_run_store = app.state.heartbeat_run_store_factory()
    return app.state.heartbeat_run_store


def _get_conversation_store(app: FastAPI) -> Any:
    """Return the app conversation store, creating the Mongo store on first use."""

    if app.state.conversation_store is None:
        app.state.conversation_store = app.state.conversation_store_factory()
    return app.state.conversation_store


def _response_time_ms(started_at: float) -> int:
    """Return elapsed response time in whole milliseconds from a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))
