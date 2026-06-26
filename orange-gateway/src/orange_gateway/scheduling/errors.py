"""Scheduler exception types and transient infrastructure error detection."""

from __future__ import annotations

from typing import Any


class ScheduledTaskError(RuntimeError):
    """Raised when a scheduled task cannot be created or advanced safely."""




class ScheduledTaskExecutionError(RuntimeError):
    """Raised when task execution fails after collecting run metadata."""

    def __init__(self, message: str, *, run_metadata: dict[str, Any] | None = None) -> None:
        """Store the user-visible failure message and optional run update fields."""

        super().__init__(message)
        self.run_metadata = dict(run_metadata or {})


def is_recoverable_infrastructure_error(exc: Exception) -> bool:
    """Return whether a middleware connection error should be retried by workers."""

    if isinstance(exc, _recoverable_infrastructure_error_types()):
        return True
    return _is_recoverable_http_error(exc)


def _is_recoverable_http_error(exc: Exception) -> bool:
    """Return whether an httpx error reflects transient Gateway unavailability.

    Transport-level failures (connect/read/write/pool timeouts and connection errors) and 5xx
    responses mean the Gateway is temporarily unreachable or broken, not that the task itself is
    invalid; the worker should retry these as infrastructure outages rather than burning the
    task's finite retry budget. A 4xx response is treated as a genuine (non-recoverable) failure.
    """

    try:
        import httpx
    except ImportError:
        return False
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return 500 <= exc.response.status_code < 600
    return False


def _recoverable_infrastructure_error_types() -> tuple[type[BaseException], ...]:
    """Return installed MongoDB and ZooKeeper transient connection exception classes."""

    error_types: list[type[BaseException]] = []
    try:
        from pymongo import errors as pymongo_errors
    except ImportError:
        pass
    else:
        error_types.extend(
            error_type
            for name in (
                "AutoReconnect",
                "ConnectionFailure",
                "NetworkTimeout",
                "ServerSelectionTimeoutError",
            )
            if isinstance(error_type := getattr(pymongo_errors, name, None), type)
        )
    try:
        from kazoo import exceptions as kazoo_exceptions
    except ImportError:
        pass
    else:
        error_types.extend(
            error_type
            for name in (
                "ConnectionLoss",
                "ConnectionClosedError",
                "KazooTimeoutError",
                "OperationTimeoutError",
                "SessionExpiredError",
            )
            if isinstance(error_type := getattr(kazoo_exceptions, name, None), type)
        )
    return tuple(error_types)


