"""Shared cancellation context for active Orange Agent runs."""

from __future__ import annotations

import contextvars
from typing import Any

_CURRENT_RUN_HANDLE: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "orange_agent_current_run_handle",
    default=None,
)


class AgentRunCanceled(Exception):
    """Raised internally when a user cancels the active session run."""


def current_run_handle() -> Any | None:
    """Return the active stream handle visible to synchronous tool code, if any."""

    return _CURRENT_RUN_HANDLE.get()


def set_current_run_handle(handle: Any) -> contextvars.Token[Any | None]:
    """Set the active run handle for code executing within the current context."""

    return _CURRENT_RUN_HANDLE.set(handle)


def reset_current_run_handle(token: contextvars.Token[Any | None]) -> None:
    """Restore the previous active run handle context."""

    _CURRENT_RUN_HANDLE.reset(token)
