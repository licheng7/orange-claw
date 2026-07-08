"""Process-local runtime health and background task helpers for Orange services."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

_TASK_MANAGER_REGISTRY: dict[str, BackgroundTaskManager] = {}

RUNTIME_STATUS_OK = "ok"
RUNTIME_STATUS_DEGRADED = "degraded"
RUNTIME_STATUS_UNREADY = "unready"
RUNTIME_STATUS_DISABLED = "disabled"


def default_or_template_config_path(root: Path, filename: str) -> Path:
    """Return the local config path, falling back to config/templates when absent."""

    config_path = root / "config" / filename
    if config_path.exists():
        return config_path
    template_path = root / "config" / "templates" / filename
    if template_path.exists():
        return template_path
    return config_path


@dataclass
class RuntimeComponentState:
    """Describe readiness for one process-local runtime component."""

    name: str
    status: str
    message: str = ""
    required: bool = False
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize component state for readiness endpoints and tests."""

        return {
            "status": self.status,
            "message": self.message,
            "required": self.required,
            "updated_at": self.updated_at,
            "details": dict(self.details),
        }


class RuntimeHealth:
    """Track component readiness for one service process."""

    def __init__(self, *, service: str) -> None:
        """Store the service name and initialize an empty component map."""

        normalized_service = service.strip()
        if not normalized_service:
            raise ValueError("service must not be empty.")
        self._service = normalized_service
        self._components: dict[str, RuntimeComponentState] = {}

    def set_component(
        self,
        name: str,
        status: str,
        *,
        message: str = "",
        required: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Create or replace readiness state for one named component."""

        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("name must not be empty.")
        self._components[normalized_name] = RuntimeComponentState(
            name=normalized_name,
            status=status,
            message=message,
            required=required,
            details=dict(details or {}),
        )

    def mark_ok(
        self,
        name: str,
        *,
        message: str = "",
        required: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Mark one component ready and available."""

        self.set_component(
            name,
            RUNTIME_STATUS_OK,
            message=message,
            required=required,
            details=details,
        )

    def mark_degraded(
        self,
        name: str,
        *,
        message: str,
        required: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Mark one component degraded without necessarily failing readiness."""

        self.set_component(
            name,
            RUNTIME_STATUS_DEGRADED,
            message=message,
            required=required,
            details=details,
        )

    def mark_unready(
        self,
        name: str,
        *,
        message: str,
        required: bool = True,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Mark one component unavailable for readiness calculations."""

        self.set_component(
            name,
            RUNTIME_STATUS_UNREADY,
            message=message,
            required=required,
            details=details,
        )

    def mark_disabled(self, name: str, *, message: str = "disabled") -> None:
        """Record that an optional component is intentionally disabled."""

        self.set_component(name, RUNTIME_STATUS_DISABLED, message=message, required=False)

    def snapshot(self) -> dict[str, Any]:
        """Return the aggregate readiness status and component details."""

        components = {
            name: state.to_dict()
            for name, state in sorted(self._components.items(), key=lambda item: item[0])
        }
        status = RUNTIME_STATUS_OK
        if any(
            state.status == RUNTIME_STATUS_UNREADY and state.required
            for state in self._components.values()
        ):
            status = RUNTIME_STATUS_UNREADY
        elif any(
            state.status in {RUNTIME_STATUS_DEGRADED, RUNTIME_STATUS_UNREADY}
            for state in self._components.values()
        ):
            status = RUNTIME_STATUS_DEGRADED
        return {
            "status": status,
            "service": self._service,
            "components": components,
        }


class BackgroundTaskManager:
    """Track fire-and-forget tasks for one process-local runtime namespace."""

    def __init__(
        self,
        name: str,
        *,
        max_concurrency: int = 1,
        logger_name: str | None = None,
    ) -> None:
        """Store the runtime namespace, concurrency cap, and failure logger."""

        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("name must not be empty.")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")
        self._name = normalized_name
        self._logger = logging.getLogger(logger_name or normalized_name)
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    @property
    def name(self) -> str:
        """Return the runtime namespace used for registry lookups and logs."""

        return self._name

    @property
    def closed(self) -> bool:
        """Return whether the manager has been closed and can no longer spawn tasks."""

        return self._closed

    @property
    def active_tasks(self) -> tuple[asyncio.Task[Any], ...]:
        """Return a snapshot of the tasks currently tracked by this manager."""

        return tuple(self._active_tasks)

    @property
    def active_count(self) -> int:
        """Return the number of tasks still tracked by this manager."""

        return len(self._active_tasks)

    def spawn(
        self,
        factory: Callable[[], Awaitable[T]],
        *,
        name: str | None = None,
        on_done: Callable[[asyncio.Task[T]], None] | None = None,
        daemon: bool = False,
    ) -> asyncio.Task[T]:
        """Schedule one awaitable and optionally bypass finite-job concurrency.

        The returned task is tracked until completion so shutdown can cancel and
        await it deterministically. Finite jobs run under the manager semaphore;
        daemon loops are tracked for shutdown but do not consume finite-job
        capacity. ``on_done`` can update service-specific readiness without
        changing the manager's shared logging behavior.
        """

        if self._closed:
            raise RuntimeError(f"Background task manager {self._name} is closed.")
        try:
            asyncio.get_running_loop()
        except RuntimeError as exc:
            raise RuntimeError("spawn() must be called from an active event loop.") from exc

        async def run() -> T:
            """Run one task body with semaphore protection for finite jobs."""

            if daemon:
                return await factory()
            async with self._semaphore:
                return await factory()

        task_name = name or self._name
        task = asyncio.create_task(run(), name=task_name)
        self._active_tasks.add(task)
        task.add_done_callback(self._on_task_done)
        if on_done is not None:
            task.add_done_callback(on_done)
        return task

    async def close(self, *, grace_seconds: float = 0.0) -> None:
        """Drain active tasks for an optional grace period, then cancel remaining tasks."""

        if self._closed:
            return
        self._closed = True
        tasks = list(self._active_tasks)
        if tasks and grace_seconds > 0:
            done, pending = await asyncio.wait(tasks, timeout=grace_seconds)
            if done:
                await asyncio.gather(*done, return_exceptions=True)
            tasks = list(pending)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_tasks.clear()

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        """Remove a finished task and log uncaught exceptions."""

        self._active_tasks.discard(task)
        if task.cancelled():
            return
        try:
            exception = task.exception()
        except asyncio.CancelledError:
            return
        if exception is None:
            return
        self._logger.error(
            "runtime.background_task.failed runtime=%s task=%s",
            self._name,
            task.get_name(),
            exc_info=(type(exception), exception, exception.__traceback__),
        )


def get_background_task_manager(
    name: str,
    *,
    max_concurrency: int = 1,
    logger_name: str | None = None,
) -> BackgroundTaskManager:
    """Return a named manager, creating or refreshing it when needed."""

    normalized_name = name.strip()
    if not normalized_name:
        raise ValueError("name must not be empty.")
    manager = _TASK_MANAGER_REGISTRY.get(normalized_name)
    if manager is None or manager.closed:
        manager = BackgroundTaskManager(
            normalized_name,
            max_concurrency=max_concurrency,
            logger_name=logger_name,
        )
        _TASK_MANAGER_REGISTRY[normalized_name] = manager
    return manager


async def close_background_task_manager(name: str, *, grace_seconds: float = 0.0) -> None:
    """Close a named manager and drop it from the shared registry."""

    normalized_name = name.strip()
    if not normalized_name:
        raise ValueError("name must not be empty.")
    manager = _TASK_MANAGER_REGISTRY.get(normalized_name)
    if manager is None:
        return
    await manager.close(grace_seconds=grace_seconds)
    if _TASK_MANAGER_REGISTRY.get(normalized_name) is manager:
        _TASK_MANAGER_REGISTRY.pop(normalized_name, None)
