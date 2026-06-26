"""Registry and result types for Gateway maintenance tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from orange_gateway.maintenance.utils import _required_text


@dataclass(frozen=True)
class SystemTaskResult:
    """Execution counters and metadata produced by one system task run."""

    scanned_count: int = 0
    succeeded_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    metadata: dict[str, Any] | None = None


class SystemTaskExecutor(Protocol):
    """Executor interface for Gateway system maintenance tasks."""

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> SystemTaskResult:
        """Execute one claimed system task and return run counters."""


class SystemTaskRegistry:
    """Resolve system task executors by task type."""

    def __init__(self) -> None:
        """Initialize an empty task-type to executor map."""

        self._executors: dict[str, SystemTaskExecutor] = {}

    def register(self, task_type: str, executor: SystemTaskExecutor) -> None:
        """Register an executor for one non-empty system task type."""

        resolved_task_type = _required_text(task_type)
        self._executors[resolved_task_type] = executor

    def executor_for(self, task_type: str) -> SystemTaskExecutor:
        """Return the executor for a task type or raise a useful configuration error."""

        resolved_task_type = _required_text(task_type)
        executor = self._executors.get(resolved_task_type)
        if executor is None:
            raise RuntimeError(f"No system task executor registered for {resolved_task_type}.")
        return executor


