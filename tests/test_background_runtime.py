import asyncio

import pytest
from orange_common.runtime import (
    BackgroundTaskManager,
    RuntimeHealth,
    close_background_task_manager,
    get_background_task_manager,
)


class _AsyncRecorder:
    """Track task execution order for background runtime tests."""

    def __init__(self) -> None:
        """Initialize call tracking and synchronization primitives."""

        self.started = 0
        self.finished = 0
        self.max_active = 0
        self.active = 0

    async def run(self, *, gate: asyncio.Event | None = None) -> None:
        """Record one run and optionally wait on a gate."""

        self.started += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if gate is not None:
                await gate.wait()
        finally:
            self.active -= 1
            self.finished += 1


def test_background_task_manager_tracks_tasks_and_limits_concurrency() -> None:
    """Verify spawn tracks active tasks and enforces the configured semaphore."""

    async def run() -> None:
        manager = BackgroundTaskManager(
            "test-runtime",
            max_concurrency=1,
            logger_name="orange_common",
        )
        first_gate = asyncio.Event()
        recorder = _AsyncRecorder()
        first = manager.spawn(lambda: recorder.run(gate=first_gate), name="first")
        second = manager.spawn(lambda: recorder.run(), name="second")
        await asyncio.sleep(0)
        assert manager.active_count == 2
        assert recorder.started == 1
        first_gate.set()
        await asyncio.gather(first, second)
        assert recorder.started == 2
        assert recorder.finished == 2
        assert recorder.max_active == 1
        assert manager.active_count == 0

    asyncio.run(run())


def test_background_task_manager_daemon_tasks_do_not_starve_finite_jobs() -> None:
    """Verify daemon loops stay tracked without consuming finite-job capacity."""

    async def run() -> None:
        manager = BackgroundTaskManager(
            "daemon-runtime",
            max_concurrency=1,
            logger_name="orange_common",
        )
        daemon_started = asyncio.Event()
        daemon_gate = asyncio.Event()
        finite_started = asyncio.Event()

        async def daemon_loop() -> None:
            """Simulate a long-running process daemon owned by the manager."""

            daemon_started.set()
            await daemon_gate.wait()

        async def finite_job() -> None:
            """Record that a finite request-created job can still start."""

            finite_started.set()

        daemon_task = manager.spawn(daemon_loop, name="daemon-loop", daemon=True)
        await daemon_started.wait()
        finite_task = manager.spawn(finite_job, name="finite-job")
        await asyncio.wait_for(finite_started.wait(), timeout=1)
        await finite_task
        await asyncio.sleep(0)
        assert manager.active_count == 1
        daemon_gate.set()
        await daemon_task
        await asyncio.sleep(0)
        assert manager.active_count == 0

    asyncio.run(run())


def test_background_task_manager_logs_failures(caplog: pytest.LogCaptureFixture) -> None:
    """Verify uncaught task failures are logged with the manager namespace."""

    async def run() -> None:
        manager = BackgroundTaskManager("failure-runtime", logger_name="orange_common")

        async def boom() -> None:
            raise RuntimeError("boom")

        task = manager.spawn(boom, name="boom-task")
        with pytest.raises(RuntimeError, match="boom"):
            await task

    with caplog.at_level("ERROR", logger="orange_common"):
        asyncio.run(run())

    assert any(
        "runtime.background_task.failed runtime=failure-runtime" in record.getMessage()
        for record in caplog.records
    )


def test_background_task_manager_done_callback_can_update_health() -> None:
    """Verify task completion callbacks can reflect failures in runtime readiness."""

    async def run() -> dict[str, object]:
        health = RuntimeHealth(service="test-service")
        health.mark_ok("worker")
        manager = BackgroundTaskManager("health-runtime", logger_name="orange_common")

        async def boom() -> None:
            raise RuntimeError("boom")

        def mark_done(task: asyncio.Task[None]) -> None:
            """Translate task failure into component readiness."""

            if task.cancelled() or task.exception() is None:
                return
            health.mark_degraded("worker", message="task failed", required=False)

        task = manager.spawn(boom, name="boom-task", on_done=mark_done)
        with pytest.raises(RuntimeError, match="boom"):
            await task
        return health.snapshot()

    snapshot = asyncio.run(run())

    assert snapshot["status"] == "degraded"
    assert snapshot["components"]["worker"]["status"] == "degraded"


def test_runtime_health_reports_required_unready_before_optional_degraded() -> None:
    """Verify aggregate readiness distinguishes required unready components."""

    health = RuntimeHealth(service="test-service")
    health.mark_ok("api")
    health.mark_degraded("optional_worker", message="failed", required=False)
    health.mark_unready("kafka", message="unavailable", required=True)

    snapshot = health.snapshot()

    assert snapshot["status"] == "unready"
    assert snapshot["components"]["kafka"]["required"] is True


def test_background_task_manager_close_cancels_active_tasks() -> None:
    """Verify close cancels tracked tasks and clears the registry snapshot."""

    async def run() -> None:
        manager = BackgroundTaskManager("close-runtime", logger_name="orange_common")
        gate = asyncio.Event()
        started = asyncio.Event()

        async def wait_forever() -> None:
            started.set()
            await gate.wait()

        task = manager.spawn(wait_forever, name="wait")
        await started.wait()
        await manager.close()
        assert task.cancelled()
        assert manager.closed
        assert manager.active_count == 0

    asyncio.run(run())


def test_background_task_manager_close_drains_tasks_within_grace() -> None:
    """Verify close waits for active tasks that finish inside the grace window."""

    async def run() -> None:
        manager = BackgroundTaskManager("close-grace-runtime", logger_name="orange_common")
        completed = False

        async def finish_soon() -> None:
            """Complete after close starts instead of being cancelled immediately."""

            nonlocal completed
            await asyncio.sleep(0.01)
            completed = True

        task = manager.spawn(finish_soon, name="finish-soon")
        await asyncio.sleep(0)
        await manager.close(grace_seconds=1.0)

        assert completed is True
        assert task.done()
        assert not task.cancelled()
        assert manager.active_count == 0

    asyncio.run(run())


def test_background_task_manager_close_swallows_drained_task_failures() -> None:
    """Verify close keeps shutdown stable when a drained task has already failed."""

    async def run() -> None:
        manager = BackgroundTaskManager("close-grace-failure-runtime", logger_name="orange_common")

        async def fail_soon() -> None:
            """Fail inside the close grace period."""

            await asyncio.sleep(0.01)
            raise RuntimeError("boom")

        task = manager.spawn(fail_soon, name="fail-soon")
        await asyncio.sleep(0)
        await manager.close(grace_seconds=1.0)

        assert task.done()
        assert isinstance(task.exception(), RuntimeError)
        assert manager.active_count == 0

    asyncio.run(run())


def test_background_task_manager_registry_reuses_named_instance() -> None:
    """Verify named manager lookups reuse the same live instance until closed."""

    async def run() -> None:
        manager = get_background_task_manager("shared-runtime", logger_name="orange_common")
        same_manager = get_background_task_manager("shared-runtime", logger_name="orange_common")
        assert manager is same_manager
        await close_background_task_manager("shared-runtime")
        fresh_manager = get_background_task_manager("shared-runtime", logger_name="orange_common")
        assert fresh_manager is not manager
        await close_background_task_manager("shared-runtime")

    asyncio.run(run())
