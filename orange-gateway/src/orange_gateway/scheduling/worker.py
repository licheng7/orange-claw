"""Scheduler worker polling, lease renewal, and execution loops."""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from datetime import UTC, datetime
from typing import Any

from orange_gateway.scheduling.constants import LOST_LOCK_ERROR_MESSAGE
from orange_gateway.scheduling.coordinator import ShardCoordinator
from orange_gateway.scheduling.errors import (
    ScheduledTaskExecutionError,
    is_recoverable_infrastructure_error,
)
from orange_gateway.scheduling.executor import (
    ActiveSessionStore,
    NoopTaskCompletionPublisher,
    NoopTaskExecutor,
    TaskCompletionPublisher,
    TaskExecutor,
)
from orange_gateway.scheduling.store import MongoScheduledTaskStore

logger = logging.getLogger("orange_gateway.scheduler")


class GatewaySchedulerWorker:
    """Poll owned logical shards, claim due tasks, and execute them."""

    def __init__(
        self,
        *,
        store: MongoScheduledTaskStore,
        coordinator: ShardCoordinator,
        executor: TaskExecutor | None = None,
        completion_publisher: TaskCompletionPublisher | None = None,
        session_store: ActiveSessionStore | None = None,
        worker_id: str | None = None,
        poll_interval_seconds: float = 5.0,
        lease_seconds: int = 30,
        batch_size: int = 10,
        max_concurrency: int = 4,
        heartbeat_enabled: bool = True,
        heartbeat_interval_seconds: float = 900.0,
        system_task_store: Any | None = None,
        system_task_registry: Any | None = None,
        system_tasks_enabled: bool = False,
        system_tasks_interval_seconds: float = 900.0,
        system_tasks_lease_seconds: int = 300,
        system_tasks_batch_size: int = 10,
        lease_renewal_enabled: bool = True,
        lease_renewal_interval_seconds: float | None = None,
        reaper_enabled: bool = True,
        reaper_interval_seconds: float = 300.0,
        reaper_orphan_after_seconds: float = 900.0,
    ) -> None:
        """Configure worker dependencies, polling limits, lease renewal, and scans."""

        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be greater than 0.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")
        if heartbeat_interval_seconds <= 0:
            raise ValueError("heartbeat_interval_seconds must be greater than 0.")
        if system_tasks_interval_seconds <= 0:
            raise ValueError("system_tasks_interval_seconds must be greater than 0.")
        if system_tasks_lease_seconds < 1:
            raise ValueError("system_tasks_lease_seconds must be at least 1.")
        if system_tasks_batch_size < 1:
            raise ValueError("system_tasks_batch_size must be at least 1.")
        if lease_renewal_interval_seconds is not None and lease_renewal_interval_seconds <= 0:
            raise ValueError("lease_renewal_interval_seconds must be greater than 0.")
        if reaper_interval_seconds <= 0:
            raise ValueError("reaper_interval_seconds must be greater than 0.")
        if reaper_orphan_after_seconds <= 0:
            raise ValueError("reaper_orphan_after_seconds must be greater than 0.")
        self.store = store
        self.coordinator = coordinator
        self.executor = executor or NoopTaskExecutor()
        self.completion_publisher = completion_publisher or NoopTaskCompletionPublisher()
        self.session_store = session_store
        self.worker_id = worker_id or f"gateway-scheduler-{uuid.uuid4()}"
        self.poll_interval_seconds = poll_interval_seconds
        # Exponential backoff state for recoverable infrastructure outages: start at
        # the poll interval and grow up to a cap so a sustained outage is retried with
        # decreasing frequency instead of hammering the dependency every poll interval.
        self._error_backoff_seconds = poll_interval_seconds
        self._max_backoff_seconds = max(poll_interval_seconds * 16.0, 60.0)
        self.lease_seconds = lease_seconds
        self.batch_size = batch_size
        self.max_concurrency = max_concurrency
        self.heartbeat_enabled = heartbeat_enabled
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.system_task_store = system_task_store
        self.system_task_registry = system_task_registry
        self.system_tasks_enabled = system_tasks_enabled
        self.system_tasks_interval_seconds = system_tasks_interval_seconds
        self.system_tasks_lease_seconds = system_tasks_lease_seconds
        self.system_tasks_batch_size = system_tasks_batch_size
        self.lease_renewal_enabled = lease_renewal_enabled
        self.lease_renewal_interval_seconds = lease_renewal_interval_seconds
        self.reaper_enabled = reaper_enabled
        self.reaper_interval_seconds = reaper_interval_seconds
        self.reaper_orphan_after_seconds = reaper_orphan_after_seconds
        self._shutdown = asyncio.Event()
        self._pending_notifications: set[asyncio.Task[None]] = set()

    def request_shutdown(self) -> None:
        """Signal the worker to stop claiming new tasks and exit after draining in-flight work.

        Safe to call from a signal handler. The current tick (and any task already executing in it)
        runs to completion; the polling loop then exits and releases shard ownership cleanly, which
        avoids abandoning a held lease and causing another worker to re-run the task.
        """

        self._shutdown.set()

    async def _sleep_or_shutdown(self, seconds: float) -> None:
        """Sleep for the interval unless shutdown is requested first."""

        try:
            await asyncio.wait_for(self._shutdown.wait(), timeout=seconds)
        except TimeoutError:
            return

    async def _backoff_after_infrastructure_error(self) -> None:
        """Sleep the current jittered backoff, then grow it toward the cap.

        Resets via :meth:`_reset_error_backoff` after a healthy tick so transient
        blips do not permanently slow the loop.
        """

        jittered = self._error_backoff_seconds * random.uniform(0.8, 1.2)
        await self._sleep_or_shutdown(jittered)
        self._error_backoff_seconds = min(
            self._error_backoff_seconds * 2.0,
            self._max_backoff_seconds,
        )

    def _reset_error_backoff(self) -> None:
        """Reset the recoverable-error backoff to the base poll interval."""

        self._error_backoff_seconds = self.poll_interval_seconds

    async def run_forever(self) -> None:
        """Run the worker polling loop, retrying transient middleware outages."""

        started = False
        heartbeat_task: asyncio.Task[None] | None = None
        system_task: asyncio.Task[None] | None = None
        reaper_task: asyncio.Task[None] | None = None
        try:
            while not started:
                try:
                    self.coordinator.start()
                    heartbeat_task = self._create_heartbeat_task()
                    system_task = self._create_system_task()
                    reaper_task = self._create_reaper_task()
                    started = True
                except Exception as exc:
                    if not is_recoverable_infrastructure_error(exc):
                        raise
                    logger.warning(
                        "scheduler.worker.infrastructure_unavailable "
                        "worker_id=%s phase=startup error_type=%s error=%s",
                        self.worker_id,
                        exc.__class__.__name__,
                        exc,
                    )
                    await self._backoff_after_infrastructure_error()
                if self._shutdown.is_set():
                    return
            while not self._shutdown.is_set():
                tick_failed = False
                try:
                    await self.tick()
                    self._reset_error_backoff()
                except Exception as exc:
                    if not is_recoverable_infrastructure_error(exc):
                        raise
                    tick_failed = True
                    logger.warning(
                        "scheduler.worker.infrastructure_unavailable "
                        "worker_id=%s phase=tick error_type=%s error=%s",
                        self.worker_id,
                        exc.__class__.__name__,
                        exc,
                    )
                if self._shutdown.is_set():
                    break
                if tick_failed:
                    # Recoverable outage: back off exponentially before retrying.
                    await self._backoff_after_infrastructure_error()
                else:
                    await self._sleep_or_shutdown(self.poll_interval_seconds)
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass
            if system_task is not None:
                system_task.cancel()
                try:
                    await system_task
                except asyncio.CancelledError:
                    pass
            if reaper_task is not None:
                reaper_task.cancel()
                try:
                    await reaper_task
                except asyncio.CancelledError:
                    pass
            self.coordinator.stop()
            await self._drain_pending_notifications()
            await self._aclose_executor()

    async def _aclose_executor(self) -> None:
        """Release the executor's pooled HTTP client on shutdown when it exposes aclose."""

        aclose = getattr(self.executor, "aclose", None)
        if aclose is None:
            return
        try:
            await aclose()
        except Exception:
            logger.warning("scheduler.worker.executor_close_failed worker_id=%s", self.worker_id)

    async def tick(self) -> int:
        """Process one polling batch concurrently and return the number of claimed tasks.

        A task is claimed only after a concurrency slot is acquired, so the worker never holds a
        lease for a task that is merely queued (which could expire before execution starts and be
        re-claimed elsewhere). Up to max_concurrency tasks then execute at once, so one slow task
        no longer blocks the rest of the batch.
        """

        processed = 0
        owned_shards = self.coordinator.owned_shards()
        semaphore = asyncio.Semaphore(self.max_concurrency)
        running: list[asyncio.Task[None]] = []
        for _ in range(self.batch_size):
            if self._shutdown.is_set():
                break
            await semaphore.acquire()
            task = await asyncio.to_thread(
                self.store.claim_due_task,
                worker_id=self.worker_id,
                owned_shards=owned_shards,
                lease_seconds=self.lease_seconds,
            )
            if task is None:
                semaphore.release()
                break
            processed += 1
            running.append(asyncio.create_task(self._execute_then_release(task, semaphore)))
        if running:
            await asyncio.gather(*running)
        await self._drain_pending_notifications()
        return processed

    async def _drain_pending_notifications(self) -> None:
        """Await any in-flight completion notifications, swallowing their individual failures."""

        if not self._pending_notifications:
            return
        await asyncio.gather(*list(self._pending_notifications), return_exceptions=True)

    async def _execute_then_release(
        self,
        task: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> None:
        """Execute one claimed task and always free its concurrency slot afterwards."""

        try:
            await self._execute_claimed_task(task)
        finally:
            semaphore.release()

    def _create_heartbeat_task(self) -> asyncio.Task[None] | None:
        """Start the heartbeat loop when configured with a session store."""

        if not self.heartbeat_enabled:
            return None
        if self.session_store is None:
            raise RuntimeError("session_store is required when scheduler heartbeat is enabled.")
        return asyncio.create_task(self._run_heartbeat_loop())

    def _create_system_task(self) -> asyncio.Task[None] | None:
        """Start the system task loop when configured with store and registry."""

        if not self.system_tasks_enabled:
            return None
        if self.system_task_store is None or self.system_task_registry is None:
            raise RuntimeError(
                "system_task_store and system_task_registry are required when enabled."
            )
        return asyncio.create_task(self._run_system_task_loop())

    def _create_reaper_task(self) -> asyncio.Task[None] | None:
        """Start the orphaned-run reaper loop when enabled."""

        if not self.reaper_enabled:
            return None
        return asyncio.create_task(self._run_reaper_loop())

    async def _run_heartbeat_loop(self) -> None:
        """Run heartbeat scans, retrying transient middleware outages."""

        while not self._shutdown.is_set():
            try:
                await self.heartbeat_once()
            except Exception as exc:
                if not is_recoverable_infrastructure_error(exc):
                    raise
                logger.warning(
                    "scheduler.worker.infrastructure_unavailable "
                    "worker_id=%s phase=heartbeat error_type=%s error=%s",
                    self.worker_id,
                    exc.__class__.__name__,
                    exc,
                )
            await self._sleep_or_shutdown(self.heartbeat_interval_seconds)

    async def _run_system_task_loop(self) -> None:
        """Run system maintenance scans, retrying transient middleware outages."""

        while not self._shutdown.is_set():
            try:
                await self.system_tasks_once()
            except Exception as exc:
                if not is_recoverable_infrastructure_error(exc):
                    raise
                logger.warning(
                    "scheduler.worker.infrastructure_unavailable "
                    "worker_id=%s phase=system_tasks error_type=%s error=%s",
                    self.worker_id,
                    exc.__class__.__name__,
                    exc,
                )
            await self._sleep_or_shutdown(self.system_tasks_interval_seconds)

    async def _run_reaper_loop(self) -> None:
        """Run orphaned-run reaping scans, retrying transient middleware outages."""

        while not self._shutdown.is_set():
            try:
                await self.reap_once()
            except Exception as exc:
                if not is_recoverable_infrastructure_error(exc):
                    raise
                logger.warning(
                    "scheduler.worker.infrastructure_unavailable "
                    "worker_id=%s phase=reaper error_type=%s error=%s",
                    self.worker_id,
                    exc.__class__.__name__,
                    exc,
                )
            await self._sleep_or_shutdown(self.reaper_interval_seconds)

    async def reap_once(self) -> int:
        """Fail runs abandoned by crashed workers and return how many were reaped.

        Only one worker needs to run this for the shared collection, so it is gated on owning at
        least one shard to avoid every worker scanning at once. The sweep itself is global (it is
        not shard-scoped) because an orphaned run's owner is already gone.
        """

        if not self.reaper_enabled:
            return 0
        owned_shards = self.coordinator.owned_shards()
        if not owned_shards:
            return 0
        return await asyncio.to_thread(
            self.store.reap_orphaned_runs,
            orphan_after_seconds=self.reaper_orphan_after_seconds,
        )

    async def heartbeat_once(self) -> int:
        """Log one heartbeat for each active session when this worker owns shards."""

        if not self.heartbeat_enabled or self.session_store is None:
            return 0
        owned_shards = self.coordinator.owned_shards()
        if not owned_shards:
            logger.debug(
                "scheduler.heartbeat.skipped worker_id=%s reason=no_owned_shards",
                self.worker_id,
            )
            return 0

        sessions = await asyncio.to_thread(self.session_store.list_active_sessions)
        executed_at = datetime.now(UTC).isoformat()
        for session in sessions:
            logger.info(
                "scheduler.heartbeat task_type=HEARTBEAT user_id=%s session_id=%s executed_at=%s",
                session.get("user_id"),
                session.get("session_id"),
                executed_at,
            )
        if not sessions:
            logger.debug(
                "scheduler.heartbeat.empty worker_id=%s owned_shards=%s",
                self.worker_id,
                len(owned_shards),
            )
        return len(sessions)

    async def system_tasks_once(self) -> int:
        """Process due system tasks when this worker currently owns any shard."""

        if (
            not self.system_tasks_enabled
            or self.system_task_store is None
            or self.system_task_registry is None
        ):
            return 0
        owned_shards = self.coordinator.owned_shards()
        if not owned_shards:
            logger.debug(
                "scheduler.system_tasks.skipped worker_id=%s reason=no_owned_shards",
                self.worker_id,
            )
            return 0
        processed = 0
        for _ in range(self.system_tasks_batch_size):
            if self._shutdown.is_set():
                break
            task = await asyncio.to_thread(
                self.system_task_store.claim_due_task,
                worker_id=self.worker_id,
                lease_seconds=self.system_tasks_lease_seconds,
            )
            if task is None:
                break
            processed += 1
            await self._execute_claimed_system_task(task)
        return processed

    async def _execute_claimed_task(self, task: dict[str, Any]) -> None:
        """Create a run record, renew the lease during execution, and finish safely."""

        run = await asyncio.to_thread(
            self.store.create_run_for_claim, task=task, worker_id=self.worker_id
        )
        if not await asyncio.to_thread(
            self.store.mark_run_running, task=task, run_id=run["run_id"]
        ):
            await asyncio.to_thread(
                self.store.mark_run_lost_lock,
                task=task,
                run=run,
                error_message=LOST_LOCK_ERROR_MESSAGE,
            )
            return
        renewal = self._start_task_lock_renewal(
            task=task,
            lease_seconds=self.lease_seconds,
        )
        try:
            run_metadata = await self.executor.execute(task, run)
        except ScheduledTaskExecutionError as exc:
            await self._stop_task_lock_renewal(renewal)
            logger.exception(
                "scheduler.task.failed task_id=%s run_id=%s worker_id=%s",
                task.get("task_id"),
                run.get("run_id"),
                self.worker_id,
            )
            await asyncio.to_thread(
                self.store.complete_failure,
                task=task,
                run=run,
                error_message=str(exc),
                run_metadata=exc.run_metadata,
            )
            return
        except Exception as exc:
            await self._stop_task_lock_renewal(renewal)
            if is_recoverable_infrastructure_error(exc):
                # The dependency (e.g. Gateway) is temporarily unavailable; release the claim
                # without consuming the task's retry budget so it fires again once recovered.
                logger.warning(
                    "scheduler.task.infra_retry task_id=%s run_id=%s worker_id=%s "
                    "error_type=%s error=%s",
                    task.get("task_id"),
                    run.get("run_id"),
                    self.worker_id,
                    exc.__class__.__name__,
                    exc,
                )
                await asyncio.to_thread(
                    self.store.release_for_infra_retry,
                    task=task,
                    run=run,
                    error_message=str(exc),
                )
                return
            logger.exception(
                "scheduler.task.failed task_id=%s run_id=%s worker_id=%s",
                task.get("task_id"),
                run.get("run_id"),
                self.worker_id,
            )
            await asyncio.to_thread(
                self.store.complete_failure, task=task, run=run, error_message=str(exc)
            )
            return
        lost_lock_message = await self._stop_task_lock_renewal(renewal)
        if lost_lock_message:
            await asyncio.to_thread(
                self.store.mark_run_lost_lock,
                task=task,
                run=run,
                error_message=lost_lock_message,
                run_metadata=run_metadata,
            )
            return
        updated_task = await asyncio.to_thread(
            self.store.complete_success, task=task, run=run, run_metadata=run_metadata
        )
        if updated_task is None:
            return
        self._schedule_completion_notification(
            task=task,
            run=run,
            run_metadata=run_metadata or {},
        )

    def _schedule_completion_notification(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Publish the completion notification off the polling path so slow Redis cannot stall it.

        The task has already committed successfully, so notification is best-effort. It runs as a
        tracked background task (awaited on shutdown so it is not lost) rather than inline, where a
        hung publish would block the next claim in the same tick.
        """

        notification = asyncio.create_task(
            self._publish_completion_safe(task=task, run=run, run_metadata=run_metadata)
        )
        self._pending_notifications.add(notification)
        notification.add_done_callback(self._pending_notifications.discard)

    async def _publish_completion_safe(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Publish one completion notification, swallowing and logging any publish failure."""

        try:
            await self.completion_publisher.publish_completed(
                task=task,
                run=run,
                run_metadata=run_metadata,
            )
        except Exception:
            logger.exception(
                "scheduler.task.notification_failed task_id=%s run_id=%s worker_id=%s",
                task.get("task_id"),
                run.get("run_id"),
                self.worker_id,
            )

    async def _execute_claimed_system_task(self, task: dict[str, Any]) -> None:
        """Create a system run, renew its lease during execution, and finish safely."""

        run = await asyncio.to_thread(
            self.system_task_store.create_run_for_claim,
            task=task,
            worker_id=self.worker_id,
        )
        renewal = self._start_system_task_lock_renewal(
            task=task,
            lease_seconds=self.system_tasks_lease_seconds,
        )
        try:
            executor = self.system_task_registry.executor_for(task["task_type"])
            result = await executor.execute(task, run)
        except Exception as exc:
            await self._stop_task_lock_renewal(renewal)
            logger.exception(
                "scheduler.system_task.failed task_id=%s run_id=%s worker_id=%s",
                task.get("task_id"),
                run.get("run_id"),
                self.worker_id,
            )
            await asyncio.to_thread(
                self.system_task_store.complete_failure,
                task=task,
                run=run,
                error_message=str(exc),
            )
            return
        lost_lock_message = await self._stop_task_lock_renewal(renewal)
        if lost_lock_message:
            await asyncio.to_thread(
                self.system_task_store.mark_run_lost_lock,
                task=task,
                run=run,
                error_message=lost_lock_message,
                result=result,
            )
            return
        if getattr(result, "failed_count", 0):
            await asyncio.to_thread(
                self.system_task_store.complete_failure,
                task=task,
                run=run,
                error_message=f"{result.failed_count} item(s) failed.",
                result=result,
            )
            return
        await asyncio.to_thread(
            self.system_task_store.complete_success, task=task, run=run, result=result
        )

    def _start_task_lock_renewal(
        self,
        *,
        task: dict[str, Any],
        lease_seconds: int,
    ) -> asyncio.Task[str | None] | None:
        """Start scheduled task lock renewal when enabled for long executor calls."""

        if not self.lease_renewal_enabled:
            return None
        return asyncio.create_task(
            self._renew_task_lock_loop(task=task, lease_seconds=lease_seconds)
        )

    def _start_system_task_lock_renewal(
        self,
        *,
        task: dict[str, Any],
        lease_seconds: int,
    ) -> asyncio.Task[str | None] | None:
        """Start system task lock renewal when enabled for maintenance executors."""

        if not self.lease_renewal_enabled:
            return None
        return asyncio.create_task(
            self._renew_system_task_lock_loop(task=task, lease_seconds=lease_seconds)
        )

    async def _renew_task_lock_loop(
        self,
        *,
        task: dict[str, Any],
        lease_seconds: int,
    ) -> str | None:
        """Renew a scheduled task lock until canceled or ownership is lost."""

        interval = self._lease_renewal_interval(lease_seconds)
        while True:
            await asyncio.sleep(interval)
            if not await asyncio.to_thread(
                self.store.renew_task_lock, task=task, lease_seconds=lease_seconds
            ):
                logger.warning(
                    "scheduler.task.renewal_failed task_id=%s worker_id=%s",
                    task.get("task_id"),
                    self.worker_id,
                )
                return LOST_LOCK_ERROR_MESSAGE

    async def _renew_system_task_lock_loop(
        self,
        *,
        task: dict[str, Any],
        lease_seconds: int,
    ) -> str | None:
        """Renew a system task lock until canceled or ownership is lost."""

        interval = self._lease_renewal_interval(lease_seconds)
        while True:
            await asyncio.sleep(interval)
            if not await asyncio.to_thread(
                self.system_task_store.renew_task_lock,
                task=task,
                lease_seconds=lease_seconds,
            ):
                logger.warning(
                    "scheduler.system_task.renewal_failed task_id=%s worker_id=%s",
                    task.get("task_id"),
                    self.worker_id,
                )
                return LOST_LOCK_ERROR_MESSAGE

    async def _stop_task_lock_renewal(
        self,
        renewal: asyncio.Task[str | None] | None,
    ) -> str | None:
        """Stop a renewal task and return its lost-lock message when it already failed."""

        if renewal is None:
            return None
        if renewal.done():
            return renewal.result()
        renewal.cancel()
        try:
            await renewal
        except asyncio.CancelledError:
            return None
        return renewal.result()

    def _lease_renewal_interval(self, lease_seconds: int) -> float:
        """Return configured renewal cadence or lease_seconds / 3 with a one-second floor."""

        if self.lease_renewal_interval_seconds is not None:
            return self.lease_renewal_interval_seconds
        return max(1.0, lease_seconds / 3)

