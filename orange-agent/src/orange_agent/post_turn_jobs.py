"""Durable post-turn memory jobs for successful Agent conversations."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from orange_agent.config import AgentConfig
from orange_agent.experience import ExperienceLessonTurn
from orange_agent.long_term_memory import LongTermMemoryTurn
from orange_agent.reflection import ReflectionMemory
from orange_agent.recent_profile_memory import RecentProfileTurn
from orange_agent.short_term_memory import ShortTermTurn
from orange_agent.short_term_turn_compactor import ShortTermTurnCompactor

logger = logging.getLogger("orange_agent")

JOB_TYPE_SHORT_TERM_MEMORY = "short_term_memory"
JOB_TYPE_MEMORY_COMPRESSION = "memory_compression"
JOB_TYPE_LONG_TERM_MEMORY = "long_term_memory"
JOB_TYPE_RECENT_PROFILE = "recent_profile"
JOB_TYPE_EXPERIENCE_LESSON = "experience_lesson"
JOB_TYPE_REFLECTION = "reflection"
JOB_TYPE_MEMORY_PREDICTION = "memory_prediction"

JOB_STATUS_PENDING = "pending"
JOB_STATUS_RUNNING = "running"
JOB_STATUS_RETRYING = "retrying"
JOB_STATUS_SUCCEEDED = "succeeded"
JOB_STATUS_DEAD_LETTER = "dead_letter"

DEFAULT_JOB_TYPES = [
    JOB_TYPE_SHORT_TERM_MEMORY,
    JOB_TYPE_MEMORY_COMPRESSION,
    JOB_TYPE_LONG_TERM_MEMORY,
    JOB_TYPE_RECENT_PROFILE,
    JOB_TYPE_EXPERIENCE_LESSON,
    JOB_TYPE_REFLECTION,
]


def utc_now() -> datetime:
    """Return the current timezone-aware UTC time for job records."""

    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class PostTurnRecord:
    """Describe one durable successful-turn fact source."""

    turn_id: str
    trace_id: str
    user_id: str
    session_id: str
    source: str
    user_message: str
    agent_output: str
    tool_calls: list[dict[str, Any]]
    runtime_events: list[dict[str, Any]]
    mentioned_at: str
    recent_history: list[dict[str, Any]]

    @classmethod
    def create(
        cls,
        *,
        trace_id: str,
        user_id: str,
        session_id: str,
        source: str,
        user_message: str,
        agent_output: str,
        tool_calls: list[dict[str, Any]],
        runtime_events: list[dict[str, Any]],
        mentioned_at: str,
        recent_history: list[dict[str, Any]],
    ) -> PostTurnRecord:
        """Create a stable turn record with a fresh durable turn ID."""

        return cls(
            turn_id=f"{session_id}:{trace_id or uuid4().hex}:{uuid4().hex[:8]}",
            trace_id=trace_id,
            user_id=user_id,
            session_id=session_id,
            source=source,
            user_message=user_message,
            agent_output=agent_output,
            tool_calls=tool_calls,
            runtime_events=runtime_events,
            mentioned_at=mentioned_at,
            recent_history=recent_history,
        )


class MongoPostTurnJobStore:
    """Persist successful-turn facts and durable post-turn jobs in MongoDB."""

    def __init__(self, turns_collection: Any, jobs_collection: Any) -> None:
        """Store Mongo collections and create idempotency and claim indexes."""

        self._turns = turns_collection
        self._jobs = jobs_collection
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: AgentConfig) -> MongoPostTurnJobStore:
        """Build the job store from Agent memory MongoDB configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for Agent post-turn jobs.") from exc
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
        jobs = config.memory.post_turn_jobs
        return cls(database[jobs.turns_collection], database[jobs.jobs_collection])

    def _ensure_indexes(self) -> None:
        """Create indexes needed for idempotent creation and worker claims."""

        self._turns.create_index([("turn_id", 1)], unique=True, name="post_turn_id_unique")
        self._jobs.create_index([("job_id", 1)], unique=True, name="post_turn_job_id_unique")
        self._jobs.create_index(
            [("turn_id", 1), ("job_type", 1)],
            unique=True,
            name="post_turn_job_turn_type_unique",
        )
        self._jobs.create_index(
            [("status", 1), ("next_run_at", 1), ("locked_until", 1)],
            name="post_turn_job_claim_lookup",
        )

    def create_turn_and_jobs(
        self,
        turn: PostTurnRecord,
        *,
        job_types: list[str] | None = None,
    ) -> list[str]:
        """Persist one turn fact and create idempotent pending jobs for it."""

        now = utc_now()
        self._turns.update_one(
            {"turn_id": turn.turn_id},
            {
                "$setOnInsert": {
                    "turn_id": turn.turn_id,
                    "trace_id": turn.trace_id,
                    "user_id": turn.user_id,
                    "session_id": turn.session_id,
                    "source": turn.source,
                    "user_message": turn.user_message,
                    "agent_output": turn.agent_output,
                    "tool_calls": turn.tool_calls,
                    "runtime_events": turn.runtime_events,
                    "mentioned_at": turn.mentioned_at,
                    "recent_history": turn.recent_history,
                    "created_at": now,
                    "updated_at": now,
                }
            },
            upsert=True,
        )
        job_ids: list[str] = []
        for job_type in job_types or DEFAULT_JOB_TYPES:
            job_id = f"{turn.turn_id}:{job_type}"
            self._jobs.update_one(
                {"turn_id": turn.turn_id, "job_type": job_type},
                {
                    "$setOnInsert": {
                        "job_id": job_id,
                        "job_type": job_type,
                        "turn_id": turn.turn_id,
                        "status": JOB_STATUS_PENDING,
                        "attempts": 0,
                        "next_run_at": now,
                        "locked_by": None,
                        "locked_until": None,
                        "last_error": None,
                        "created_at": now,
                        "updated_at": now,
                    }
                },
                upsert=True,
            )
            job_ids.append(job_id)
        return job_ids

    def claim_due_jobs(
        self,
        *,
        worker_id: str,
        lease_seconds: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Atomically claim due pending or retrying jobs for one worker."""

        claimed: list[dict[str, Any]] = []
        for _ in range(limit):
            now = utc_now()
            locked_until = now + timedelta(seconds=lease_seconds)
            document = self._jobs.find_one_and_update(
                {
                    "status": {"$in": [JOB_STATUS_PENDING, JOB_STATUS_RETRYING]},
                    "next_run_at": {"$lte": now},
                    "$or": [
                        {"locked_until": None},
                        {"locked_until": {"$exists": False}},
                        {"locked_until": {"$lte": now}},
                    ],
                },
                {
                    "$set": {
                        "status": JOB_STATUS_RUNNING,
                        "locked_by": worker_id,
                        "locked_until": locked_until,
                        "updated_at": now,
                    },
                    "$inc": {"attempts": 1},
                },
                sort=[("next_run_at", 1), ("created_at", 1)],
                return_document=True,
            )
            if document is None:
                break
            claimed.append(dict(document))
        return claimed

    def renew_job_lease(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        """Extend the lease for a running job currently held by this worker."""

        now = utc_now()
        result = self._jobs.update_one(
            {
                "job_id": job_id,
                "status": JOB_STATUS_RUNNING,
                "locked_by": worker_id,
            },
            {"$set": {"locked_until": now + timedelta(seconds=lease_seconds), "updated_at": now}},
            upsert=False,
        )
        return bool(result.modified_count)

    def mark_succeeded(self, job_id: str, *, worker_id: str) -> None:
        """Mark one running job as succeeded and clear its lease."""

        now = utc_now()
        self._jobs.update_one(
            {"job_id": job_id, "locked_by": worker_id},
            {
                "$set": {
                    "status": JOB_STATUS_SUCCEEDED,
                    "locked_by": None,
                    "locked_until": None,
                    "last_error": None,
                    "updated_at": now,
                }
            },
            upsert=False,
        )

    def mark_failed(
        self,
        job: dict[str, Any],
        *,
        worker_id: str,
        error: str,
        retry_backoff_seconds: float,
        max_attempts: int,
    ) -> None:
        """Mark one failed job as retrying or dead-lettered based on attempts."""

        now = utc_now()
        attempts = int(job.get("attempts") or 0)
        dead = attempts >= max_attempts
        self._jobs.update_one(
            {"job_id": job["job_id"], "locked_by": worker_id},
            {
                "$set": {
                    "status": JOB_STATUS_DEAD_LETTER if dead else JOB_STATUS_RETRYING,
                    "next_run_at": now + timedelta(seconds=retry_backoff_seconds),
                    "locked_by": None,
                    "locked_until": None,
                    "last_error": error,
                    "updated_at": now,
                }
            },
            upsert=False,
        )

    def get_turn(self, turn_id: str) -> dict[str, Any] | None:
        """Load a durable turn fact by ID."""

        document = self._turns.find_one({"turn_id": turn_id})
        return dict(document) if document is not None else None

    def queue_stats(self) -> dict[str, Any]:
        """Return operational queue depth and oldest pending age diagnostics."""

        now = utc_now()
        counts = {
            JOB_STATUS_PENDING: 0,
            JOB_STATUS_RETRYING: 0,
            JOB_STATUS_RUNNING: 0,
            JOB_STATUS_SUCCEEDED: 0,
            JOB_STATUS_DEAD_LETTER: 0,
        }
        oldest_due_at: datetime | None = None
        for status in counts:
            counts[status] = int(self._jobs.count_documents({"status": status}))
        for document in self._jobs.find(
            {"status": {"$in": [JOB_STATUS_PENDING, JOB_STATUS_RETRYING]}},
            {"next_run_at": 1, "created_at": 1},
        ):
            candidate = document.get("next_run_at") or document.get("created_at")
            if isinstance(candidate, datetime) and (
                oldest_due_at is None or candidate < oldest_due_at
            ):
                oldest_due_at = candidate
        oldest_age_seconds = None
        if oldest_due_at is not None:
            oldest_age_seconds = max(0.0, (now - oldest_due_at).total_seconds())
        return {
            "pending": counts[JOB_STATUS_PENDING],
            "retrying": counts[JOB_STATUS_RETRYING],
            "running": counts[JOB_STATUS_RUNNING],
            "succeeded": counts[JOB_STATUS_SUCCEEDED],
            "dead_letter": counts[JOB_STATUS_DEAD_LETTER],
            "oldest_pending_age_seconds": oldest_age_seconds,
        }


class PostTurnJobExecutor:
    """Base class for one idempotent durable post-turn job executor."""

    job_type: str

    def __init__(self, *, agent: Any, store: MongoPostTurnJobStore) -> None:
        """Store the Agent runtime dependencies needed by the executor."""

        self._agent = agent
        self._store = store

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Execute one claimed job."""

        raise NotImplementedError


class ShortTermMemoryJobExecutor(PostTurnJobExecutor):
    """Persist one successful turn into short-term queue and Mongo fallback storage."""

    job_type = JOB_TYPE_SHORT_TERM_MEMORY

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Compact and append one turn into the short-term memory queue."""

        _ = job
        if self._agent.short_term_queue is None:
            return
        short_turn = ShortTermTurn.create(
            session_id=str(turn["session_id"]),
            user_id=str(turn["user_id"]),
            user_message=str(turn["user_message"]),
            agent_message=str(turn["agent_output"]),
            tool_calls=[dict(call) for call in turn.get("tool_calls", [])],
            source=str(turn.get("source", "")),
        )
        compaction = await ShortTermTurnCompactor(config=self._agent.config).compact_for_queue(
            short_turn
        )
        writer = getattr(self._agent.memory_store, "ainsert_short_term_turn", None)
        if writer is not None:
            await writer(compaction.turn)
        await self._agent.short_term_queue.aappend_turn(compaction.turn)


class MemoryCompressionJobExecutor(PostTurnJobExecutor):
    """Compress the current pending short-term snapshot into durable memories."""

    job_type = JOB_TYPE_MEMORY_COMPRESSION

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Compress pending short-term memory if the queue has data."""

        _ = job
        if self._agent.short_term_queue is None or self._agent.memory_compressor is None:
            return
        snapshot = await self._agent.short_term_queue.arecent_snapshot(
            str(turn["user_id"]),
            str(turn["session_id"]),
        )
        if not snapshot:
            return
        await self._agent.memory_compressor.compress_and_store(snapshot)
        await self._agent.short_term_queue.aclear_pending(
            str(turn["user_id"]),
            str(turn["session_id"]),
        )


class LongTermMemoryJobExecutor(PostTurnJobExecutor):
    """Extract durable long-term memory facts from one successful user turn."""

    job_type = JOB_TYPE_LONG_TERM_MEMORY

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Run the configured long-term memory updater for one turn."""

        _ = job
        if self._agent.long_term_memory_updater is None:
            return
        await self._agent.long_term_memory_updater.update_from_turn(
            LongTermMemoryTurn(
                user_id=str(turn["user_id"]),
                session_id=str(turn["session_id"]),
                user_message=str(turn["user_message"]),
                mentioned_at=str(turn["mentioned_at"]),
                suppress_explicit_memories=False,
            )
        )


class RecentProfileJobExecutor(PostTurnJobExecutor):
    """Extract session-scoped recent profile memory from one turn."""

    job_type = JOB_TYPE_RECENT_PROFILE

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Run the recent profile updater for one successful turn."""

        _ = job
        if self._agent.recent_profile_memory_updater is None:
            return
        await self._agent.recent_profile_memory_updater.update_from_turn(
            RecentProfileTurn(
                user_id=str(turn["user_id"]),
                session_id=str(turn["session_id"]),
                user_message=str(turn["user_message"]),
                agent_output=str(turn["agent_output"]),
                source_turn_id=str(turn["turn_id"]),
            )
        )


class ExperienceLessonJobExecutor(PostTurnJobExecutor):
    """Extract experience lessons from one successful execution trace."""

    job_type = JOB_TYPE_EXPERIENCE_LESSON

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Run the experience lesson memory writer for one turn."""

        _ = job
        if self._agent.experience_lesson_memory is None:
            return
        await self._agent.experience_lesson_memory.store_from_turn(
            ExperienceLessonTurn(
                user_id=str(turn["user_id"]),
                session_id=str(turn["session_id"]),
                user_message=str(turn["user_message"]),
                agent_output=str(turn["agent_output"]),
                tool_calls=[dict(call) for call in turn.get("tool_calls", [])],
                runtime_events=[dict(event) for event in turn.get("runtime_events", [])],
                extracted_at=str(turn["mentioned_at"]),
                source_turn_id=str(turn["turn_id"]),
                recent_history=[dict(item) for item in turn.get("recent_history", [])],
            )
        )


class ReflectionJobExecutor(PostTurnJobExecutor):
    """Evaluate turn feedback and consolidate stable reflection lessons."""

    job_type = JOB_TYPE_REFLECTION

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Run the reflection gate and stabilization pass for one completed turn."""

        _ = job
        reflection = getattr(self._agent, "reflection_memory", None)
        if reflection is None:
            return
        await reflection.process_turn(turn)


class MemoryPredictionJobExecutor(PostTurnJobExecutor):
    """Drain legacy prediction marker jobs that were previously created by default."""

    job_type = JOB_TYPE_MEMORY_PREDICTION

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Skip legacy marker jobs because compression owns prediction side effects."""

        _ = (turn, job)
        return


class PostTurnJobWorker:
    """Poll, claim, execute, and mark durable post-turn memory jobs."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        agent: Any,
        store: MongoPostTurnJobStore,
        worker_id: str,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Create a worker with executors for every supported post-turn job type."""

        self._config = config.memory.post_turn_jobs
        self._agent = agent
        self._store = store
        self._worker_id = worker_id
        self._stop_event = stop_event or asyncio.Event()
        self._semaphore = asyncio.Semaphore(self._config.concurrency)
        self._executors = self._build_executors()
        self._tasks: set[asyncio.Task[None]] = set()

    async def run_forever(self) -> None:
        """Poll for due jobs until stopped, then wait for in-flight jobs to finish."""

        try:
            while not self._stop_event.is_set():
                await self._claim_and_start_jobs()
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._config.poll_interval_seconds,
                    )
                except TimeoutError:
                    continue
        finally:
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)

    def stop(self) -> None:
        """Request graceful shutdown after current in-flight jobs finish."""

        self._stop_event.set()

    async def _claim_and_start_jobs(self) -> None:
        """Claim due jobs up to available concurrency and start executor tasks."""

        available = self._config.concurrency - len(self._tasks)
        if available <= 0:
            return
        jobs = await asyncio.to_thread(
            self._store.claim_due_jobs,
            worker_id=self._worker_id,
            lease_seconds=self._config.lease_seconds,
            limit=min(self._config.batch_size, available),
        )
        for job in jobs:
            task = asyncio.create_task(self._run_job(job))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _run_job(self, job: dict[str, Any]) -> None:
        """Execute one claimed job and persist its terminal or retry state."""

        async with self._semaphore:
            started_at = time.perf_counter()
            renew_stop = asyncio.Event()
            renewal = asyncio.create_task(self._renew_until_stopped(str(job["job_id"]), renew_stop))
            try:
                turn = await asyncio.to_thread(self._store.get_turn, str(job["turn_id"]))
                if turn is None:
                    raise RuntimeError(f"Missing post-turn fact: {job['turn_id']}")
                executor = self._executors.get(str(job["job_type"]))
                if executor is None:
                    raise RuntimeError(f"Unsupported post-turn job type: {job['job_type']}")
                await executor.execute(turn, job)
                await asyncio.to_thread(
                    self._store.mark_succeeded,
                    str(job["job_id"]),
                    worker_id=self._worker_id,
                )
                logger.info(
                    "agent.post_turn_job.success job_id=%s job_type=%s turn_id=%s "
                    "worker_id=%s elapsed_ms=%s",
                    job["job_id"],
                    job["job_type"],
                    job["turn_id"],
                    self._worker_id,
                    int((time.perf_counter() - started_at) * 1000),
                )
            except Exception as exc:
                await asyncio.to_thread(
                    self._store.mark_failed,
                    job,
                    worker_id=self._worker_id,
                    error=str(exc),
                    retry_backoff_seconds=self._config.retry_backoff_seconds,
                    max_attempts=self._config.max_attempts,
                )
                logger.exception(
                    "agent.post_turn_job.failed job_id=%s job_type=%s turn_id=%s worker_id=%s",
                    job.get("job_id", ""),
                    job.get("job_type", ""),
                    job.get("turn_id", ""),
                    self._worker_id,
                )
            finally:
                renew_stop.set()
                await asyncio.gather(renewal, return_exceptions=True)

    async def _renew_until_stopped(self, job_id: str, stop_event: asyncio.Event) -> None:
        """Renew a running job lease until execution completes."""

        while not stop_event.is_set():
            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self._config.lease_renewal_interval_seconds,
                )
            except TimeoutError:
                renewed = await asyncio.to_thread(
                    self._store.renew_job_lease,
                    job_id,
                    worker_id=self._worker_id,
                    lease_seconds=self._config.lease_seconds,
                )
                if not renewed:
                    logger.warning(
                        "agent.post_turn_job.lease_renew_failed job_id=%s worker_id=%s",
                        job_id,
                        self._worker_id,
                    )

    def _build_executors(self) -> dict[str, PostTurnJobExecutor]:
        """Instantiate one executor per supported durable job type."""

        executor_classes: list[type[PostTurnJobExecutor]] = [
            ShortTermMemoryJobExecutor,
            MemoryCompressionJobExecutor,
            LongTermMemoryJobExecutor,
            RecentProfileJobExecutor,
            ExperienceLessonJobExecutor,
            ReflectionJobExecutor,
            MemoryPredictionJobExecutor,
        ]
        return {
            executor_cls.job_type: executor_cls(agent=self._agent, store=self._store)
            for executor_cls in executor_classes
        }


def generate_worker_id() -> str:
    """Return a unique default Agent post-turn worker identifier."""

    return f"orange-agent-post-turn-{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"


async def run_post_turn_worker(
    *,
    config: AgentConfig,
    agent_factory: Callable[[], Any],
    worker_id: str | None = None,
) -> None:
    """Build and run the production durable post-turn worker."""

    agent = agent_factory()
    store = MongoPostTurnJobStore.from_config(config)
    worker = PostTurnJobWorker(
        config=config,
        agent=agent,
        store=store,
        worker_id=worker_id or generate_worker_id(),
    )
    await worker.run_forever()
