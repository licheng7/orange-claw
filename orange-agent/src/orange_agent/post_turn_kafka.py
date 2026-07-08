"""Kafka-backed durable post-turn event delivery for Orange Agent."""

from __future__ import annotations

import json
import logging
import os
import socket
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from orange_agent.config import AgentConfig
from orange_agent.experience import ExperienceLessonTurn
from orange_agent.long_term_memory import LongTermMemoryTurn
from orange_agent.memory_routing import MemoryWritePlan
from orange_agent.recent_profile_memory import RecentProfileTurn
from orange_agent.short_term_memory import ShortTermTurn
from orange_agent.short_term_turn_compactor import ShortTermTurnCompactor
from orange_agent.tools.future_intent_registry import current_intent

logger = logging.getLogger("orange_agent")

JOB_TYPE_SHORT_TERM_MEMORY = "short_term_memory"
JOB_TYPE_MEMORY_COMPRESSION = "memory_compression"
JOB_TYPE_LONG_TERM_MEMORY = "long_term_memory"
JOB_TYPE_RECENT_PROFILE = "recent_profile"
JOB_TYPE_EXPERIENCE_LESSON = "experience_lesson"
JOB_TYPE_REFLECTION = "reflection"
JOB_TYPE_MEMORY_PREDICTION = "memory_prediction"

JOB_TYPES_SUPPORTED_BY_KAFKA = (
    JOB_TYPE_SHORT_TERM_MEMORY,
    JOB_TYPE_MEMORY_COMPRESSION,
    JOB_TYPE_LONG_TERM_MEMORY,
    JOB_TYPE_RECENT_PROFILE,
    JOB_TYPE_EXPERIENCE_LESSON,
)


@dataclass(frozen=True, slots=True)
class PostTurnRecord:
    """Describe one successful turn that can be replayed by Kafka consumers."""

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
        """Create a durable turn record with a stable replay key."""

        stable_trace_id = trace_id.strip() or uuid4().hex
        return cls(
            turn_id=f"{session_id}:{stable_trace_id}",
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


@dataclass(frozen=True, slots=True)
class PostTurnEvent:
    """Carry one durable turn plus the Kafka job types that should run."""

    turn: PostTurnRecord
    job_types: list[str]
    published_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the event to a JSON-friendly Kafka payload."""

        turn = self.turn
        return {
            "turn_id": turn.turn_id,
            "trace_id": turn.trace_id,
            "user_id": turn.user_id,
            "session_id": turn.session_id,
            "source": turn.source,
            "user_message": turn.user_message,
            "agent_output": turn.agent_output,
            "tool_calls": [dict(call) for call in turn.tool_calls],
            "runtime_events": [dict(event) for event in turn.runtime_events],
            "mentioned_at": turn.mentioned_at,
            "recent_history": [dict(item) for item in turn.recent_history],
            "job_types": list(self.job_types),
            "published_at": self.published_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PostTurnEvent:
        """Validate one Kafka payload and convert it back into an event object."""

        turn = PostTurnRecord.create(
            trace_id=str(payload.get("trace_id", "")),
            user_id=str(payload.get("user_id", "")),
            session_id=str(payload.get("session_id", "")),
            source=str(payload.get("source", "")),
            user_message=str(payload.get("user_message", "")),
            agent_output=str(payload.get("agent_output", "")),
            tool_calls=[
                dict(call)
                for call in payload.get("tool_calls", [])
                if isinstance(call, dict)
            ],
            runtime_events=[
                dict(event)
                for event in payload.get("runtime_events", [])
                if isinstance(event, dict)
            ],
            mentioned_at=str(payload.get("mentioned_at", "")),
            recent_history=[
                dict(item) for item in payload.get("recent_history", []) if isinstance(item, dict)
            ],
        )
        job_types = _normalize_job_types(payload.get("job_types"))
        if not job_types:
            raise ValueError("job_types must not be empty.")
        return cls(
            turn=turn,
            job_types=job_types,
            published_at=str(payload.get("published_at", "")),
        )


@dataclass(frozen=True, slots=True)
class KafkaJsonMessage:
    """Carry one decoded Kafka message and the consumer that owns its offset."""

    key: str | None
    value: dict[str, Any]
    consumer: Any

    async def commit(self) -> None:
        """Commit the consumed offset after all side effects succeed."""

        await self.consumer.commit()


class KafkaJsonProducer:
    """Publish JSON payloads to Kafka with string keys."""

    def __init__(self, config: Any) -> None:
        """Store Kafka config and defer producer creation until needed."""

        self._config = config
        self._producer: Any | None = None

    async def start(self) -> None:
        """Start the underlying aiokafka producer once."""

        if self._producer is not None:
            return
        try:
            from aiokafka import AIOKafkaProducer
        except ImportError as exc:
            raise RuntimeError("aiokafka is required for Agent post-turn Kafka transport.") from exc
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self._bootstrap_servers,
            acks=self._config.acks,
            enable_idempotence=True,
            retries=self._config.retries,
            request_timeout_ms=self._config.request_timeout_ms,
            retry_backoff_ms=self._config.retry_backoff_ms,
            value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
            key_serializer=lambda value: value.encode("utf-8") if value is not None else None,
        )
        await self._producer.start()

    async def send(self, topic: str, *, key: str, value: dict[str, Any]) -> None:
        """Publish one keyed JSON message, starting the producer on demand."""

        await self.start()
        await self._producer.send_and_wait(topic, key=key, value=value)

    async def stop(self) -> None:
        """Stop the underlying producer if it was started."""

        if self._producer is None:
            return
        await self._producer.stop()
        self._producer = None

    @property
    def _bootstrap_servers(self) -> str:
        """Return aiokafka bootstrap server text from config."""

        return f"{self._config.host}:{self._config.port}"


class KafkaJsonConsumer:
    """Consume JSON payloads from Kafka topics with string keys."""

    def __init__(self, config: Any, topics: list[str], *, group_id: str) -> None:
        """Store consumer configuration and topics until startup."""

        self._config = config
        self._topics = topics
        self._group_id = group_id
        self._consumer: Any | None = None

    async def start(self) -> None:
        """Start the underlying aiokafka consumer once."""

        if self._consumer is not None:
            return
        try:
            from aiokafka import AIOKafkaConsumer
        except ImportError as exc:
            raise RuntimeError("aiokafka is required for Agent post-turn Kafka transport.") from exc
        self._consumer = AIOKafkaConsumer(
            *self._topics,
            bootstrap_servers=self._bootstrap_servers,
            group_id=self._group_id,
            enable_auto_commit=False,
            request_timeout_ms=self._config.request_timeout_ms,
            retry_backoff_ms=self._config.retry_backoff_ms,
            session_timeout_ms=self._config.session_timeout_ms,
            max_poll_interval_ms=self._config.max_poll_interval_ms,
            max_poll_records=self._config.max_poll_records,
            auto_offset_reset=self._config.auto_offset_reset,
            key_deserializer=lambda value: value.decode("utf-8") if value is not None else None,
            value_deserializer=lambda value: json.loads(value.decode("utf-8")),
        )
        await self._consumer.start()

    async def messages(self) -> AsyncIterator[KafkaJsonMessage]:
        """Yield decoded Kafka messages that callers must commit after success."""

        await self.start()
        async for message in self._consumer:
            yield KafkaJsonMessage(message.key, message.value, self._consumer)

    async def stop(self) -> None:
        """Stop the underlying consumer if it was started."""

        if self._consumer is None:
            return
        await self._consumer.stop()
        self._consumer = None

    @property
    def _bootstrap_servers(self) -> str:
        """Return aiokafka bootstrap server text from config."""

        return f"{self._config.host}:{self._config.port}"


@dataclass(frozen=True, slots=True)
class PostTurnJobProductionInput:
    """Describe the inputs required to publish one post-turn event."""

    config: AgentConfig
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
    memory_plan: MemoryWritePlan
    post_turn_publisher: Any | None = None
    post_turn_publisher_factory: Callable[[], Any] | None = None
    owns_post_turn_publisher: bool = False


@dataclass(frozen=True, slots=True)
class PostTurnJobProductionResult:
    """Report whether Kafka owned side effects and what was published."""

    durable_owned: bool
    turn_id: str | None = None
    job_ids: list[str] = field(default_factory=list)
    job_types: list[str] = field(default_factory=list)


class PostTurnJobProducer:
    """Publish one successful turn to Kafka or fall back to local execution."""

    async def produce(self, data: PostTurnJobProductionInput) -> PostTurnJobProductionResult:
        """Publish one durable post-turn event or return a fallback signal."""

        if not data.config.memory.enabled or not data.config.memory.post_turn_jobs.enabled:
            return PostTurnJobProductionResult(durable_owned=False)
        if not data.config.memory.post_turn_jobs.kafka.enabled:
            return PostTurnJobProductionResult(durable_owned=False)
        publisher, owns_publisher = self._resolve_publisher(data)
        try:
            turn = self._build_turn(data)
            job_types = self._build_job_types(data.memory_plan)
            event = PostTurnEvent(
                turn=turn,
                job_types=job_types,
                published_at=data.mentioned_at,
            )
            key = getattr(turn, data.config.memory.post_turn_jobs.kafka.message_key_field)
            await publisher.send(
                data.config.memory.post_turn_jobs.kafka.topic,
                key=str(key),
                value=event.to_dict(),
            )
            return PostTurnJobProductionResult(
                durable_owned=True,
                turn_id=turn.turn_id,
                job_ids=[f"{turn.turn_id}:{job_type}" for job_type in job_types],
                job_types=job_types,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.post_turn_job.create_failed trace_id=%s user_id=%s session_id=%s",
                data.trace_id,
                data.user_id,
                data.session_id,
            )
            return PostTurnJobProductionResult(durable_owned=False)
        finally:
            if owns_publisher:
                await self._close_publisher(publisher)

    def _resolve_publisher(
        self,
        data: PostTurnJobProductionInput,
    ) -> tuple[Any, bool]:
        """Return the Kafka publisher and whether this producer should close it."""

        if data.post_turn_publisher is not None:
            return data.post_turn_publisher, False
        if data.post_turn_publisher_factory is not None:
            return data.post_turn_publisher_factory(), data.owns_post_turn_publisher
        return KafkaJsonProducer(data.config.memory.post_turn_jobs.kafka), True

    def _build_turn(self, data: PostTurnJobProductionInput) -> PostTurnRecord:
        """Create the durable turn record used by all Kafka jobs."""

        return PostTurnRecord.create(
            trace_id=data.trace_id,
            user_id=data.user_id,
            session_id=data.session_id,
            source=data.source,
            user_message=data.user_message,
            agent_output=data.agent_output,
            tool_calls=[dict(call) for call in data.tool_calls],
            runtime_events=[dict(event) for event in data.runtime_events],
            mentioned_at=data.mentioned_at,
            recent_history=list(data.recent_history),
        )

    def _build_job_types(self, memory_plan: MemoryWritePlan) -> list[str]:
        """Return the Kafka job types for one completed turn."""

        return _normalize_job_types(
            [
                JOB_TYPE_SHORT_TERM_MEMORY,
                JOB_TYPE_MEMORY_COMPRESSION,
                *memory_plan.enabled_job_types(),
            ]
        )

    async def _close_publisher(self, publisher: Any) -> None:
        """Close a producer-owned publisher when this producer created it."""

        closer = getattr(publisher, "stop", None)
        if closer is not None:
            await closer()


class PostTurnJobExecutor:
    """Base class for one idempotent Kafka-backed post-turn job executor."""

    job_type: str

    def __init__(self, *, agent: Any) -> None:
        """Store the Agent runtime dependencies needed by the executor."""

        self._agent = agent

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Execute one job type for one successful turn."""

        raise NotImplementedError


class ShortTermMemoryJobExecutor(PostTurnJobExecutor):
    """Persist one successful turn into the short-term queue."""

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
            memory_id=str(turn["turn_id"]),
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
        """Compress pending short-term memory if a snapshot is available."""

        _ = job
        if self._agent.short_term_queue is None or self._agent.memory_compressor is None:
            return
        snapshot = await self._agent.short_term_queue.apending_snapshot(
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
        suppress_explicit_memories = _should_suppress_explicit_memories(str(turn["trace_id"]))
        await self._agent.long_term_memory_updater.update_from_turn(
            LongTermMemoryTurn(
                user_id=str(turn["user_id"]),
                session_id=str(turn["session_id"]),
                user_message=str(turn["user_message"]),
                mentioned_at=str(turn["mentioned_at"]),
                source_turn_id=str(turn["turn_id"]),
                suppress_explicit_memories=suppress_explicit_memories,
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
    """Leave reflection in the local background path instead of Kafka delivery."""

    job_type = JOB_TYPE_REFLECTION

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Skip Kafka-delivered reflection work."""

        _ = (turn, job)
        return


class MemoryPredictionJobExecutor(PostTurnJobExecutor):
    """Drain legacy prediction marker jobs without creating new side effects."""

    job_type = JOB_TYPE_MEMORY_PREDICTION

    async def execute(self, turn: dict[str, Any], job: dict[str, Any]) -> None:
        """Skip prediction marker jobs because compression owns prediction writes."""

        _ = (turn, job)
        return


def _should_suppress_explicit_memories(trace_id: str) -> bool:
    """Return whether future-intent turns should skip explicit long-term memories."""

    return current_intent(trace_id) in {"scheduled_task", "heartbeat"}


class PostTurnKafkaWorker:
    """Consume durable post-turn events and execute each requested job type."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        agent: Any,
        consumer: KafkaJsonConsumer,
        dead_letter_publisher: KafkaJsonProducer | None = None,
        worker_id: str,
    ) -> None:
        """Store worker dependencies and initialize job executors."""

        self._config = config
        self._agent = agent
        self._consumer = consumer
        self._dead_letter_publisher = dead_letter_publisher
        self._worker_id = worker_id
        self._executors = self._build_executors()

    async def run_forever(self) -> None:
        """Consume Kafka messages until the consumer is stopped or canceled."""

        try:
            async for message in self._consumer.messages():
                await self._process_message(message)
        finally:
            await self._consumer.stop()
            if self._dead_letter_publisher is not None:
                await self._dead_letter_publisher.stop()

    async def _process_message(self, message: KafkaJsonMessage) -> None:
        """Execute one Kafka payload and commit it when all work succeeds."""

        try:
            event = PostTurnEvent.from_dict(message.value)
        except Exception as exc:  # noqa: BLE001
            await self._dead_letter(message, error=exc)
            await message.commit()
            logger.exception(
                "agent.post_turn_kafka.message_invalid worker_id=%s key=%s",
                self._worker_id,
                message.key or "",
            )
            return

        try:
            await self._execute_event(event, message)
            await message.commit()
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.post_turn_kafka.message_failed worker_id=%s turn_id=%s",
                self._worker_id,
                event.turn.turn_id,
            )

    async def _dead_letter(
        self,
        message: KafkaJsonMessage,
        *,
        error: Exception,
        failed_job_type: str | None = None,
    ) -> None:
        """Best-effort send one invalid payload to the dead-letter topic."""

        if self._dead_letter_publisher is None:
            return
        payload = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "message_key": message.key,
            "message_value": message.value,
            "failed_job_type": failed_job_type,
            "worker_id": self._worker_id,
        }
        try:
            await self._dead_letter_publisher.send(
                self._config.memory.post_turn_jobs.kafka.dead_letter_topic,
                key=message.key or message.value.get("turn_id", ""),
                value=payload,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "agent.post_turn_kafka.dead_letter_failed worker_id=%s key=%s",
                self._worker_id,
                message.key or "",
            )
            return

    async def _execute_event(self, event: PostTurnEvent, message: KafkaJsonMessage) -> None:
        """Run each Kafka job in order for one durable turn."""

        turn = event.turn
        turn_payload = {
            "turn_id": turn.turn_id,
            "trace_id": turn.trace_id,
            "user_id": turn.user_id,
            "session_id": turn.session_id,
            "source": turn.source,
            "user_message": turn.user_message,
            "agent_output": turn.agent_output,
            "tool_calls": [dict(call) for call in turn.tool_calls],
            "runtime_events": [dict(item) for item in turn.runtime_events],
            "mentioned_at": turn.mentioned_at,
            "recent_history": [dict(item) for item in turn.recent_history],
        }
        for job_type in event.job_types:
            executor = self._executors.get(job_type)
            if executor is None:
                logger.info(
                    "agent.post_turn_kafka.job_skipped worker_id=%s turn_id=%s job_type=%s",
                    self._worker_id,
                    turn.turn_id,
                    job_type,
                )
                continue
            try:
                await executor.execute(turn_payload, {"job_type": job_type})
            except Exception as exc:  # noqa: BLE001
                await self._dead_letter(message, error=exc, failed_job_type=job_type)
                return

    def _build_executors(self) -> dict[str, PostTurnJobExecutor]:
        """Instantiate one executor per supported Kafka job type."""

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
            executor_cls.job_type: executor_cls(agent=self._agent)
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
    consumer: KafkaJsonConsumer | None = None,
    dead_letter_publisher: KafkaJsonProducer | None = None,
) -> None:
    """Build and run the production durable post-turn Kafka worker."""

    agent = agent_factory()
    kafka_config = config.memory.post_turn_jobs.kafka
    own_consumer = consumer is None
    kafka_consumer = consumer or KafkaJsonConsumer(
        kafka_config,
        [kafka_config.topic],
        group_id=kafka_config.consumer_group,
    )
    worker = PostTurnKafkaWorker(
        config=config,
        agent=agent,
        consumer=kafka_consumer,
        dead_letter_publisher=dead_letter_publisher,
        worker_id=worker_id or generate_worker_id(),
    )
    try:
        await worker.run_forever()
    finally:
        if own_consumer:
            await kafka_consumer.stop()


def _normalize_job_types(value: Any) -> list[str]:
    """Return a de-duplicated list of supported Kafka job types."""

    if not isinstance(value, list):
        return []
    normalized: list[str] = []
    for item in value:
        job_type = str(item).strip()
        if job_type and job_type not in normalized:
            normalized.append(job_type)
    return normalized
