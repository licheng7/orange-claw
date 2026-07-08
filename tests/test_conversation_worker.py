from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta

from orange_gateway import GatewayConfig
from orange_gateway.channel import WebSocketChannelAdapter
from orange_gateway.conversation import MESSAGE_KIND_CANCEL_REQUESTED, InMemoryConversationStore
from orange_gateway.conversation.constants import (
    CONVERSATION_STATUS_RUNNING,
    DELIVERY_STATUS_PENDING,
    DELIVERY_STATUS_PUBLISHED,
    MESSAGE_STATE_COMPLETED,
    MESSAGE_STATE_DISPATCHED,
    MESSAGE_STATE_QUEUED,
)
from orange_gateway.conversation.models import utc_now
from orange_gateway.conversation.redis_queue import RedisConversationQueueMessage
from orange_gateway.conversation.worker import GatewayConversationWorker


class RecordingProducer:
    """Channel ingress producer test double that records publishes."""

    def __init__(self) -> None:
        """Initialize the recorded publish list."""

        self.messages: list[dict[str, object]] = []
        self.started = 0

    async def start(self) -> None:
        """Satisfy the worker producer lifecycle contract."""

        self.started += 1
        return None

    async def send(self, topic: str, *, key: str, value: dict[str, object]) -> None:
        """Record one publish for assertions."""

        self.messages.append({"topic": topic, "key": key, "value": value})

    async def stop(self) -> None:
        """Satisfy the worker producer lifecycle contract."""

        return None


def test_conversation_worker_does_not_start_kafka_producer_before_first_publish() -> None:
    """Verify worker startup stays lazy until a real Kafka publish is needed."""

    async def scenario() -> None:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(agent_url="http://agent.test"),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await asyncio.sleep(0.05)
            assert producer.started == 0
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


class QueueConsumer:
    """Redis queue consumer test double backed by an asyncio queue."""

    def __init__(self) -> None:
        """Initialize the inbound message queue."""

        self.queue: asyncio.Queue[QueueMessage] = asyncio.Queue()
        self.commits = 0

    async def put(self, key: str | None, value: dict[str, object]) -> None:
        """Add one decoded queue message for the worker to consume."""

        await self.queue.put(QueueMessage(key=key, value=value, owner=self))

    async def messages(self):  # noqa: ANN201
        """Yield queued messages until the worker task is cancelled."""

        while True:
            yield await self.queue.get()

    async def stop(self) -> None:
        """Satisfy the worker consumer lifecycle contract."""

        return None

    async def commit(self) -> None:
        """Record one manual commit from a consumed message."""

        self.commits += 1


class RedisQueueStore:
    """Redis conversation queue test double for worker ingress behavior."""

    def __init__(self) -> None:
        """Initialize per-session queues and claimed sessions."""

        self.queues: dict[str, list[dict[str, object]]] = {}
        self.claimed: list[str] = []
        self.released: list[str] = []

    async def enqueue(self, *, conversation_key: str, payload: dict[str, object]) -> None:
        """Append one payload to the per-session queue."""

        self.queues.setdefault(conversation_key, []).append(dict(payload))

    async def claim_ready_session(self, *, timeout_seconds: float = 1.0) -> str | None:  # noqa: ARG002
        """Return the next session with queued work."""

        for key, values in self.queues.items():
            if values and key not in self.claimed:
                self.claimed.append(key)
                return key
        await asyncio.sleep(0.01)
        return None

    async def pop(self, conversation_key: str) -> dict[str, object] | None:
        """Pop the next queued payload for one session."""

        queue = self.queues.get(conversation_key, [])
        if not queue:
            return None
        return queue.pop(0)

    async def release_session(self, conversation_key: str) -> str:
        """Release one claimed session after its actor drains."""

        self.released.append(conversation_key)
        if conversation_key in self.claimed:
            self.claimed.remove(conversation_key)
        return "idle"

    async def refresh_session(self, conversation_key: str) -> None:  # noqa: ARG002
        """Satisfy the queue store refresh contract."""

        return None


class EmptyClaimRedisQueueStore(RedisQueueStore):
    """Redis queue double whose claimed session currently has live processing."""

    async def claim(self, conversation_key: str) -> None:  # noqa: ARG002
        """Return no payload to simulate a duplicate ready signal during processing."""

        return None


class QueueMessage:
    """Decoded queue message test double with manual commit support."""

    def __init__(self, *, key: str | None, value: dict[str, object], owner: QueueConsumer) -> None:
        """Store decoded message fields and owning consumer."""

        self.key = key
        self.value = value
        self._owner = owner

    async def commit(self) -> None:
        """Commit this message through the owning fake consumer."""

        await self._owner.commit()


class AuditStore:
    """Minimal input audit store for worker terminal update tests."""

    def __init__(self) -> None:
        """Initialize mutable input audit records."""

        self.records: dict[str, dict[str, object]] = {"input-trace-1": {"status": "queued"}}

    def complete_input_record(
        self,
        *,
        input_id: str,
        result: str,
        response_time_ms: int,
    ) -> None:
        """Record a successful async execution completion."""

        self.records[input_id].update(
            {
                "status": "succeeded",
                "result": result,
                "response_time_ms": response_time_ms,
            }
        )

    def fail_input_record(
        self,
        *,
        input_id: str,
        result: str,
        error_message: str,
        response_time_ms: int,
    ) -> None:
        """Record a failed async execution completion."""

        self.records[input_id].update(
            {
                "status": "failed",
                "result": result,
                "error_message": error_message,
                "response_time_ms": response_time_ms,
            }
        )


class RecordingAgentCanceler:
    """Agent canceler test double that records cancellation payloads."""

    def __init__(self) -> None:
        """Initialize captured cancel calls."""

        self.calls: list[dict[str, object]] = []

    async def __call__(self, agent_url: str, payload: dict[str, object]) -> dict[str, object]:
        """Record one Agent cancellation request and return an accepted response."""

        self.calls.append({"agent_url": agent_url, "payload": dict(payload)})
        return {
            "status": "accepted",
            "session_id": payload.get("session_id"),
            "canceled_count": 1,
            "trace_id": payload.get("trace_id"),
        }


class RecordingHeartbeatRunStore:
    """Heartbeat run store fake that records terminal updates from the worker."""

    def __init__(self) -> None:
        """Initialize captured terminal heartbeat updates."""

        self.successes: list[dict[str, object]] = []
        self.skipped: list[dict[str, object]] = []
        self.failures: list[dict[str, object]] = []

    def complete_success(self, **kwargs: object) -> None:
        """Record one succeeded heartbeat run update."""

        self.successes.append(dict(kwargs))

    def complete_skipped(self, **kwargs: object) -> None:
        """Record one skipped heartbeat run update."""

        self.skipped.append(dict(kwargs))

    def complete_failure(self, **kwargs: object) -> None:
        """Record one failed heartbeat run update."""

        self.failures.append(dict(kwargs))


class BlockingAgentStreamer:
    """Agent streamer test double that blocks after recording started traces."""

    def __init__(self) -> None:
        """Initialize started trace capture and release event."""

        self.started_trace_ids: list[str] = []
        self.release = asyncio.Event()

    async def __call__(self, agent_url, payload):  # noqa: ANN001, ARG002, ANN204
        """Record that one Agent stream started and wait until released."""

        self.started_trace_ids.append(str(payload["trace_id"]))
        await self.release.wait()
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}


class RecordingAgentStreamer:
    """Agent streamer test double that captures submitted Agent payloads."""

    def __init__(self) -> None:
        """Initialize captured Agent payloads."""

        self.payloads: list[dict[str, object]] = []

    async def __call__(self, agent_url, payload):  # noqa: ANN001, ARG002, ANN204
        """Record one payload and finish the stream."""

        self.payloads.append(dict(payload))
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}


class AskInterruptAgentStreamer:
    """Agent streamer test double that emits an ask event with an empty interrupt id."""

    async def __call__(self, agent_url, payload):  # noqa: ANN001, ARG002, ANN204
        """Emit ask with no interrupt id so worker normalization can be asserted."""

        _ = agent_url
        yield "ask", {
            "session_id": payload["session_id"],
            "kind": "choice",
            "message": "Pick one",
            "options": ["A", "B"],
            "interrupt_id": "",
            "trace_id": payload["trace_id"],
        }


async def _done_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
    """Return one deterministic done event for worker tests."""

    await asyncio.sleep(0.05)
    yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}


async def _scheduler_delta_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
    """Return scheduler reminder deltas followed by a terminal done event."""

    yield "delta", {
        "session_id": payload["session_id"],
        "trace_id": payload["trace_id"],
        "content": "该",
    }
    yield "delta", {
        "session_id": payload["session_id"],
        "trace_id": payload["trace_id"],
        "content": "喝水啦",
    }
    yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}


async def _slow_done_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
    """Delay before returning done so tests can enqueue cancel requests."""

    await asyncio.sleep(0.25)
    yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}


async def _keyerror_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
    """Raise a non-stream exception type to exercise the catch-all error path."""

    raise KeyError("unexpected execution failure")
    yield  # pragma: no cover - makes this an async generator.


async def _wait_until(predicate, timeout: float = 1.0) -> None:  # noqa: ANN001
    """Poll until predicate is true or fail the test."""

    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for worker condition.")
        await asyncio.sleep(0.01)


def _inbound_for_session(content: str, trace_id: str, session_id: str) -> dict[str, object]:
    """Build one canonical inbound payload for a specific WebSocket session."""

    return WebSocketChannelAdapter().from_agent_payload(
        {
            "session_id": session_id,
            "user_id": "user-1",
            "trace_id": trace_id,
            "message": content,
            "source": "tui",
            "terminal_info": {"source": "tui"},
        },
        session_id=session_id,
        input_id=f"input-{trace_id}",
    ).to_dict()


def _inbound(content: str, trace_id: str) -> dict[str, object]:
    """Build one canonical inbound payload from a WebSocket chat message."""

    return _inbound_for_session(content, trace_id, "session-1")


def _cancel_inbound(trace_id: str, *, target_trace_id: str | None = None) -> dict[str, object]:
    """Build one canonical cancel ingress payload for worker tests."""

    payload = _inbound("cancel", trace_id)
    payload["message_kind"] = MESSAGE_KIND_CANCEL_REQUESTED
    payload["body"] = "cancel"
    if target_trace_id:
        metadata = dict(payload.get("metadata") or {})
        metadata["target_trace_id"] = target_trace_id
        agent_payload = dict(metadata.get("agent_payload") or {})
        agent_payload["target_trace_id"] = target_trace_id
        metadata["agent_payload"] = agent_payload
        payload["metadata"] = metadata
    return payload


def _heartbeat_inbound(content: str, trace_id: str) -> dict[str, object]:
    """Build one canonical heartbeat ingress payload as queued by Gateway heartbeat."""

    payload = _inbound(content, trace_id)
    metadata = dict(payload.get("metadata") or {})
    agent_payload = dict(metadata.get("agent_payload") or {})
    agent_payload["source"] = "heartbeat"
    metadata.update(
        {
            "execution_source": "heartbeat",
            "heartbeat_run_id": trace_id,
            "heartbeat_task_id": "heartbeat:user-1:session-1",
            "heartbeat_triggered_at": "2026-07-03T01:00:00+00:00",
            "heartbeat_agent_input": content,
            "heartbeat_prepare_response": {
                "should_run": True,
                "agent_input": content,
                "selected_entries": [{"id": "entry-1"}],
            },
            "heartbeat_selected_entries": [{"id": "entry-1"}],
            "agent_payload": agent_payload,
        }
    )
    payload["metadata"] = metadata
    return payload


def test_conversation_worker_uses_redis_session_queue_without_global_serialization() -> None:
    """Verify separate sessions are scheduled from Redis as independent mailboxes."""

    async def scenario() -> list[tuple[str, str | None]]:
        store = RedisQueueStore()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-redis",
            agent_streamer=_done_agent_streamer,
            producer=producer,
        )
        await store.enqueue(
            conversation_key="tui:user-1:session-1",
            payload=_inbound("A", "trace-1"),
        )
        await store.enqueue(
            conversation_key="tui:user-2:session-2",
            payload=_inbound("B", "trace-2"),
        )
        await worker._drain_redis_ready_session(  # noqa: SLF001
            RedisConversationQueueMessage(
                key="tui:user-1:session-1",
                value={
                    "__redis_conversation_ready": True,
                    "conversation_key": "tui:user-1:session-1",
                },
                store=store,  # type: ignore[arg-type]
            )
        )
        await worker._drain_redis_ready_session(  # noqa: SLF001
            RedisConversationQueueMessage(
                key="tui:user-2:session-2",
                value={
                    "__redis_conversation_ready": True,
                    "conversation_key": "tui:user-2:session-2",
                },
                store=store,  # type: ignore[arg-type]
            )
        )
        await _wait_until(
            lambda: [
                message["value"]["payload"]["type"]
                for message in producer.messages
                if message["topic"] == "channel.egress"
            ].count("chat.started")
            == 2
        )
        return [
            (message["value"]["payload"]["type"], message["value"]["payload"].get("trace_id"))
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]

    egress = asyncio.run(scenario())

    assert ("chat.started", "trace-1") in egress
    assert ("chat.started", "trace-2") in egress


def test_conversation_worker_does_not_release_empty_redis_claim() -> None:
    """Verify duplicate ready signals do not release a live Redis processing claim."""

    async def scenario() -> list[str]:
        store = EmptyClaimRedisQueueStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(agent_url="http://agent.test"),
            store=InMemoryConversationStore(),
            worker_id="worker-redis",
            agent_streamer=_done_agent_streamer,
            producer=RecordingProducer(),
        )
        await worker._drain_redis_ready_session(  # noqa: SLF001
            RedisConversationQueueMessage(
                key="tui:user-1:session-1",
                value={
                    "__redis_conversation_ready": True,
                    "conversation_key": "tui:user-1:session-1",
                },
                store=store,  # type: ignore[arg-type]
            )
        )
        return list(store.released)

    released = asyncio.run(scenario())

    assert released == []


def test_conversation_worker_queues_same_conversation_until_done() -> None:
    """Verify the worker publishes queued state and dispatches FIFO after done."""

    async def scenario() -> None:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))
            await ingress_consumer.put("tui:user-1:session-1", _inbound("B", "trace-2"))
            await _wait_until(
                lambda: [
                    message["value"]["payload"]["type"]
                    for message in producer.messages
                    if message["topic"] == "channel.egress"
                ].count("chat.done")
                == 2
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        egress_types = [
            message["value"]["payload"]["type"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        egress_by_trace = [
            (
                message["value"]["payload"]["type"],
                message["value"]["payload"].get("trace_id"),
            )
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        assert ("chat.queued", "trace-2") in egress_by_trace
        assert egress_by_trace.index(("chat.done", "trace-1")) < egress_by_trace.index(
            ("chat.dequeued", "trace-2")
        )
        assert egress_types.count("chat.started") == 2
        assert egress_types.count("chat.done") == 2

    asyncio.run(scenario())


def test_conversation_worker_scheduler_turn_publishes_only_completion() -> None:
    """Verify scheduler turns do not stream duplicate chat deltas to clients."""

    async def scenario() -> list[dict[str, object]]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_scheduler_delta_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        inbound = _inbound("scheduled reminder", "scheduler-run-1")
        metadata = dict(inbound.get("metadata") or {})
        metadata.update(
            {
                "execution_source": "scheduler",
                "task_id": "task-1",
                "run_id": "run-1",
            }
        )
        inbound["metadata"] = metadata
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", inbound)
            await _wait_until(
                lambda: any(
                    message["value"]["payload"].get("type") == "scheduled_task.completed"
                    for message in producer.messages
                    if message["topic"] == "channel.egress"
                )
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return [
            message["value"]["payload"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]

    egress_payloads = asyncio.run(scenario())
    egress_types = [payload["type"] for payload in egress_payloads]
    completed = [
        payload for payload in egress_payloads if payload["type"] == "scheduled_task.completed"
    ]

    assert "chat.delta" not in egress_types
    assert "chat.done" not in egress_types
    assert len(completed) == 1
    assert completed[0]["content"] == "该喝水啦"
    assert completed[0]["task_id"] == "task-1"
    assert completed[0]["run_id"] == "run-1"


def test_conversation_worker_heartbeat_turn_publishes_completion_and_updates_run() -> None:
    """Verify queued heartbeat turns finish through egress and heartbeat run persistence."""

    async def scenario() -> tuple[list[dict[str, object]], RecordingHeartbeatRunStore]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        heartbeat_store = RecordingHeartbeatRunStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_scheduler_delta_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            heartbeat_run_store=heartbeat_store,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put(
                "tui:user-1:session-1",
                _heartbeat_inbound("run heartbeat", "heartbeat-run-1"),
            )
            await _wait_until(
                lambda: any(
                    message["value"]["payload"].get("type") == "scheduled_task.completed"
                    for message in producer.messages
                    if message["topic"] == "channel.egress"
                )
                and bool(heartbeat_store.successes)
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return [
            message["value"]["payload"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ], heartbeat_store

    egress_payloads, heartbeat_store = asyncio.run(scenario())
    egress_types = [payload["type"] for payload in egress_payloads]
    completed = [
        payload for payload in egress_payloads if payload["type"] == "scheduled_task.completed"
    ]

    assert "chat.queued" not in egress_types
    assert "chat.dequeued" not in egress_types
    assert "chat.started" not in egress_types
    assert "chat.delta" not in egress_types
    assert "chat.done" not in egress_types
    assert len(completed) == 1
    assert completed[0]["content"] == "该喝水啦"
    assert completed[0]["task_type"] == "HEARTBEAT"
    assert completed[0]["task_id"] == "heartbeat:user-1:session-1"
    assert completed[0]["run_id"] == "heartbeat-run-1"
    assert heartbeat_store.successes == [
        {
            "run_id": "heartbeat-run-1",
            "prepare_response": {
                "should_run": True,
                "agent_input": "run heartbeat",
                "selected_entries": [{"id": "entry-1"}],
            },
            "agent_input": "run heartbeat",
            "agent_output": "该喝水啦",
            "selected_entries": [{"id": "entry-1"}],
        }
    ]
    assert heartbeat_store.skipped == []
    assert heartbeat_store.failures == []


def test_conversation_worker_heartbeat_empty_output_marks_skipped() -> None:
    """Verify heartbeat turns with no Agent text do not publish empty reminders."""

    async def scenario() -> tuple[list[dict[str, object]], RecordingHeartbeatRunStore]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        heartbeat_store = RecordingHeartbeatRunStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            heartbeat_run_store=heartbeat_store,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put(
                "tui:user-1:session-1",
                _heartbeat_inbound("run heartbeat", "heartbeat-run-empty"),
            )
            await _wait_until(lambda: bool(heartbeat_store.skipped))
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return [
            message["value"]["payload"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ], heartbeat_store

    egress_payloads, heartbeat_store = asyncio.run(scenario())

    assert [
        payload for payload in egress_payloads if payload["type"] == "scheduled_task.completed"
    ] == []
    assert heartbeat_store.skipped == [
        {
            "run_id": "heartbeat-run-empty",
            "skipped_reason": "empty_agent_output",
            "prepare_response": {
                "should_run": True,
                "agent_input": "run heartbeat",
                "selected_entries": [{"id": "entry-1"}],
            },
            "agent_input": "run heartbeat",
            "agent_output": "",
            "selected_entries": [{"id": "entry-1"}],
        }
    ]
    assert heartbeat_store.successes == []
    assert heartbeat_store.failures == []


def test_conversation_worker_updates_gateway_input_audit_on_done() -> None:
    """Verify worker terminal events complete the original Gateway audit input."""

    async def scenario() -> AuditStore:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        audit_store = AuditStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            session_store=audit_store,
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))
            await _wait_until(
                lambda: audit_store.records["input-trace-1"]["status"] == "succeeded"
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return audit_store

    audit_store = asyncio.run(scenario())

    record = audit_store.records["input-trace-1"]
    assert record["status"] == "succeeded"
    assert record["result"] == ""
    assert isinstance(record["response_time_ms"], int)


def test_conversation_worker_cancel_preserves_queued_message() -> None:
    """Verify cancel stops active execution through Agent and leaves queued work runnable."""

    async def scenario() -> tuple[list[tuple[str, str | None]], RecordingAgentCanceler]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        agent_canceler = RecordingAgentCanceler()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_slow_done_agent_streamer,
            agent_canceler=agent_canceler,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))
            await ingress_consumer.put("tui:user-1:session-1", _inbound("B", "trace-2"))
            await ingress_consumer.put(
                "tui:user-1:session-1",
                _cancel_inbound("trace-cancel", target_trace_id="trace-1"),
            )
            await _wait_until(
                lambda: ("chat.done", "trace-2")
                in [
                    (
                        message["value"]["payload"]["type"],
                        message["value"]["payload"].get("trace_id"),
                    )
                    for message in producer.messages
                    if message["topic"] == "channel.egress"
                ],
                timeout=2.0,
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        egress = [
            (
                message["value"]["payload"]["type"],
                message["value"]["payload"].get("trace_id"),
            )
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        return egress, agent_canceler

    egress_by_trace, agent_canceler = asyncio.run(scenario())

    assert ("chat.canceled", "trace-1") in egress_by_trace
    assert ("chat.done", "trace-2") in egress_by_trace
    assert ("chat.queued", "trace-cancel") not in egress_by_trace
    assert ("chat.dequeued", "trace-cancel") not in egress_by_trace
    assert ("chat.started", "trace-cancel") not in egress_by_trace
    assert egress_by_trace.index(("chat.canceled", "trace-1")) < egress_by_trace.index(
        ("chat.dequeued", "trace-2")
    )
    assert agent_canceler.calls == [
        {
            "agent_url": "http://agent.test/",
            "payload": {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
            },
        }
    ]


def test_conversation_worker_queue_positions_skip_cancel_with_compact_ranks() -> None:
    """Verify cancel control messages never create gaps in visible queue positions."""

    async def scenario() -> list[dict[str, object]]:
        store = InMemoryConversationStore()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(agent_url="http://agent.test"),
            store=store,
            worker_id="worker-1",
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        adapter = WebSocketChannelAdapter()
        first = adapter.from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "A",
                "source": "tui",
            },
            session_id="session-1",
        )
        cancel = replace(
            adapter.from_agent_payload(
                {
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "trace_id": "trace-cancel",
                    "message": "cancel",
                    "source": "tui",
                },
                session_id="session-1",
            ),
            message_kind=MESSAGE_KIND_CANCEL_REQUESTED,
            body="cancel",
        )
        second = adapter.from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-2",
                "message": "B",
                "source": "tui",
            },
            session_id="session-1",
        )
        for inbound in (first, cancel, second):
            store.register_ingress_message(inbound.to_conversation_message())
            store.update_message_state(inbound.message_id, MESSAGE_STATE_QUEUED)
        snapshot = store.get_snapshot(first.to_conversation_message().conversation_key)
        snapshot.pending_message_ids = [first.message_id, cancel.message_id, second.message_id]
        store.pending_message_ids[first.conversation_key] = list(snapshot.pending_message_ids)
        store.save_snapshot(snapshot)

        await worker._publish_positions(first)  # noqa: SLF001
        position_payloads = [
            message["value"]["payload"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
            and message["value"]["payload"]["type"] == "queue.position_changed"
        ]
        return position_payloads[-1]["items"]

    items = asyncio.run(scenario())

    assert [item["trace_id"] for item in items] == ["trace-1", "trace-2"]
    assert [item["queue_position"] for item in items] == [1, 2]


def test_conversation_worker_cancel_calls_agent_when_execution_is_remote() -> None:
    """Verify a cancel reaches Agent even when this worker has no local task."""

    async def scenario() -> tuple[RecordingAgentCanceler, list[str]]:
        producer = RecordingProducer()
        agent_canceler = RecordingAgentCanceler()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_slow_done_agent_streamer,
            agent_canceler=agent_canceler,
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )

        await worker._handle_actor_ingress(  # noqa: SLF001
            WebSocketChannelAdapter().from_agent_payload(
                {
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "trace_id": "trace-1",
                    "message": "A",
                    "source": "tui",
                },
                session_id="session-1",
            )
        )
        await worker._handle_actor_ingress(  # noqa: SLF001
            replace(
                WebSocketChannelAdapter().from_agent_payload(
                    {
                        "session_id": "session-1",
                        "user_id": "user-1",
                        "trace_id": "trace-cancel",
                        "message": "cancel",
                        "source": "tui",
                    },
                    session_id="session-1",
                ),
                message_kind=MESSAGE_KIND_CANCEL_REQUESTED,
                body="cancel",
                metadata={
                    "trace_id": "trace-cancel",
                    "target_trace_id": "trace-1",
                    "agent_payload": {
                        "session_id": "session-1",
                        "user_id": "user-1",
                        "trace_id": "trace-cancel",
                        "target_trace_id": "trace-1",
                        "source": "tui",
                    },
                },
            )
        )

        egress_types = [
            str(message["value"]["payload"]["type"])
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        return agent_canceler, egress_types

    agent_canceler, egress_types = asyncio.run(scenario())

    assert agent_canceler.calls == [
        {
            "agent_url": "http://agent.test/",
            "payload": {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
            },
        }
    ]
    assert "chat.canceled" in egress_types


def test_conversation_worker_late_cancel_emits_notice_without_agent_cancel() -> None:
    """Verify late cancel requests surface a notice instead of a failure."""

    async def scenario() -> tuple[list[tuple[str, str | None, str | None]], RecordingAgentCanceler]:
        producer = RecordingProducer()
        agent_canceler = RecordingAgentCanceler()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            agent_canceler=agent_canceler,
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )

        await worker._handle_actor_ingress(  # noqa: SLF001
            WebSocketChannelAdapter().from_agent_payload(
                {
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "trace_id": "trace-1",
                    "message": "hello",
                    "source": "tui",
                },
                session_id="session-1",
            )
        )
        await _wait_until(
            lambda: any(
                message["value"]["payload"].get("type") == "chat.done"
                for message in producer.messages
                if message["topic"] == "channel.egress"
            )
        )
        await worker._handle_actor_ingress(  # noqa: SLF001
            replace(
                WebSocketChannelAdapter().from_agent_payload(
                    {
                        "session_id": "session-1",
                        "user_id": "user-1",
                        "trace_id": "trace-cancel",
                        "message": "cancel",
                        "source": "tui",
                    },
                    session_id="session-1",
                ),
                message_kind=MESSAGE_KIND_CANCEL_REQUESTED,
                body="cancel",
                metadata={
                    "trace_id": "trace-cancel",
                    "agent_payload": {
                        "session_id": "session-1",
                        "user_id": "user-1",
                        "trace_id": "trace-cancel",
                        "source": "tui",
                    },
                },
            )
        )

        egress = [
            (
                str(message["value"]["payload"]["type"]),
                message["value"]["payload"].get("trace_id"),
                message["value"]["payload"].get("message"),
            )
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        return egress, agent_canceler

    egress, agent_canceler = asyncio.run(scenario())

    assert agent_canceler.calls == []
    assert ("chat.notice", "trace-cancel", "回答已完成，无需取消。") in egress
    assert all(event_type != "chat.error" for event_type, _, _ in egress)


def test_conversation_worker_commits_after_ingress_and_command_success() -> None:
    """Verify manual commits happen after successful Redis ingress handling."""

    async def scenario() -> int:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))
            await _wait_until(lambda: ingress_consumer.commits == 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return ingress_consumer.commits

    ingress_commits = asyncio.run(scenario())

    assert ingress_commits == 1


def test_conversation_worker_session_queue_starts_unrelated_sessions_concurrently() -> None:
    """Verify one long Agent stream does not block unrelated Redis session ingress."""

    async def scenario() -> list[str]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        streamer = BlockingAgentStreamer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put(
                "tui:user-1:session-1",
                _inbound_for_session("A", "trace-1", "session-1"),
            )
            await ingress_consumer.put(
                "tui:user-1:session-2",
                _inbound_for_session("B", "trace-2", "session-2"),
            )
            await _wait_until(lambda: len(streamer.started_trace_ids) == 2)
            return list(streamer.started_trace_ids)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    started_trace_ids = asyncio.run(scenario())

    assert started_trace_ids == ["trace-1", "trace-2"]


def test_conversation_worker_health_snapshot_documents_redis_ingress() -> None:
    """Verify worker readiness exposes loop state and Redis ingress semantics."""

    worker = GatewayConversationWorker(
        config=GatewayConfig(
            agent_url="http://agent.test",
        ),
        store=InMemoryConversationStore(),
        worker_id="worker-1",
        producer=RecordingProducer(),
        ingress_consumer=QueueConsumer(),
    )

    snapshot = worker.health_snapshot()

    assert snapshot["worker_id"] == "worker-1"
    assert snapshot["command_bus"] == "redis_session_actor_execution"
    assert snapshot["loops"] == {
        "ingress": "not_started",
        "recovery": "not_started",
    }
    assert snapshot["last_recovery_error"] is None
    assert snapshot["recovery_failure_count"] == 0


def test_conversation_worker_recovery_store_error_does_not_stop_worker() -> None:
    """A transient recovery-store failure is logged and retried without killing ingress."""

    class FlakyRecoveryStore(InMemoryConversationStore):
        """Conversation store that fails the first stale-running scan."""

        def __init__(self) -> None:
            """Initialize scan call tracking for assertions."""

            super().__init__()
            self.scan_calls = 0

        def stale_running_snapshots(self, *, limit: int):  # noqa: ANN201
            """Raise once to simulate a Mongo read cancellation, then recover."""

            self.scan_calls += 1
            if self.scan_calls == 1:
                raise RuntimeError("operation cancelled")
            return super().stale_running_snapshots(limit=limit)

    async def scenario() -> dict[str, object]:
        store = FlakyRecoveryStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"stuck_scan_interval_seconds": 0.01},
            ),
            store=store,
            worker_id="worker-1",
            producer=RecordingProducer(),
            ingress_consumer=QueueConsumer(),
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await _wait_until(lambda: worker.health_snapshot()["recovery_failure_count"] == 1)
            task_done_after_failure = task.done()
            await _wait_until(
                lambda: store.scan_calls >= 2
                and worker.health_snapshot()["loops"]["recovery"] == "running"
            )
            return {
                "task_done_after_failure": task_done_after_failure,
                "task_done_after_retry": task.done(),
                "scan_calls": store.scan_calls,
                "snapshot": worker.health_snapshot(),
            }
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    result = asyncio.run(scenario())
    snapshot = result["snapshot"]

    assert result["task_done_after_failure"] is False
    assert result["task_done_after_retry"] is False
    assert result["scan_calls"] >= 2
    assert snapshot["loops"]["recovery"] == "running"  # type: ignore[index]
    assert snapshot["last_recovery_error"] is None  # type: ignore[index]
    assert snapshot["recovery_failure_count"] == 1  # type: ignore[index]


def test_lease_renew_failure_cancels_execution_task() -> None:
    """A failed lease renewal cancels the in-flight execution to avoid double-processing."""

    class LeaseLostStore(InMemoryConversationStore):
        """Conversation store whose lease renewal always reports the lease lost."""

        def renew_active_lease(self, *args: object, **kwargs: object) -> bool:
            """Simulate the lease having been re-claimed by another worker."""

            return False

    async def scenario() -> bool:
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"lease_renewal_interval_seconds": 0.01},
            ),
            store=LeaseLostStore(),
            worker_id="worker-1",
            producer=RecordingProducer(),
            ingress_consumer=QueueConsumer(),
        )

        async def never_finishes() -> None:
            await asyncio.Event().wait()

        execution_task = asyncio.create_task(never_finishes())
        worker._active_tasks["msg-1"] = execution_task  # noqa: SLF001
        stop_event = asyncio.Event()
        await worker._renew_lease_until_stopped(  # noqa: SLF001
            "conv-1", "msg-1", "lease-1", stop_event
        )
        await asyncio.gather(execution_task, return_exceptions=True)
        return execution_task.cancelled()

    assert asyncio.run(scenario()) is True


def test_conversation_worker_delivery_outbox_retries_pending_until_published() -> None:
    """Verify pending deliveries republish while published deliveries suppress duplicates."""

    async def scenario() -> tuple[list[dict[str, object]], str, str]:
        producer = RecordingProducer()
        store = InMemoryConversationStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=store,
            worker_id="worker-1",
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        inbound = WebSocketChannelAdapter().from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-1",
        )
        delivery_id = f"{inbound.conversation_key}:{inbound.message_id}:chat.done"
        await worker._publish_chat_event(inbound, "chat.done", {})
        published_status = store.deliveries[delivery_id].status
        store.deliveries[delivery_id] = store.deliveries[delivery_id].__class__(
            delivery_id=store.deliveries[delivery_id].delivery_id,
            channel=store.deliveries[delivery_id].channel,
            tenant_id=store.deliveries[delivery_id].tenant_id,
            conversation_key=store.deliveries[delivery_id].conversation_key,
            event_type=store.deliveries[delivery_id].event_type,
            payload=store.deliveries[delivery_id].payload,
            target_message_id=store.deliveries[delivery_id].target_message_id,
            status=DELIVERY_STATUS_PENDING,
            attempt_count=store.deliveries[delivery_id].attempt_count,
            created_at=store.deliveries[delivery_id].created_at,
            updated_at=store.deliveries[delivery_id].updated_at,
            published_at=None,
        )
        await worker._publish_chat_event(inbound, "chat.done", {})
        store.mark_delivery_published(delivery_id)
        await worker._publish_chat_event(inbound, "chat.done", {})
        return producer.messages, published_status, store.deliveries[delivery_id].status

    messages, first_status, final_status = asyncio.run(scenario())

    assert first_status == DELIVERY_STATUS_PUBLISHED
    assert final_status == DELIVERY_STATUS_PUBLISHED
    assert [
        message["value"]["delivery_id"]
        for message in messages
        if message["topic"] == "channel.egress"
    ].count(messages[0]["value"]["delivery_id"]) == 2


def test_conversation_worker_blocks_pseudo_tool_text_before_delivery_outbox() -> None:
    """Verify Agent pseudo tool text is blocked before delivery persistence/publish."""

    async def scenario() -> tuple[list[dict[str, object]], dict[str, object], str]:
        producer = RecordingProducer()
        store = InMemoryConversationStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                public_error_message="Public fallback.",
            ),
            store=store,
            worker_id="worker-1",
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        inbound = WebSocketChannelAdapter().from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-1",
        )

        await worker._publish_chat_event(  # noqa: SLF001
            inbound,
            "chat.delta",
            {
                "content": '<invoke name="lookup"><parameter name="q">x</parameter></invoke>',
            },
        )
        egress_messages = [
            message["value"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        return egress_messages, next(iter(store.deliveries.values())).payload, inbound.message_id

    egress_messages, stored_payload, message_id = asyncio.run(scenario())

    assert len(egress_messages) == 1
    assert egress_messages[0]["event_type"] == "chat.error"
    assert egress_messages[0]["payload"] == {
        "type": "chat.error",
        "message": "Public fallback.",
        "trace_id": "trace-1",
        "session_id": "session-1",
        "message_id": message_id,
    }
    assert stored_payload == egress_messages[0]["payload"]


def test_conversation_worker_rejects_malformed_conversation_key() -> None:
    """Verify forged ingress keys are committed without creating forged actors."""

    async def scenario() -> tuple[int, list[str], int]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        store = InMemoryConversationStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=store,
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        malformed = _inbound("A", "trace-1")
        malformed["conversation_key"] = "tui:user-1:forged-session"
        try:
            await ingress_consumer.put("tui:user-1:forged-session", malformed)
            await _wait_until(lambda: ingress_consumer.commits == 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return ingress_consumer.commits, list(worker._actor_queues), len(store.messages)

    commits, actor_keys, stored_messages = asyncio.run(scenario())

    assert commits == 1
    assert actor_keys == []
    assert stored_messages == 0


def test_conversation_worker_actor_idle_cleans_queue_and_task() -> None:
    """Verify idle conversation actors retire after their mailbox is empty."""

    async def scenario() -> tuple[dict[str, object], dict[str, object]]:
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_canceler=RecordingAgentCanceler(),
            producer=RecordingProducer(),
            ingress_consumer=QueueConsumer(),
        )
        worker._actor_idle_timeout_seconds = 0.01
        inbound = WebSocketChannelAdapter().from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-cancel",
                "message": "cancel",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-cancel",
        )
        inbound = inbound.__class__(
            message_id=inbound.message_id,
            idempotency_key=inbound.idempotency_key,
            conversation_key=inbound.conversation_key,
            channel=inbound.channel,
            tenant_id=inbound.tenant_id,
            conversation_id=inbound.conversation_id,
            user_id=inbound.user_id,
            session_id=inbound.session_id,
            message_kind=MESSAGE_KIND_CANCEL_REQUESTED,
            body="cancel",
            reply_to_interrupt_id=inbound.reply_to_interrupt_id,
            attachments=inbound.attachments,
            metadata=inbound.metadata,
            received_at=inbound.received_at,
        )
        await worker._submit_actor(inbound.conversation_key, "ingress", inbound)
        await _wait_until(lambda: inbound.conversation_key not in worker._actor_tasks)
        return dict(worker._actor_tasks), dict(worker._actor_queues)

    actor_tasks, actor_queues = asyncio.run(scenario())

    assert actor_tasks == {}
    assert actor_queues == {}


def test_conversation_worker_forwards_rehydrated_attachment_references() -> None:
    """Verify recovered messages pass stored attachment paths back to Agent execution."""

    async def scenario() -> list[dict[str, object]]:
        ingress_consumer = QueueConsumer()
        streamer = RecordingAgentStreamer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(agent_url="http://agent.test"),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=streamer,
            producer=RecordingProducer(),
            ingress_consumer=ingress_consumer,
        )
        payload = _inbound("parse this", "trace-attachment")
        attachment = {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
            "temporary_relative_path": "user-1/upload/note.txt",
        }
        payload["attachments"] = [attachment]
        payload["metadata"]["attachments"] = [attachment]  # type: ignore[index]
        payload["metadata"]["agent_payload"].pop("attachments", None)  # type: ignore[index]
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", payload)
            await _wait_until(lambda: len(streamer.payloads) == 1)
            return streamer.payloads
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    payloads = asyncio.run(scenario())

    assert payloads[0]["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
            "temporary_relative_path": "user-1/upload/note.txt",
        }
    ]


def test_conversation_worker_recovery_dispatches_pending_after_terminal_active() -> None:
    """Recovery clears terminal active state and starts the next queued message."""

    async def scenario() -> tuple[list[str], list[str], str | None]:
        store = InMemoryConversationStore()
        streamer = BlockingAgentStreamer()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(agent_url="http://agent.test"),
            store=store,
            worker_id="worker-1",
            agent_streamer=streamer,
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        adapter = WebSocketChannelAdapter()
        first = adapter.from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-terminal",
                "message": "done already",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-terminal",
        )
        second = adapter.from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-next",
                "message": "next",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-next",
        )
        first_message = first.to_conversation_message()
        second_message = second.to_conversation_message()
        store.register_ingress_message(first_message)
        store.register_ingress_message(second_message)
        store.update_message_state(first.message_id, MESSAGE_STATE_COMPLETED)
        store.update_message_state(second.message_id, MESSAGE_STATE_QUEUED)
        snapshot = store.get_snapshot(first_message.conversation_key)
        snapshot.status = CONVERSATION_STATUS_RUNNING
        snapshot.active_message_id = first.message_id
        snapshot.pending_message_ids = [first.message_id, second.message_id]
        snapshot.locked_until = utc_now() - timedelta(seconds=1)
        store.pending_message_ids[first.conversation_key] = [
            first.message_id,
            second.message_id,
        ]
        store.save_snapshot(snapshot)

        result = worker._orchestrator.reconcile_terminal_active(  # noqa: SLF001
            snapshot,
            first.message_id,
        )
        await worker._handle_recovery_reconcile_result(result)  # noqa: SLF001
        await _wait_until(lambda: streamer.started_trace_ids == ["trace-next"])
        recovered_snapshot = store.get_snapshot(first_message.conversation_key)
        active_message_id = recovered_snapshot.active_message_id
        pending = list(store.pending_message_ids[first.conversation_key])
        streamer.release.set()
        await _wait_until(lambda: store.is_message_terminal(second.message_id))
        return streamer.started_trace_ids, pending, active_message_id

    started_trace_ids, pending, active_message_id = asyncio.run(scenario())

    assert started_trace_ids == ["trace-next"]
    assert pending == []
    assert active_message_id is not None


def test_conversation_worker_recovery_removes_active_duplicate_from_pending() -> None:
    """Recovery removes active/pending duplicates before restarting active execution."""

    store = InMemoryConversationStore()
    worker = GatewayConversationWorker(
        config=GatewayConfig(agent_url="http://agent.test"),
        store=store,
        worker_id="worker-1",
        producer=RecordingProducer(),
        ingress_consumer=QueueConsumer(),
    )
    first = WebSocketChannelAdapter().from_agent_payload(
        {
            "session_id": "session-1",
            "user_id": "user-1",
            "trace_id": "trace-active",
            "message": "active",
            "source": "tui",
        },
        session_id="session-1",
        input_id="input-trace-active",
    )
    second = WebSocketChannelAdapter().from_agent_payload(
        {
            "session_id": "session-1",
            "user_id": "user-1",
            "trace_id": "trace-pending",
            "message": "pending",
            "source": "tui",
        },
        session_id="session-1",
        input_id="input-trace-pending",
    )
    first_message = first.to_conversation_message()
    store.register_ingress_message(first_message)
    store.register_ingress_message(second.to_conversation_message())
    store.update_message_state(first.message_id, MESSAGE_STATE_DISPATCHED)
    store.update_message_state(second.message_id, MESSAGE_STATE_QUEUED)
    snapshot = store.get_snapshot(first_message.conversation_key)
    snapshot.status = CONVERSATION_STATUS_RUNNING
    snapshot.active_message_id = first.message_id
    snapshot.pending_message_ids = [first.message_id, second.message_id]
    store.pending_message_ids[first.conversation_key] = [
        first.message_id,
        second.message_id,
    ]
    store.save_snapshot(snapshot)

    worker._remove_recovered_active_from_pending(snapshot, first.message_id)  # noqa: SLF001

    assert snapshot.pending_message_ids == [second.message_id]
    assert store.pending_message_ids[first.conversation_key] == [second.message_id]


def test_conversation_worker_normalizes_empty_ask_interrupt_id() -> None:
    """Verify ask events get a non-empty interrupt id before waiting state updates."""

    async def scenario() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        producer = RecordingProducer()
        store = InMemoryConversationStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(agent_url="http://agent.test"),
            store=store,
            worker_id="worker-1",
            agent_streamer=AskInterruptAgentStreamer(),
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        inbound = WebSocketChannelAdapter().from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-ask",
                "message": "please clarify",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-ask",
        )
        await worker._handle_actor_ingress(inbound)  # noqa: SLF001
        await _wait_until(
            lambda: any(
                message["value"]["payload"].get("type") == "chat.ask"
                for message in producer.messages
                if message["topic"] == "channel.egress"
            )
        )
        egress = [
            message["value"]["payload"]
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]
        return egress, [
            message for message in producer.messages if message["topic"] == "conversation.events"
        ]

    egress, _events = asyncio.run(scenario())

    egress_types = [payload["type"] for payload in egress]
    ask_payloads = [payload for payload in egress if payload["type"] == "chat.ask"]
    assert len(ask_payloads) == 1
    assert str(ask_payloads[0]["interrupt_id"]).strip() != ""
    assert "chat.error" not in egress_types


def test_conversation_worker_rejects_ingress_when_actor_count_is_full() -> None:
    """Verify worker rejects new conversation actors when capacity is exhausted."""

    async def scenario() -> list[tuple[str, str | None]]:
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={
                    "max_actor_count": 1,
                    "actor_queue_size": 1,
                },
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        first = _inbound("A", "trace-1")
        second = _inbound("B", "trace-2")
        second["conversation_id"] = "session-2"
        second["session_id"] = "session-2"
        second["conversation_key"] = "tui:user-1:session-2"
        worker._actor_queues[first["conversation_key"]] = asyncio.Queue(maxsize=1)
        inbound = WebSocketChannelAdapter().from_agent_payload(
            {
                "session_id": "session-2",
                "user_id": "user-1",
                "trace_id": "trace-2",
                "message": "B",
                "source": "tui",
            },
            session_id="session-2",
            input_id="input-trace-2",
        )

        await worker._submit_actor(second["conversation_key"], "ingress", inbound)

        return [
            (
                message["value"]["payload"]["type"],
                message["value"]["payload"].get("trace_id"),
            )
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ]

    egress_by_trace = asyncio.run(scenario())

    assert ("chat.error", "trace-2") in egress_by_trace


def test_conversation_worker_public_chat_error_uses_configured_message() -> None:
    """Verify worker egress chat.error payloads use the public fallback message."""

    async def scenario() -> tuple[list[tuple[str, str | None]], AuditStore]:
        producer = RecordingProducer()
        audit_store = AuditStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                public_error_message="Custom public error.",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            session_store=audit_store,
            producer=producer,
            ingress_consumer=QueueConsumer(),
        )
        inbound = WebSocketChannelAdapter().from_agent_payload(
            {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
            session_id="session-1",
            input_id="input-trace-1",
        )

        await worker._publish_chat_event(inbound, "chat.error", {"message": "internal detail"})
        await worker._update_audit_for_terminal(
            inbound,
            "error",
            {"message": "internal detail"},
            result="partial",
            started_at=0.0,
        )
        return [
            (
                message["value"]["payload"]["type"],
                message["value"]["payload"].get("message"),
            )
            for message in producer.messages
            if message["topic"] == "channel.egress"
        ], audit_store

    egress_messages, audit_store = asyncio.run(scenario())

    assert ("chat.error", "Custom public error.") in egress_messages
    assert audit_store.records["input-trace-1"]["error_message"] == "internal detail"


def test_execution_unexpected_exception_emits_error_not_silent_hang() -> None:
    """An unhandled execution exception surfaces a chat.error instead of staying running."""

    async def scenario() -> list[str]:
        ingress_consumer = QueueConsumer()
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_keyerror_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))

            def saw_error() -> bool:
                return any(
                    message["topic"] == "channel.egress"
                    and message["value"]["payload"].get("type") == "chat.error"
                    for message in producer.messages
                )

            await _wait_until(saw_error)
            return [
                message["value"]["payload"]["type"]
                for message in producer.messages
                if message["topic"] == "channel.egress"
            ]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    egress_types = asyncio.run(scenario())

    assert "chat.error" in egress_types
