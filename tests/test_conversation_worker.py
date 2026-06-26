from __future__ import annotations

import asyncio
from dataclasses import replace

from orange_gateway import GatewayConfig
from orange_gateway.channel import WebSocketChannelAdapter
from orange_gateway.conversation import MESSAGE_KIND_CANCEL_REQUESTED, InMemoryConversationStore
from orange_gateway.conversation.constants import DELIVERY_STATUS_PENDING, DELIVERY_STATUS_PUBLISHED
from orange_gateway.conversation.worker import GatewayConversationWorker


class RecordingProducer:
    """Kafka producer test double that records publishes."""

    def __init__(self, command_consumer: QueueConsumer | None = None) -> None:
        """Store an optional legacy command consumer for older call sites."""

        self.messages: list[dict[str, object]] = []
        self.command_consumer = command_consumer

    async def start(self) -> None:
        """Satisfy the worker producer lifecycle contract."""

        return None

    async def send(self, topic: str, *, key: str, value: dict[str, object]) -> None:
        """Record one publish without feeding execution through command topics."""

        self.messages.append({"topic": topic, "key": key, "value": value})
        if topic == "conversation.command" and self.command_consumer is not None:
            await self.command_consumer.put(key, value)

    async def stop(self) -> None:
        """Satisfy the worker producer lifecycle contract."""

        return None


class QueueConsumer:
    """Async Kafka consumer test double backed by an asyncio queue."""

    def __init__(self) -> None:
        """Initialize the inbound message queue."""

        self.queue: asyncio.Queue[QueueMessage] = asyncio.Queue()
        self.commits = 0

    async def put(self, key: str | None, value: dict[str, object]) -> None:
        """Add one decoded Kafka message for the worker to consume."""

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


class QueueMessage:
    """Decoded Kafka message test double with manual commit support."""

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


async def _done_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
    """Return one deterministic done event for worker tests."""

    await asyncio.sleep(0.05)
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


def _cancel_inbound(trace_id: str) -> dict[str, object]:
    """Build one canonical cancel ingress payload for worker tests."""

    payload = _inbound("cancel", trace_id)
    payload["message_kind"] = MESSAGE_KIND_CANCEL_REQUESTED
    payload["body"] = "cancel"
    return payload


def test_conversation_worker_queues_same_conversation_until_done() -> None:
    """Verify the worker publishes queued state and dispatches FIFO after done."""

    async def scenario() -> None:
        ingress_consumer = QueueConsumer()
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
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


def test_conversation_worker_updates_gateway_input_audit_on_done() -> None:
    """Verify worker terminal events complete the original Gateway audit input."""

    async def scenario() -> AuditStore:
        ingress_consumer = QueueConsumer()
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        audit_store = AuditStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            session_store=audit_store,
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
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
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        agent_canceler = RecordingAgentCanceler()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_slow_done_agent_streamer,
            agent_canceler=agent_canceler,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))
            await ingress_consumer.put("tui:user-1:session-1", _inbound("B", "trace-2"))
            await ingress_consumer.put("tui:user-1:session-1", _cancel_inbound("trace-cancel"))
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
    assert egress_by_trace.index(("chat.canceled", "trace-1")) < egress_by_trace.index(
        ("chat.dequeued", "trace-2")
    )
    assert agent_canceler.calls == [
        {
            "agent_url": "http://agent.test/",
            "payload": {
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-cancel",
            },
        }
    ]


def test_conversation_worker_cancel_calls_agent_when_execution_is_remote() -> None:
    """Verify a Kafka cancel reaches Agent even when this worker has no local task."""

    async def scenario() -> tuple[RecordingAgentCanceler, list[str]]:
        producer = RecordingProducer()
        agent_canceler = RecordingAgentCanceler()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_slow_done_agent_streamer,
            agent_canceler=agent_canceler,
            producer=producer,
            ingress_consumer=QueueConsumer(),
            command_consumer=QueueConsumer(),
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
                    "agent_payload": {
                        "session_id": "session-1",
                        "user_id": "user-1",
                        "trace_id": "trace-cancel",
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
                "trace_id": "trace-cancel",
            },
        }
    ]
    assert "chat.canceled" in egress_types


def test_conversation_worker_commits_after_ingress_and_command_success() -> None:
    """Verify manual Kafka commits happen after successful ingress and command handling."""

    async def scenario() -> tuple[int, int]:
        ingress_consumer = QueueConsumer()
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
        )
        task = asyncio.create_task(worker.run_forever())
        try:
            await ingress_consumer.put("tui:user-1:session-1", _inbound("A", "trace-1"))
            await _wait_until(lambda: ingress_consumer.commits == 1)
            await _wait_until(lambda: command_consumer.commits == 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return ingress_consumer.commits, command_consumer.commits

    ingress_commits, command_commits = asyncio.run(scenario())

    assert ingress_commits == 1
    assert command_commits == 1


def test_conversation_worker_command_loop_starts_unrelated_commands_concurrently() -> None:
    """Verify one long Agent stream does not block unrelated command consumption."""

    async def scenario() -> tuple[list[str], int]:
        ingress_consumer = QueueConsumer()
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        streamer = BlockingAgentStreamer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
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
            await _wait_until(lambda: command_consumer.commits == 2)
            return list(streamer.started_trace_ids), command_consumer.commits
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    started_trace_ids, command_commits = asyncio.run(scenario())

    assert started_trace_ids == ["trace-1", "trace-2"]
    assert command_commits == 2


def test_conversation_worker_health_snapshot_documents_command_bus() -> None:
    """Verify worker readiness exposes loop state and durable command bus semantics."""

    worker = GatewayConversationWorker(
        config=GatewayConfig(
            agent_url="http://agent.test",
            conversation={"kafka": {"enabled": True}},
        ),
        store=InMemoryConversationStore(),
        worker_id="worker-1",
        producer=RecordingProducer(),
        ingress_consumer=QueueConsumer(),
        command_consumer=QueueConsumer(),
    )

    snapshot = worker.health_snapshot()

    assert snapshot["worker_id"] == "worker-1"
    assert snapshot["command_bus"] == "durable_execution_bus"
    assert snapshot["loops"] == {
        "ingress": "not_started",
        "command": "not_started",
        "recovery": "not_started",
    }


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
                conversation={
                    "kafka": {"enabled": True},
                    "lease_renewal_interval_seconds": 0.01,
                },
            ),
            store=LeaseLostStore(),
            worker_id="worker-1",
            producer=RecordingProducer(),
            ingress_consumer=QueueConsumer(),
            command_consumer=QueueConsumer(),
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
                conversation={"kafka": {"enabled": True}},
            ),
            store=store,
            worker_id="worker-1",
            producer=producer,
            ingress_consumer=QueueConsumer(),
            command_consumer=QueueConsumer(),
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


def test_conversation_worker_rejects_malformed_conversation_key() -> None:
    """Verify forged ingress keys are committed without creating forged actors."""

    async def scenario() -> tuple[int, list[str], int]:
        ingress_consumer = QueueConsumer()
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        store = InMemoryConversationStore()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=store,
            worker_id="worker-1",
            agent_streamer=_done_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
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
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_canceler=RecordingAgentCanceler(),
            producer=RecordingProducer(),
            ingress_consumer=QueueConsumer(),
            command_consumer=QueueConsumer(),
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


def test_conversation_worker_rejects_ingress_when_actor_count_is_full() -> None:
    """Verify worker rejects new conversation actors when capacity is exhausted."""

    async def scenario() -> list[tuple[str, str | None]]:
        producer = RecordingProducer()
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={
                    "kafka": {"enabled": True},
                    "max_actor_count": 1,
                    "actor_queue_size": 1,
                },
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            producer=producer,
            ingress_consumer=QueueConsumer(),
            command_consumer=QueueConsumer(),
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
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            session_store=audit_store,
            producer=producer,
            ingress_consumer=QueueConsumer(),
            command_consumer=QueueConsumer(),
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
        command_consumer = QueueConsumer()
        producer = RecordingProducer(command_consumer)
        worker = GatewayConversationWorker(
            config=GatewayConfig(
                agent_url="http://agent.test",
                conversation={"kafka": {"enabled": True}},
            ),
            store=InMemoryConversationStore(),
            worker_id="worker-1",
            agent_streamer=_keyerror_agent_streamer,
            producer=producer,
            ingress_consumer=ingress_consumer,
            command_consumer=command_consumer,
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
