from __future__ import annotations

import asyncio
from typing import Any

import pytest
from orange_gateway import GatewayConfig
from orange_gateway.channel.egress import ChannelEgressPushWorker, egress_consumer_group_id
from orange_gateway.channel.events import ChannelEventBroker, ChannelEventSubscription
from orange_gateway.conversation.kafka_bus import KafkaJsonMessage


class CommitRecorder:
    """Record manual Kafka commits from KafkaJsonMessage test doubles."""

    def __init__(self) -> None:
        """Initialize commit call tracking."""

        self.commits = 0

    async def commit(self) -> None:
        """Record one offset commit."""

        self.commits += 1


class ListConsumer:
    """Yield a finite list of KafkaJsonMessage objects for egress tests."""

    def __init__(self, values: list[dict[str, Any]], recorder: CommitRecorder) -> None:
        """Store decoded values and the commit recorder used by yielded messages."""

        self.values = values
        self.recorder = recorder
        self.stopped = False

    async def messages(self):  # noqa: ANN201
        """Yield scripted decoded Kafka messages."""

        for value in self.values:
            yield KafkaJsonMessage(
                key=value["conversation_key"],
                value=value,
                consumer=self.recorder,
            )

    async def stop(self) -> None:
        """Record consumer cleanup."""

        self.stopped = True


class RecordingConnectionManager:
    """Connection manager test double that records pushed WebSocket payloads."""

    def __init__(self, *, fail: bool = False, sent_count: int = 1) -> None:
        """Configure optional push failure and initialize call tracking."""

        self.fail = fail
        self.sent_count = sent_count
        self.calls: list[dict[str, Any]] = []

    async def send_to_session(
        self,
        *,
        user_id: str,
        session_id: str,
        payload: dict[str, Any],
    ) -> int:
        """Record one session push or raise the configured failure."""

        if self.fail:
            raise RuntimeError("push failed")
        self.calls.append({"user_id": user_id, "session_id": session_id, "payload": payload})
        return self.sent_count


def _egress_value(delivery_id: str) -> dict[str, Any]:
    """Build one canonical outbound egress payload."""

    return {
        "event_type": "chat.done",
        "channel": "tui",
        "tenant_id": "user-1",
        "conversation_id": "session-1",
        "user_id": "user-1",
        "session_id": "session-1",
        "conversation_key": "tui:user-1:session-1",
        "payload": {"type": "chat.done", "session_id": "session-1"},
        "message_id": "message-1",
        "trace_id": "trace-1",
        "delivery_id": delivery_id,
    }


def _langchain_egress_value(delivery_id: str) -> dict[str, Any]:
    """Build one LangChain Web canonical outbound egress payload."""

    return {
        "event_type": "chat.delta",
        "channel": "langchain-web",
        "tenant_id": "tenant-1",
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "session_id": "session-1",
        "conversation_key": "langchain-web:tenant-1:conversation-1",
        "payload": {"type": "chat.delta", "session_id": "session-1", "content": "hi"},
        "message_id": "message-1",
        "trace_id": "trace-1",
        "delivery_id": delivery_id,
    }


def _langchain_queue_egress_value(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Build one LangChain Web queue outbound egress payload."""

    return {
        "event_type": event_type,
        "channel": "langchain-web",
        "tenant_id": "tenant-1",
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "session_id": "session-1",
        "conversation_key": "langchain-web:tenant-1:conversation-1",
        "payload": payload,
        "message_id": "message-1",
        "trace_id": "trace-1",
        "delivery_id": f"delivery-{event_type}",
    }


def test_channel_egress_commits_kafka_json_message_after_push() -> None:
    """Verify egress consumes KafkaJsonMessage values and commits after success."""

    async def scenario() -> tuple[int, list[dict[str, Any]]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            consumer=ListConsumer([_egress_value("delivery-1")], recorder),
        )

        await worker.run_forever()

        return recorder.commits, manager.calls

    commits, calls = asyncio.run(scenario())

    assert commits == 1
    assert calls == [
        {
            "user_id": "user-1",
            "session_id": "session-1",
            "payload": {"type": "chat.done", "session_id": "session-1"},
        }
    ]


def test_channel_egress_group_id_is_scoped_to_gateway_instance() -> None:
    """Verify egress consumers use per-instance groups so Kafka broadcasts events."""

    config = GatewayConfig().conversation.kafka

    first_group = egress_consumer_group_id(config, "host-a:instance-1")
    second_group = egress_consumer_group_id(config, "host-b:instance-2")

    assert first_group == "orange-gateway-conversation-egress-host-a-instance-1"
    assert second_group == "orange-gateway-conversation-egress-host-b-instance-2"
    assert first_group != second_group


def test_channel_egress_commits_when_no_local_websocket_owner() -> None:
    """Verify broadcast egress replicas commit their own offset after zero local sends."""

    async def scenario() -> tuple[int, list[dict[str, Any]]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager(sent_count=0)
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            consumer=ListConsumer([_egress_value("delivery-1")], recorder),
        )

        await worker.run_forever()

        return recorder.commits, manager.calls

    commits, calls = asyncio.run(scenario())

    assert commits == 1
    assert calls == [
        {
            "user_id": "user-1",
            "session_id": "session-1",
            "payload": {"type": "chat.done", "session_id": "session-1"},
        }
    ]


def test_channel_egress_does_not_commit_when_push_fails() -> None:
    """Verify failed push leaves the Kafka offset uncommitted for retry."""

    async def scenario() -> int:
        recorder = CommitRecorder()
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=RecordingConnectionManager(fail=True),
            consumer=ListConsumer([_egress_value("delivery-1")], recorder),
        )

        with pytest.raises(RuntimeError, match="push failed"):
            await worker.run_forever()

        return recorder.commits

    assert asyncio.run(scenario()) == 0


def test_channel_egress_deduplicates_delivery_id_but_commits_offsets() -> None:
    """Verify in-process delivery dedupe suppresses duplicate pushes after commit."""

    async def scenario() -> tuple[int, list[dict[str, Any]]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            consumer=ListConsumer(
                [_egress_value("delivery-1"), _egress_value("delivery-1")],
                recorder,
            ),
        )

        await worker.run_forever()

        return recorder.commits, manager.calls

    commits, calls = asyncio.run(scenario())

    assert commits == 2
    assert len(calls) == 1


def test_channel_egress_blocks_pseudo_tool_text_before_websocket_push() -> None:
    """Verify stale dirty egress payloads are blocked before WebSocket delivery."""

    async def scenario() -> list[dict[str, Any]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        value = _egress_value("delivery-guard")
        value["event_type"] = "chat.delta"
        value["payload"] = {
            "type": "chat.delta",
            "session_id": "session-1",
            "trace_id": "trace-1",
            "content": '{"tool_calls": [{"function": {"name": "lookup", "arguments": "{}"}}]}',
        }
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            consumer=ListConsumer([value], recorder),
        )

        await worker.run_forever()
        return manager.calls

    calls = asyncio.run(scenario())

    assert len(calls) == 1
    assert calls[0]["payload"]["type"] == "chat.error"
    assert calls[0]["payload"]["trace_id"] == "trace-1"
    assert "tool_calls" not in str(calls[0]["payload"])


def test_channel_egress_publishes_langchain_web_events_to_broker() -> None:
    """Verify LangChain Web egress events feed SSE subscribers after WebSocket push."""

    async def scenario() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        broker = ChannelEventBroker()
        subscription = ChannelEventSubscription(
            channel="langchain-web",
            tenant_id="tenant-1",
            user_id="user-1",
            conversation_id="conversation-1",
            session_id="session-1",
        )
        stream = broker.subscribe(subscription)
        pending = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0)
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            channel_event_broker=broker,
            consumer=ListConsumer([_langchain_egress_value("delivery-1")], recorder),
        )

        await worker.run_forever()
        event = await pending
        await stream.aclose()
        return manager.calls, event

    calls, event = asyncio.run(scenario())

    assert calls == [
        {
            "user_id": "user-1",
            "session_id": "session-1",
            "payload": {"type": "chat.delta", "session_id": "session-1", "content": "hi"},
        }
    ]
    assert event["event"] == "delta"
    assert event["delivery_id"] == "delivery-1"
    assert event["payload"] == {"content": "hi"}


def test_channel_egress_publishes_langchain_web_queue_events_to_broker() -> None:
    """Verify LangChain Web queue egress events feed SSE subscribers."""

    async def scenario() -> list[dict[str, Any]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        broker = ChannelEventBroker()
        subscription = ChannelEventSubscription(
            channel="langchain-web",
            tenant_id="tenant-1",
            user_id="user-1",
            conversation_id="conversation-1",
            session_id="session-1",
        )
        stream = broker.subscribe(subscription)
        pending_event = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0)
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            channel_event_broker=broker,
            consumer=ListConsumer(
                [
                    _langchain_queue_egress_value(
                        "chat.dequeued",
                        {"message_id": "message-1"},
                    ),
                    _langchain_queue_egress_value(
                        "queue.position_changed",
                        {"items": [{"message_id": "message-2", "queue_position": 1}]},
                    ),
                ],
                recorder,
            ),
        )

        await worker.run_forever()
        events = [await pending_event, await stream.__anext__()]
        await stream.aclose()
        return events

    events = asyncio.run(scenario())

    assert [event["event"] for event in events] == ["dequeued", "queue_position_changed"]
    assert events[0]["payload"] == {"message_id": "message-1"}
    assert events[1]["payload"] == {
        "items": [{"message_id": "message-2", "queue_position": 1}]
    }


def test_channel_egress_commits_when_langchain_web_broker_mapping_fails() -> None:
    """Verify unsupported Web UI egress events do not poison Kafka offset commits."""

    async def scenario() -> tuple[int, list[dict[str, Any]]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            channel_event_broker=ChannelEventBroker(),
            consumer=ListConsumer(
                [
                    _langchain_queue_egress_value(
                        "chat.unsupported",
                        {"type": "chat.unsupported"},
                    )
                ],
                recorder,
            ),
        )

        await worker.run_forever()
        return recorder.commits, manager.calls

    commits, calls = asyncio.run(scenario())

    assert commits == 1
    assert calls == [
        {
            "user_id": "user-1",
            "session_id": "session-1",
            "payload": {"type": "chat.unsupported"},
        }
    ]


def test_channel_egress_dedupe_eviction_allows_old_delivery_id_again() -> None:
    """Verify bounded dedupe evicts oldest delivery IDs by capacity."""

    async def scenario() -> list[dict[str, Any]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            consumer=ListConsumer([], recorder),
            max_seen_delivery_ids=1,
        )

        await worker.push(_egress_value("delivery-1"))
        await worker.push(_egress_value("delivery-2"))
        await worker.push(_egress_value("delivery-1"))

        return manager.calls

    calls = asyncio.run(scenario())

    assert len(calls) == 3


def test_channel_egress_dedupe_ttl_allows_expired_delivery_id_again() -> None:
    """Verify duplicate suppression expires after the configured TTL."""

    async def scenario() -> list[dict[str, Any]]:
        recorder = CommitRecorder()
        manager = RecordingConnectionManager()
        worker = ChannelEgressPushWorker(
            config=GatewayConfig().conversation.kafka,
            connection_manager=manager,
            consumer=ListConsumer([], recorder),
            seen_delivery_ttl_seconds=0.001,
        )

        await worker.push(_egress_value("delivery-1"))
        await asyncio.sleep(0.01)
        await worker.push(_egress_value("delivery-1"))

        return manager.calls

    calls = asyncio.run(scenario())

    assert len(calls) == 2
