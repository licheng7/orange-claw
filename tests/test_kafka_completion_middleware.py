from __future__ import annotations

import asyncio
from types import SimpleNamespace

from orange_common.middleware.kafka_completion import KafkaAgentCompletionMiddleware


class RecordingPublisher:
    """Capture completion publishes for assertions."""

    def __init__(self) -> None:
        """Initialize captured Kafka sends."""

        self.calls: list[dict[str, object]] = []

    async def send(self, topic: str, *, key: str, value: dict[str, object]) -> None:
        """Record one completion publish call."""

        self.calls.append({"topic": topic, "key": key, "value": value})


def test_kafka_completion_middleware_publishes_completion_payload() -> None:
    """Verify completion middleware emits a keyed Kafka message on success."""

    publisher = RecordingPublisher()
    middleware = KafkaAgentCompletionMiddleware(
        publisher=publisher,
        topic="orange-claw.agent.async-subagent.completed",
    )
    state = {
        "messages": [SimpleNamespace(content="done", name="assistant")],
        "structured_response": {"status": "ok"},
    }
    runtime = {
        "configurable": {
            "session_id": "session-1",
            "user_id": "user-1",
            "thread_id": "thread-1",
            "trace_id": "trace-1",
        }
    }

    asyncio.run(middleware.aafter_agent(state, runtime))

    assert publisher.calls == [
        {
            "topic": "orange-claw.agent.async-subagent.completed",
            "key": "session-1",
            "value": {
                "status": "completed",
                "messages": [
                    {
                        "type": "SimpleNamespace",
                        "content": "done",
                        "name": "assistant",
                    }
                ],
                "structured_response": {"status": "ok"},
                "runtime": {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "thread_id": "thread-1",
                    "trace_id": "trace-1",
                },
            },
        }
    ]


def test_kafka_completion_middleware_skips_missing_key() -> None:
    """Verify completion middleware does nothing when no key field is available."""

    publisher = RecordingPublisher()
    middleware = KafkaAgentCompletionMiddleware(
        publisher=publisher,
        topic="orange-claw.agent.async-subagent.completed",
    )

    asyncio.run(middleware.aafter_agent({"messages": []}, {"configurable": {}}))

    assert publisher.calls == []


def test_kafka_completion_middleware_sync_path_publishes_completion() -> None:
    """Verify the synchronous completion hook also publishes one Kafka message."""

    publisher = RecordingPublisher()
    middleware = KafkaAgentCompletionMiddleware(
        publisher=publisher,
        topic="orange-claw.agent.async-subagent.completed",
    )

    middleware.after_agent({"messages": []}, {"configurable": {"session_id": "session-2"}})

    assert publisher.calls == [
        {
            "topic": "orange-claw.agent.async-subagent.completed",
            "key": "session-2",
            "value": {
                "status": "completed",
                "messages": [],
                "structured_response": None,
                "runtime": {
                    "user_id": "",
                    "session_id": "session-2",
                    "thread_id": "",
                    "trace_id": "",
                },
            },
        }
    ]
