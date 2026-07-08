from __future__ import annotations

from types import SimpleNamespace

from orange_agent.config import AgentConfig


def _config() -> AgentConfig:
    """Build a minimal AgentConfig for Kafka transport tests."""

    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True, "post_turn_jobs": {"enabled": True, "kafka": {"enabled": True}}},
    )


def test_kafka_producer_uses_default_partition_count() -> None:
    """Verify Kafka post-turn config defaults to 32 partitions."""

    assert _config().memory.post_turn_jobs.kafka.partitions == 32


def test_kafka_worker_dead_letters_failed_job(monkeypatch) -> None:  # noqa: ANN001
    """Verify executor failures are routed to the dead-letter topic."""

    from orange_agent import post_turn_kafka as module

    sent = []

    class FakeDeadLetterPublisher:
        async def send(self, topic: str, *, key: str, value: dict):  # noqa: ANN001
            sent.append((topic, key, value))

        async def stop(self) -> None:
            return None

    class ExplodingExecutor(module.PostTurnJobExecutor):
        job_type = "short_term_memory"

        async def execute(self, turn, job) -> None:  # noqa: ANN001
            raise RuntimeError("boom")

    worker = module.PostTurnKafkaWorker(
        config=_config(),
        agent=SimpleNamespace(short_term_queue=None),
        consumer=SimpleNamespace(messages=lambda: None, stop=lambda: None),
        dead_letter_publisher=FakeDeadLetterPublisher(),
        worker_id="worker-1",
    )
    worker._executors = {"short_term_memory": ExplodingExecutor(agent=SimpleNamespace())}  # noqa: SLF001

    class Message:
        key = "session-1"
        value = {
            "turn_id": "turn-1",
            "trace_id": "trace-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "source": "tui",
            "user_message": "hello",
            "agent_output": "done",
            "tool_calls": [],
            "runtime_events": [],
            "mentioned_at": "2026-06-30T12:00:00+00:00",
            "recent_history": [],
            "job_types": ["short_term_memory"],
            "published_at": "2026-06-30T12:00:00+00:00",
        }

        async def commit(self) -> None:
            return None

    import asyncio

    asyncio.run(worker._process_message(Message()))

    assert sent[0][0] == "orange-claw.agent.post-turn.dlq"
    assert sent[0][2]["failed_job_type"] == "short_term_memory"
