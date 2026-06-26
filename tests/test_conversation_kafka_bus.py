import sys
from types import SimpleNamespace

from orange_gateway.config import ConversationKafkaConfig
from orange_gateway.conversation.kafka_bus import KafkaJsonConsumer, KafkaJsonProducer


def test_kafka_producer_uses_reliable_defaults(monkeypatch) -> None:  # noqa: ANN001
    """Verify producer construction enables idempotent all-acks publishing."""

    captured = {}

    class FakeProducer:
        def __init__(self, **kwargs) -> None:  # noqa: ANN001
            """Capture producer keyword arguments for assertions."""

            captured.update(kwargs)

        async def start(self) -> None:
            """Satisfy the aiokafka producer lifecycle contract."""

            return None

    monkeypatch.setitem(sys.modules, "aiokafka", SimpleNamespace(AIOKafkaProducer=FakeProducer))

    producer = KafkaJsonProducer(
        ConversationKafkaConfig(host="kafka.test", request_timeout_ms=1234, retry_backoff_ms=56)
    )

    import asyncio

    asyncio.run(producer.start())

    assert captured["acks"] == "all"
    assert captured["enable_idempotence"] is True
    assert captured["request_timeout_ms"] == 1234
    assert captured["retry_backoff_ms"] == 56


def test_kafka_consumer_disables_auto_commit(monkeypatch) -> None:  # noqa: ANN001
    """Verify consumers require explicit business-success commits."""

    captured = {}

    class FakeConsumer:
        def __init__(self, *topics, **kwargs) -> None:  # noqa: ANN001
            """Capture consumer topics and keyword arguments for assertions."""

            captured["topics"] = topics
            captured.update(kwargs)

        async def start(self) -> None:
            """Satisfy the aiokafka consumer lifecycle contract."""

            return None

    monkeypatch.setitem(sys.modules, "aiokafka", SimpleNamespace(AIOKafkaConsumer=FakeConsumer))

    consumer = KafkaJsonConsumer(
        ConversationKafkaConfig(host="kafka.test", request_timeout_ms=1234, retry_backoff_ms=56),
        ["topic-a"],
        group_id="group-a",
    )

    import asyncio

    asyncio.run(consumer.start())

    assert captured["topics"] == ("topic-a",)
    assert captured["enable_auto_commit"] is False
    assert captured["request_timeout_ms"] == 1234
    assert captured["retry_backoff_ms"] == 56
