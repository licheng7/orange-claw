"""Kafka transport helpers for Gateway conversation orchestration."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from orange_gateway.config import ConversationKafkaConfig


@dataclass(frozen=True, slots=True)
class KafkaJsonMessage:
    """Carry one decoded Kafka message and the consumer that owns its offset."""

    key: str | None
    value: dict[str, Any]
    consumer: Any

    async def commit(self) -> None:
        """Commit the consumed offset after business state and publishes succeed."""

        await self.consumer.commit()


class KafkaJsonProducer:
    """Publish JSON payloads to Kafka with string keys."""

    def __init__(self, config: ConversationKafkaConfig) -> None:
        """Store Kafka config and defer aiokafka producer creation until start."""

        self._config = config
        self._producer: Any | None = None

    async def start(self) -> None:
        """Start the underlying aiokafka producer."""

        if self._producer is not None:
            return
        try:
            from aiokafka import AIOKafkaProducer
        except ImportError as exc:
            raise RuntimeError("aiokafka is required for conversation Kafka transport.") from exc
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self._bootstrap_servers,
            acks="all",
            enable_idempotence=True,
            request_timeout_ms=self._config.request_timeout_ms,
            retry_backoff_ms=self._config.retry_backoff_ms,
            value_serializer=lambda value: json.dumps(value).encode("utf-8"),
            key_serializer=lambda value: value.encode("utf-8") if value is not None else None,
        )
        await self._producer.start()

    async def send(self, topic: str, *, key: str, value: dict[str, Any]) -> None:
        """Publish one keyed JSON message, starting the producer if needed."""

        await self.start()
        await self._producer.send_and_wait(topic, key=key, value=value)

    async def stop(self) -> None:
        """Close the underlying Kafka producer if it was started."""

        if self._producer is None:
            return
        await self._producer.stop()
        self._producer = None

    @property
    def _bootstrap_servers(self) -> str:
        """Return aiokafka bootstrap server text from gateway config."""

        return f"{self._config.host}:{self._config.port}"


class KafkaJsonConsumer:
    """Consume JSON payloads from Kafka topics with string keys."""

    def __init__(
        self,
        config: ConversationKafkaConfig,
        topics: list[str],
        *,
        group_id: str,
    ) -> None:
        """Store consumer configuration and topics until startup."""

        self._config = config
        self._topics = topics
        self._group_id = group_id
        self._consumer: Any | None = None

    async def start(self) -> None:
        """Start the underlying aiokafka consumer."""

        if self._consumer is not None:
            return
        try:
            from aiokafka import AIOKafkaConsumer
        except ImportError as exc:
            raise RuntimeError("aiokafka is required for conversation Kafka transport.") from exc
        self._consumer = AIOKafkaConsumer(
            *self._topics,
            bootstrap_servers=self._bootstrap_servers,
            group_id=self._group_id,
            enable_auto_commit=False,
            request_timeout_ms=self._config.request_timeout_ms,
            retry_backoff_ms=self._config.retry_backoff_ms,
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
        """Close the underlying Kafka consumer if it was started."""

        if self._consumer is None:
            return
        await self._consumer.stop()
        self._consumer = None

    @property
    def _bootstrap_servers(self) -> str:
        """Return aiokafka bootstrap server text from gateway config."""

        return f"{self._config.host}:{self._config.port}"
