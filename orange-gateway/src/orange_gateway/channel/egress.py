"""Gateway channel egress consumer for WebSocket session pushes."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import socket
import time
from collections import OrderedDict
from dataclasses import replace
from typing import Any

from orange_common.public_text_guard import (
    PUBLIC_TEXT_GUARD_ERROR_MESSAGE,
    guard_public_event_payload,
)

from orange_gateway.channel.adapters import LANGCHAIN_WEB_CHANNEL, LangChainWebChannelAdapter
from orange_gateway.channel.models import CanonicalOutboundMessage
from orange_gateway.conversation.kafka_bus import KafkaJsonConsumer, KafkaJsonMessage

logger = logging.getLogger("orange_gateway")
_KAFKA_GROUP_TOKEN_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def egress_consumer_group_id(config: Any, instance_id: str | None = None) -> str:
    """Return a per-Gateway-instance egress consumer group for broadcast delivery."""

    raw_instance_id = instance_id or f"{socket.gethostname()}-{os.getpid()}"
    instance_token = _KAFKA_GROUP_TOKEN_PATTERN.sub("-", raw_instance_id).strip("-")
    if not instance_token:
        instance_token = "local"
    return f"{config.consumer_group}-egress-{instance_token}"


class ChannelEgressPushWorker:
    """Consume channel egress events and push them to connected WebSocket sessions."""

    def __init__(
        self,
        *,
        config: Any,
        connection_manager: Any,
        channel_event_broker: Any | None = None,
        consumer: KafkaJsonConsumer | None = None,
        consumer_group_id: str | None = None,
        max_seen_delivery_ids: int = 10_000,
        seen_delivery_ttl_seconds: float = 3600.0,
    ) -> None:
        """Store egress dependencies and bounded in-process delivery dedupe state.

        Each Gateway process must consume egress with an independent group so Kafka
        broadcasts every event to every replica; only the replica that owns the
        WebSocket sends a non-zero number of local socket messages.
        """

        self._config = config
        self._connection_manager = connection_manager
        self._channel_event_broker = channel_event_broker
        self._consumer = consumer or KafkaJsonConsumer(
            config,
            [config.egress_topic],
            group_id=consumer_group_id or egress_consumer_group_id(config),
        )
        if max_seen_delivery_ids < 1:
            raise ValueError("max_seen_delivery_ids must be at least 1.")
        if seen_delivery_ttl_seconds <= 0:
            raise ValueError("seen_delivery_ttl_seconds must be positive.")
        self._max_seen_delivery_ids = max_seen_delivery_ids
        self._seen_delivery_ttl_seconds = seen_delivery_ttl_seconds
        self._seen_delivery_ids: OrderedDict[str, float] = OrderedDict()

    async def run_forever(self) -> None:
        """Forward egress Kafka messages to active WebSocket clients until cancelled."""

        try:
            async for message in self._consumer.messages():
                value = self._message_value(message)
                await self.push(value)
                await self._commit_message(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("gateway.channel.egress.stopped")
            raise

    def _message_value(self, message: Any) -> dict[str, Any]:
        """Return the decoded egress payload from current or legacy consumer messages."""

        if isinstance(message, KafkaJsonMessage):
            return message.value
        if isinstance(message, tuple):
            return dict(message[1])
        return dict(message.value)

    async def _commit_message(self, message: Any) -> None:
        """Commit the Kafka offset after the WebSocket push path succeeds."""

        commit = getattr(message, "commit", None)
        if commit is None:
            return
        await commit()

    async def push(self, value: dict[str, Any]) -> int:
        """Push one decoded egress payload to the session-scoped connection manager."""

        message = CanonicalOutboundMessage.from_dict(value)
        message = self._guard_outbound_message(message)
        if message.delivery_id is not None:
            self._evict_seen_delivery_ids()
            if self._is_duplicate_delivery(message.delivery_id):
                logger.info(
                    "gateway.channel.egress_push_duplicate delivery_id=%s",
                    message.delivery_id,
                )
                return 0
            self._remember_delivery_id(message.delivery_id)
        sent_count = await self._connection_manager.send_to_session(
            user_id=message.user_id,
            session_id=message.session_id,
            payload=message.payload,
        )
        await self._publish_langchain_web_event(message)
        logger.info(
            "gateway.channel.egress_push type=%s trace_id=%s session_id=%s sent=%s",
            message.event_type,
            message.trace_id or "",
            message.session_id,
            sent_count,
        )
        return sent_count

    def _guard_outbound_message(
        self,
        message: CanonicalOutboundMessage,
    ) -> CanonicalOutboundMessage:
        """Block stale or malformed egress payloads before WebSocket delivery."""

        guard_result = guard_public_event_payload(
            message.payload,
            error_message=PUBLIC_TEXT_GUARD_ERROR_MESSAGE,
        )
        if not guard_result.blocked:
            return message
        guarded_payload = dict(guard_result.payload)
        logger.warning(
            "gateway.channel.egress_public_text_guard_blocked "
            "event_type=%s trace_id=%s session_id=%s reason=%s",
            message.event_type,
            message.trace_id or "",
            message.session_id,
            guard_result.reason,
        )
        return replace(
            message,
            event_type=str(guarded_payload.get("type") or "chat.error"),
            payload=guarded_payload,
            trace_id=str(guarded_payload.get("trace_id") or message.trace_id or ""),
        )

    async def _publish_langchain_web_event(self, message: CanonicalOutboundMessage) -> None:
        """Best-effort publish LangChain Web events without poisoning Kafka egress."""

        if message.channel != LANGCHAIN_WEB_CHANNEL or self._channel_event_broker is None:
            return
        adapter = LangChainWebChannelAdapter()
        try:
            await self._channel_event_broker.publish(
                adapter.to_channel_payload(adapter.from_canonical_outbound(message))
            )
        except Exception:
            logger.warning(
                "gateway.channel.langchain_web_publish_failed "
                "event_type=%s trace_id=%s session_id=%s",
                message.event_type,
                message.trace_id or "",
                message.session_id,
                exc_info=True,
            )

    async def close(self) -> None:
        """Close the underlying Kafka consumer."""

        await self._consumer.stop()

    def _is_duplicate_delivery(self, delivery_id: str) -> bool:
        """Return whether a delivery ID is still inside the bounded dedupe window."""

        seen_at = self._seen_delivery_ids.get(delivery_id)
        if seen_at is None:
            return False
        if self._delivery_age_seconds(seen_at) > self._seen_delivery_ttl_seconds:
            self._seen_delivery_ids.pop(delivery_id, None)
            return False
        self._seen_delivery_ids.move_to_end(delivery_id)
        return True

    def _remember_delivery_id(self, delivery_id: str) -> None:
        """Record a delivery ID and evict oldest entries beyond configured capacity."""

        self._seen_delivery_ids[delivery_id] = time.monotonic()
        self._seen_delivery_ids.move_to_end(delivery_id)
        while len(self._seen_delivery_ids) > self._max_seen_delivery_ids:
            self._seen_delivery_ids.popitem(last=False)

    def _evict_seen_delivery_ids(self) -> None:
        """Drop expired delivery IDs before checking duplicates."""

        while self._seen_delivery_ids:
            _, seen_at = next(iter(self._seen_delivery_ids.items()))
            if self._delivery_age_seconds(seen_at) <= self._seen_delivery_ttl_seconds:
                return
            self._seen_delivery_ids.popitem(last=False)

    def _delivery_age_seconds(self, seen_at: float) -> float:
        """Return the monotonic age for one remembered delivery ID."""

        return time.monotonic() - seen_at
