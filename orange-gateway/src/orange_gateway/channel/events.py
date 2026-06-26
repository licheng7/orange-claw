"""In-process channel event fanout used by HTTP streaming channel endpoints."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ChannelEventSubscription:
    """Describe the identity filter for one channel event stream."""

    channel: str
    tenant_id: str
    user_id: str
    conversation_id: str | None = None
    session_id: str | None = None

    def matches(self, event: dict[str, Any]) -> bool:
        """Return whether one rendered channel event belongs to this subscription."""

        if event.get("channel") != self.channel:
            return False
        if event.get("tenant_id") != self.tenant_id:
            return False
        if event.get("user_id") != self.user_id:
            return False
        if (
            self.conversation_id is not None
            and event.get("conversation_id") != self.conversation_id
        ):
            return False
        if self.session_id is not None and event.get("session_id") != self.session_id:
            return False
        return True


class ChannelEventBroker:
    """Fan out rendered channel events to active in-process SSE subscribers."""

    def __init__(self, *, max_queue_size: int = 100) -> None:
        """Initialize subscriber storage and per-subscriber backpressure limits."""

        self._max_queue_size = max_queue_size
        self._subscribers: list[tuple[ChannelEventSubscription, asyncio.Queue[dict[str, Any]]]] = []
        self._lock = asyncio.Lock()

    async def publish(self, event: dict[str, Any]) -> int:
        """Publish one event to matching subscribers and return the delivery count."""

        delivered = 0
        async with self._lock:
            subscribers = list(self._subscribers)
        for subscription, queue in subscribers:
            if not subscription.matches(event):
                continue
            if queue.full():
                await queue.get()
            await queue.put(dict(event))
            delivered += 1
        return delivered

    async def subscribe(
        self,
        subscription: ChannelEventSubscription,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield events matching the subscription until the caller disconnects."""

        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        subscriber = (subscription, queue)
        async with self._lock:
            self._subscribers.append(subscriber)
        try:
            while True:
                yield await queue.get()
        finally:
            async with self._lock:
                if subscriber in self._subscribers:
                    self._subscribers.remove(subscriber)
