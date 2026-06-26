"""Cancellation registry and Redis fanout bus for streaming chat runs."""

import asyncio
import json
import logging
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.service.schemas import ChatCancelRequest

logger = logging.getLogger("orange_agent")


@dataclass(eq=False)
class ActiveRunHandle:
    """Cancellation state for one active agent stream run."""

    session_id: str
    user_id: str
    trace_id: str
    event: asyncio.Event

    def cancel(self) -> None:
        """Signal cooperative cancellation to async runtime and threaded tool code."""

        self.event.set()

    def is_canceled(self) -> bool:
        """Return whether this run has been canceled by a client request."""

        return self.event.is_set()


class ActiveRunRegistry:
    """Track active agent runs and cancel them by user and session ID."""

    def __init__(self) -> None:
        """Initialize an empty registry guarded by an asyncio lock."""

        self._runs_by_user_session: dict[tuple[str, str], set[ActiveRunHandle]] = {}
        self._lock = asyncio.Lock()

    async def register(self, handle: ActiveRunHandle) -> None:
        """Register a run so later user-scoped session cancellation can signal it."""

        async with self._lock:
            key = (handle.user_id, handle.session_id)
            self._runs_by_user_session.setdefault(key, set()).add(handle)

    async def unregister(self, handle: ActiveRunHandle) -> None:
        """Remove a run from the registry after its stream ends."""

        async with self._lock:
            key = (handle.user_id, handle.session_id)
            handles = self._runs_by_user_session.get(key)
            if handles is None:
                return
            handles.discard(handle)
            if not handles:
                self._runs_by_user_session.pop(key, None)

    async def cancel_session(self, user_id: str, session_id: str) -> int:
        """Cancel currently active runs for one user's session and return the count."""

        async with self._lock:
            handles = list(self._runs_by_user_session.get((user_id, session_id), ()))
        for handle in handles:
            handle.cancel()
        return len(handles)


class RedisCancelBus:
    """Redis Pub/Sub bus that fans cancellation requests to all agent nodes."""

    def __init__(self, *, config: AgentConfig, registry: ActiveRunRegistry) -> None:
        """Store cancel bus config and the process-local active run registry."""

        self._config = config.cancel_bus
        self._registry = registry
        self._client: Any | None = None
        self._listener_task: asyncio.Task[None] | None = None

    @classmethod
    def from_config(
        cls,
        *,
        config: AgentConfig | None,
        registry: ActiveRunRegistry,
    ) -> "RedisCancelBus | None":
        """Build a bus only when agent cancel bus configuration is enabled."""

        if config is None or not config.cancel_bus.enabled:
            return None
        return cls(config=config, registry=registry)

    async def start(self) -> None:
        """Connect to Redis and start the background subscription loop."""

        if self._listener_task is not None:
            return
        client = self._build_client()
        self._client = client
        self._listener_task = asyncio.create_task(self._listen(client))

    async def stop(self) -> None:
        """Cancel the listener and close the Redis client."""

        if self._listener_task is not None:
            self._listener_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._listener_task
            self._listener_task = None
        client = self._client
        self._client = None
        if client is not None:
            close = getattr(client, "aclose", None) or getattr(client, "close", None)
            if close is not None:
                result = close()
                if hasattr(result, "__await__"):
                    await result

    async def publish_cancel(self, request: ChatCancelRequest, *, trace_id: str) -> None:
        """Publish one cancellation event for peer agent processes."""

        client = self._client or self._build_client()
        payload = {
            "user_id": request.user_id,
            "session_id": request.session_id,
            "trace_id": request.trace_id or trace_id,
            "requested_at": datetime.now(UTC).isoformat(),
        }
        await client.publish(
            self._config.channel,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )

    def _build_client(self) -> Any:
        """Create a Redis asyncio client from cancel bus configuration."""

        try:
            import redis.asyncio as redis_asyncio
        except ImportError as exc:
            raise RuntimeError("redis is required for agent cancel bus.") from exc

        kwargs: dict[str, Any] = {
            "host": self._config.host,
            "port": self._config.port,
            "db": self._config.db,
            "decode_responses": True,
        }
        if self._config.username is not None:
            kwargs["username"] = self._config.username
        if self._config.password is not None:
            kwargs["password"] = self._config.password.get_secret_value()
        return redis_asyncio.Redis(**kwargs)

    async def _listen(self, client: Any) -> None:
        """Subscribe to cancellation events and apply matching local cancels."""

        pubsub = client.pubsub()
        try:
            await pubsub.subscribe(self._config.channel)
            async for message in pubsub.listen():
                if not isinstance(message, dict) or message.get("type") != "message":
                    continue
                await self._handle_message(message.get("data"))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("agent.cancel_bus.listener_failed channel=%s", self._config.channel)
        finally:
            close = getattr(pubsub, "aclose", None) or getattr(pubsub, "close", None)
            if close is not None:
                result = close()
                if hasattr(result, "__await__"):
                    await result

    async def _handle_message(self, data: Any) -> None:
        """Parse a cancel bus message and cancel matching local active runs."""

        try:
            payload = json.loads(data if isinstance(data, str) else data.decode())
        except (AttributeError, json.JSONDecodeError, UnicodeDecodeError):
            logger.warning("agent.cancel_bus.invalid_message")
            return
        if not isinstance(payload, dict):
            logger.warning("agent.cancel_bus.invalid_payload")
            return
        user_id = str(payload.get("user_id") or "").strip()
        session_id = str(payload.get("session_id") or "").strip()
        trace_id = str(payload.get("trace_id") or "").strip()
        if not user_id or not session_id:
            logger.warning("agent.cancel_bus.missing_identity trace_id=%s", trace_id)
            return
        canceled_count = await self._registry.cancel_session(user_id, session_id)
        logger.info(
            "agent.cancel_bus.received trace_id=%s session_id=%s user_id=%s canceled_count=%s",
            trace_id,
            session_id,
            user_id,
            canceled_count,
        )
