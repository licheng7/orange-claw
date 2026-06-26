"""Redis Pub/Sub notifications for completed scheduler task runs."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Protocol

from orange_gateway.websocket_manager import ConnectionManager

SCHEDULER_EVENT_COMPLETED = "scheduled_task.completed"

logger = logging.getLogger("orange_gateway.scheduler")

NotificationHandler = Callable[[dict[str, Any]], Awaitable[None]]


class SchedulerNotificationPublisher(Protocol):
    """Publisher interface used by the scheduler worker after successful runs."""

    async def publish_completed(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Publish one best-effort completed-run notification."""


class RedisSchedulerNotificationPublisher:
    """Publish scheduler notifications to a Redis Pub/Sub channel."""

    def __init__(self, client: Any, *, channel: str) -> None:
        """Store a Redis-compatible async client and target channel."""

        self._client = client
        self._channel = channel

    @classmethod
    def from_config(cls, config: Any) -> RedisSchedulerNotificationPublisher:
        """Build a Redis publisher from gateway scheduler notification config."""

        try:
            import redis.asyncio as async_redis
        except ImportError as exc:
            raise RuntimeError("redis is required for scheduler notifications.") from exc

        return cls(async_redis.Redis(**_redis_kwargs(config)), channel=config.channel)

    async def publish_completed(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Encode and publish one successful scheduled task completion with routing logs."""

        payload = build_completed_notification(task=task, run=run, run_metadata=run_metadata)
        subscriber_count = await self._client.publish(
            self._channel,
            json.dumps(payload, ensure_ascii=False),
        )
        log_method = logger.warning if subscriber_count == 0 else logger.info
        log_method(
            "scheduler.notifications.published task_id=%s run_id=%s user_id=%s "
            "session_id=%s channel=%s subscribers=%s",
            payload.get("task_id", ""),
            payload.get("run_id", ""),
            payload.get("user_id", ""),
            payload.get("session_id", ""),
            self._channel,
            subscriber_count,
        )

    async def close(self) -> None:
        """Close the underlying Redis client when the publisher owns its lifecycle."""

        close = getattr(self._client, "aclose", None)
        if close is not None:
            await close()


class RedisSchedulerNotificationListener:
    """Subscribe to Redis scheduler notifications and hand decoded events to Gateway."""

    def __init__(self, client: Any, *, channel: str) -> None:
        """Store a Redis-compatible async client and subscribed channel."""

        self._client = client
        self._channel = channel
        self._pubsub: Any | None = None

    @classmethod
    def from_config(cls, config: Any) -> RedisSchedulerNotificationListener:
        """Build a Redis listener from gateway scheduler notification config."""

        try:
            import redis.asyncio as async_redis
        except ImportError as exc:
            raise RuntimeError("redis is required for scheduler notifications.") from exc

        return cls(async_redis.Redis(**_redis_kwargs(config)), channel=config.channel)

    async def listen(self, handler: NotificationHandler) -> None:
        """Run the subscription loop and log subscription and delivery checkpoints."""

        pubsub = self._client.pubsub()
        self._pubsub = pubsub
        await pubsub.subscribe(self._channel)
        logger.info("gateway.scheduler_notifications.subscribed channel=%s", self._channel)
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                logger.info("gateway.scheduler_notifications.received channel=%s", self._channel)
                payload = decode_notification(message.get("data"))
                if payload is None:
                    continue
                await handler(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("gateway.scheduler_notifications.listen_failed")
            raise
        finally:
            await self.close()

    async def close(self) -> None:
        """Close Pub/Sub and Redis resources owned by this listener."""

        if self._pubsub is not None:
            close_pubsub = getattr(self._pubsub, "aclose", None)
            if close_pubsub is not None:
                await close_pubsub()
            self._pubsub = None
        close_client = getattr(self._client, "aclose", None)
        if close_client is not None:
            await close_client()


def build_completed_notification(
    *,
    task: dict[str, Any],
    run: dict[str, Any],
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Return the WebSocket-ready payload for one successful scheduled task run."""

    session_id = str(
        run_metadata.get("target_session_id")
        or task.get("source_session_id")
        or task.get("target_session_id")
        or "default"
    )
    trace_id = str(run_metadata.get("agent_trace_id") or f"scheduler-{run['run_id']}")
    content = str(run_metadata.get("agent_output_preview") or "").strip()
    return {
        "type": SCHEDULER_EVENT_COMPLETED,
        "task_id": str(task["task_id"]),
        "run_id": str(run["run_id"]),
        "trace_id": trace_id,
        "session_id": session_id,
        "user_id": str(task["user_id"]),
        "content": content,
        "scheduled_fire_at": _datetime_to_wire(run.get("scheduled_fire_at")),
        "actual_fire_at": _datetime_to_wire(run.get("actual_fire_at")),
        "status": "succeeded",
    }


def decode_notification(value: Any) -> dict[str, Any] | None:
    """Decode a Redis message payload, returning None for malformed events."""

    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        logger.warning("gateway.scheduler_notifications.invalid_type type=%s", type(value).__name__)
        return None
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        logger.warning("gateway.scheduler_notifications.invalid_json")
        return None
    if not isinstance(payload, dict):
        logger.warning("gateway.scheduler_notifications.invalid_payload")
        return None
    if payload.get("type") != SCHEDULER_EVENT_COMPLETED:
        return None
    if not _has_required_text(payload, "user_id", "session_id"):
        logger.warning("gateway.scheduler_notifications.missing_route_fields")
        return None
    return payload


async def dispatch_scheduler_notification(
    payload: dict[str, Any],
    *,
    connection_manager: ConnectionManager,
    channel_event_broker: Any | None = None,
    langchain_web_channel: str = "langchain-web",
) -> None:
    """Route one decoded scheduler notification to online clients on every transport.

    Always delivers to WebSocket sessions (channel-agnostic) via the connection manager. When a
    channel event broker is provided, ALSO publishes a rendered event to it so langchain-web SSE
    subscribers receive the same completion. The broker is in-process, but each Gateway instance
    runs its own Redis notification listener, so the instance holding the SSE subscriber publishes
    locally and delivers it — matching how WebSocket delivery already fans out per instance.
    """

    if payload.get("type") != SCHEDULER_EVENT_COMPLETED:
        return
    user_id = str(payload.get("user_id") or "").strip()
    session_id = str(payload.get("session_id") or "").strip()
    if not user_id or not session_id:
        logger.warning("gateway.scheduler_notifications.route_missing")
        return
    sent_count = await connection_manager.send_to_session(
        user_id=user_id,
        session_id=session_id,
        payload=payload,
    )
    broker_count = 0
    if channel_event_broker is not None:
        event = build_channel_notification_event(
            payload,
            channel=langchain_web_channel,
        )
        broker_count = await channel_event_broker.publish(event)
    logger.info(
        "gateway.scheduler_notifications.dispatched user_id=%s session_id=%s sent=%s broker=%s",
        user_id,
        session_id,
        sent_count,
        broker_count,
    )


def build_channel_notification_event(
    payload: dict[str, Any],
    *,
    channel: str,
) -> dict[str, Any]:
    """Render a scheduler notification as a channel-event-broker event for SSE subscribers.

    Produces the same top-level identity fields the broker filters on (channel/tenant_id/user_id/
    session_id) and the {event,type,payload} shape SSE clients parse. tenant_id defaults to user_id
    to match how the langchain-web Web UI subscribes (tenant defaults to the user ID).
    """

    user_id = str(payload.get("user_id") or "").strip()
    session_id = str(payload.get("session_id") or "").strip()
    trace_id = str(payload.get("trace_id") or "")
    return {
        "event": SCHEDULER_EVENT_COMPLETED,
        "type": SCHEDULER_EVENT_COMPLETED,
        "channel": channel,
        "tenant_id": user_id,
        "user_id": user_id,
        "conversation_id": session_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "message_id": str(payload.get("run_id") or trace_id),
        "payload": {
            "content": str(payload.get("content") or ""),
            "task_id": str(payload.get("task_id") or ""),
            "run_id": str(payload.get("run_id") or ""),
            "status": str(payload.get("status") or "succeeded"),
            "scheduled_fire_at": str(payload.get("scheduled_fire_at") or ""),
            "actual_fire_at": str(payload.get("actual_fire_at") or ""),
        },
    }


def _redis_kwargs(config: Any) -> dict[str, Any]:
    """Return Redis client kwargs shared by listener and publisher constructors."""

    kwargs: dict[str, Any] = {
        "host": config.host,
        "port": config.port,
        "db": config.db,
        "decode_responses": False,
    }
    if config.username is not None:
        kwargs["username"] = config.username
    if config.password is not None:
        kwargs["password"] = config.password.get_secret_value()
    return kwargs


def _datetime_to_wire(value: Any) -> str:
    """Serialize datetimes to ISO-8601 while preserving existing string values."""

    if isinstance(value, datetime):
        return value.isoformat()
    return str(value or "")


def _has_required_text(payload: dict[str, Any], *field_names: str) -> bool:
    """Return whether all named payload fields are non-empty strings after trim."""

    for field_name in field_names:
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            return False
    return True
