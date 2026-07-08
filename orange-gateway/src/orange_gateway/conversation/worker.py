"""Redis-backed conversation worker for serialized Gateway chat execution."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from orange_common.public_text_guard import guard_public_event_payload

from orange_gateway.agent_client import (
    AgentCancelError,
    cancel_agent_session,
    stream_agent_events,
)
from orange_gateway.api.factory_support import _response_time_ms
from orange_gateway.api.websocket.audit import (
    _cancel_input_record,
    _complete_input_record,
    _fail_input_record,
    _mark_input_waiting_for_user,
)
from orange_gateway.api.websocket.payloads import _coerce_error_message
from orange_gateway.channel.models import (
    CanonicalInboundMessage,
    CanonicalOutboundMessage,
    conversation_key_value,
)
from orange_gateway.config import GatewayConfig
from orange_gateway.conversation.constants import (
    ACTION_CANCELED,
    ACTION_DISPATCH,
    ACTION_DUPLICATE,
    ACTION_QUEUED,
    ACTION_REJECTED,
    EVENT_AGENT_ASK,
    EVENT_AGENT_CANCELED,
    EVENT_AGENT_DELTA,
    EVENT_AGENT_DONE,
    EVENT_AGENT_ERROR,
    EVENT_AGENT_STARTED,
    MESSAGE_KIND_CANCEL_REQUESTED,
)
from orange_gateway.conversation.kafka_bus import KafkaJsonProducer
from orange_gateway.conversation.models import ChannelDelivery, ConversationEvent, DispatchCommand
from orange_gateway.conversation.orchestrator import ConversationOrchestrator
from orange_gateway.conversation.redis_queue import (
    RedisConversationQueueConsumer,
    RedisConversationQueueMessage,
)
from orange_gateway.conversation.store import MongoConversationStore
from orange_gateway.session_store import MongoSessionStore

logger = logging.getLogger("orange_gateway")
ACTOR_IDLE_TIMEOUT_SECONDS = 0.1
ACTOR_CAPACITY_REJECT_MESSAGE = "系统繁忙，请稍后重试"
# Bounded window to let in-flight executions finish their terminal handling on
# shutdown before Kafka resources close; caps how long shutdown can block.
SHUTDOWN_DRAIN_SECONDS = 10.0
RECOVERY_ERROR_BACKOFF_SECONDS = 5.0

AgentEventStreamer = Callable[
    [str, dict[str, Any]],
    AsyncIterator[tuple[str, dict[str, Any]]],
]
AgentSessionCanceler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
_AGENT_STREAM_EVENT_TYPE_BY_NAME = {
    "delta": EVENT_AGENT_DELTA,
    "done": EVENT_AGENT_DONE,
    "canceled": EVENT_AGENT_CANCELED,
    "ask": EVENT_AGENT_ASK,
    "error": EVENT_AGENT_ERROR,
    "trace": "chat.trace",
    "reasoning": "chat.reasoning",
}


def _public_trace_payload(event_payload: dict[str, Any]) -> dict[str, Any]:
    """Return the public chat.trace payload, preserving structured plan snapshots."""

    payload: dict[str, Any] = {
        "kind": str(event_payload.get("kind", "")),
        "message": str(event_payload.get("message", "")),
        "group": str(event_payload.get("group", "")),
    }
    todos = event_payload.get("todos")
    if isinstance(todos, list):
        payload["todos"] = todos
    total = event_payload.get("total")
    if isinstance(total, int) and total >= 0:
        payload["total"] = total
    return payload


class GatewayConversationWorker:
    """Consume canonical ingress and execute serialized conversation commands."""

    LATE_CANCEL_NOTICE = "回答已完成，无需取消。"

    def __init__(
        self,
        *,
        config: GatewayConfig,
        store: Any,
        worker_id: str,
        agent_streamer: AgentEventStreamer = stream_agent_events,
        agent_canceler: AgentSessionCanceler = cancel_agent_session,
        session_store: Any | None = None,
        heartbeat_run_store: Any | None = None,
        producer: KafkaJsonProducer | None = None,
        ingress_consumer: RedisConversationQueueConsumer | None = None,
    ) -> None:
        """Store worker dependencies and initialize Redis ingress and Kafka egress."""

        self._config = config
        self._store = store
        self._orchestrator = ConversationOrchestrator(store)
        self._worker_id = worker_id
        # Bind the configured SSE read timeout onto the real streamer so a hung agent
        # stream fails instead of leaking; injected fakes pass through unchanged.
        if agent_streamer is stream_agent_events:
            self._agent_streamer = functools.partial(
                stream_agent_events,
                read_timeout=float(config.agent_stream_read_timeout_seconds),
            )
        else:
            self._agent_streamer = agent_streamer
        self._agent_canceler = agent_canceler
        self._session_store = session_store
        self._heartbeat_run_store = heartbeat_run_store
        self._producer = producer or KafkaJsonProducer(config.conversation.kafka)
        self._ingress_consumer = ingress_consumer or RedisConversationQueueConsumer.from_config(
            config.conversation.redis_queue
        )
        self._lease_seconds = config.conversation.lease_seconds
        self._lease_renewal_interval_seconds = config.conversation.lease_renewal_interval_seconds
        self._stuck_scan_interval_seconds = config.conversation.stuck_scan_interval_seconds
        self._recovery_batch_size = config.conversation.recovery_batch_size
        self._max_actor_count = config.conversation.max_actor_count
        self._actor_queue_size = config.conversation.actor_queue_size
        self._actor_queues: dict[str, asyncio.Queue[tuple[str, Any, asyncio.Future[Any]]]] = {}
        self._actor_tasks: dict[str, asyncio.Task[None]] = {}
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._active_inbounds: dict[str, CanonicalInboundMessage] = {}
        self._active_result_parts: dict[str, list[str]] = {}
        self._delivery_sequences: dict[tuple[str, str, str], int] = {}
        self._actor_idle_timeout_seconds = ACTOR_IDLE_TIMEOUT_SECONDS
        self._shutdown_drain_seconds = SHUTDOWN_DRAIN_SECONDS
        self._loop_status: dict[str, str] = {
            "ingress": "not_started",
            "recovery": "not_started",
        }
        self._last_ingress_error: str | None = None
        self._last_recovery_error: str | None = None
        self._recovery_failure_count = 0

    def _public_error_message(self) -> str:
        """Return the configured user-visible fallback message for chat.error events."""

        return str(self._config.public_error_message)

    async def run_forever(self) -> None:
        """Run Redis ingress, actors, and recovery scanning until cancelled.

        The Kafka producer is left lazy so gateway startup does not fail before the
        first real publish; the producer still starts on the first send path.
        """

        ingress_task = asyncio.create_task(self._run_ingress_loop())
        recovery_task = asyncio.create_task(self._run_recovery_loop())
        gather_tasks = [task for task in (ingress_task, recovery_task) if task]
        try:
            await asyncio.gather(*gather_tasks)
        finally:
            loop_tasks = [
                task
                for task in (
                    ingress_task,
                    recovery_task,
                    *self._actor_tasks.values(),
                )
                if task is not None
                if not task.done()
            ]
            active_tasks = [task for task in self._active_tasks.values() if not task.done()]
            for task in (*loop_tasks, *active_tasks):
                task.cancel()
            # Await cancelled tasks so in-flight executions run their terminal
            # audit/finally blocks before Kafka resources close (offset commits,
            # state persistence). Bounded so a stuck task cannot block shutdown.
            if loop_tasks or active_tasks:
                await asyncio.wait(
                    [*loop_tasks, *active_tasks],
                    timeout=self._shutdown_drain_seconds,
                )
            await self.close()

    async def close(self) -> None:
        """Close all worker-owned Redis and Kafka resources."""

        await self._ingress_consumer.stop()
        await self._producer.stop()

    def health_snapshot(self) -> dict[str, Any]:
        """Return loop and workload state for worker readiness inspection."""

        snapshot = {
            "worker_id": self._worker_id,
            "loops": dict(self._loop_status),
            "last_ingress_error": self._last_ingress_error,
            "last_recovery_error": self._last_recovery_error,
            "recovery_failure_count": self._recovery_failure_count,
            "actor_count": len(self._actor_queues),
            "active_execution_count": len(
                [task for task in self._active_tasks.values() if not task.done()]
            ),
            "command_bus": "redis_session_actor_execution",
            "topics": {
                "ingress": self._config.conversation.redis_queue.key_prefix,
                "egress": self._config.conversation.kafka.egress_topic,
            },
        }
        ingress_consumer = self._ingress_consumer_health_snapshot()
        if ingress_consumer is not None:
            snapshot["ingress_consumer"] = ingress_consumer
        return snapshot

    def _ingress_consumer_health_snapshot(self) -> dict[str, Any] | None:
        """Return optional live health from the configured ingress consumer."""

        health_snapshot = getattr(self._ingress_consumer, "health_snapshot", None)
        if health_snapshot is None:
            return None
        try:
            snapshot = health_snapshot()
        except Exception as exc:
            return {"status": "unavailable", "last_error": f"{type(exc).__name__}: {exc}"}
        return dict(snapshot) if isinstance(snapshot, dict) else {"status": str(snapshot)}

    async def _run_ingress_loop(self) -> None:
        """Consume channel ingress or ready Redis sessions and submit actor work."""

        self._loop_status["ingress"] = "running"
        try:
            async for message in self._ingress_consumer.messages():
                try:
                    await self._handle_ingress_message(message)
                except asyncio.CancelledError:
                    self._loop_status["ingress"] = "cancelled"
                    raise
                except Exception as exc:
                    self._last_ingress_error = f"{type(exc).__name__}: {exc}"
                    logger.exception(
                        "gateway.conversation.ingress_message_failed worker_id=%s "
                        "error_type=%s",
                        self._worker_id,
                        type(exc).__name__,
                    )
                    continue
        except asyncio.CancelledError:
            self._loop_status["ingress"] = "cancelled"
            raise
        except Exception:
            self._loop_status["ingress"] = "failed"
            raise

    async def _handle_ingress_message(self, message: Any) -> None:
        """Process one ingress message and commit it after successful handoff."""

        value = self._message_value(message)
        if value.get("__redis_conversation_ready") is True:
            await self._drain_redis_ready_session(message)
            await self._commit_message(message)
            return
        inbound = CanonicalInboundMessage.from_dict(value)
        if not await self._validate_ingress_key(inbound):
            await self._commit_message(message)
            return
        await self._submit_actor(inbound.conversation_key, "ingress", inbound)
        await self._commit_message(message)

    def _log_execution_task_done(self, message_id: str, task: asyncio.Task[None]) -> None:
        """Log unexpected background execution failures without blocking command intake."""

        if task.cancelled():
            return
        try:
            exception = task.exception()
        except asyncio.CancelledError:
            return
        if exception is None:
            return
        logger.error(
            "gateway.conversation.execution_task_failed message_id=%s worker_id=%s",
            message_id,
            self._worker_id,
            exc_info=(type(exception), exception, exception.__traceback__),
        )

    async def _submit_actor(self, conversation_key: str, kind: str, payload: Any) -> Any:
        """Submit one item to a bounded per-conversation actor mailbox."""

        queue = self._actor_queues.get(conversation_key)
        if queue is None:
            if len(self._actor_queues) >= self._max_actor_count:
                await self._reject_actor_over_capacity(conversation_key, kind, payload, "actors")
                return None
            queue = asyncio.Queue(maxsize=self._actor_queue_size)
            self._actor_queues[conversation_key] = queue
            self._actor_tasks[conversation_key] = asyncio.create_task(
                self._run_actor(conversation_key, queue)
            )
        if queue.full():
            await self._reject_actor_over_capacity(conversation_key, kind, payload, "queue")
            return None
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        queue.put_nowait((kind, payload, future))
        return await future

    async def _drain_redis_ready_session(self, message: Any) -> None:
        """Move one claimed Redis session message into its actor and release when owned.

        A ``None`` claim from the Redis store can mean another ready signal raced with a
        live processing payload; in that case this worker must not release the session
        because release would requeue the still-unacked payload.
        """

        if not isinstance(message, RedisConversationQueueMessage):
            return
        conversation_key = str(message.value.get("conversation_key") or message.key)
        release_now = True
        try:
            claim = getattr(message.store, "claim", None)
            if claim is not None:
                claimed = await claim(conversation_key)
                if claimed is None:
                    release_now = False
                    return
                payload, raw_payload = claimed
            else:
                payload = await message.store.pop(conversation_key)
                raw_payload = payload
            if payload is None:
                return
            inbound = CanonicalInboundMessage.from_dict(payload)
            if not await self._validate_ingress_key(inbound):
                ack = getattr(message.store, "ack", None)
                if ack is not None:
                    await ack(conversation_key, raw_payload)
                return
            await self._submit_actor(inbound.conversation_key, "ingress", inbound)
            ack = getattr(message.store, "ack", None)
            if ack is not None:
                await ack(conversation_key, raw_payload)
            if self._has_active_execution(conversation_key):
                release_now = False
                asyncio.create_task(
                    self._release_redis_session_after_execution(message.store, conversation_key)
                )
        finally:
            if release_now:
                await message.store.release_session(conversation_key)

    async def _release_redis_session_after_execution(
        self,
        queue_store: Any,
        conversation_key: str,
    ) -> None:
        """Hold a Redis session lease until local execution for that session finishes."""

        try:
            while self._has_active_execution(conversation_key):
                refresh = getattr(queue_store, "refresh_session", None)
                if refresh is not None:
                    await refresh(conversation_key)
                await asyncio.sleep(min(5.0, float(self._lease_renewal_interval_seconds)))
        finally:
            release = getattr(queue_store, "release_session", None)
            if release is not None:
                await release(conversation_key)

    async def _reject_actor_over_capacity(
        self,
        conversation_key: str,
        kind: str,
        payload: Any,
        limit: str,
    ) -> None:
        """Reject ingress over capacity while preserving stream event progress."""

        logger.warning(
            "gateway.conversation.actor_capacity_rejected conversation_key=%s kind=%s "
            "limit=%s actor_count=%s",
            conversation_key,
            kind,
            limit,
            len(self._actor_queues),
        )
        if kind != "ingress":
            return
        await self._publish_error(payload, ACTOR_CAPACITY_REJECT_MESSAGE)

    async def _run_actor(
        self,
        conversation_key: str,
        queue: asyncio.Queue[tuple[str, Any, asyncio.Future[Any]]],
    ) -> None:
        """Serially apply ingress and Agent events for one conversation key."""

        try:
            while True:
                try:
                    kind, payload, future = await asyncio.wait_for(
                        queue.get(),
                        timeout=self._actor_idle_timeout_seconds,
                    )
                except TimeoutError:
                    if queue.empty() and not self._has_active_execution(conversation_key):
                        return
                    continue
                try:
                    if kind == "ingress":
                        result = await self._handle_actor_ingress(payload)
                    elif kind == "agent_event":
                        inbound, event_type, event_payload, lease_id = payload
                        result = await self._handle_actor_agent_event(
                            inbound,
                            event_type,
                            event_payload,
                            lease_id,
                        )
                    else:
                        raise ValueError(f"Unsupported actor item: {kind}")
                except Exception as exc:
                    failure_context = self._actor_failure_context(kind, payload)
                    logger.exception(
                        (
                            "gateway.conversation.actor_item_failed worker_id=%s kind=%s "
                            "trace_id=%s session_id=%s message_id=%s "
                            "last_agent_event=%s event_type=%s"
                        ),
                        self._worker_id,
                        kind,
                        failure_context["trace_id"],
                        failure_context["session_id"],
                        failure_context["message_id"],
                        failure_context["last_agent_event"],
                        failure_context["event_type"],
                    )
                    if not future.done():
                        future.set_exception(exc)
                else:
                    if not future.done():
                        future.set_result(result)
        finally:
            if self._actor_tasks.get(conversation_key) is asyncio.current_task():
                self._actor_tasks.pop(conversation_key, None)
            if self._actor_queues.get(conversation_key) is queue:
                self._actor_queues.pop(conversation_key, None)

    def _actor_failure_context(self, kind: str, payload: Any) -> dict[str, str]:
        """Return normalized identifiers for logging one failed actor mailbox item."""

        inbound: CanonicalInboundMessage | None = None
        event_payload: dict[str, Any] = {}
        event_type = ""
        last_agent_event = ""
        if kind == "agent_event" and isinstance(payload, tuple) and len(payload) >= 3:
            candidate = payload[0]
            if isinstance(candidate, CanonicalInboundMessage):
                inbound = candidate
            event_type = str(payload[1] or "")
            if isinstance(payload[2], dict):
                event_payload = payload[2]
            last_agent_event = str(
                event_payload.get("last_agent_event")
                or event_payload.get("type")
                or event_type
            )
        elif isinstance(payload, CanonicalInboundMessage):
            inbound = payload
        if inbound is None:
            return {
                "trace_id": str(event_payload.get("trace_id") or ""),
                "session_id": str(event_payload.get("session_id") or ""),
                "message_id": "",
                "last_agent_event": last_agent_event,
                "event_type": event_type,
            }
        trace_id = str(event_payload.get("trace_id") or inbound.metadata.get("trace_id") or "")
        return {
            "trace_id": trace_id,
            "session_id": str(event_payload.get("session_id") or inbound.session_id),
            "message_id": inbound.message_id,
            "last_agent_event": last_agent_event,
            "event_type": event_type,
        }

    def _has_active_execution(self, conversation_key: str) -> bool:
        """Return whether this worker still owns active execution for the actor key."""

        for message_id, inbound in self._active_inbounds.items():
            if inbound.conversation_key != conversation_key:
                continue
            task = self._active_tasks.get(message_id)
            if task is None or not task.done():
                return True
        return False

    async def _validate_ingress_key(self, inbound: CanonicalInboundMessage) -> bool:
        """Reject forged ingress records whose key does not match canonical identity."""

        expected_key = conversation_key_value(
            inbound.channel,
            inbound.tenant_id,
            inbound.conversation_id,
        )
        if inbound.conversation_key == expected_key:
            return True
        logger.error(
            (
                "gateway.conversation.invalid_conversation_key expected=%s actual=%s "
                "message_id=%s"
            ),
            expected_key,
            inbound.conversation_key,
            inbound.message_id,
        )
        return False

    async def _run_recovery_loop(self) -> None:
        """Periodically recover expired leases without letting transient store errors exit."""

        self._loop_status["recovery"] = "running"
        try:
            while True:
                await asyncio.sleep(self._stuck_scan_interval_seconds)
                try:
                    scan_failures = await self._run_recovery_scan()
                except asyncio.CancelledError:
                    self._loop_status["recovery"] = "cancelled"
                    raise
                except Exception as exc:
                    self._record_recovery_failure(exc)
                    await asyncio.sleep(self._recovery_error_backoff_seconds())
                else:
                    if scan_failures == 0:
                        self._loop_status["recovery"] = "running"
                        self._last_recovery_error = None
        except asyncio.CancelledError:
            self._loop_status["recovery"] = "cancelled"
            raise

    async def _run_recovery_scan(self) -> int:
        """Run one bounded recovery scan and return per-snapshot failure count."""

        failures = 0
        for snapshot in self._store.stale_running_snapshots(limit=self._recovery_batch_size):
            try:
                await self._recover_snapshot(snapshot)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                conversation_key = getattr(snapshot, "conversation_key", None)
                self._record_recovery_failure(
                    exc,
                    conversation_key=str(getattr(conversation_key, "value", "")),
                    message_id=str(getattr(snapshot, "active_message_id", "") or ""),
                )
                continue
        return failures

    async def _recover_snapshot(self, snapshot: Any) -> None:
        """Recover one expired active conversation snapshot if it still needs work."""

        message_id = snapshot.active_message_id
        if message_id is None:
            return
        if self._store.is_message_terminal(message_id):
            result = self._orchestrator.reconcile_terminal_active(
                snapshot,
                message_id,
            )
            await self._handle_recovery_reconcile_result(result)
            logger.info(
                (
                    "gateway.conversation.recovery_terminal_active "
                    "conversation_key=%s message_id=%s worker_id=%s"
                ),
                snapshot.conversation_key.value,
                message_id,
                self._worker_id,
            )
            return
        self._remove_recovered_active_from_pending(snapshot, message_id)
        message = self._store.get_message(message_id)
        if message is None:
            return
        inbound = self._inbound_from_message(message)
        command = DispatchCommand(
            conversation_key=snapshot.conversation_key,
            message_id=message.message_id,
            message_kind=message.message_kind,
            body=message.body,
            resume_interrupt_id=None,
            resume_token=snapshot.active_resume_token,
        )
        logger.info(
            (
                "gateway.conversation.recovery conversation_key=%s "
                "message_id=%s worker_id=%s"
            ),
            snapshot.conversation_key.value,
            message_id,
            self._worker_id,
        )
        await self._start_execution(command, inbound)

    def _record_recovery_failure(
        self,
        exc: Exception,
        *,
        conversation_key: str = "",
        message_id: str = "",
    ) -> None:
        """Record one recovery-loop failure and keep the worker alive for ingress."""

        self._loop_status["recovery"] = "recovering"
        self._last_recovery_error = f"{type(exc).__name__}: {exc}"
        self._recovery_failure_count += 1
        logger.exception(
            (
                "gateway.conversation.recovery_scan_failed worker_id=%s error_type=%s "
                "conversation_key=%s message_id=%s"
            ),
            self._worker_id,
            type(exc).__name__,
            conversation_key,
            message_id,
        )

    def _recovery_error_backoff_seconds(self) -> float:
        """Return a bounded delay before retrying recovery after store failures."""

        return min(
            RECOVERY_ERROR_BACKOFF_SECONDS,
            max(0.1, float(self._stuck_scan_interval_seconds)),
        )

    async def _handle_recovery_reconcile_result(
        self,
        result: Any,
    ) -> None:
        """Start the next queued message emitted after terminal-active reconciliation."""

        if result.action != ACTION_DISPATCH or result.dispatch_command is None:
            return
        next_message = self._store.get_message(result.dispatch_command.message_id)
        if next_message is None:
            return
        next_inbound = self._inbound_from_message(next_message)
        await self._publish_dequeued(next_inbound)
        await self._publish_started(next_inbound)
        await self._start_execution(result.dispatch_command, next_inbound)

    def _remove_recovered_active_from_pending(
        self,
        snapshot: Any,
        message_id: str,
    ) -> None:
        """Remove a recovered active message from pending to prevent later replay."""

        pending_ids = list(getattr(snapshot, "pending_message_ids", []) or [])
        if message_id not in pending_ids:
            return
        remove_pending_message = getattr(self._store, "remove_pending_message", None)
        if remove_pending_message is not None:
            remove_pending_message(snapshot.conversation_key, message_id)
        snapshot.pending_message_ids = [
            pending_id for pending_id in pending_ids if pending_id != message_id
        ]
        logger.info(
            (
                "gateway.conversation.recovery_active_pending_dedupe "
                "conversation_key=%s message_id=%s worker_id=%s"
            ),
            snapshot.conversation_key.value,
            message_id,
            self._worker_id,
        )

    async def _handle_actor_ingress(self, inbound: CanonicalInboundMessage) -> None:
        """Apply one ingress message inside its conversation actor."""

        result = self._orchestrator.accept_message(inbound.to_conversation_message())
        if inbound.message_kind == MESSAGE_KIND_CANCEL_REQUESTED:
            if result.action == ACTION_CANCELED:
                await self._cancel_agent_session(inbound)
            elif result.action == ACTION_REJECTED and result.reason == "no_active_execution":
                await self._publish_notice(inbound, self.LATE_CANCEL_NOTICE)
        if result.action == ACTION_DISPATCH and result.dispatch_command is not None:
            await self._publish_dequeued(inbound)
            await self._publish_started(inbound)
            await self._start_execution(result.dispatch_command, inbound)
        elif result.action == ACTION_QUEUED:
            await self._publish_queued(inbound)
            await self._publish_positions(inbound)
        elif result.action == ACTION_REJECTED:
            if not (
                inbound.message_kind == MESSAGE_KIND_CANCEL_REQUESTED
                and result.reason == "no_active_execution"
            ):
                await self._publish_error(inbound, "交互已失效，请重新发起")
        elif result.action == ACTION_CANCELED:
            canceled = self._active_tasks.pop(result.message_id or "", None)
            if canceled is not None and not canceled.done():
                canceled.cancel()
            active_inbound = self._active_inbounds.pop(result.message_id or "", None)
            self._active_result_parts.pop(result.message_id or "", None)
            if active_inbound is None and result.message_id is not None:
                active_message = self._store.get_message(result.message_id)
                if active_message is not None:
                    active_inbound = self._inbound_from_message(active_message)
            if active_inbound is not None:
                await self._publish_chat_event(active_inbound, "chat.canceled", {})
            if result.dispatch_command is not None:
                next_message = self._store.get_message(result.dispatch_command.message_id)
                if next_message is not None:
                    next_inbound = self._inbound_from_message(next_message)
                    await self._publish_dequeued(next_inbound)
                    await self._publish_started(next_inbound)
                    await self._start_execution(result.dispatch_command, next_inbound)
        elif result.action == ACTION_DUPLICATE:
            logger.info(
                "gateway.conversation.duplicate message_id=%s duplicate_message_id=%s",
                inbound.message_id,
                result.duplicate_message_id or "",
            )

    async def _cancel_agent_session(self, inbound: CanonicalInboundMessage) -> None:
        """Forward a Kafka cancel request to Agent before committing orchestration state."""

        payload = self._agent_cancel_payload(inbound)
        try:
            await self._agent_canceler(str(self._config.agent_url), payload)
        except AgentCancelError:
            logger.exception(
                "gateway.conversation.agent_cancel_failed trace_id=%s session_id=%s user_id=%s",
                payload.get("trace_id", ""),
                payload.get("session_id", ""),
                payload.get("user_id", ""),
            )
            raise
        except Exception:
            logger.exception(
                "gateway.conversation.agent_cancel_unexpected trace_id=%s session_id=%s user_id=%s",
                payload.get("trace_id", ""),
                payload.get("session_id", ""),
                payload.get("user_id", ""),
            )
            raise

    def _agent_cancel_payload(self, inbound: CanonicalInboundMessage) -> dict[str, Any]:
        """Build the Agent cancel payload accepted by the Agent cancellation schema."""

        metadata_payload = dict(inbound.metadata.get("agent_payload") or {})
        target_trace_id = self._first_non_blank_text(
            inbound.metadata.get("target_trace_id"),
            metadata_payload.get("target_trace_id"),
        )
        return {
            "session_id": self._first_non_blank_text(
                metadata_payload.get("session_id"),
                inbound.session_id,
            ),
            "user_id": self._first_non_blank_text(
                metadata_payload.get("user_id"),
                inbound.user_id,
            ),
            "trace_id": self._first_non_blank_text(
                target_trace_id,
                metadata_payload.get("trace_id"),
                inbound.metadata.get("trace_id"),
            ),
        }

    def _first_non_blank_text(self, *values: Any) -> str:
        """Return the first non-empty string value from metadata or model fields."""

        for value in values:
            text = "" if value is None else str(value).strip()
            if text:
                return text
        return ""

    async def _cancel_agent_after_stream_failure(self, inbound: CanonicalInboundMessage) -> None:
        """Best-effort cancel the agent run after a stream failure/timeout.

        Unlike :meth:`_cancel_agent_session` this never raises: it runs inside the
        stream error path purely to stop the agent from burning tokens on an
        abandoned turn, so any cancel failure is logged and swallowed.
        """

        payload = self._agent_cancel_payload(inbound)
        try:
            await self._agent_canceler(str(self._config.agent_url), payload)
        except Exception:  # noqa: BLE001 - cancel is best-effort cleanup on the error path.
            logger.warning(
                "gateway.conversation.agent_cancel_after_failure_failed "
                "trace_id=%s session_id=%s user_id=%s",
                payload.get("trace_id", ""),
                payload.get("session_id", ""),
                payload.get("user_id", ""),
            )

    async def _handle_actor_agent_event(
        self,
        inbound: CanonicalInboundMessage,
        event_type: str,
        event_payload: dict[str, Any],
        lease_id: str,
    ) -> None:
        """Apply one Agent event inside the actor and continue queued work if needed."""

        result = await self._apply_and_publish_event(
            inbound,
            event_type,
            event_payload,
            lease_id=lease_id,
            publish_chat=self._should_publish_agent_chat_event(inbound, event_type),
        )
        if self._is_scheduler_turn(inbound) and event_type == EVENT_AGENT_DONE:
            await self._publish_chat_event(
                inbound,
                "scheduled_task.completed",
                self._background_completion_payload(
                    inbound,
                    content="".join(self._active_result_parts.get(inbound.message_id, [])),
                ),
            )
        elif self._is_heartbeat_turn(inbound) and event_type == EVENT_AGENT_DONE:
            content = "".join(self._active_result_parts.get(inbound.message_id, []))
            if content.strip():
                await self._publish_chat_event(
                    inbound,
                    "scheduled_task.completed",
                    self._background_completion_payload(inbound, content=content),
                )
                await self._complete_heartbeat_success(inbound, agent_output=content)
            else:
                await self._complete_heartbeat_skipped(
                    inbound,
                    skipped_reason="empty_agent_output",
                    agent_output=content,
                )
        elif self._is_heartbeat_turn(inbound) and event_type in {
            EVENT_AGENT_ERROR,
            EVENT_AGENT_CANCELED,
        }:
            await self._complete_heartbeat_failure(
                inbound,
                error_message=self._heartbeat_error_message(event_type, event_payload),
                agent_output="".join(self._active_result_parts.get(inbound.message_id, [])),
            )
        if result.action == ACTION_DISPATCH and result.dispatch_command is not None:
            next_message = self._store.get_message(result.dispatch_command.message_id)
            if next_message is None:
                return
            next_inbound = self._inbound_from_message(next_message)
            await self._publish_dequeued(next_inbound)
            await self._publish_started(next_inbound)
            await self._start_execution(result.dispatch_command, next_inbound)

    def _is_scheduler_turn(self, inbound: CanonicalInboundMessage) -> bool:
        """Return whether an inbound message was generated by the scheduler worker."""

        return str(inbound.metadata.get("execution_source") or "").strip() == "scheduler"

    def _is_heartbeat_turn(self, inbound: CanonicalInboundMessage) -> bool:
        """Return whether an inbound message was generated by the heartbeat runner."""

        return str(inbound.metadata.get("execution_source") or "").strip() == "heartbeat"

    def _is_background_turn(self, inbound: CanonicalInboundMessage) -> bool:
        """Return whether a turn should avoid normal chat lifecycle rendering."""

        return self._is_scheduler_turn(inbound) or self._is_heartbeat_turn(inbound)

    def _is_control_turn(self, inbound: CanonicalInboundMessage) -> bool:
        """Return whether an inbound is a control command instead of visible user input."""

        return inbound.message_kind == MESSAGE_KIND_CANCEL_REQUESTED

    def _should_publish_queue_lifecycle(self, inbound: CanonicalInboundMessage) -> bool:
        """Return whether queue lifecycle events should be visible to channel clients."""

        return not self._is_background_turn(inbound) and not self._is_control_turn(inbound)

    def _should_publish_agent_chat_event(
        self,
        inbound: CanonicalInboundMessage,
        event_type: str,
    ) -> bool:
        """Return whether an Agent event should be pushed as a public chat event.

        Background scheduler and heartbeat turns are rendered through a single
        ``scheduled_task.completed`` event after the Agent finishes. Suppressing
        their streaming deltas prevents clients from displaying the same reminder
        once as chat text and again as a scheduled-task completion.
        """

        if event_type == EVENT_AGENT_STARTED:
            return False
        if not self._is_background_turn(inbound):
            return True
        if self._is_heartbeat_turn(inbound):
            return False
        return event_type in {EVENT_AGENT_ASK, EVENT_AGENT_ERROR, EVENT_AGENT_CANCELED}

    def _background_completion_payload(
        self,
        inbound: CanonicalInboundMessage,
        *,
        content: str,
    ) -> dict[str, Any]:
        """Build the scheduled_task.completed payload for background-originated turns."""

        payload = {
            "content": content,
            "task_id": str(
                inbound.metadata.get("task_id")
                or inbound.metadata.get("heartbeat_task_id")
                or ""
            ),
            "run_id": str(
                inbound.metadata.get("run_id")
                or inbound.metadata.get("heartbeat_run_id")
                or ""
            ),
        }
        task_type = inbound.metadata.get("task_type")
        if self._is_heartbeat_turn(inbound):
            task_type = "HEARTBEAT"
        if isinstance(task_type, str) and task_type.strip():
            payload["task_type"] = task_type.strip()
        scheduled_fire_at = inbound.metadata.get("scheduled_fire_at")
        if self._is_heartbeat_turn(inbound):
            scheduled_fire_at = inbound.metadata.get("heartbeat_triggered_at")
        if isinstance(scheduled_fire_at, str) and scheduled_fire_at.strip():
            payload["scheduled_fire_at"] = scheduled_fire_at.strip()
        payload["actual_fire_at"] = datetime.now(UTC).isoformat()
        payload["status"] = "succeeded"
        return payload

    async def _complete_heartbeat_success(
        self,
        inbound: CanonicalInboundMessage,
        *,
        agent_output: str,
    ) -> None:
        """Best-effort mark a heartbeat run succeeded after completion was emitted."""

        await self._complete_heartbeat_run(
            "complete_success",
            inbound,
            prepare_response=self._heartbeat_prepare_response(inbound),
            agent_input=self._heartbeat_agent_input(inbound),
            agent_output=agent_output,
            selected_entries=self._heartbeat_selected_entries(inbound),
        )

    async def _complete_heartbeat_skipped(
        self,
        inbound: CanonicalInboundMessage,
        *,
        skipped_reason: str,
        agent_output: str = "",
    ) -> None:
        """Best-effort mark a heartbeat run skipped after an empty Agent result."""

        await self._complete_heartbeat_run(
            "complete_skipped",
            inbound,
            skipped_reason=skipped_reason,
            prepare_response=self._heartbeat_prepare_response(inbound),
            agent_input=self._heartbeat_agent_input(inbound),
            agent_output=agent_output,
            selected_entries=self._heartbeat_selected_entries(inbound),
        )

    async def _complete_heartbeat_failure(
        self,
        inbound: CanonicalInboundMessage,
        *,
        error_message: str,
        agent_output: str = "",
    ) -> None:
        """Best-effort mark a heartbeat run failed after Agent execution errors."""

        await self._complete_heartbeat_run(
            "complete_failure",
            inbound,
            error_message=error_message,
            prepare_response=self._heartbeat_prepare_response(inbound),
            agent_input=self._heartbeat_agent_input(inbound),
            agent_output=agent_output,
            selected_entries=self._heartbeat_selected_entries(inbound),
        )

    async def _complete_heartbeat_run(
        self,
        method_name: str,
        inbound: CanonicalInboundMessage,
        **kwargs: Any,
    ) -> None:
        """Call one heartbeat run-store terminal method without failing the worker."""

        run_id = str(inbound.metadata.get("heartbeat_run_id") or "").strip()
        if not run_id:
            return
        store = self._heartbeat_run_store
        complete = getattr(store, method_name, None)
        if complete is None:
            return
        try:
            await asyncio.to_thread(complete, run_id=run_id, **kwargs)
        except Exception:
            logger.exception(
                "gateway.conversation.heartbeat_persistence_failed method=%s run_id=%s",
                method_name,
                run_id,
            )

    def _heartbeat_prepare_response(self, inbound: CanonicalInboundMessage) -> dict[str, Any]:
        """Return the persisted heartbeat prepare response metadata."""

        prepare_response = inbound.metadata.get("heartbeat_prepare_response")
        return dict(prepare_response) if isinstance(prepare_response, dict) else {}

    def _heartbeat_selected_entries(self, inbound: CanonicalInboundMessage) -> list[Any]:
        """Return selected heartbeat entries from persisted metadata."""

        selected_entries = inbound.metadata.get("heartbeat_selected_entries")
        return list(selected_entries) if isinstance(selected_entries, list) else []

    def _heartbeat_agent_input(self, inbound: CanonicalInboundMessage) -> str:
        """Return the heartbeat Agent input originally queued by the runner."""

        return str(inbound.metadata.get("heartbeat_agent_input") or inbound.body)

    def _heartbeat_error_message(
        self,
        event_type: str,
        event_payload: dict[str, Any],
    ) -> str:
        """Return a concise heartbeat terminal error from Agent event payloads."""

        if event_type == EVENT_AGENT_CANCELED:
            return "heartbeat_canceled"
        message = str(
            event_payload.get("message")
            or event_payload.get("error")
            or "heartbeat_failed"
        ).strip()
        return message or "heartbeat_failed"

    def _message_value(self, message: Any) -> dict[str, Any]:
        """Return decoded queue payload while remaining compatible with older test doubles."""

        if isinstance(message, tuple):
            return dict(message[1])
        return dict(message.value)

    async def _commit_message(self, message: Any) -> None:
        """Commit one consumed queue message after dependent writes succeed."""

        commit = getattr(message, "commit", None)
        if commit is None:
            return
        await commit()
        logger.info("gateway.conversation.kafka.commit worker_id=%s", self._worker_id)

    async def _start_execution(
        self,
        command: DispatchCommand,
        inbound: CanonicalInboundMessage,
    ) -> None:
        """Start one execution task directly from the Redis session queue."""

        self._active_inbounds[inbound.message_id] = inbound
        execution_task = asyncio.create_task(
            self._execute_command(
                inbound,
                {
                    "conversation_key": command.conversation_key.value,
                    "message_id": command.message_id,
                    "message_kind": command.message_kind,
                    "body": command.body,
                    "resume_interrupt_id": command.resume_interrupt_id,
                    "resume_token": command.resume_token,
                },
            )
        )
        self._active_tasks[inbound.message_id] = execution_task
        execution_task.add_done_callback(
            lambda task, message_id=inbound.message_id: self._log_execution_task_done(
                message_id,
                task,
            )
        )

    async def _execute_command(
        self,
        inbound: CanonicalInboundMessage,
        command: dict[str, Any],
    ) -> None:
        """Run the Agent stream for one dispatch command and publish terminal events."""

        conversation_message = inbound.to_conversation_message()
        if self._store.is_message_terminal(inbound.message_id):
            logger.info(
                "gateway.conversation.skip_terminal message_id=%s worker_id=%s",
                inbound.message_id,
                self._worker_id,
            )
            return
        lease_id = str(uuid4())
        if not self._store.claim_active_lease(
            conversation_message.conversation_key,
            inbound.message_id,
            worker_id=self._worker_id,
            lease_id=lease_id,
            lease_seconds=self._lease_seconds,
        ):
            logger.info(
                "gateway.conversation.lease_claim_skipped message_id=%s worker_id=%s",
                inbound.message_id,
                self._worker_id,
            )
            return
        result_parts: list[str] = []
        self._active_result_parts[inbound.message_id] = result_parts
        started_at = time.perf_counter()
        stop_renewal = asyncio.Event()
        renewal_task = asyncio.create_task(
            self._renew_lease_until_stopped(
                conversation_message.conversation_key,
                inbound.message_id,
                lease_id,
                stop_renewal,
            )
        )
        agent_payload = dict(inbound.metadata.get("agent_payload") or {})
        agent_payload.setdefault("message", inbound.body)
        agent_payload.setdefault("session_id", inbound.session_id)
        agent_payload.setdefault("user_id", inbound.user_id)
        agent_payload.setdefault("source", inbound.channel)
        agent_payload.setdefault("trace_id", inbound.metadata.get("trace_id"))
        if inbound.attachments:
            agent_payload.setdefault("attachments", list(inbound.attachments))
        if command.get("resume_interrupt_id"):
            agent_payload["reply_to_interrupt_id"] = command["resume_interrupt_id"]
        last_agent_event = "started"
        last_event_type = EVENT_AGENT_STARTED
        try:
            await self._submit_actor(
                inbound.conversation_key,
                "agent_event",
                (inbound, EVENT_AGENT_STARTED, {}, lease_id),
            )
            async for event_name, event_data in self._agent_streamer(
                str(self._config.agent_url),
                agent_payload,
            ):
                last_agent_event = str(event_name)
                last_event_type = _AGENT_STREAM_EVENT_TYPE_BY_NAME.get(
                    last_agent_event,
                    EVENT_AGENT_ERROR,
                )
                event_payload = dict(event_data)
                if event_name == "delta":
                    result_parts.append(str(event_payload.get("content", "")))
                    event_payload["sequence"] = len(result_parts)
                    await self._submit_actor(
                        inbound.conversation_key,
                        "agent_event",
                        (inbound, EVENT_AGENT_DELTA, event_payload, lease_id),
                    )
                elif event_name == "done":
                    await self._submit_actor(
                        inbound.conversation_key,
                        "agent_event",
                        (inbound, EVENT_AGENT_DONE, event_payload, lease_id),
                    )
                    await self._update_audit_for_terminal(
                        inbound,
                        "done",
                        event_payload,
                        result="".join(result_parts),
                        started_at=started_at,
                    )
                    return
                elif event_name == "canceled":
                    await self._submit_actor(
                        inbound.conversation_key,
                        "agent_event",
                        (inbound, EVENT_AGENT_CANCELED, event_payload, lease_id),
                    )
                    await self._update_audit_for_terminal(
                        inbound,
                        "canceled",
                        event_payload,
                        result="".join(result_parts),
                        started_at=started_at,
                    )
                    return
                elif event_name == "ask":
                    if self._is_heartbeat_turn(inbound):
                        event_payload = {"message": "Heartbeat run requested user input."}
                        await self._submit_actor(
                            inbound.conversation_key,
                            "agent_event",
                            (inbound, EVENT_AGENT_ERROR, event_payload, lease_id),
                        )
                        await self._update_audit_for_terminal(
                            inbound,
                            "error",
                            event_payload,
                            result="".join(result_parts),
                            started_at=started_at,
                        )
                        return
                    event_payload = self._normalize_ask_payload(
                        event_payload,
                        message_id=inbound.message_id,
                    )
                    await self._submit_actor(
                        inbound.conversation_key,
                        "agent_event",
                        (inbound, EVENT_AGENT_ASK, event_payload, lease_id),
                    )
                    await self._update_audit_for_terminal(
                        inbound,
                        "ask",
                        event_payload,
                        result="".join(result_parts),
                        started_at=started_at,
                    )
                    return
                elif event_name == "error":
                    await self._submit_actor(
                        inbound.conversation_key,
                        "agent_event",
                        (inbound, EVENT_AGENT_ERROR, event_payload, lease_id),
                    )
                    await self._update_audit_for_terminal(
                        inbound,
                        "error",
                        event_payload,
                        result="".join(result_parts),
                        started_at=started_at,
                    )
                    return
                elif event_name == "trace":
                    if not self._is_background_turn(inbound):
                        await self._publish_chat_event(inbound, "chat.trace", event_payload)
                elif event_name == "reasoning":
                    if not self._is_background_turn(inbound):
                        await self._publish_chat_event(inbound, "chat.reasoning", event_payload)
                else:
                    await self._submit_actor(
                        inbound.conversation_key,
                        "agent_event",
                        (
                            inbound,
                            EVENT_AGENT_ERROR,
                            {"message": f"Unsupported agent event: {event_name}"},
                            lease_id,
                        ),
                    )
                    await self._update_audit_for_terminal(
                        inbound,
                        "error",
                        {"message": f"Unsupported agent event: {event_name}"},
                        result="".join(result_parts),
                        started_at=started_at,
                    )
                    return
            await self._submit_actor(
                inbound.conversation_key,
                "agent_event",
                (inbound, EVENT_AGENT_DONE, {}, lease_id),
            )
            await self._update_audit_for_terminal(
                inbound,
                "done",
                {},
                result="".join(result_parts),
                started_at=started_at,
            )
        except asyncio.CancelledError:
            await self._update_audit_for_terminal(
                inbound,
                "canceled",
                {},
                result="".join(result_parts),
                started_at=started_at,
            )
            raise
        except Exception as exc:  # noqa: BLE001 - surface all failures as terminal errors.
            # Surface ANY execution failure as a terminal error event + audit, so a
            # crash (stream timeout, KeyError, Kafka/Mongo error, …) does not leave the
            # message stuck in "running" until the recovery scan. The stream may also
            # have failed, so cancel the agent best-effort to stop token burn.
            logger.exception(
                (
                    "gateway.conversation.execute_command_failed worker_id=%s "
                    "trace_id=%s session_id=%s message_id=%s "
                    "last_agent_event=%s event_type=%s"
                ),
                self._worker_id,
                agent_payload.get("trace_id", ""),
                agent_payload.get("session_id", ""),
                inbound.message_id,
                last_agent_event,
                last_event_type,
            )
            await self._cancel_agent_after_stream_failure(inbound)
            event_payload = {
                "message": _coerce_error_message(exc, self._public_error_message())
            }
            await self._submit_actor(
                inbound.conversation_key,
                "agent_event",
                (inbound, EVENT_AGENT_ERROR, event_payload, lease_id),
            )
            await self._update_audit_for_terminal(
                inbound,
                "error",
                event_payload,
                result="".join(result_parts),
                started_at=started_at,
            )
        finally:
            stop_renewal.set()
            await asyncio.gather(renewal_task, return_exceptions=True)
            self._active_tasks.pop(inbound.message_id, None)
            self._active_inbounds.pop(inbound.message_id, None)
            self._active_result_parts.pop(inbound.message_id, None)
            self._discard_delivery_sequences(inbound.message_id)

    async def _renew_lease_until_stopped(
        self,
        conversation_key: Any,
        message_id: str,
        lease_id: str,
        stop_event: asyncio.Event,
    ) -> None:
        """Renew a running conversation lease until command execution finishes."""

        while not stop_event.is_set():
            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self._lease_renewal_interval_seconds,
                )
            except TimeoutError:
                renewed = self._store.renew_active_lease(
                    conversation_key,
                    message_id,
                    worker_id=self._worker_id,
                    lease_id=lease_id,
                    lease_seconds=self._lease_seconds,
                )
                if not renewed:
                    # Lease lost (e.g. expired and re-claimed by another worker).
                    # Stop executing immediately so two workers do not concurrently
                    # mutate the same conversation state; cancelling the execution
                    # task triggers the CancelledError -> "canceled" audit path.
                    logger.warning(
                        "gateway.conversation.lease_renew_failed message_id=%s worker_id=%s "
                        "stopping_execution=1",
                        message_id,
                        self._worker_id,
                    )
                    execution_task = self._active_tasks.get(message_id)
                    if execution_task is not None and not execution_task.done():
                        execution_task.cancel()
                    return

    async def _apply_and_publish_event(
        self,
        inbound: CanonicalInboundMessage,
        event_type: str,
        event_payload: dict[str, Any],
        *,
        lease_id: str,
        publish_chat: bool = True,
    ) -> Any:
        """Apply one Agent event to the orchestrator and publish matching egress."""

        conversation_event = self._conversation_event(
            inbound,
            event_type,
            event_payload,
            lease_id=lease_id,
        )
        result = self._orchestrator.apply_event(conversation_event)
        if result.action == ACTION_REJECTED and result.reason == "stale_lease":
            logger.info(
                "gateway.conversation.stale_event message_id=%s event_type=%s lease_id=%s",
                inbound.message_id,
                event_type,
                lease_id,
            )
            return result
        await self._producer.send(
            self._config.conversation.kafka.event_topic,
            key=inbound.conversation_key,
            value={
                "event_type": event_type,
                "conversation_key": inbound.conversation_key,
                "message_id": inbound.message_id,
                "lease_id": lease_id,
                "payload": event_payload,
            },
        )
        if publish_chat:
            await self._publish_chat_event(inbound, self._chat_type(event_type), event_payload)
        return result

    def _conversation_event(
        self,
        inbound: CanonicalInboundMessage,
        event_type: str,
        event_payload: dict[str, Any],
        *,
        lease_id: str,
    ) -> ConversationEvent:
        """Build an orchestrator event from one Agent stream payload."""

        return ConversationEvent(
            conversation_key=inbound.to_conversation_message().conversation_key,
            message_id=inbound.message_id,
            event_type=event_type,
            interrupt_id=event_payload.get("interrupt_id"),
            interrupt_kind=event_payload.get("kind"),
            interrupt_message=str(event_payload.get("message", "")),
            interrupt_options=(
                event_payload.get("options")
                if isinstance(event_payload.get("options"), list)
                else []
            ),
            resume_token=event_payload.get("resume_token"),
            lease_id=lease_id,
            execution_id=inbound.message_id,
            payload=event_payload,
        )

    def _normalize_ask_payload(
        self,
        event_payload: dict[str, Any],
        *,
        message_id: str,
    ) -> dict[str, Any]:
        """Return an ask payload with a non-empty interrupt_id for downstream storage."""

        normalized = dict(event_payload)
        interrupt_id = str(normalized.get("interrupt_id", "")).strip()
        if not interrupt_id:
            interrupt_id = f"gateway-{message_id}"
            normalized["interrupt_id"] = interrupt_id
        logger.info(
            (
                "gateway.conversation.ask_interrupt_id_normalized "
                "message_id=%s worker_id=%s interrupt_id=%s"
            ),
            message_id,
            self._worker_id,
            interrupt_id,
        )
        return normalized

    async def _update_audit_for_terminal(
        self,
        inbound: CanonicalInboundMessage,
        event_name: str,
        event_payload: dict[str, Any],
        *,
        result: str,
        started_at: float,
    ) -> None:
        """Update the original Gateway input audit after asynchronous execution ends."""

        if self._session_store is None:
            return
        input_id = inbound.metadata.get("input_id")
        if not isinstance(input_id, str) or not input_id.strip():
            return
        response_time_ms = _response_time_ms(started_at)
        if event_name == "done":
            await _complete_input_record(
                self._session_store,
                input_id=input_id,
                result=result,
                response_time_ms=response_time_ms,
            )
        elif event_name == "canceled":
            await _cancel_input_record(
                self._session_store,
                input_id=input_id,
                result=result,
                response_time_ms=response_time_ms,
            )
        elif event_name == "ask":
            options = event_payload.get("options", [])
            await _mark_input_waiting_for_user(
                self._session_store,
                input_id=input_id,
                result=result,
                interrupt_id=str(event_payload.get("interrupt_id", "")),
                interrupt_kind=str(event_payload.get("kind", "question")),
                interrupt_message=str(event_payload.get("message", "")),
                interrupt_options=options if isinstance(options, list) else [],
                response_time_ms=response_time_ms,
            )
        elif event_name == "error":
            await _fail_input_record(
                self._session_store,
                input_id=input_id,
                result=result,
                error_message=_coerce_error_message(
                    event_payload.get("message"),
                    self._public_error_message(),
                ),
                response_time_ms=response_time_ms,
            )

    def _inbound_from_message(self, message: Any) -> CanonicalInboundMessage:
        """Rehydrate a canonical inbound message from a stored orchestrator message."""

        metadata = dict(message.metadata)
        attachments = metadata.pop("attachments", [])
        trace_id = str(metadata.get("trace_id") or message.upstream_message_id)
        return CanonicalInboundMessage(
            message_id=message.message_id,
            idempotency_key=message.upstream_message_id,
            conversation_key=message.conversation_key.value,
            channel=message.channel,
            tenant_id=message.tenant_id,
            conversation_id=message.conversation_id,
            user_id=message.user_id,
            session_id=message.conversation_id,
            message_kind=message.message_kind,
            body=message.body,
            reply_to_interrupt_id=message.reply_to_interrupt_id,
            attachments=list(attachments or []),
            metadata={**metadata, "trace_id": trace_id},
            received_at=message.received_at,
        )

    async def _publish_queued(self, inbound: CanonicalInboundMessage) -> None:
        """Publish the visible queued acknowledgement for one inbound message."""

        if not self._should_publish_queue_lifecycle(inbound):
            return
        position = self._queue_position(inbound)
        await self._publish_chat_event(
            inbound,
            "chat.queued",
            {"queue_position": position},
        )

    async def _publish_positions(self, inbound: CanonicalInboundMessage) -> None:
        """Publish queue position updates for the conversation snapshot."""

        if not self._should_publish_queue_lifecycle(inbound):
            return
        snapshot = self._store.get_snapshot(inbound.to_conversation_message().conversation_key)
        items = self._queue_position_items(snapshot.pending_message_ids)
        await self._publish_chat_event(inbound, "queue.position_changed", {"items": items})

    def _queue_position_items(self, pending_message_ids: list[str]) -> list[dict[str, object]]:
        """Build visible queue positions with control messages removed and ranks compacted."""

        items: list[dict[str, object]] = []
        for message_id in pending_message_ids:
            message = self._store.get_message(message_id)
            if not self._is_visible_queue_message(message):
                continue
            queue_position = len(items) + 1
            trace_id = str(message.metadata.get("trace_id") or message.upstream_message_id)
            items.append(
                {
                    "message_id": message_id,
                    "trace_id": trace_id,
                    "queue_position": queue_position,
                }
            )
        return items

    def _is_visible_queue_message(self, message: Any) -> bool:
        """Return whether a persisted queued message should be shown as user input."""

        return message is not None and message.message_kind != MESSAGE_KIND_CANCEL_REQUESTED

    async def _publish_dequeued(self, inbound: CanonicalInboundMessage) -> None:
        """Publish that one queued message has moved into execution."""

        if not self._should_publish_queue_lifecycle(inbound):
            return
        await self._publish_chat_event(inbound, "chat.dequeued", {})

    async def _publish_started(self, inbound: CanonicalInboundMessage) -> None:
        """Publish the start event for one dispatched message."""

        if not self._should_publish_queue_lifecycle(inbound):
            return
        await self._publish_chat_event(inbound, "chat.started", {})

    async def _publish_error(self, inbound: CanonicalInboundMessage, message: str) -> None:
        """Publish a user-visible orchestration error for one inbound message."""

        logger.info(
            "gateway.conversation.public_error message=%s message_id=%s worker_id=%s",
            message,
            inbound.message_id,
            self._worker_id,
        )
        await self._publish_chat_event(
            inbound,
            "chat.error",
            {"message": self._public_error_message()},
        )

    async def _publish_notice(self, inbound: CanonicalInboundMessage, message: str) -> None:
        """Publish a non-error user notice for one inbound message."""

        logger.info(
            "gateway.conversation.notice message=%s message_id=%s worker_id=%s",
            message,
            inbound.message_id,
            self._worker_id,
        )
        await self._publish_chat_event(
            inbound,
            "chat.notice",
            {"message": message},
        )

    async def _publish_chat_event(
        self,
        inbound: CanonicalInboundMessage,
        event_type: str,
        event_payload: dict[str, Any],
    ) -> None:
        """Publish one canonical outbound event to channel egress."""

        trace_id = str(event_payload.get("trace_id") or inbound.metadata.get("trace_id") or "")
        session_id = str(event_payload.get("session_id") or inbound.session_id)
        payload = {
            "type": event_type,
            "trace_id": trace_id,
            "session_id": session_id,
            "message_id": inbound.message_id,
        }
        if event_type == "chat.delta":
            payload["content"] = str(event_payload.get("content", ""))
        elif event_type == "chat.reasoning":
            payload["content"] = str(event_payload.get("content", ""))
        elif event_type == "chat.trace":
            payload.update(_public_trace_payload(event_payload))
        elif event_type == "chat.ask":
            payload["interrupt_id"] = str(event_payload.get("interrupt_id", ""))
            payload["kind"] = str(event_payload.get("kind", "question"))
            payload["message"] = str(event_payload.get("message", ""))
            options = event_payload.get("options", [])
            payload["options"] = options if isinstance(options, list) else []
        elif event_type == "scheduled_task.completed":
            payload["content"] = str(event_payload.get("content", ""))
            payload["task_id"] = str(event_payload.get("task_id", ""))
            payload["run_id"] = str(event_payload.get("run_id", ""))
            for field_name in (
                "task_type",
                "scheduled_fire_at",
                "actual_fire_at",
                "status",
            ):
                field_value = str(event_payload.get(field_name) or "").strip()
                if field_value:
                    payload[field_name] = field_value
        elif event_type == "chat.error":
            payload["message"] = self._public_error_message()
        elif event_type == "chat.notice":
            payload["message"] = str(event_payload.get("message", ""))
        elif event_type == "chat.queued":
            payload["queue_position"] = int(event_payload.get("queue_position") or 0)
        elif event_type == "queue.position_changed":
            payload["items"] = list(event_payload.get("items") or [])
        guard_result = guard_public_event_payload(
            payload,
            error_message=self._public_error_message(),
        )
        if guard_result.blocked:
            logger.warning(
                "gateway.conversation.public_text_guard_blocked "
                "event_type=%s trace_id=%s session_id=%s reason=%s",
                event_type,
                trace_id,
                session_id,
                guard_result.reason,
            )
            payload = dict(guard_result.payload)
            event_type = str(payload.get("type") or "chat.error")
        delivery_id = self._delivery_id(inbound, event_type, event_payload)
        outbound = CanonicalOutboundMessage(
            event_type=event_type,
            channel=inbound.channel,
            tenant_id=inbound.tenant_id,
            conversation_id=inbound.conversation_id,
            user_id=inbound.user_id,
            session_id=session_id,
            conversation_key=inbound.conversation_key,
            payload=payload,
            message_id=inbound.message_id,
            trace_id=trace_id,
            delivery_id=delivery_id,
        )
        should_publish, _delivery_id = self._store.save_delivery(
            ChannelDelivery(
                delivery_id=delivery_id,
                channel=inbound.channel,
                tenant_id=inbound.tenant_id,
                conversation_key=inbound.conversation_key,
                event_type=event_type,
                payload=payload,
                target_message_id=inbound.message_id,
            )
        )
        if not should_publish:
            logger.info(
                "gateway.channel.egress_already_published delivery_id=%s message_id=%s",
                delivery_id,
                inbound.message_id,
            )
            return
        await self._producer.send(
            self._config.conversation.kafka.egress_topic,
            key=inbound.conversation_key,
            value=outbound.to_dict(),
        )
        mark_published = getattr(self._store, "mark_delivery_published", None)
        if mark_published is not None:
            mark_published(delivery_id)

    def _delivery_id(
        self,
        inbound: CanonicalInboundMessage,
        event_type: str,
        event_payload: dict[str, Any],
    ) -> str:
        """Return a stable delivery ID while allowing repeated stream events."""

        base_id = f"{inbound.conversation_key}:{inbound.message_id}:{event_type}"
        if event_type not in {"chat.delta", "chat.trace", "chat.reasoning"}:
            return base_id
        sequence = event_payload.get("sequence") or event_payload.get("delivery_sequence")
        if sequence is None:
            key = (inbound.conversation_key, inbound.message_id, event_type)
            sequence = self._delivery_sequences.get(key, 0) + 1
            self._delivery_sequences[key] = int(sequence)
        return f"{base_id}:{int(sequence)}"

    def _discard_delivery_sequences(self, message_id: str) -> None:
        """Drop delivery-sequence counters for a finished turn to bound memory growth.

        The counters are keyed by (conversation_key, message_id, event_type); message_id is
        unique per turn, so without this cleanup the dict would grow without bound for the
        lifetime of the long-running worker process.
        """

        stale_keys = [key for key in self._delivery_sequences if key[1] == message_id]
        for key in stale_keys:
            self._delivery_sequences.pop(key, None)

    def _queue_position(self, inbound: CanonicalInboundMessage) -> int:
        """Return the current one-based pending queue position for a message."""

        snapshot = self._store.get_snapshot(inbound.to_conversation_message().conversation_key)
        try:
            return snapshot.pending_message_ids.index(inbound.message_id) + 1
        except ValueError:
            return 0

    def _chat_type(self, event_type: str) -> str:
        """Map orchestrator event constants to public chat event types."""

        return {
            EVENT_AGENT_STARTED: "chat.started",
            EVENT_AGENT_DELTA: "chat.delta",
            EVENT_AGENT_DONE: "chat.done",
            EVENT_AGENT_ERROR: "chat.error",
            EVENT_AGENT_CANCELED: "chat.canceled",
            EVENT_AGENT_ASK: "chat.ask",
        }[event_type]


def generate_worker_id() -> str:
    """Return a unique default conversation worker identifier."""

    return f"orange-gateway-cw-{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"


async def run_conversation_worker(config: GatewayConfig, worker_id: str | None = None) -> None:
    """Construct and run the production Mongo and Redis-backed conversation worker."""

    resolved_worker_id = worker_id or os.environ.get("ORANGE_CONVERSATION_WORKER_ID")
    if resolved_worker_id is None:
        resolved_worker_id = generate_worker_id()
    store = MongoConversationStore.from_config(config.mongodb)
    session_store = MongoSessionStore.from_config(config.mongodb)
    worker = GatewayConversationWorker(
        config=config,
        store=store,
        worker_id=resolved_worker_id,
        session_store=session_store,
    )
    logger.info("Starting gateway conversation worker id=%s", resolved_worker_id)
    await worker.run_forever()
