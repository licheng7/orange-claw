"""Kafka-backed conversation worker for serialized Gateway chat execution."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from uuid import uuid4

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
from orange_gateway.conversation.kafka_bus import (
    KafkaJsonConsumer,
    KafkaJsonMessage,
    KafkaJsonProducer,
)
from orange_gateway.conversation.models import ChannelDelivery, ConversationEvent, DispatchCommand
from orange_gateway.conversation.orchestrator import ConversationOrchestrator
from orange_gateway.conversation.store import MongoConversationStore
from orange_gateway.session_store import MongoSessionStore

logger = logging.getLogger("orange_gateway")
ACTOR_IDLE_TIMEOUT_SECONDS = 0.1
ACTOR_CAPACITY_REJECT_MESSAGE = "系统繁忙，请稍后重试"
# Bounded window to let in-flight executions finish their terminal handling on
# shutdown before Kafka resources close; caps how long shutdown can block.
SHUTDOWN_DRAIN_SECONDS = 10.0

AgentEventStreamer = Callable[
    [str, dict[str, Any]],
    AsyncIterator[tuple[str, dict[str, Any]]],
]
AgentSessionCanceler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class GatewayConversationWorker:
    """Consume canonical ingress and execute serialized conversation commands."""

    def __init__(
        self,
        *,
        config: GatewayConfig,
        store: Any,
        worker_id: str,
        agent_streamer: AgentEventStreamer = stream_agent_events,
        agent_canceler: AgentSessionCanceler = cancel_agent_session,
        session_store: Any | None = None,
        producer: KafkaJsonProducer | None = None,
        ingress_consumer: KafkaJsonConsumer | None = None,
        command_consumer: KafkaJsonConsumer | None = None,
    ) -> None:
        """Store worker dependencies and initialize Kafka transports."""

        kafka = config.conversation.kafka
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
        self._producer = producer or KafkaJsonProducer(kafka)
        self._ingress_consumer = ingress_consumer or KafkaJsonConsumer(
            kafka,
            [kafka.ingress_topic],
            group_id=f"{kafka.consumer_group}-ingress",
        )
        self._command_consumer = command_consumer or KafkaJsonConsumer(
            kafka,
            [kafka.command_topic],
            group_id=f"{kafka.consumer_group}-command",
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
            "command": "not_started",
            "recovery": "not_started",
        }

    def _public_error_message(self) -> str:
        """Return the configured user-visible fallback message for chat.error events."""

        return str(self._config.public_error_message)

    async def run_forever(self) -> None:
        """Run ingress, command execution, actors, and recovery scanning until cancelled.

        The command topic is intentionally treated as a durable execution bus: actor
        ingress persists orchestration state and publishes commands, then the command
        consumer claims leases and executes them.
        """

        await self._producer.start()
        ingress_task = asyncio.create_task(self._run_ingress_loop())
        command_task = asyncio.create_task(self._run_command_loop())
        recovery_task = asyncio.create_task(self._run_recovery_loop())
        try:
            await asyncio.gather(ingress_task, command_task, recovery_task)
        finally:
            loop_tasks = [
                task
                for task in (ingress_task, command_task, recovery_task, *self._actor_tasks.values())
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
        """Close all Kafka resources owned by the worker."""

        await self._ingress_consumer.stop()
        await self._command_consumer.stop()
        await self._producer.stop()

    def health_snapshot(self) -> dict[str, Any]:
        """Return loop and workload state for worker readiness inspection."""

        return {
            "worker_id": self._worker_id,
            "loops": dict(self._loop_status),
            "actor_count": len(self._actor_queues),
            "active_execution_count": len(
                [task for task in self._active_tasks.values() if not task.done()]
            ),
            "command_bus": "durable_execution_bus",
            "topics": {
                "ingress": self._config.conversation.kafka.ingress_topic,
                "command": self._config.conversation.kafka.command_topic,
                "egress": self._config.conversation.kafka.egress_topic,
            },
        }

    async def _run_ingress_loop(self) -> None:
        """Consume channel ingress and submit each message to its conversation actor."""

        self._loop_status["ingress"] = "running"
        try:
            async for message in self._ingress_consumer.messages():
                value = self._message_value(message)
                inbound = CanonicalInboundMessage.from_dict(value)
                if not await self._validate_ingress_key(inbound):
                    await self._commit_message(message)
                    continue
                await self._submit_actor(inbound.conversation_key, "ingress", inbound)
                await self._commit_message(message)
        except asyncio.CancelledError:
            self._loop_status["ingress"] = "cancelled"
            raise
        except Exception:
            self._loop_status["ingress"] = "failed"
            raise

    async def _run_command_loop(self) -> None:
        """Consume execution commands and start Agent work after successful claim."""

        self._loop_status["command"] = "running"
        try:
            async for message in self._command_consumer.messages():
                value = self._message_value(message)
                inbound = CanonicalInboundMessage.from_dict(dict(value["inbound"]))
                command = dict(value["command"])
                execution_task = asyncio.create_task(self._execute_command(inbound, command))
                self._active_tasks[inbound.message_id] = execution_task
                execution_task.add_done_callback(
                    lambda task, message_id=inbound.message_id: self._log_execution_task_done(
                        message_id,
                        task,
                    )
                )
                await self._commit_message(message)
        except asyncio.CancelledError:
            self._loop_status["command"] = "cancelled"
            raise
        except Exception:
            self._loop_status["command"] = "failed"
            raise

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
        """Periodically re-publish commands for expired running conversation leases."""

        self._loop_status["recovery"] = "running"
        try:
            while True:
                await asyncio.sleep(self._stuck_scan_interval_seconds)
                for snapshot in self._store.stale_running_snapshots(
                    limit=self._recovery_batch_size
                ):
                    message_id = snapshot.active_message_id
                    if message_id is None or self._store.is_message_terminal(message_id):
                        continue
                    message = self._store.get_message(message_id)
                    if message is None:
                        continue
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
        except asyncio.CancelledError:
            self._loop_status["recovery"] = "cancelled"
            raise
        except Exception:
            self._loop_status["recovery"] = "failed"
            raise

    async def _handle_actor_ingress(self, inbound: CanonicalInboundMessage) -> None:
        """Apply one ingress message inside its conversation actor."""

        if inbound.message_kind == MESSAGE_KIND_CANCEL_REQUESTED:
            await self._cancel_agent_session(inbound)
        result = self._orchestrator.accept_message(inbound.to_conversation_message())
        if result.action == ACTION_DISPATCH and result.dispatch_command is not None:
            await self._publish_dequeued(inbound)
            await self._publish_started(inbound)
            await self._start_execution(result.dispatch_command, inbound)
        elif result.action == ACTION_QUEUED:
            await self._publish_queued(inbound)
            await self._publish_positions(inbound)
        elif result.action == ACTION_REJECTED:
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
        return {
            "session_id": metadata_payload.get("session_id") or inbound.session_id,
            "user_id": metadata_payload.get("user_id") or inbound.user_id,
            "trace_id": metadata_payload.get("trace_id") or inbound.metadata.get("trace_id"),
        }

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

        scheduler_turn = str(inbound.metadata.get("execution_source") or "").strip() == "scheduler"
        result = await self._apply_and_publish_event(
            inbound,
            event_type,
            event_payload,
            lease_id=lease_id,
            publish_chat=event_type != EVENT_AGENT_STARTED and not (
                scheduler_turn and event_type == EVENT_AGENT_DONE
            ),
        )
        if scheduler_turn and event_type == EVENT_AGENT_DONE:
            await self._publish_chat_event(
                inbound,
                "scheduled_task.completed",
                {
                    "content": "".join(self._active_result_parts.get(inbound.message_id, [])),
                    "task_id": str(inbound.metadata.get("task_id") or ""),
                    "run_id": str(inbound.metadata.get("run_id") or ""),
                },
            )
        if result.action == ACTION_DISPATCH and result.dispatch_command is not None:
            next_message = self._store.get_message(result.dispatch_command.message_id)
            if next_message is None:
                return
            next_inbound = self._inbound_from_message(next_message)
            await self._publish_dequeued(next_inbound)
            await self._publish_started(next_inbound)
            await self._start_execution(result.dispatch_command, next_inbound)

    def _message_value(self, message: Any) -> dict[str, Any]:
        """Return decoded Kafka value while remaining compatible with older test doubles."""

        if isinstance(message, KafkaJsonMessage):
            return message.value
        if isinstance(message, tuple):
            return dict(message[1])
        return dict(message.value)

    async def _commit_message(self, message: Any) -> None:
        """Commit a consumed Kafka message after all dependent writes and publishes succeed."""

        commit = getattr(message, "commit", None)
        if commit is None:
            return
        await commit()
        logger.info("gateway.conversation.kafka.commit worker_id=%s", self._worker_id)

    async def _publish_command(
        self,
        command: DispatchCommand,
        inbound: CanonicalInboundMessage,
    ) -> None:
        """Publish one serialized execution command to the command topic."""

        await self._producer.send(
            self._config.conversation.kafka.command_topic,
            key=command.conversation_key.value,
            value={
                "worker_id": self._worker_id,
                "command": {
                    "conversation_key": command.conversation_key.value,
                    "message_id": command.message_id,
                    "message_kind": command.message_kind,
                    "body": command.body,
                    "resume_interrupt_id": command.resume_interrupt_id,
                    "resume_token": command.resume_token,
                },
                "inbound": inbound.to_dict(),
            },
        )

    async def _start_execution(
        self,
        command: DispatchCommand,
        inbound: CanonicalInboundMessage,
    ) -> None:
        """Publish one execution command for the command loop to consume."""

        await self._publish_command(command, inbound)
        self._active_inbounds[inbound.message_id] = inbound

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
        if command.get("resume_interrupt_id"):
            agent_payload["reply_to_interrupt_id"] = command["resume_interrupt_id"]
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
                    await self._publish_chat_event(inbound, "chat.trace", event_payload)
                elif event_name == "reasoning":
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

        position = self._queue_position(inbound)
        await self._publish_chat_event(
            inbound,
            "chat.queued",
            {"queue_position": position},
        )

    async def _publish_positions(self, inbound: CanonicalInboundMessage) -> None:
        """Publish queue position updates for the conversation snapshot."""

        snapshot = self._store.get_snapshot(inbound.to_conversation_message().conversation_key)
        items = []
        for index, message_id in enumerate(snapshot.pending_message_ids, start=1):
            message = self._store.get_message(message_id)
            if message is None:
                continue
            trace_id = str(message.metadata.get("trace_id") or message.upstream_message_id)
            items.append(
                {
                    "message_id": message_id,
                    "trace_id": trace_id,
                    "queue_position": index,
                }
            )
        await self._publish_chat_event(inbound, "queue.position_changed", {"items": items})

    async def _publish_dequeued(self, inbound: CanonicalInboundMessage) -> None:
        """Publish that one queued message has moved into execution."""

        await self._publish_chat_event(inbound, "chat.dequeued", {})

    async def _publish_started(self, inbound: CanonicalInboundMessage) -> None:
        """Publish the start event for one dispatched message."""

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
            payload["kind"] = str(event_payload.get("kind", ""))
            payload["message"] = str(event_payload.get("message", ""))
            payload["group"] = str(event_payload.get("group", ""))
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
        elif event_type == "chat.error":
            payload["message"] = self._public_error_message()
        elif event_type == "chat.queued":
            payload["queue_position"] = int(event_payload.get("queue_position") or 0)
        elif event_type == "queue.position_changed":
            payload["items"] = list(event_payload.get("items") or [])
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
    """Construct and run the production Mongo/Kafka conversation worker."""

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
