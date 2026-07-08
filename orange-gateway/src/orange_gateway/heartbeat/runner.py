"""Periodic Gateway heartbeat execution for online WebSocket sessions."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from orange_common import BackgroundTaskManager, get_background_task_manager

from orange_gateway.channel.adapters import WebSocketChannelAdapter
from orange_gateway.heartbeat.store import compact_error_message
from orange_gateway.websocket_manager import ConnectionManager

logger = logging.getLogger("orange_gateway")

HeartbeatPreparer = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class GatewayHeartbeatRunner:
    """Scan online WebSocket sessions and run at most one heartbeat per session."""

    def __init__(
        self,
        *,
        agent_url: str,
        connection_manager: ConnectionManager,
        heartbeat_preparer: HeartbeatPreparer,
        channel_ingress_producer: Any,
        interval_seconds: float,
        heartbeat_run_store: Any | None = None,
        default_channel: str = "tui",
        default_timezone: str = "UTC",
        background_task_manager: BackgroundTaskManager | None = None,
    ) -> None:
        """Store Gateway dependencies and initialize per-session queue tracking."""

        self._agent_url = agent_url
        self._connection_manager = connection_manager
        self._heartbeat_preparer = heartbeat_preparer
        self._channel_ingress_producer = channel_ingress_producer
        self._interval_seconds = interval_seconds
        self._heartbeat_run_store = heartbeat_run_store
        self._default_channel = default_channel.strip() or "tui"
        self._default_timezone = default_timezone
        self._running_sessions: set[tuple[str, str]] = set()
        self._running_lock = asyncio.Lock()
        self._background_task_manager = background_task_manager or get_background_task_manager(
            "orange-gateway.heartbeat-sessions",
            max_concurrency=8,
            logger_name="orange_gateway",
        )

    async def run_forever(self) -> None:
        """Run heartbeat scans until the task is canceled."""

        try:
            while True:
                await self._scan_sessions(await_completion=False)
                await asyncio.sleep(self._interval_seconds)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("gateway.heartbeat.loop_failed")
            raise

    async def run_once(self) -> None:
        """Scan current online sessions and start heartbeat runs for idle sessions."""

        await self._scan_sessions(await_completion=True)

    async def close(self) -> None:
        """Cancel in-flight background heartbeat runs owned by the periodic loop."""

        await self._background_task_manager.close()

    async def _scan_sessions(self, *, await_completion: bool) -> None:
        """Start heartbeat tasks for current sessions and optionally wait for them."""

        sessions = await self._connection_manager.active_sessions()
        if not sessions:
            logger.debug("gateway.heartbeat.no_online_sessions")
            return
        tasks = [
            self._background_task_manager.spawn(
                lambda user_id=user_id, session_id=session_id: self._run_session(
                    user_id=user_id,
                    session_id=session_id,
                ),
                name=f"gateway-heartbeat:{user_id}:{session_id}",
            )
            for user_id, session_id in sessions
        ]
        if await_completion:
            await asyncio.gather(*tasks)

    async def _run_session(self, *, user_id: str, session_id: str) -> None:
        """Run one online session using its latest WebSocket chat timezone."""

        key = (user_id, session_id)
        if not await self._try_mark_running(key):
            logger.info(
                "gateway.heartbeat.skip_running user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return
        if await self._has_running_persistent_run(user_id=user_id, session_id=session_id):
            logger.info(
                "gateway.heartbeat.skip_persistent_running user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            await self._clear_running(key)
            return
        trace_id = f"heartbeat-{uuid.uuid4()}"
        triggered_at = datetime.now(UTC).isoformat()
        timezone = await self._connection_manager.get_session_timezone(
            user_id=user_id,
            session_id=session_id,
            default_timezone=self._default_timezone,
        )
        prepare_request = {
            "user_id": user_id,
            "session_id": session_id,
            "trace_id": trace_id,
            "timezone": timezone,
            "triggered_at": triggered_at,
        }
        await self._create_run(
            run_id=trace_id,
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            timezone=timezone,
            triggered_at=triggered_at,
            prepare_request=prepare_request,
        )
        prepare: dict[str, Any] | None = None
        agent_input = ""
        content = ""
        try:
            prepare = await self._heartbeat_preparer(self._agent_url, prepare_request)
            if not prepare.get("should_run"):
                skipped_reason = str(prepare.get("skipped_reason") or "prepare_skipped")
                logger.info(
                    "gateway.heartbeat.skip_prepare user_id=%s session_id=%s reason=%s",
                    user_id,
                    session_id,
                    skipped_reason,
                )
                await self._complete_skipped(
                    run_id=trace_id,
                    skipped_reason=skipped_reason,
                    prepare_response=prepare,
                    selected_entries=self._selected_entries(prepare),
                )
                return
            agent_input = str(prepare.get("agent_input") or "").strip()
            if not agent_input:
                logger.info(
                    "gateway.heartbeat.skip_empty_input user_id=%s session_id=%s",
                    user_id,
                    session_id,
                )
                await self._complete_skipped(
                    run_id=trace_id,
                    skipped_reason="empty_agent_input",
                    prepare_response=prepare,
                    selected_entries=self._selected_entries(prepare),
                )
                return
            await self._enqueue_heartbeat(
                user_id=user_id,
                session_id=session_id,
                trace_id=trace_id,
                agent_input=agent_input,
                prepare_response=prepare,
                timezone=timezone,
                triggered_at=triggered_at,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(
                "gateway.heartbeat.session_failed user_id=%s session_id=%s trace_id=%s",
                user_id,
                session_id,
                trace_id,
            )
            await self._complete_failure(
                run_id=trace_id,
                error_message=compact_error_message(exc),
                prepare_response=prepare,
                agent_input=agent_input,
                agent_output=content,
                selected_entries=self._selected_entries(prepare),
            )
        finally:
            await self._clear_running(key)

    async def _enqueue_heartbeat(
        self,
        *,
        user_id: str,
        session_id: str,
        trace_id: str,
        agent_input: str,
        prepare_response: dict[str, Any],
        timezone: str,
        triggered_at: str,
    ) -> None:
        """Queue one heartbeat turn through Gateway's Redis conversation ingress."""

        adapter = WebSocketChannelAdapter()
        inbound = adapter.from_agent_payload(
            {
                "user_id": user_id,
                "session_id": session_id,
                "trace_id": trace_id,
                "message": agent_input,
                "source": self._default_channel,
                "timezone": timezone,
                "metadata": {
                    "execution_source": "heartbeat",
                    "heartbeat_run_id": trace_id,
                    "heartbeat_triggered_at": triggered_at,
                    "heartbeat_prepare_response": dict(prepare_response),
                    "heartbeat_agent_input": agent_input,
                    "heartbeat_selected_entries": self._selected_entries(prepare_response),
                    "heartbeat_task_id": f"heartbeat:{user_id}:{session_id}",
                },
            },
            session_id=session_id,
            input_id=trace_id,
        )
        metadata = dict(inbound.metadata)
        agent_payload = dict(metadata.get("agent_payload") or {})
        agent_payload.update(
            {
                "source": "heartbeat",
                "timezone": timezone,
            }
        )
        metadata["agent_payload"] = agent_payload
        queued = replace(inbound, metadata=metadata)
        await self._channel_ingress_producer.send(
            key=queued.conversation_key,
            value=queued.to_dict(),
        )
        logger.info(
            "gateway.heartbeat.queued user_id=%s session_id=%s trace_id=%s key=%s",
            user_id,
            session_id,
            trace_id,
            queued.conversation_key,
        )

    def _selected_entries(self, prepare: dict[str, Any] | None) -> list[Any]:
        """Return selected heartbeat entries from a prepare response if present."""

        if not isinstance(prepare, dict):
            return []
        selected_entries = prepare.get("selected_entries")
        if isinstance(selected_entries, list):
            return list(selected_entries)
        return []

    async def _create_run(self, **kwargs: Any) -> None:
        """Best-effort persist a running heartbeat record without blocking execution."""

        store = self._heartbeat_run_store
        create_run = getattr(store, "create_run", None)
        if create_run is None:
            return
        try:
            await asyncio.to_thread(create_run, **kwargs)
        except Exception:
            logger.exception(
                "gateway.heartbeat.persistence.create_failed run_id=%s",
                kwargs.get("run_id", ""),
            )

    async def _has_running_persistent_run(self, *, user_id: str, session_id: str) -> bool:
        """Return whether durable heartbeat state already has an active run."""

        store = self._heartbeat_run_store
        has_running = getattr(store, "has_running_session", None)
        if has_running is None:
            return False
        try:
            return bool(
                await asyncio.to_thread(
                    has_running,
                    user_id=user_id,
                    session_id=session_id,
                )
            )
        except Exception:
            logger.exception(
                "gateway.heartbeat.persistence.running_check_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return False

    async def _complete_skipped(self, **kwargs: Any) -> None:
        """Best-effort mark a heartbeat record skipped."""

        await self._complete_run("complete_skipped", **kwargs)

    async def _complete_success(self, **kwargs: Any) -> None:
        """Best-effort mark a heartbeat record succeeded."""

        await self._complete_run("complete_success", **kwargs)

    async def _complete_failure(self, **kwargs: Any) -> None:
        """Best-effort mark a heartbeat record failed."""

        await self._complete_run("complete_failure", **kwargs)

    async def _complete_run(self, method_name: str, **kwargs: Any) -> None:
        """Call one terminal persistence method and log failures."""

        store = self._heartbeat_run_store
        complete = getattr(store, method_name, None)
        if complete is None:
            return
        try:
            await asyncio.to_thread(complete, **kwargs)
        except Exception:
            logger.exception(
                "gateway.heartbeat.persistence.%s_failed run_id=%s",
                method_name,
                kwargs.get("run_id", ""),
            )

    async def _try_mark_running(self, key: tuple[str, str]) -> bool:
        """Mark a session as running and return False when it was already active."""

        async with self._running_lock:
            if key in self._running_sessions:
                return False
            self._running_sessions.add(key)
            return True

    async def _clear_running(self, key: tuple[str, str]) -> None:
        """Clear a session's running marker after completion or failure."""

        async with self._running_lock:
            self._running_sessions.discard(key)
