"""Lifecycle runner that keeps session mailboxes aligned with online sessions."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from orange_gateway.session_mailbox.protocols import SessionMailboxStore
from orange_gateway.session_store import ACTIVE_SESSION_STATUS
from orange_gateway.websocket_manager import ConnectionManager

logger = logging.getLogger("orange_gateway.session_mailbox")


class SessionMailboxLifecycleRunner:
    """Refresh online mailbox owners and release sessions that are no longer active."""

    def __init__(
        self,
        *,
        connection_manager: ConnectionManager,
        mailbox_store: SessionMailboxStore,
        session_store_provider: Any,
        refresh_interval_seconds: float,
        refresh_concurrency: int = 16,
        stats_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Store lifecycle dependencies used by the periodic mailbox scan."""

        self._connection_manager = connection_manager
        self._mailbox_store = mailbox_store
        self._session_store_provider = session_store_provider
        self._refresh_interval_seconds = refresh_interval_seconds
        self._refresh_concurrency = refresh_concurrency
        self._stats_callback = stats_callback
        self.last_stats: dict[str, Any] = {}
        if refresh_interval_seconds <= 0:
            raise ValueError("refresh_interval_seconds must be greater than 0.")
        if refresh_concurrency < 1:
            raise ValueError("refresh_concurrency must be at least 1.")

    async def run_forever(self) -> None:
        """Refresh mailbox owner TTLs until the task is cancelled."""

        while True:
            await self.refresh_once()
            await asyncio.sleep(self._refresh_interval_seconds)

    async def refresh_once(self) -> dict[str, Any]:
        """Concurrently refresh online mailboxes and return one round of stats."""

        started_at = time.perf_counter()
        online_sessions = await self._connection_manager.active_sessions()
        active_session_keys = await asyncio.to_thread(self._load_active_session_keys)
        semaphore = asyncio.Semaphore(self._refresh_concurrency)
        results = await asyncio.gather(
            *[
                self._process_session(
                    user_id=user_id,
                    session_id=session_id,
                    active_session_keys=active_session_keys,
                    semaphore=semaphore,
                )
                for user_id, session_id in online_sessions
            ]
        )
        stats = {
            "total": len(online_sessions),
            "refreshed": sum(1 for result in results if result == "refreshed"),
            "activated": sum(1 for result in results if result == "activated"),
            "released": sum(1 for result in results if result == "released"),
            "failed": sum(1 for result in results if result == "failed"),
            "elapsed_ms": max(0, int((time.perf_counter() - started_at) * 1000)),
        }
        self.last_stats = stats
        logger.info(
            "gateway.session_mailbox.refresh_stats total=%s refreshed=%s activated=%s "
            "released=%s failed=%s elapsed_ms=%s",
            stats["total"],
            stats["refreshed"],
            stats["activated"],
            stats["released"],
            stats["failed"],
            stats["elapsed_ms"],
        )
        if self._stats_callback is not None:
            self._stats_callback(dict(stats))
        return stats

    async def _process_session(
        self,
        *,
        user_id: str,
        session_id: str,
        active_session_keys: set[tuple[str, str]] | None,
        semaphore: asyncio.Semaphore,
    ) -> str:
        """Refresh, reactivate, or release one online session under concurrency control."""

        async with semaphore:
            try:
                if active_session_keys is None:
                    mongo_active = await asyncio.to_thread(
                        self._is_mongo_session_active,
                        user_id,
                        session_id,
                    )
                else:
                    mongo_active = (user_id, session_id) in active_session_keys
                if not mongo_active:
                    await self._mailbox_store.release(user_id=user_id, session_id=session_id)
                    return "released"
                refreshed = await self._mailbox_store.refresh(
                    user_id=user_id,
                    session_id=session_id,
                )
                if refreshed:
                    return "refreshed"
                if not refreshed and not await self._mailbox_store.has_owner(
                    user_id=user_id,
                    session_id=session_id,
                ):
                    await self._mailbox_store.cleanup_expired_owner(
                        user_id=user_id,
                        session_id=session_id,
                    )
                    await self._mailbox_store.activate(user_id=user_id, session_id=session_id)
                    return "activated"
                return "refreshed"
            except Exception:
                logger.exception(
                    "gateway.session_mailbox.refresh_failed user_id=%s session_id=%s",
                    user_id,
                    session_id,
                )
                return "failed"

    def _load_active_session_keys(self) -> set[tuple[str, str]] | None:
        """Return all active session keys when the session store exposes a bulk API."""

        session_store = self._session_store_provider()
        list_active_sessions = getattr(session_store, "list_active_sessions", None)
        if list_active_sessions is None:
            return None
        return {
            (str(session.get("user_id") or ""), str(session.get("session_id") or ""))
            for session in list_active_sessions()
            if str(session.get("status") or ACTIVE_SESSION_STATUS) == ACTIVE_SESSION_STATUS
        }

    def _is_mongo_session_active(self, user_id: str, session_id: str) -> bool:
        """Return whether Mongo still marks the session active for the user."""

        session_store = self._session_store_provider()
        get_session = getattr(session_store, "get_session", None)
        if get_session is not None:
            document = get_session(session_id=session_id)
            return (
                document is not None
                and str(document.get("user_id") or "") == user_id
                and str(document.get("status") or "") == ACTIVE_SESSION_STATUS
            )
        active_sessions = getattr(session_store, "list_active_sessions", lambda: [])()
        return any(
            str(session.get("user_id") or "") == user_id
            and str(session.get("session_id") or "") == session_id
            for session in active_sessions
        )
