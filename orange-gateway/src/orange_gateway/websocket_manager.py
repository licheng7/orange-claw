"""WebSocket connection registry for Gateway session-scoped pushes."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("orange_gateway")


class ConnectionManager:
    """Track active Gateway WebSocket clients by user and session."""

    def __init__(self) -> None:
        """Initialize empty connection indexes protected by one async lock."""

        self._connections: dict[tuple[str, str], set[WebSocket]] = {}
        self._websocket_keys: dict[WebSocket, tuple[str, str]] = {}
        self._session_timezones: dict[tuple[str, str], str] = {}
        self._lock = asyncio.Lock()

    async def register(
        self,
        user_id: str,
        session_id: str,
        websocket: WebSocket,
    ) -> tuple[str, str] | None:
        """Register one WebSocket and return any previous session made empty."""

        key = (user_id.strip(), session_id.strip())
        async with self._lock:
            previous_key = self._websocket_keys.get(websocket)
            removed_key = self._remove_websocket_locked(
                websocket,
                clear_timezone=previous_key != key,
            )
            released_key = removed_key if previous_key != key else None
            self._connections.setdefault(key, set()).add(websocket)
            self._websocket_keys[websocket] = key
        logger.info(
            "gateway.websocket.register user_id=%s session_id=%s",
            key[0],
            key[1],
        )
        return released_key

    async def unregister(
        self,
        user_id: str,
        session_id: str,
        websocket: WebSocket,
    ) -> None:
        """Remove one WebSocket from the requested user/session registry."""

        key = (user_id.strip(), session_id.strip())
        async with self._lock:
            sockets = self._connections.get(key)
            if sockets is not None:
                sockets.discard(websocket)
                if not sockets:
                    self._connections.pop(key, None)
                    self._session_timezones.pop(key, None)
            if self._websocket_keys.get(websocket) == key:
                self._websocket_keys.pop(websocket, None)

    async def unregister_websocket(self, websocket: WebSocket) -> tuple[str, str] | None:
        """Remove one WebSocket and return the session key if its last socket vanished."""

        async with self._lock:
            return self._remove_websocket_locked(websocket)

    async def set_session_timezone(
        self,
        *,
        user_id: str,
        session_id: str,
        timezone: str,
    ) -> None:
        """Remember the latest non-empty timezone for one active session."""

        key = (user_id.strip(), session_id.strip())
        normalized_timezone = timezone.strip()
        if not normalized_timezone:
            return
        async with self._lock:
            if key not in self._connections:
                return
            self._session_timezones[key] = normalized_timezone

    async def get_session_timezone(
        self,
        *,
        user_id: str,
        session_id: str,
        default_timezone: str = "UTC",
    ) -> str:
        """Return the remembered timezone for a session or a caller default."""

        key = (user_id.strip(), session_id.strip())
        async with self._lock:
            return self._session_timezones.get(key, default_timezone)

    async def send_to_session(
        self,
        *,
        user_id: str,
        session_id: str,
        payload: dict[str, Any],
    ) -> int:
        """Send one JSON payload to every online WebSocket for a user session."""

        key = (user_id.strip(), session_id.strip())
        async with self._lock:
            targets = list(self._connections.get(key, set()))

        if not targets:
            return 0

        async def _send_one(websocket: WebSocket) -> bool:
            """Send to one socket; return True on success, False if it is stale."""

            try:
                await websocket.send_json(payload)
                return True
            except Exception:  # noqa: BLE001 - any send failure means this socket is stale.
                logger.exception(
                    "gateway.websocket.push_failed user_id=%s session_id=%s type=%s",
                    key[0],
                    key[1],
                    payload.get("type", "unknown"),
                )
                return False

        # Fan out concurrently so one slow client cannot delay delivery to others.
        results = await asyncio.gather(*(_send_one(ws) for ws in targets))
        sent_count = sum(1 for ok in results if ok)
        stale_websockets = [ws for ws, ok in zip(targets, results, strict=True) if not ok]

        if stale_websockets:
            async with self._lock:
                for websocket in stale_websockets:
                    self._remove_websocket_locked(websocket)
        return sent_count

    async def count(self, *, user_id: str, session_id: str) -> int:
        """Return the number of active WebSockets registered for one session."""

        key = (user_id.strip(), session_id.strip())
        async with self._lock:
            return len(self._connections.get(key, set()))

    async def active_sessions(self) -> list[tuple[str, str]]:
        """Return a stable snapshot of user/session pairs with online WebSockets."""

        async with self._lock:
            return [
                (user_id, session_id)
                for (user_id, session_id), sockets in self._connections.items()
                if sockets
            ]

    def _remove_websocket_locked(
        self,
        websocket: WebSocket,
        *,
        clear_timezone: bool = True,
    ) -> tuple[str, str] | None:
        """Remove a WebSocket while locked and report a newly empty session key."""

        key = self._websocket_keys.pop(websocket, None)
        if key is None:
            return None
        sockets = self._connections.get(key)
        if sockets is None:
            return None
        sockets.discard(websocket)
        if not sockets:
            self._connections.pop(key, None)
            if clear_timezone:
                self._session_timezones.pop(key, None)
            return key
        return None
