"""Service layer for session mailbox send and receive workflows."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from orange_gateway.session_mailbox.models import (
    ERROR_NOTIFICATION_MESSAGE_TYPE,
    MAILBOX_SEND_DELIVERED,
    MAILBOX_SEND_RECIPIENT_INACTIVE,
    MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
    SessionMail,
    SessionMailboxReceiveRequest,
    SessionMailboxReceiveResponse,
    SessionMailboxSendRequest,
    SessionMailboxSendResponse,
)
from orange_gateway.session_mailbox.protocols import SessionMailboxStore
from orange_gateway.session_store import ACTIVE_SESSION_STATUS

logger = logging.getLogger("orange_gateway.session_mailbox")


class SessionMailboxError(RuntimeError):
    """Base class for service errors that routes map to HTTP responses."""


class SessionMailboxInactiveSenderError(SessionMailboxError):
    """Raised when the sender session is not active in Mongo and Redis."""


class SessionMailboxInactiveReceiverError(SessionMailboxError):
    """Raised when a receive request targets an inactive session mailbox."""


class SessionMailboxNotificationUnavailableError(SessionMailboxError):
    """Raised when the sender cannot receive a delivery failure notification."""


class SessionMailboxMessageTooLargeError(SessionMailboxError):
    """Raised when one serialized mailbox message exceeds the configured byte cap."""

    def __init__(self, *, actual_bytes: int, max_bytes: int) -> None:
        """Store measured and allowed message sizes for HTTP error details."""

        super().__init__("Mailbox message is too large.")
        self.actual_bytes = actual_bytes
        self.max_bytes = max_bytes


class SessionMailboxReceiveBusyError(SessionMailboxError):
    """Raised when receive long-poll concurrency is already at its configured cap."""


class SessionMailboxService:
    """Coordinate active-session checks, delivery, notifications, and receive limits."""

    def __init__(
        self,
        *,
        mailbox_store: SessionMailboxStore,
        session_store_provider: Callable[[], Any],
        receive_max_count: int,
        receive_max_timeout_seconds: float,
        receive_max_concurrency: int,
        message_max_bytes: int,
    ) -> None:
        """Store mailbox dependencies and validate service-level limits."""

        if receive_max_count < 1:
            raise ValueError("receive_max_count must be at least 1.")
        if receive_max_timeout_seconds < 0:
            raise ValueError("receive_max_timeout_seconds must be at least 0.")
        if receive_max_concurrency < 1:
            raise ValueError("receive_max_concurrency must be at least 1.")
        if message_max_bytes < 1:
            raise ValueError("message_max_bytes must be at least 1.")
        self._mailbox_store = mailbox_store
        self._session_store_provider = session_store_provider
        self._receive_max_count = receive_max_count
        self._receive_max_timeout_seconds = receive_max_timeout_seconds
        self._receive_max_concurrency = receive_max_concurrency
        self._message_max_bytes = message_max_bytes
        self._receive_lock = asyncio.Lock()
        self._receive_active_count = 0

    async def send(self, request: SessionMailboxSendRequest) -> SessionMailboxSendResponse:
        """Send one mailbox message or notify the sender about delivery failure."""

        mail = request.to_mail()
        actual_bytes = len(mail.model_dump_json().encode("utf-8"))
        if actual_bytes > self._message_max_bytes:
            logger.warning(
                "gateway.session_mailbox.message_too_large sender_user_id=%s "
                "sender_session_id=%s recipient_user_id=%s recipient_session_id=%s "
                "actual_bytes=%s max_bytes=%s",
                request.sender_user_id,
                request.sender_session_id,
                request.recipient_user_id,
                request.recipient_session_id,
                actual_bytes,
                self._message_max_bytes,
            )
            raise SessionMailboxMessageTooLargeError(
                actual_bytes=actual_bytes,
                max_bytes=self._message_max_bytes,
            )

        sender_started_at = time.perf_counter()
        sender_active = await self._is_session_active(
            user_id=request.sender_user_id,
            session_id=request.sender_session_id,
        )
        sender_check_ms = self._elapsed_ms(sender_started_at)
        if not sender_active:
            logger.warning(
                "gateway.session_mailbox.sender_inactive user_id=%s session_id=%s "
                "sender_check_ms=%s",
                request.sender_user_id,
                request.sender_session_id,
                sender_check_ms,
            )
            raise SessionMailboxInactiveSenderError("Sender session is not active.")

        recipient_started_at = time.perf_counter()
        recipient_active = await self._is_session_active(
            user_id=request.recipient_user_id,
            session_id=request.recipient_session_id,
        )
        recipient_check_ms = self._elapsed_ms(recipient_started_at)
        if not recipient_active:
            notification = await self._send_error_notification(
                request=request,
                reason="recipient_inactive",
                detail="Recipient session is not active.",
            )
            self._log_send_result(
                request=request,
                sender_check_ms=sender_check_ms,
                recipient_check_ms=recipient_check_ms,
                redis_send_ms=0,
                final_status="error_notified",
                send_status=MAILBOX_SEND_RECIPIENT_INACTIVE,
            )
            return SessionMailboxSendResponse(
                status="error_notified",
                notification_message_id=notification.message_id,
                detail="Recipient session is not active.",
            )

        redis_started_at = time.perf_counter()
        try:
            send_status = await self._mailbox_store.send(mail)
        except Exception as exc:
            redis_send_ms = self._elapsed_ms(redis_started_at)
            logger.exception(
                "gateway.session_mailbox.send_failed sender_user_id=%s sender_session_id=%s "
                "recipient_user_id=%s recipient_session_id=%s redis_send_ms=%s",
                request.sender_user_id,
                request.sender_session_id,
                request.recipient_user_id,
                request.recipient_session_id,
                redis_send_ms,
            )
            notification = await self._send_error_notification(
                request=request,
                reason="delivery_failed",
                detail=type(exc).__name__,
            )
            self._log_send_result(
                request=request,
                sender_check_ms=sender_check_ms,
                recipient_check_ms=recipient_check_ms,
                redis_send_ms=redis_send_ms,
                final_status="error_notified",
                send_status="delivery_failed",
            )
            return SessionMailboxSendResponse(
                status="error_notified",
                notification_message_id=notification.message_id,
                detail="Delivery failed.",
            )
        redis_send_ms = self._elapsed_ms(redis_started_at)
        if send_status == MAILBOX_SEND_DELIVERED:
            self._log_send_result(
                request=request,
                sender_check_ms=sender_check_ms,
                recipient_check_ms=recipient_check_ms,
                redis_send_ms=redis_send_ms,
                final_status="delivered",
                send_status=send_status,
            )
            return SessionMailboxSendResponse(status="delivered", message_id=mail.message_id)
        return await self._status_to_notification_response(
            request=request,
            send_status=send_status,
            sender_check_ms=sender_check_ms,
            recipient_check_ms=recipient_check_ms,
            redis_send_ms=redis_send_ms,
        )

    async def receive(
        self,
        request: SessionMailboxReceiveRequest,
    ) -> SessionMailboxReceiveResponse:
        """Receive mail for an active session while enforcing the long-poll limit."""

        if not await self._is_session_active(
            user_id=request.user_id,
            session_id=request.session_id,
        ):
            raise SessionMailboxInactiveReceiverError("Session is not active.")
        if not await self._enter_receive_slot():
            raise SessionMailboxReceiveBusyError("Too many receive requests.")
        try:
            messages = await self._mailbox_store.receive(
                user_id=request.user_id,
                session_id=request.session_id,
                max_count=min(request.max_count, self._receive_max_count),
                timeout_seconds=min(
                    request.timeout_seconds,
                    self._receive_max_timeout_seconds,
                ),
            )
        finally:
            await self._exit_receive_slot()
        return SessionMailboxReceiveResponse(messages=messages)

    async def _status_to_notification_response(
        self,
        *,
        request: SessionMailboxSendRequest,
        send_status: str,
        sender_check_ms: int,
        recipient_check_ms: int,
        redis_send_ms: int,
    ) -> SessionMailboxSendResponse:
        """Convert non-delivered Redis send statuses into sender notifications."""

        if send_status == MAILBOX_SEND_RECIPIENT_INACTIVE:
            reason = "recipient_inactive"
            detail = "Recipient session is not active."
        elif send_status == MAILBOX_SEND_RECIPIENT_QUEUE_FULL:
            reason = "recipient_queue_full"
            detail = "Recipient mailbox queue is full."
        else:
            reason = "delivery_failed"
            detail = "Delivery failed."
        notification = await self._send_error_notification(
            request=request,
            reason=reason,
            detail=detail,
        )
        self._log_send_result(
            request=request,
            sender_check_ms=sender_check_ms,
            recipient_check_ms=recipient_check_ms,
            redis_send_ms=redis_send_ms,
            final_status="error_notified",
            send_status=send_status,
        )
        return SessionMailboxSendResponse(
            status="error_notified",
            notification_message_id=notification.message_id,
            detail=detail,
        )

    async def _send_error_notification(
        self,
        *,
        request: SessionMailboxSendRequest,
        reason: str,
        detail: str,
    ) -> SessionMail:
        """Send one error notification to the sender mailbox or raise if unavailable."""

        notification = SessionMail(
            sender_user_id="gateway",
            sender_session_id="gateway",
            recipient_user_id=request.sender_user_id,
            recipient_session_id=request.sender_session_id,
            body={
                "reason": reason,
                "detail": detail,
                "recipient_user_id": request.recipient_user_id,
                "recipient_session_id": request.recipient_session_id,
            },
            need_reply=False,
            reference_message_ids=[],
            message_type=ERROR_NOTIFICATION_MESSAGE_TYPE,
        )
        send_status = await self._mailbox_store.send(notification)
        if send_status != MAILBOX_SEND_DELIVERED:
            logger.warning(
                "gateway.session_mailbox.error_notification_unavailable user_id=%s "
                "session_id=%s status=%s",
                request.sender_user_id,
                request.sender_session_id,
                send_status,
            )
            raise SessionMailboxNotificationUnavailableError(
                "Sender mailbox is unavailable."
            )
        return notification

    async def _is_session_active(self, *, user_id: str, session_id: str) -> bool:
        """Return whether Mongo and Redis owner state both mark a session active."""

        session_store = self._session_store_provider()
        mongo_active = await asyncio.to_thread(
            self._is_mongo_session_active,
            session_store,
            user_id=user_id,
            session_id=session_id,
        )
        if not mongo_active:
            return False
        return bool(await self._mailbox_store.has_owner(user_id=user_id, session_id=session_id))

    def _is_mongo_session_active(
        self,
        session_store: Any,
        *,
        user_id: str,
        session_id: str,
    ) -> bool:
        """Return whether the configured session store marks a session active."""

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

    async def _enter_receive_slot(self) -> bool:
        """Try to reserve one receive slot without waiting behind long polls."""

        async with self._receive_lock:
            if self._receive_active_count >= self._receive_max_concurrency:
                return False
            self._receive_active_count += 1
            return True

    async def _exit_receive_slot(self) -> None:
        """Release one receive slot after receive work completes."""

        async with self._receive_lock:
            self._receive_active_count = max(0, self._receive_active_count - 1)

    def _log_send_result(
        self,
        *,
        request: SessionMailboxSendRequest,
        sender_check_ms: int,
        recipient_check_ms: int,
        redis_send_ms: int,
        final_status: str,
        send_status: str,
    ) -> None:
        """Write one structured delivery outcome log with stage timings."""

        logger.info(
            "gateway.session_mailbox.send_result sender_user_id=%s sender_session_id=%s "
            "recipient_user_id=%s recipient_session_id=%s sender_check_ms=%s "
            "recipient_check_ms=%s redis_send_ms=%s send_status=%s final_status=%s",
            request.sender_user_id,
            request.sender_session_id,
            request.recipient_user_id,
            request.recipient_session_id,
            sender_check_ms,
            recipient_check_ms,
            redis_send_ms,
            send_status,
            final_status,
        )

    def _elapsed_ms(self, started_at: float) -> int:
        """Return elapsed milliseconds since a perf-counter timestamp."""

        return max(0, int((time.perf_counter() - started_at) * 1000))
