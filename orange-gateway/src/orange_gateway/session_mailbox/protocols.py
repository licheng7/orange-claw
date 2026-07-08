"""Protocols describing the session mailbox storage boundary."""

from __future__ import annotations

from typing import Protocol

from orange_gateway.session_mailbox.models import (
    SessionMail,
    SessionMailboxAckRequest,
    SessionMailboxAckResponse,
    SessionMailboxSendStatus,
)


class SessionMailboxStore(Protocol):
    """Expose mailbox owner and queue operations used by routes and lifecycle code."""

    async def activate(self, *, user_id: str, session_id: str) -> None:
        """Create or refresh this process owner lease for one online session."""

    async def refresh(self, *, user_id: str, session_id: str) -> bool:
        """Refresh this process owner lease and report whether it still matched."""

    async def has_owner(self, *, user_id: str, session_id: str) -> bool:
        """Return whether at least one live owner lease exists for a session."""

    async def send(self, mail: SessionMail) -> SessionMailboxSendStatus:
        """Append one message when the recipient mailbox is active and has space."""

    async def receive(
        self,
        *,
        user_id: str,
        session_id: str,
        max_count: int,
        timeout_seconds: float,
    ) -> list[SessionMail]:
        """Receive a bounded FIFO batch for one active session mailbox."""

    async def ack(self, request: SessionMailboxAckRequest) -> SessionMailboxAckResponse:
        """Acknowledge one or more claimed mailbox messages."""

    async def release(self, *, user_id: str, session_id: str) -> int:
        """Release this process owner lease and return discarded queue count."""

    async def cleanup_expired_owner(self, *, user_id: str, session_id: str) -> int:
        """Remove stale owner indexes and orphaned queue data for one session."""

    async def close(self) -> None:
        """Close any resources held by the mailbox store."""
