"""Pydantic models for Gateway session mailbox messages and API payloads."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

NORMAL_MESSAGE_TYPE = "normal"
ERROR_NOTIFICATION_MESSAGE_TYPE = "error_notification"
SessionMailType = Literal["normal", "error_notification"]
MAILBOX_SEND_DELIVERED = "delivered"
MAILBOX_SEND_RECIPIENT_INACTIVE = "recipient_inactive"
MAILBOX_SEND_RECIPIENT_QUEUE_FULL = "recipient_queue_full"
SessionMailboxSendStatus = Literal[
    "delivered",
    "recipient_inactive",
    "recipient_queue_full",
]


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp for mailbox payloads."""

    return datetime.now(UTC)


def _strip_required(value: str) -> str:
    """Trim a required string and reject empty values."""

    value = value.strip()
    if not value:
        raise ValueError("Value must not be empty.")
    return value


class SessionMail(BaseModel):
    """One structured FIFO mailbox message addressed to a Gateway session."""

    message_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    sender_user_id: str = Field(min_length=1)
    sender_session_id: str = Field(min_length=1)
    recipient_user_id: str = Field(min_length=1)
    recipient_session_id: str = Field(min_length=1)
    sent_at: datetime = Field(default_factory=_utc_now)
    body: dict[str, Any] = Field(default_factory=dict)
    need_reply: bool = False
    reference_message_ids: list[str] = Field(default_factory=list)
    message_type: SessionMailType = NORMAL_MESSAGE_TYPE
    claim_token: str | None = Field(default=None)

    @field_validator(
        "message_id",
        "sender_user_id",
        "sender_session_id",
        "recipient_user_id",
        "recipient_session_id",
    )
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Normalize required identity fields before storing or delivering mail."""

        return _strip_required(value)

    @field_validator("reference_message_ids")
    @classmethod
    def _validate_reference_message_ids(cls, value: list[str]) -> list[str]:
        """Trim reference IDs and reject blank entries."""

        references: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("reference_message_ids must contain strings.")
            references.append(_strip_required(item))
        return references

    @field_validator("claim_token")
    @classmethod
    def _validate_claim_token(cls, value: str | None) -> str | None:
        """Normalize optional claim tokens returned by mailbox receive calls."""

        if value is None:
            return None
        return _strip_required(value)


class SessionMailboxSendRequest(BaseModel):
    """Request body for sending one mailbox message through the Gateway."""

    sender_user_id: str = Field(min_length=1)
    sender_session_id: str = Field(min_length=1)
    recipient_user_id: str = Field(min_length=1)
    recipient_session_id: str = Field(min_length=1)
    body: dict[str, Any] = Field(default_factory=dict)
    need_reply: bool = False
    reference_message_ids: list[str] = Field(default_factory=list)
    message_type: SessionMailType = NORMAL_MESSAGE_TYPE

    @field_validator(
        "sender_user_id",
        "sender_session_id",
        "recipient_user_id",
        "recipient_session_id",
    )
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Normalize sender and recipient identity fields for route handlers."""

        return _strip_required(value)

    @field_validator("reference_message_ids")
    @classmethod
    def _validate_reference_message_ids(cls, value: list[str]) -> list[str]:
        """Trim reference IDs and reject blank entries."""

        references: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("reference_message_ids must contain strings.")
            references.append(_strip_required(item))
        return references

    def to_mail(self) -> SessionMail:
        """Build the stored SessionMail object from the send request fields."""

        return SessionMail(**self.model_dump())


class SessionMailboxSendResponse(BaseModel):
    """Response body returned after a mailbox send attempt."""

    status: str
    message_id: str | None = None
    notification_message_id: str | None = None
    detail: str = ""


class SessionMailboxReceiveRequest(BaseModel):
    """Request body for blocking receive from one Gateway session mailbox."""

    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    max_count: int = Field(default=1, ge=1)
    timeout_seconds: float = Field(default=0.0, ge=0)

    @field_validator("user_id", "session_id")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Normalize the mailbox owner identity fields used for receiving."""

        return _strip_required(value)


class SessionMailboxReceiveResponse(BaseModel):
    """Response body containing a bounded batch of claimed mailbox messages."""

    messages: list[SessionMail] = Field(default_factory=list)


class SessionMailboxAckRequest(BaseModel):
    """Request body for acknowledging previously claimed mailbox messages."""

    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    claim_tokens: list[str] = Field(default_factory=list)

    @field_validator("user_id", "session_id")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Normalize the mailbox owner identity fields used for acknowledgements."""

        return _strip_required(value)

    @field_validator("claim_tokens")
    @classmethod
    def _validate_claim_tokens(cls, value: list[str]) -> list[str]:
        """Trim claim tokens and reject blank entries."""

        tokens: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("claim_tokens must contain strings.")
            tokens.append(_strip_required(item))
        return tokens


class SessionMailboxAckResponse(BaseModel):
    """Response body returned after acknowledging claimed mailbox messages."""

    acked_count: int = Field(default=0, ge=0)
