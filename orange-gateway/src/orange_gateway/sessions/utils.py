"""Helper functions for Gateway session persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from orange_gateway.sessions.constants import (
    INPUT_TEXT_EDGE_LIMIT,
    INPUT_TEXT_LIMIT,
    INPUT_TEXT_TRUNCATION_MARKER,
)


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


def _new_session_id() -> str:
    """Return a random session identifier suitable for gateway sessions."""

    return str(uuid4())


def _truncate_input_text(value: str) -> str:
    """Return input audit text with long values shortened by preserving both edges."""

    if len(value) <= INPUT_TEXT_LIMIT:
        return value
    return (
        value[:INPUT_TEXT_EDGE_LIMIT]
        + INPUT_TEXT_TRUNCATION_MARKER
        + value[-INPUT_TEXT_EDGE_LIMIT:]
    )


def _onboarding_id(user_id: str) -> str:
    """Return the stable onboarding interaction identifier for a gateway user."""

    return f"onboarding:{user_id}"
