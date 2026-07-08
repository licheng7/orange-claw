"""Gateway-owned slash command handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GatewayCommandResult:
    """Result of handling a gateway command before agent forwarding."""

    handled: bool
    event: dict[str, Any] | None = None
    invalidated_session_ids: tuple[str, ...] = ()


def _new_session_parts(result: Any) -> tuple[str, tuple[str, ...]]:
    """Return a session ID and invalidated sessions from old or new store results."""

    if hasattr(result, "session_id"):
        session_id = str(result.session_id)
        invalidated = getattr(result, "invalidated_session_ids", None) or ()
        return session_id, tuple(str(value) for value in invalidated)
    if isinstance(result, dict):
        session_id = str(result.get("session_id", ""))
        invalidated = result.get("invalidated_session_ids") or ()
        return session_id, tuple(str(value) for value in invalidated)
    return str(result), ()


def handle_gateway_command(
    *,
    content: str,
    user_id: str,
    terminal_info: dict[str, Any],
    session_store: Any,
) -> GatewayCommandResult:
    """Handle gateway remote commands and return the WebSocket event to emit."""

    command = content.split(maxsplit=1)[0].lower()
    if command != "/new-session":
        return GatewayCommandResult(handled=False)

    create_result = session_store.create_new_session(
        user_id=user_id,
        terminal_info=terminal_info,
    )
    session_id, invalidated_session_ids = _new_session_parts(create_result)
    return GatewayCommandResult(
        handled=True,
        invalidated_session_ids=invalidated_session_ids,
        event={
            "type": "session.created",
            "session_id": session_id,
            "user_id": user_id,
        },
    )
