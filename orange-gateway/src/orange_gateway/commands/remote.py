"""Gateway-owned slash command handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GatewayCommandResult:
    """Result of handling a gateway command before agent forwarding."""

    handled: bool
    event: dict[str, Any] | None = None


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

    session_id = session_store.create_new_session(
        user_id=user_id,
        terminal_info=terminal_info,
    )
    return GatewayCommandResult(
        handled=True,
        event={
            "type": "session.created",
            "session_id": session_id,
            "user_id": user_id,
        },
    )
