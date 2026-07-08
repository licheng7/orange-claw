"""Typed lifecycle hook contracts for Orange Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

HookEventName = Literal[
    "user_prompt_submit",
    "pre_tool_use",
    "post_tool_use",
    "before_final_answer",
    "post_turn",
]

USER_PROMPT_SUBMIT = "user_prompt_submit"
PRE_TOOL_USE = "pre_tool_use"
POST_TOOL_USE = "post_tool_use"
BEFORE_FINAL_ANSWER = "before_final_answer"
POST_TURN = "post_turn"


@dataclass(slots=True)
class HookContext:
    """Runtime context passed to one lifecycle hook invocation."""

    event: HookEventName
    trace_id: str = ""
    session_id: str = ""
    user_id: str = ""
    source: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class HookResult:
    """Normalized lifecycle hook decision returned to the caller."""

    allow: bool = True
    reason: str = ""
    message: str = ""
    payload: dict[str, Any] | None = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def deny(cls, *, reason: str, message: str = "") -> HookResult:
        """Return a fail-closed hook decision with an optional user-safe message."""

        return cls(allow=False, reason=reason, message=message)

    @classmethod
    def rewrite_payload(cls, payload: dict[str, Any], *, reason: str = "") -> HookResult:
        """Return an allow decision that replaces or augments the event payload."""

        return cls(allow=True, reason=reason, payload=payload)

    @classmethod
    def replace_output(cls, output: Any, *, reason: str = "") -> HookResult:
        """Return an allow decision that replaces a post-hook output object."""

        return cls(allow=True, reason=reason, output=output)


class LifecycleHook(Protocol):
    """Protocol implemented by synchronous Orange lifecycle hooks."""

    event: HookEventName

    def run(self, context: HookContext) -> HookResult:
        """Inspect one event context and return a normalized hook decision."""
