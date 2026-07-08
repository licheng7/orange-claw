"""Public lifecycle hook API for Orange Agent."""

from orange_agent.hooks.contracts import (
    BEFORE_FINAL_ANSWER,
    POST_TOOL_USE,
    POST_TURN,
    PRE_TOOL_USE,
    USER_PROMPT_SUBMIT,
    HookContext,
    HookResult,
)
from orange_agent.hooks.runner import HookRunner, build_default_hook_runner

__all__ = [
    "BEFORE_FINAL_ANSWER",
    "POST_TOOL_USE",
    "POST_TURN",
    "PRE_TOOL_USE",
    "USER_PROMPT_SUBMIT",
    "HookContext",
    "HookResult",
    "HookRunner",
    "build_default_hook_runner",
]
