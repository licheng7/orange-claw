"""Lifecycle hook runner and default registry builder."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from orange_agent.hooks.builtins import (
    BeforeFinalAnswerHook,
    PostToolUseHook,
    PostTurnHook,
    PreToolUseHook,
    UserPromptSubmitHook,
    default_blocked_hosts,
)
from orange_agent.hooks.contracts import (
    BEFORE_FINAL_ANSWER,
    POST_TOOL_USE,
    POST_TURN,
    PRE_TOOL_USE,
    USER_PROMPT_SUBMIT,
    HookContext,
    HookEventName,
    HookResult,
    LifecycleHook,
)

logger = logging.getLogger("orange_agent")


class HookRunner:
    """Run registered lifecycle hooks with deterministic fail-open error handling."""

    def __init__(
        self,
        hooks: Iterable[LifecycleHook],
        *,
        enabled: bool = True,
        hook_errors_fail_closed: bool = False,
    ) -> None:
        """Index hooks by event and store hook-error policy."""

        self._enabled = enabled
        self._hook_errors_fail_closed = hook_errors_fail_closed
        self._hooks_by_event: dict[HookEventName, list[LifecycleHook]] = {}
        for hook in hooks:
            self._hooks_by_event.setdefault(hook.event, []).append(hook)

    def run(self, context: HookContext) -> HookResult:
        """Run all hooks for one event and merge payload/output decisions."""

        if not self._enabled:
            return HookResult(payload=context.payload)
        payload = dict(context.payload)
        output: Any = None
        metadata: dict[str, Any] = {}
        reason = ""
        message = ""
        for hook in self._hooks_by_event.get(context.event, []):
            hook_context = HookContext(
                event=context.event,
                trace_id=context.trace_id,
                session_id=context.session_id,
                user_id=context.user_id,
                source=context.source,
                payload=payload,
            )
            try:
                result = hook.run(hook_context)
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "agent.hook.failed event=%s hook=%s trace_id=%s session_id=%s",
                    context.event,
                    type(hook).__name__,
                    context.trace_id or "unknown",
                    context.session_id or "unknown",
                )
                if self._hook_errors_fail_closed:
                    return HookResult.deny(
                        reason="hook_error",
                        message=f"Hook 执行失败：{type(exc).__name__}",
                    )
                continue
            if result.metadata:
                metadata[type(hook).__name__] = result.metadata
            if result.reason:
                reason = result.reason
            if result.message:
                message = result.message
            if result.payload is not None:
                payload.update(result.payload)
            if result.output is not None:
                output = result.output
                payload["output"] = output
            if not result.allow:
                return HookResult(
                    allow=False,
                    reason=reason,
                    message=message,
                    payload=payload,
                    output=output,
                    metadata=metadata,
                )
        return HookResult(
            allow=True,
            reason=reason,
            message=message,
            payload=payload,
            output=output,
            metadata=metadata,
        )

    async def arun(self, context: HookContext) -> HookResult:
        """Asynchronously run hooks that currently execute synchronously."""

        return self.run(context)


def build_default_hook_runner(config: Any) -> HookRunner:
    """Build the built-in hook registry from Agent hook configuration."""

    blocked_hosts = set(getattr(config, "pre_tool_blocked_hosts", None) or [])
    if getattr(config, "pre_tool_block_local_urls", True):
        blocked_hosts.update(default_blocked_hosts())
    hooks: list[LifecycleHook] = [
        UserPromptSubmitHook(
            enabled=bool(getattr(config, "user_prompt_submit_enabled", True)),
            max_chars=getattr(config, "max_user_prompt_chars", None),
            sensitive_block_enabled=bool(
                getattr(config, "sensitive_prompt_block_enabled", False)
            ),
        ),
        PreToolUseHook(
            enabled=bool(getattr(config, "pre_tool_use_enabled", True)),
            blocked_tool_names=set(getattr(config, "pre_tool_blocked_tool_names", []) or []),
            blocked_hosts=blocked_hosts,
        ),
        PostToolUseHook(
            enabled=bool(getattr(config, "post_tool_use_enabled", True)),
            max_chars=getattr(config, "post_tool_output_max_chars", None),
        ),
        BeforeFinalAnswerHook(
            enabled=bool(getattr(config, "before_final_answer_enabled", True)),
        ),
        PostTurnHook(enabled=bool(getattr(config, "post_turn_enabled", True))),
    ]
    return HookRunner(
        hooks,
        enabled=bool(getattr(config, "enabled", True)),
        hook_errors_fail_closed=bool(getattr(config, "hook_errors_fail_closed", False)),
    )


def context_from_metadata(
    *,
    event: HookEventName,
    metadata: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
) -> HookContext:
    """Build a hook context from request/runtime metadata dictionaries."""

    metadata = metadata or {}
    return HookContext(
        event=event,
        trace_id=str(metadata.get("trace_id") or ""),
        session_id=str(metadata.get("session_id") or ""),
        user_id=str(metadata.get("user_id") or ""),
        source=str(metadata.get("source") or ""),
        payload=dict(payload or {}),
    )


__all__ = [
    "BEFORE_FINAL_ANSWER",
    "POST_TOOL_USE",
    "POST_TURN",
    "PRE_TOOL_USE",
    "USER_PROMPT_SUBMIT",
    "HookRunner",
    "build_default_hook_runner",
    "context_from_metadata",
]
