"""Wire payload builders for onboarding Gateway and Agent messages."""

from __future__ import annotations

from typing import Any

from orange_gateway.onboarding.replies import is_final_confirmation_step
from orange_gateway.onboarding.steps import (
    FINAL_CONFIRMATION_FIELDS,
    WELCOME_MESSAGE,
    OnboardingStep,
)


def ask_payload(
    *,
    onboarding_id: str,
    session_id: str,
    user_id: str,
    step: OnboardingStep,
    onboarding_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Gateway-to-TUI ask payload for one onboarding step."""

    message = step.message
    if is_final_confirmation_step(step.name):
        message = final_confirmation_message(onboarding_data or {})

    return {
        "type": "onboarding.ask",
        "session_id": session_id,
        "user_id": user_id,
        "onboarding_id": onboarding_id,
        "step": step.name,
        "message": _with_skip_hint(message) if step.skippable else message,
        "kind": step.kind,
    }


def started_payload(*, session_id: str, user_id: str, onboarding_id: str) -> dict[str, Any]:
    """Build the Gateway-to-TUI onboarding start payload."""

    return {
        "type": "onboarding.started",
        "session_id": session_id,
        "user_id": user_id,
        "onboarding_id": onboarding_id,
        "message": WELCOME_MESSAGE,
    }


def memory_payload(
    *,
    user_id: str,
    session_id: str,
    onboarding_id: str,
    onboarding_data: dict[str, Any],
) -> dict[str, Any]:
    """Build the Agent structured memory payload for completed onboarding."""

    return {
        "user_id": user_id,
        "session_id": session_id,
        "onboarding_id": onboarding_id,
        "onboarding_data": onboarding_data,
    }


def reply_payload(
    *,
    onboarding_id: str,
    session_id: str,
    user_id: str,
    step: str,
    content: str,
) -> dict[str, Any]:
    """Build a Gateway onboarding reply payload for client submission."""

    return {
        "type": "onboarding.reply",
        "session_id": session_id,
        "user_id": user_id,
        "onboarding_id": onboarding_id,
        "step": step,
        "content": content,
    }


def error_payload(
    *,
    session_id: str,
    user_id: str,
    onboarding_id: str,
    message: str,
) -> dict[str, Any]:
    """Build a Gateway-to-TUI onboarding error payload."""

    return {
        "type": "onboarding.error",
        "session_id": session_id,
        "user_id": user_id,
        "onboarding_id": onboarding_id,
        "message": message,
    }


def completed_payload(
    *,
    session_id: str,
    user_id: str,
    onboarding_id: str,
) -> dict[str, Any]:
    """Build a Gateway-to-TUI onboarding completion payload."""

    return {
        "type": "onboarding.completed",
        "session_id": session_id,
        "user_id": user_id,
        "onboarding_id": onboarding_id,
        "message": "初始化完成，接下来可以正常对话。",
    }


def final_confirmation_message(onboarding_data: dict[str, Any]) -> str:
    """Return the confirmation prompt with all collected onboarding answers."""

    lines = ["已收集到以下信息："]
    for field_name in FINAL_CONFIRMATION_FIELDS:
        value = str(onboarding_data.get(field_name) or "未提供").strip() or "未提供"
        lines.append(f"{field_name}: {value}")
    lines.append("回复 确认/yes/y/确定/是/开始 完成，或回复 放弃/abandon/cancel 放弃。")
    return "\n".join(lines)


def _with_skip_hint(message: str) -> str:
    """Append the skip hint to one onboarding question message."""

    if not message.strip():
        return "输入skip可跳过。"
    if "skip" in message.lower():
        return message
    return f"{message}（输入skip可跳过）"
