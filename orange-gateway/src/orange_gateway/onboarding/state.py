"""State transition helpers for deterministic onboarding answers."""

from __future__ import annotations

from typing import Any

from orange_gateway.onboarding.replies import is_final_confirmation_step
from orange_gateway.onboarding.steps import OnboardingStep, next_step_after, step_for_name

DEFAULT_MARKERS = {"", "默认", "default"}


def normalize_reply(step: OnboardingStep, content: str) -> str:
    """Normalize an onboarding answer and apply deterministic defaults."""

    value = content.strip()
    if step.default is not None and value.lower() in DEFAULT_MARKERS:
        return step.default
    return value or "未提供"


def apply_reply(
    *,
    onboarding_data: dict[str, Any],
    step_name: str,
    content: str,
) -> tuple[dict[str, Any], OnboardingStep | None]:
    """Apply one onboarding reply and return updated data plus the next step."""

    step = step_for_name(step_name)
    updated = dict(onboarding_data)
    if step.key is not None:
        updated[step.key] = normalize_reply(step, content)
    next_step = next_step_after(step.name)
    if next_step is None or is_final_confirmation_step(next_step.name):
        updated["user_address"] = user_address(updated)
    return updated, next_step


def user_address(onboarding_data: dict[str, Any]) -> str:
    """Choose the assistant's deterministic address for the user."""

    identity = str(onboarding_data.get("assistant_identity") or "智能助手").strip()
    user_name = str(onboarding_data.get("user_name") or "用户").strip()
    if "员工" in identity:
        return "老板/BOSS"
    if "兄弟" in identity:
        return "老铁"
    if identity == "智能助手":
        return "主人"
    return user_name or "用户"
