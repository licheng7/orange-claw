"""Reply validation helpers for the Gateway onboarding flow."""

from __future__ import annotations

from orange_gateway.onboarding.steps import (
    FINAL_CONFIRMATION_STEP,
    START_CONFIRMATION_STEP,
    step_for_name,
)

SKIP_COMMANDS = {"跳过", "skip", "/skip", "/skip-onboarding"}
CONFIRM_COMMANDS = {"yes", "y", "确认", "确定", "是", "开始"}
ABANDON_COMMANDS = {"放弃", "abandon", "cancel"}


def is_skip_reply(content: str) -> bool:
    """Return whether an onboarding reply asks to defer the flow."""

    return content.strip().lower() in SKIP_COMMANDS


def is_confirmation_reply(content: str) -> bool:
    """Return whether a reply confirms an onboarding confirmation prompt."""

    return content.strip().lower() in CONFIRM_COMMANDS


def is_abandon_reply(content: str) -> bool:
    """Return whether a reply abandons unconfirmed onboarding answers."""

    return content.strip().lower() in ABANDON_COMMANDS


def is_skippable_reply(step_name: str, content: str) -> bool:
    """Return whether a reply can defer onboarding for the current step."""

    return step_for_name(step_name).skippable and is_skip_reply(content)


def is_start_confirmation_step(step_name: str) -> bool:
    """Return whether the step gates entry into the formal onboarding questions."""

    return step_name == START_CONFIRMATION_STEP


def is_final_confirmation_step(step_name: str) -> bool:
    """Return whether the step asks the user to approve collected answers."""

    return step_name == FINAL_CONFIRMATION_STEP
