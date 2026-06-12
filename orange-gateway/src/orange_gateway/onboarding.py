"""Gateway-owned first-login onboarding flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

WELCOME_MESSAGE = (
    "[hello,我是你的智能助手🍊小橘子] 我可以陪你做对话协助、任务拆解、工具调用、"
    "记忆偏好沉淀和持续协作。我们先做一次很短的初始化。"
)
SKIP_COMMANDS = {"跳过", "skip", "/skip", "/skip-onboarding"}
DEFAULT_MARKERS = {"", "默认", "default"}


@dataclass(frozen=True)
class OnboardingStep:
    """One deterministic onboarding question and its storage behavior."""

    name: str
    key: str | None
    message: str
    kind: str = "question"
    default: str | None = None


ONBOARDING_STEPS = (
    OnboardingStep(
        name="greeting",
        key=None,
        message="先和我打个招呼，确认终端和网关连通。",
    ),
    OnboardingStep(
        name="assistant_name",
        key="assistant_name",
        message="连通性测试通过。你希望我叫什么名字？输入“默认”则使用“小橘子”。",
        default="小橘子",
    ),
    OnboardingStep(
        name="thinking_style",
        key="thinking_style",
        message="你希望我的思考风格是什么？输入“默认”则使用“严谨、先分析再结论”。",
        default="严谨、先分析再结论",
    ),
    OnboardingStep(
        name="speaking_style",
        key="speaking_style",
        message="你希望我的讲话风格是什么？例如：严谨/幽默/古风/二次元/自嘲/怼人。",
    ),
    OnboardingStep(
        name="assistant_identity",
        key="assistant_identity",
        message="你希望我的助手身份是什么？输入“默认”则使用“智能助手”。",
        default="智能助手",
    ),
    OnboardingStep(
        name="user_name",
        key="user_name",
        message="我该怎么称呼你？",
    ),
    OnboardingStep(
        name="user_occupation",
        key="user_occupation",
        message="你的职业是什么？",
    ),
    OnboardingStep(
        name="gender_preference",
        key="gender_preference",
        message="你的性别或称谓偏好是什么？也可以填“不透露”。",
    ),
    OnboardingStep(
        name="content_preferences",
        key="content_preferences",
        message="你喜欢的内容、工作习惯或其他偏好是什么？",
    ),
)

_STEP_BY_NAME = {step.name: step for step in ONBOARDING_STEPS}
_STEP_INDEX_BY_NAME = {step.name: index for index, step in enumerate(ONBOARDING_STEPS)}


def is_skip_reply(content: str) -> bool:
    """Return whether an onboarding reply asks to defer the flow."""

    return content.strip().lower() in SKIP_COMMANDS


def first_step() -> OnboardingStep:
    """Return the first onboarding step."""

    return ONBOARDING_STEPS[0]


def step_for_name(name: str | None) -> OnboardingStep:
    """Return the configured step for a stored name, defaulting to the first step."""

    if name in _STEP_BY_NAME:
        return _STEP_BY_NAME[name]
    return first_step()


def next_step_after(name: str) -> OnboardingStep | None:
    """Return the next onboarding step after the named step, if any."""

    index = _STEP_INDEX_BY_NAME.get(name, 0)
    next_index = index + 1
    if next_index >= len(ONBOARDING_STEPS):
        return None
    return ONBOARDING_STEPS[next_index]


def ask_payload(
    *,
    onboarding_id: str,
    session_id: str,
    user_id: str,
    step: OnboardingStep,
) -> dict[str, Any]:
    """Build the Gateway-to-TUI ask payload for one onboarding step."""

    return {
        "type": "onboarding.ask",
        "session_id": session_id,
        "user_id": user_id,
        "onboarding_id": onboarding_id,
        "step": step.name,
        "message": step.message,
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
    if next_step is None:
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
