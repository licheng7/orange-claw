"""Deterministic first-login onboarding step definitions."""

from __future__ import annotations

from dataclasses import dataclass

WELCOME_MESSAGE = (
    "[hello,我是你的智能助手🍊小橘子] 我可以陪你做对话协助、任务拆解、工具调用、"
    "记忆偏好沉淀和持续协作。我们先做一次很短的初始化。"
)
START_CONFIRMATION_STEP = "start_confirmation"
FINAL_CONFIRMATION_STEP = "final_confirmation"
FINAL_CONFIRMATION_FIELDS = (
    "assistant_name",
    "thinking_style",
    "speaking_style",
    "assistant_identity",
    "user_name",
    "user_occupation",
    "gender_preference",
    "user_address",
)


@dataclass(frozen=True)
class OnboardingStep:
    """One deterministic onboarding question and its storage behavior."""

    name: str
    key: str | None
    message: str
    kind: str = "question"
    default: str | None = None
    skippable: bool = True


ONBOARDING_STEPS = (
    OnboardingStep(
        name="greeting",
        key=None,
        message="先和我打个招呼，确认终端和网关连通。",
        skippable=False,
    ),
    OnboardingStep(
        name=START_CONFIRMATION_STEP,
        key=None,
        message="现在让我们相互认识下吧。回复 yes 开始，也可以回复 skip 跳过。",
    ),
    OnboardingStep(
        name="assistant_name",
        key="assistant_name",
        message="[现在,让我们互相认识下:]\n连通性测试通过。你希望我叫什么名字？输入“默认”则使用“小橘子”。",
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
        message="你的性别是什么？也可以填“不透露”。",
    ),
    OnboardingStep(
        name=FINAL_CONFIRMATION_STEP,
        key=None,
        message="",
        skippable=False,
    ),
)

_STEP_BY_NAME = {step.name: step for step in ONBOARDING_STEPS}
_STEP_INDEX_BY_NAME = {step.name: index for index, step in enumerate(ONBOARDING_STEPS)}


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
