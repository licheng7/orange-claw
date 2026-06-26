"""Centralized prompts for onboarding memory normalization."""

from __future__ import annotations

import json

from orange_agent.prompts.types import PromptKind, PromptSpec


def render_onboarding_normalization_prompt(
    onboarding_data: dict[str, str],
    *,
    fields: tuple[str, ...],
    context_window: int,
) -> PromptSpec:
    """渲染受上下文窗口限制的严格 JSON 清理提示。"""

    payload = json.dumps(onboarding_data, ensure_ascii=False, sort_keys=True)
    text = (
        "你要在长期记忆存储前清理首次登录的 onboarding 答案。\n"
        "只返回一个 JSON 对象。允许的键必须正好是："
        f"{', '.join(fields)}。\n"
        "规则：\n"
        "- 修正明显错别字、空格问题和重复填充。\n"
        "- 去掉口语填充词和无意义噪声。\n"
        "- 只提取中文对话包装里的核心值。例如，“你叫橘橘橘”和“叫你橘橘橘”都整理成“橘橘橘”；“我的名字是李雷”整理成“李雷”。\n"
        "- 当用户的明确意图和措辞有意义时，要保留。\n"
        "- 不要推断缺失事实，也不要新增字段。\n"
        "- 对于含义是“随便”、“都可以”、“不知道”、“跳过”或无效的回答，省略该字段或把它设为空字符串。\n"
        "- 不要包含 content_preferences 或未知键。\n\n"
        f"原始 onboarding JSON:\n{payload}"
    )
    return PromptSpec(
        id="onboarding.normalization",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.onboarding_memory.OnboardingDataNormalizer.normalize",
        purpose="Clean first-login onboarding answers before identity memory storage.",
        output_contract=f"JSON object with only allowed keys: {', '.join(fields)}.",
        text=text[:context_window],
    )
