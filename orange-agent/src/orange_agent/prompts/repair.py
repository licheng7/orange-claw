"""Shared JSON repair prompts for non-agent LLM task calls."""

from __future__ import annotations

import json
from typing import Any

from orange_agent.prompts.types import PromptKind, PromptSpec


def render_json_repair_prompt(
    *,
    original_prompt: str | None,
    messages: list[dict[str, Any]] | None,
    invalid_response: str,
    response_limit: int,
) -> PromptSpec:
    """渲染仅用于修复无效 JSON 的提示。"""

    capped_response = invalid_response[:response_limit]
    if len(invalid_response) > response_limit:
        capped_response += "\n...[truncated]"
    original_instruction = original_prompt or _messages_text(messages)
    return PromptSpec(
        id="repair.json",
        version="1.0",
        kind=PromptKind.REPAIR,
        used_by="orange_agent.llm_tasks.runner.LlmTaskRunner",
        purpose="Repair a non-empty invalid model response into the original JSON shape.",
        output_contract="A single valid JSON object matching the original requested shape.",
        text=(
            "上一轮响应不是有效 JSON。只返回一个与原始请求形状一致的有效 JSON 对象。"
            "不要添加解释、Markdown 或代码块。\n\n"
            "原始指令：\n"
            f"{original_instruction}\n\n"
            "Invalid response:\n"
            f"{capped_response}\n\n"
            "无效响应：\n"
            f"{capped_response}"
        ),
    )


def _messages_text(messages: list[dict[str, Any]] | None) -> str:
    """将聊天消息序列化为 JSON 修复上下文文本。"""

    if not messages:
        return ""
    return json.dumps(messages, ensure_ascii=False)
