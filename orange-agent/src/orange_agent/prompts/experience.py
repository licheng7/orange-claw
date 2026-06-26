"""Centralized prompts for experience lesson memory tasks."""

from __future__ import annotations

import json
from typing import Any

from orange_agent.prompts.types import PromptKind, PromptSpec


def render_experience_lesson_extract_prompt(payload: dict[str, Any]) -> PromptSpec:
    """渲染可复用经验教训的门控抽取提示。"""

    return PromptSpec(
        id="experience.lesson.extract",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.experience.service.ExperienceLessonMemory._extract_lesson",
        purpose="Decide whether a completed turn contains a reusable execution lesson.",
        output_contract=(
            '{"should_store":false,"trigger_type":"none","target_turn_ids":[],"reason":"",'
            '"lesson":{"scenario":"","guidance":"","lesson":"","trigger_reasons":[],"solved":false}}'
        ),
        text=(
            "你在做经验教训抽取门控。只返回一个符合结构化 schema 字段的有效 JSON 对象。\n"
            "先按下面顺序判断，任何一步不满足都要拒绝保存：\n"
            "1. 是否存在明确触发信号；\n"
            "2. 触发信号是否来自当前轮次，或 recent_history 中与本轮同一问题链条直接相关的轮次；\n"
            "3. 当前轮次是否已经成功处理了该问题；\n"
            "4. 是否能沉淀成未来可复用的具体执行经验。\n"
            "经验抽取必须严格围绕本轮 user_message、本轮 agent_output、本轮 runtime_events，"
            "以及 recent_history 中同一问题链条的内容。"
            "recent_history 只能用来确认纠错链、多轮修改链或失败恢复链，不能拿来拼接无关背景。"
            "严禁从无关的长期记忆、跨会话历史、跨主题历史或其他主题上下文中抽取、拼接或推断经验。"
            "如果无法证明与当前轮次强相关，一律设置 should_store=false。\n"
            "只有以下三类触发才考虑保存：\n"
            "1. user_correction：用户明确纠正、质疑、不满、指出错误或遗漏、认为答非所问、"
            "方向不对、结果不符合要求，并且本轮最终回答已经处理了这个纠正。"
            "必须能在 recent_history 中找到同一问题链条里被质疑的轮次。"
            "普通追问、单纯回顾上一轮、没有不满语气的新问题，不算 user_correction。\n"
            "2. user_satisfaction_after_iterations：用户明确表示当前版本正确、可接受、"
            "满意、终于修好，"
            "并且 recent_history 显示同一问题链条经历过失败、修改、返工或不满。"
            "要总结前面绕路点、最后为什么有效。\n"
            "3. self_recovery：runtime_events 明确出现 failure、error、exception、empty result、"
            "retry 等失败信号，"
            "并且本轮通过调整工具、参数、流程、检索策略或回答策略恢复成功。"
            "要总结失败模式和恢复策略。\n"
            "4. successful_pattern：本轮没有明显错误，但成功形成了可复用的执行做法，例如"
            "切换工具、分步处理、先定位再修复、先验证再收敛、或其他明显可重复的操作模式。"
            "这类经验必须具体、可执行、不是普通顺利回答，也不是简单重复用户偏好。\n"
            "下面这些情况一律不保存：普通问答、单轮成功、普通追问、新需求、单纯感谢、"
            "“谢谢”“好的”“继续”等普通反馈、含糊反馈、单纯回顾历史、未恢复成功的失败、"
            "以及必须依赖无关历史才能成立的经验。\n"
            "字段职责如下：scenario 写未来可复用的具体场景；guidance 写下次遇到同类场景该怎么做；"
            "lesson 写本轮触发信号、问题点和最终有效做法；trigger_reasons 只写短标签；"
            "solved 只有在本轮已经成功处理时才为 true；reason 说明命中或拒绝的关键证据。"
            "对于 user_correction，lesson 尽量沉淀：原始用户请求、被质疑的 Agent 回复摘要、"
            "用户质疑点、未来回复策略。"
            "如有不确定，设置 should_store=false、trigger_type=none、target_turn_ids=[]，"
            "并把 lesson 留空。\n"
            "必需响应骨架：\n"
            '{"should_store":false,"trigger_type":"none","target_turn_ids":[],"reason":"",'
            '"lesson":{"scenario":"","guidance":"","lesson":"","trigger_reasons":[],"solved":false}}'
            "\n当 payload 使用中文时，优先用中文生成 lesson。Payload:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_experience_lesson_dedupe_prompt(
    lesson: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> PromptSpec:
    """渲染教训新增与更新二选一去重所需的严格 JSON 提示。"""

    payload = {
        "new_lesson": lesson,
        "candidates": [_candidate_payload(candidate) for candidate in candidates],
    }
    return PromptSpec(
        id="experience.lesson.dedupe",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.experience.service.ExperienceLessonMemory._dedupe_lesson",
        purpose="Decide whether a new lesson should insert or update an existing lesson.",
        output_contract=(
            '{"decision":{"action":"update|insert","id":"candidate-id-or-empty",'
            '"merged_lesson":{"scenario":"...","guidance":"...","lesson":"...",'
            '"trigger_reasons":[]}}}'
        ),
        text=(
            "只返回严格 JSON。判断新的经验教训应该更新某个已有候选，还是作为独立教训插入。"
            "只有在相同用户场景和指导原则在实质上相同的时候才选择 update；否则选择 insert。"
            "更新时，把旧经验和新经验合并成完整、改进后的教训。对于 update，"
            "merged_lesson 必须包含 scenario、guidance、lesson 和 trigger_reasons。"
            'Response shape: {"decision":{"action":"update|insert","id":"candidate-id-or-empty",'
            '"merged_lesson":{"scenario":"...","guidance":"...","lesson":"...",'
            '"trigger_reasons":[]}}}. '
            "Payload:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_experience_error_filter_prompt(
    *,
    user_message: str,
    error_message: str,
    runtime_events: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> PromptSpec:
    """渲染运行时错误教训过滤所需的严格 JSON 提示。"""

    payload = {
        "user_message": user_message,
        "error_message": error_message,
        "runtime_events": runtime_events,
        "candidates": [_candidate_payload(candidate) for candidate in candidates],
    }
    return PromptSpec(
        id="experience.error_filter",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.experience.service.ExperienceLessonMemory._filter_error_lessons",
        purpose="Keep only retrieved lessons useful for recovering from a runtime error.",
        output_contract='{"decision":{"retain_ids":["lesson-id"]}}',
        text=(
            "只返回严格 JSON。判断哪些检索到的经验教训与当前 agent 运行时错误相关，"
            "并且最可能有助于恢复。"
            "只保留直接处理该错误或失败执行模式的教训。若没有明显有用的内容，"
            "就返回空的 retain_ids 列表，因为无关指导可能有害。"
            '响应结构：{"decision":{"retain_ids":["lesson-id"]}}。Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_experience_lesson_compression_prompt(
    *,
    user_message: str,
    error_message: str,
    runtime_events: list[dict[str, Any]],
    lessons: list[dict[str, Any]],
    max_lessons: int,
    max_tokens: int,
) -> PromptSpec:
    """渲染重试教训相关性压缩所需的严格 JSON 提示。"""

    payload = {
        "user_message": user_message,
        "error_message": error_message,
        "runtime_events": runtime_events,
        "max_lessons": max_lessons,
        "max_tokens_per_rendered_lesson": max_tokens,
        "lessons": [_candidate_payload(lesson) for lesson in lessons],
    }
    return PromptSpec(
        id="experience.retry_lesson_compression",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.experience.service.ExperienceLessonMemory._compress_retry_lessons",
        purpose="Select and compress retry lessons to fit error recovery prompt limits.",
        output_contract=(
            '{"decision":{"lessons":[{"id":"lesson-id","scenario":"...",'
            '"guidance":"...","lesson":"...","trigger_reasons":["..."]}]}}'
        ),
        text=(
            "只返回严格 JSON。最多保留 max_lessons 条与当前用户请求和运行时错误强相关的经验教训，"
            "删除关联较弱的教训。"
            "对每条保留的教训，压缩 scenario、guidance、lesson 和 trigger_reasons，"
            "使渲染后的教训按粗略 token 估算保持在 max_tokens_per_rendered_lesson 以下。"
            "保留每条教训原始的 id。"
            'Response shape: {"decision":{"lessons":[{"id":"lesson-id","scenario":"...",'
            '"guidance":"...","lesson":"...","trigger_reasons":["..."]}]}}. Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def _candidate_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    """返回向经验记忆提示展示的稳定候选字段。"""

    return {
        "id": candidate.get("id", ""),
        "score": candidate.get("score", 0),
        "scenario": candidate.get("scenario", ""),
        "guidance": candidate.get("guidance", ""),
        "lesson": candidate.get("lesson", ""),
        "trigger_reasons": candidate.get("trigger_reasons", []),
    }
