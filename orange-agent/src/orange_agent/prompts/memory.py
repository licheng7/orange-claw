"""Centralized prompts for memory-related non-agent LLM tasks."""

from __future__ import annotations

import json
from typing import Any

from orange_agent.prompts.types import PromptKind, PromptSpec


def render_long_term_memory_update_prompt(
    *,
    turn: Any,
    current_payload: dict[str, Any],
    memory_types: dict[str, str],
    user_identity_allowed_fields: list[str],
) -> PromptSpec:
    """渲染单次长期记忆更新决策所需的严格 JSON 提示。"""

    payload = {
        "mentioned_at": turn.mentioned_at,
        "user_input": turn.user_message,
        "suppress_explicit_memories": turn.suppress_explicit_memories,
        "current_memories": current_payload,
        "memory_types": memory_types,
        "user_identity_allowed_fields": user_identity_allowed_fields,
    }
    allowed_fields = ", ".join(user_identity_allowed_fields)
    return PromptSpec(
        id="memory.long_term.update",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.long_term_memory.LongTermMemoryUpdater._invoke_update",
        purpose="Extract durable user memories from one completed user turn.",
        output_contract=(
            '{"memories":{"user_identity":{"action":"no_op|update","fields":{}},'
            '"user_preferences":{"action":"no_op|append|update|merge","entries":[]},'
            '"recent_interests":{"action":"no_op|append|update|merge","entries":[]},'
            '"explicit_memories":{"action":"no_op|append|update|merge","entries":[]}}}'
        ),
        text=(
            "只返回严格 JSON。只分析 user_input，不要从 assistant 消息中推断。"
            "长期记忆抽取是可选的；当 user_input 没有稳定、可复用的长期价值时，"
            "四类记忆都返回 no_op 是有效且通常更好的选择。"
            "all four memory types to return no_op is allowed. "
            "请应用严格的长期价值门槛。strict long-term value threshold applies. "
            "do not store full sentences, task descriptions, current execution actions, "
            "assistant output, or inferred information. "
            "不要保存一次性任务、普通问答、当前执行动作、assistant 输出或推断信息。"
            "为 user_identity 和三个用户级记忆列表做出一次更新决策。把用户姓名、职业、"
            "常驻地点等用户自身身份事实放入 user_identity。不要把 assistant 昵称、"
            "assistant 风格、用户希望被如何称呼、回答风格或工具选择写入 user_identity；"
            "这些都属于 interaction/user_preferences。把普通回答偏好、助手称呼偏好、"
            "用户称呼偏好、工具偏好和项目决定放入 user_preferences。"
            "user_preferences 和 recent_interests 不能把同一语义重复存两次："
            "如果表达的是长期稳定偏好，写 user_preferences；如果只是近期观察、兴趣、"
            "目标或当前会话画像，写 recent_interests；"
            "如果无法判断为稳定偏好，就先留在 recent_interests，不要直接升级到 user_preferences。"
            "对 recent_interests，只存短主题或关键词文本，例如“Python 测试”或"
            "“儿童英语故事”；不要存完整句子、任务描述，"
            "也不要存“用户对……感兴趣”这类措辞。"
            "对 explicit_memories，只保存用户用直接语言明确要求记住或保存的信息，"
            "例如“记住这个”、“保存这个”或“以后记得”。"
            "explicit_memories must return action no_op with entries [] when "
            "suppress_explicit_memories is true. "
            "如果 suppress_explicit_memories 为 true，explicit_memories 必须返回 action "
            "no_op 且 entries []。"
            "对 user_identity，只能返回 action no_op 或 update，并且更新后只允许包含这些固定键："
            f"{allowed_fields}。"
            "未知的身份键必须省略。对每种列表记忆类型，先判断现有记忆需要 no_op、"
            "append、update 还是 merge。"
            "append 只用于新增彼此独立的偏好、事实或兴趣；append 时只返回要添加的新条目。"
            "当 user_input 修正、否定、替换或合并了已有记忆时，使用 update 或 merge，"
            "包括“不是 A，是 B”、“改成 B”、“从现在起 B”或“前面说错了”之类表述。"
            "对 update 和 merge，返回该记忆类型完整、规范化后的最终条目列表。"
            "修正已有条目时，复用该条目的 id，并更新其 text，而不是新增冲突条目。"
            "最终条目里每个主题或偏好只保留当前有效版本，不保留过时的冲突条目。"
            "更新或合并时尽量保留有用的现有条目 id。"
            "text_dates 只从 user_input 中明确出现的日期提取；能识别的日期归一化为 "
            "ISO 8601 字符串，若没有则使用 []。"
            "绝不超过这些上限：user_preferences 50、recent_interests 20、"
            "explicit_memories 50。响应结构："
            '{"memories":{"user_identity":{"action":"no_op|update","fields":{}},'
            '"user_preferences":{"action":"no_op|append|update|merge",'
            '"entries":[]},"recent_interests":{"action":"no_op|append|update|merge",'
            '"entries":[]},"explicit_memories":{"action":"no_op|append|update|merge",'
            '"entries":[]}}}. Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_memory_compression_topic_prompt(
    max_topics: int,
    payload: dict[str, Any],
) -> PromptSpec:
    """渲染将短期轮次分组为主题的严格 JSON 提示。"""

    return PromptSpec(
        id="memory.compression.topics",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.memory_compression.MemoryCompressor._topic_drafts",
        purpose="Group pending short-term memory turns into a bounded set of topics.",
        output_contract='{"topics":[{"topic":"...","title":"...","keywords":[],"turn_ids":[]}]}',
        text=(
            "只返回严格 JSON。为给定轮次识别对话主题。"
            f"最多使用 {max_topics} 个主题。每个主题必须包含 topic、title、keywords 和 turn_ids。"
            "Payload:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_memory_compression_summary_prompt(
    *,
    topic: str,
    title: str,
    target_tokens: int,
    source_text: str,
) -> PromptSpec:
    """渲染压缩单个记忆主题的结构化输出提示。"""

    return PromptSpec(
        id="memory.compression.summary",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.memory_compression.MemoryCompressor._summary_for_topic",
        purpose="Compress selected turns for one topic into a factual reusable summary.",
        output_contract='Structured object with non-empty "summary" string.',
        text=(
            "只返回严格 JSON，且 summary 字符串不能为空。"
            f"将主题“{title}”压缩到大约 {target_tokens} 个 token，"
            "同时保留用户偏好、决定、任务和持久事实。"
            "\n"
            f"{source_text}"
        ),
    )


def render_memory_compression_summary_repair_prompt(
    *,
    topic: str,
    title: str,
    previous_output: str,
    response_limit: int,
) -> PromptSpec:
    """渲染无效结构化摘要输出的纯文本修复提示。"""

    capped_output = previous_output[:response_limit]
    if len(previous_output) > response_limit:
        capped_output += "\n...[truncated]"
    return PromptSpec(
        id="memory.compression.summary_repair",
        version="1.0",
        kind=PromptKind.REPAIR,
        used_by="orange_agent.memory_compression.MemoryCompressor._repair_summary",
        purpose="Rewrite unusable structured summary output into plain memory text.",
        output_contract="Plain text summary only, without JSON or Markdown fences.",
        text=(
            "上一轮压缩响应不能作为结构化输出使用。请把上一轮响应改写成简洁的纯文本记忆摘要。"
            "不要返回 JSON、Markdown 代码块或关于格式的解释。\n\n"
            f"Topic: {topic}\n"
            f"Title: {title}\n\n"
            "上一轮模型输出：\n"
            f"{capped_output}"
        ),
    )


def render_short_term_turn_compaction_prompt(payload: dict[str, Any]) -> PromptSpec:
    """渲染压缩单个超长短期记忆轮次的 JSON 提示。"""

    return PromptSpec(
        id="memory.short_term.turn_compaction",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.short_term_turn_compactor.ShortTermTurnCompactor",
        purpose="Summarize one oversized short-term turn while preserving its schema.",
        output_contract='{"user_message":"...","agent_message":"...","tool_calls":[]}',
        text=(
            "请将这一轮对话压缩为短期记忆。只返回一个 JSON 对象，包含 user_message、"
            "agent_message 和 tool_calls 三个键。保留用户意图、assistant 结论、关键决定、"
            "待办、偏好、错误和工具结果事实。"
            "对每个工具调用保留 name 和 input，把 output 替换为简洁的事实摘要。不要编造细节。\n\n"
            f"Turn JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_recent_profile_prompt(payload: dict[str, Any]) -> PromptSpec:
    """渲染近期画像条目抽取所需的严格 JSON 提示。"""

    return PromptSpec(
        id="memory.recent_profile.extract",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.recent_profile_memory.RecentProfileMemoryUpdater",
        purpose="Extract session-relevant recent profile facts from one completed turn.",
        output_contract=(
            '{"interests":[],"hobbies":[],"recent_activities":[],"goals":[]}; '
            "items are objects with label and optional details."
        ),
        text=(
            "只返回严格 JSON，并且顶层数组必须正好是 interests、hobbies、recent_activities、goals。"
            "Use exactly these top-level arrays. "
            "只抽取由用户消息或 assistant 回复明确支持的、近期且与本次会话相关的事实。"
            "recent_profile 是偏好候选池和会话画像，不是长期偏好本体；如果一条内容明显是稳定偏好，"
            "应优先交给 user_preferences 语义，recent_profile 只保留短期观察、兴趣、"
            "目标或会话状态。"
            "每个数组项都必须是一个对象，包含非空的 label 字符串，以及可选的 details 字符串。"
            "如果没有支持的条目就使用 []。Payload:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_memory_prediction_prompt(
    *,
    fact: dict[str, Any],
    context: dict[str, Any],
    limit: int,
) -> PromptSpec:
    """渲染基于事实的谨慎预测所需的严格 JSON 提示。"""

    payload = {
        "max_predictions": limit,
        "fact": {
            "document_id": fact.get("document_id", ""),
            "topic": fact.get("topic", ""),
            "title": fact.get("title", ""),
            "keywords": fact.get("keywords", []),
            "summary": fact.get("summary", ""),
            "session_id": fact.get("session_id", ""),
            "user_id": fact.get("user_id", ""),
        },
        "long_term_memory": context,
    }
    return PromptSpec(
        id="memory.prediction.generate",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.memory_prediction._generate_predictions",
        purpose="Generate low-risk predictions that help future memory retrieval.",
        output_contract='{"predictions":[{"prediction":"...","rationale":"..."}]}',
        text=(
            "只返回严格 JSON。生成 0 到 "
            f"{limit} 条谨慎预测，这些预测应有助于未来检索。宁缺毋滥："
            "除非某个预测低风险、合理，并且能被提供的事实记忆加上 user_preferences "
            "或 recent_interests 直接支持，否则就返回空的 predictions 列表。"
            "预测不是事实；不要把预测写成已确认的真相，不要编造私密或敏感属性，"
            "也不要做医学、法律、金融、安全或身份推断。"
            "每项都必须包含 prediction 和 rationale。响应结构："
            'shape: {"predictions":[{"prediction":"...","rationale":"..."}]}. Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_memory_conflict_resolution_prompt(
    *,
    kind: str,
    current_items: list[dict[str, Any]],
    historical_candidates: list[dict[str, Any]],
) -> PromptSpec:
    """渲染事实或预测冲突淘汰所需的严格 JSON 提示。"""

    payload = {
        "kind": kind,
        "current_items": current_items,
        "historical_candidates": historical_candidates,
    }
    return PromptSpec(
        id="memory.conflict_resolution.decide",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.memory_conflict_resolution.MemoryConflictResolver",
        purpose="Decide which historical memory records are superseded or contradicted.",
        output_contract=(
            '{"decisions":[{"current_id":"...","historical_id":"...",'
            '"action":"superseded|contradicts|duplicate|consistent|unrelated|uncertain",'
            '"reason":"..."}]}'
        ),
        text=(
            "只返回严格 JSON。你在做写入侧记忆冲突判定，不是在总结记忆。"
            "只能基于 provided current_items 和 historical_candidates 判断历史记录是否应保留。"
            "不要删除 current_items 中的新记录；只对历史记录做是否淘汰的判断。"
            "只有 action 为 superseded 或 contradicts 时，历史记录才应该被删除或淘汰。"
            "duplicate、consistent、unrelated、uncertain 都表示保留历史记录。"
            "判定要保守：不确定时保留。"
            "每个 decision 都必须包含 current_id、historical_id、action 和 reason。"
            "current_id 和 historical_id 必须原样来自输入项中的 id 字段。"
            "当候选项包含 document_id 时，它才是实际用于 Mongo 删除的历史事实标识；"
            "不要把 Milvus 向量 id 当成要删除的事实 id。"
            "响应结构："
            '{"decisions":[{"current_id":"...","historical_id":"...",'
            '"action":"superseded|contradicts|duplicate|consistent|unrelated|uncertain",'
            '"reason":"..."}]}. Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_memory_search_rewrite_prompt(
    *,
    payload: dict[str, Any],
    max_subqueries: int,
) -> PromptSpec:
    """渲染历史记忆搜索改写所需的严格 JSON 提示。"""

    return PromptSpec(
        id="memory.search.rewrite",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.memory_search.QueryRewriter.rewrite",
        purpose="Rewrite a user input into explicit historical memory search subqueries.",
        output_contract=(
            '{"subqueries":["..."],"execution_order":["..."],'
            '"resolved_references":{},"hypothetical_answer":"..."}'
        ),
        text=(
            "只返回严格 JSON。把当前用户输入改写为明确的历史记忆搜索子查询。"
            "尽可能使用 recent_turns 和 pending_turns 消解代词、省略和追问引用。"
            "历史记忆只能用于消歧和补全，不得覆盖当前用户本轮明确说出的新指令、新否定或新约束。"
            f"把复合请求拆成最多 {max_subqueries} 个子查询。输出中要包含 "
            "execution_order、resolved_references 和 hypothetical_answer。响应结构："
            '{"subqueries":["..."],"execution_order":["..."],"resolved_references":{},'
            '"hypothetical_answer":"..."}. Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_memory_search_selection_prompt(
    *,
    payload: dict[str, Any],
    prediction_notice: str,
) -> PromptSpec:
    """渲染最终记忆候选选择所需的严格 JSON 提示。"""

    return PromptSpec(
        id="memory.search.selection",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.memory_search.MemorySearchTool._select_relevant",
        purpose="Select historical memory candidates relevant to the current request.",
        output_contract='{"selected_ids":["candidate-id"],"rationale":"short private rationale"}',
        text=(
            "只返回严格 JSON。选择与原始输入和改写结果相关的历史记忆候选。"
            "你可以全选、部分选，或者不选。"
            "优先保留能帮助回答当前请求的具体记忆；排除只是主题相近但无法提供有用上下文的项。"
            "历史记忆只能作为背景参考，不得覆盖当前用户输入中已经明确给出的结论、限制或确认。"
            f"对于 kind=prediction 的候选，{prediction_notice}响应结构："
            '{"selected_ids":["candidate-id"],"rationale":"short private rationale"}. Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )
