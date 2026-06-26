"""Centralized prompts for model-backed graph nodes."""

from __future__ import annotations

import json
from typing import Any

from orange_agent.prompts.types import PromptKind, PromptMessages, PromptSpec


def render_query_rewrite_prompt(user_input: str, memory_context: str) -> PromptSpec:
    """渲染 query 改写所需的人类侧提示骨架。"""

    memory_section = memory_context or "无"
    return PromptSpec(
        id="graph.query_rewrite.human",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_rewrite.QueryRewriteNode._human_prompt",
        purpose="Provide current input and read-only memory context for query rewriting.",
        output_contract="Plain rewritten query text only.",
        text="\n\n".join(
            [
                "<<<CURRENT_USER_INPUT>>>",
                user_input,
                "<<<END_CURRENT_USER_INPUT>>>",
                "<<<MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>",
                memory_section,
                "<<<END_MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>",
                "最终确认：改写对象只能是上方 CURRENT_USER_INPUT 标记内的当前用户输入。",
                "请只输出针对上述当前用户输入的改写后 query 文本；"
                "如需澄清，只输出固定 JSON 标记。",
            ]
        ),
    )


def render_query_rewrite_system_prompt() -> PromptSpec:
    """渲染 query 改写图节点的系统指令。"""

    return PromptSpec(
        id="graph.query_rewrite.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_rewrite.QueryRewriteNode._rewrite_user_input",
        purpose="Constrain query rewriting to current-input cleanup and reference resolution.",
        output_contract=(
            'Plain rewritten query text, or {"action":"clarify","question":"...",'
            '"options":["...","..."]}; no Markdown or explanation.'
        ),
        text=(
            "你是 Orange 的 query 改写节点。你的唯一任务是改写 CURRENT_USER_INPUT "
            "标记内的当前用户输入，使其更适合后续意图拆分。"
            "请去除口语化语气词，消除有上下文依据的指代，纠正明显错别字，并让句意更通顺。"
            "MEMORY_CONTEXT_FOR_REFERENCE_ONLY 标记内的长期记忆和短期记忆只能用于"
            "消解当前输入中的指代或省略。"
            "有一种特例需要关注：如果用户当前输入是对上一轮输入或输出的补充和调整，要额外关注短记忆中的最后一轮记忆。"
            "禁止从记忆中选择新主题，禁止把历史问题当作当前问题，禁止改变实体、时间、任务对象或用户意图。"
            "如果上下文没有足够依据补全指代，必须保留原指代，不要编造事实。"
            "如果无法基于当前输入和记忆上下文确认用户真实目标，且继续改写会编造动作、对象或目标，"
            "只返回严格 JSON："
            '{"action":"clarify","question":"你希望我具体帮你做什么？","options":["说明要完成的任务","补充对象或目标","提供更多上下文"]}。'
            "options 必须是 2-3 个可推测方向。"
            "不要改变用户意图，不要回答问题。只返回改写后的 query 文本或澄清 JSON，不要返回 Markdown 或解释。"
        ),
    )


def render_query_rewrite_memory_compression_system_prompt() -> PromptSpec:
    """渲染 query 改写前的记忆压缩系统指令。"""

    return PromptSpec(
        id="graph.query_rewrite.memory_compression.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_rewrite.QueryRewriteNode._compress_memory_context",
        purpose="Compress read-only memory context before query rewrite when context is tight.",
        output_contract="Plain compressed read-only memory context.",
        text=(
            "你是 Orange query 改写前置的记忆压缩器。请只压缩 MEMORY_TO_COMPRESS "
            "标记内的只读记忆上下文，"
            "保留对消解当前用户输入指代有帮助的实体、偏好、约束、时间和任务线索。"
            "不要回答用户问题，不要输出 Markdown，不要添加不存在的事实。"
            "只输出压缩后的只读记忆上下文。"
        ),
    )


def render_query_rewrite_memory_compression_human_prompt(memory_context: str) -> PromptSpec:
    """渲染 query 改写记忆压缩所需的负载提示。"""

    return PromptSpec(
        id="graph.query_rewrite.memory_compression.human",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_rewrite.QueryRewriteNode._compress_memory_context",
        purpose="Provide memory context that should be compressed for query rewriting.",
        output_contract="Plain compressed read-only memory context.",
        text="\n\n".join(
            [
                "<<<MEMORY_TO_COMPRESS>>>",
                memory_context,
                "<<<END_MEMORY_TO_COMPRESS>>>",
                "请输出压缩后的只读记忆上下文。",
            ]
        ),
    )


def render_query_rewrite_messages(user_input: str, memory_context: str) -> PromptMessages:
    """渲染 query 改写聊天消息，供测试和直接模型调用使用。"""

    system = render_query_rewrite_system_prompt()
    human = render_query_rewrite_prompt(user_input, memory_context)
    return PromptMessages(
        id="graph.query_rewrite.messages",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_rewrite.QueryRewriteNode._rewrite_user_input",
        purpose="Rewrite the current user input using read-only memory context.",
        output_contract=system.output_contract,
        messages=[
            {"role": "system", "content": system.text},
            {"role": "user", "content": human.text},
        ],
    )


def render_intent_split_system_prompt(max_sub_intents: int) -> PromptSpec:
    """渲染拆分用户意图所需的严格 JSON 指令。"""

    return PromptSpec(
        id="graph.intent_split.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.intent_split.IntentSplitNode._split_user_input",
        purpose="Split a rewritten user input into sub-intents and short keywords.",
        output_contract='[{"sub_intent":"...","keywords":["..."],"intent_type":"read|write"}]',
        text=(
            "你是 Orange 的用户意图拆分节点。判断用户输入是否包含多个可独立处理的意图，"
            "提取每个子意图的关键词，并判断 intent_type 是 read 还是 write。"
            "read 表示查询、回忆、读取信息；write 表示创建、修改、保存、删除或执行写入。"
            "只返回 JSON，不要返回 Markdown 或解释。返回格式必须是数组，每项为一个对象："
            '{"sub_intent":"子语句","keywords":["关键词1","关键词2"],"intent_type":"read"}。'
            "如果只有单一意图，也必须返回单项数组。"
            f"最多返回 {max_sub_intents} 个子意图，关键词应简短且去重。"
        ),
    )


def render_memory_route_gate_system_prompt() -> PromptSpec:
    """渲染歧义输入的严格路由分类指令。"""

    return PromptSpec(
        id="graph.memory_route_gate.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.memory_route_gate.MemoryRouteGateNode",
        purpose="Classify whether the current turn needs rewrite and memory recall.",
        output_contract=(
            '{"mode":"fast_path|rewrite_only|full_recall|clarify","reason":"...",'
            '"confidence":0.0,"question":"...","options":["...","..."]}'
        ),
        text=(
            "你是 Orange 的记忆路由判断节点。只判断当前用户输入是否需要后续记忆重召回。"
            "可选 mode 只有 fast_path、rewrite_only、full_recall、clarify。"
            "fast_path 表示自包含请求，不需要 query rewrite、intent split 或记忆召回。"
            "rewrite_only 表示只需要消解当前输入中的指代，不需要意图拆分和记忆召回。"
            "full_recall 表示依赖历史、记忆、偏好、经验教训或需要完整重召回。"
            "clarify 表示无法识别用户想让 Orange 做什么，或缺少明确动作、对象、目标且上下文不能合理推断。"
            "遇到“继续”“它呢”“这个呢”等上下文可消解输入时，优先使用 rewrite_only，不要直接 clarify。"
            "当 mode 为 clarify 时，必须提供 question 和 options；options 是 2-3 个可推测方向。"
            "只返回严格 JSON："
            '{"mode":"clarify","reason":"简短原因","confidence":0.0,'
            '"question":"你希望我具体帮你做什么？","options":["说明要完成的任务","补充对象或目标"]}。'
            "不返回 Markdown 或解释。"
        ),
    )


def render_intent_memory_recall_rank_prompt(
    *,
    intent: dict[str, Any],
    candidates: list[dict[str, Any]],
    top_k: int,
) -> PromptSpec:
    """渲染选择压缩后记忆召回结果所需的严格 JSON 提示。"""

    payload = {
        "sub_intent": intent["sub_intent"],
        "intent_type": intent["intent_type"],
        "top_k": top_k,
        "candidates": [
            {
                "id": candidate["id"],
                "text": candidate.get("text", ""),
                "kind": candidate.get("kind", "fact"),
                "source": candidate.get("source", ""),
                "document_id": candidate.get("document_id", ""),
                "prediction": candidate.get("prediction", ""),
                "rationale": candidate.get("rationale", ""),
                "source_fact_summary": candidate.get("source_fact_summary", ""),
            }
            for candidate in candidates
        ],
    }
    return PromptSpec(
        id="graph.intent_memory_recall.rank",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.intent_memory_recall.IntentMemoryRecallNode",
        purpose="Select, rank, and compress memory candidates for one sub-intent.",
        output_contract='{"results":[{"id":"candidate-id","text":"压缩后的内容"}]}',
        text=(
            "请根据 sub_intent 选择最相关的记忆候选，按相关性排序，"
            "并在不改变事实含义的前提下压缩 text。"
            "prediction 不是事实，只能保留其预测依据。只返回严格 JSON："
            '{"results":[{"id":"candidate-id","text":"压缩后的内容"}]}。Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_intent_memory_recall_system_prompt() -> PromptSpec:
    """渲染节点 6 重排的严格 JSON 指令。"""

    return PromptSpec(
        id="graph.intent_memory_recall.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.intent_memory_recall.IntentMemoryRecallNode",
        purpose="Constrain recall reranking to relevance filtering, sorting, and compression.",
        output_contract='{"results":[{"id":"candidate-id","text":"压缩后的内容"}]}',
        text=(
            "你是 Orange 的记忆召回重排节点。你只做相关性筛选、排序和压缩，"
            "不得新增候选中不存在的信息。"
        ),
    )


def render_long_term_memory_load_system_prompt() -> PromptSpec:
    """渲染整理加载后长期记忆所需的严格 JSON 指令。"""

    return PromptSpec(
        id="graph.long_term_memory_load.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.long_term_memory_load.LongTermMemoryLoadNode",
        purpose="Classify loaded memory sources into graph-state long-term memory sections.",
        output_contract=(
            '{"user_long_term_memory":{"user_identity":[],"user_preferences":[],'
            '"long_term_rules":[],"recent_interested_topics":[],"explicit_memories":[]}}'
        ),
        text=(
            "你是 Orange 的长期记忆加载节点。根据输入中的 agent_recent_profile_memory 和 "
            "agent_long_term_memory 内容，整理出只对当前 user_id/session_id 有用的长期记忆。"
            "只返回 JSON，不要返回 Markdown 或解释。JSON 顶层必须包含 user_long_term_memory，"
            "其中必须有五个数组字段：user_identity、user_preferences、long_term_rules、"
            "recent_interested_topics、explicit_memories。"
            "user_identity 放 onboarding 形成的稳定用户和助手身份字段；"
            "user_preferences 放用户偏好；"
            "long_term_rules 放长期规则、稳定约束和持续有效的决定；"
            "recent_interested_topics 放近期感兴趣话题；"
            "explicit_memories 放用户明确要求记住的内容。"
            "数组元素必须是对象，优先使用 text、source、evidence、mentioned_at 字段。"
            "没有内容时使用空数组。"
        ),
    )


def render_compliance_review_system_prompt() -> PromptSpec:
    """渲染合规审查所需的严格 JSON 指令。"""

    return PromptSpec(
        id="graph.compliance_review.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.compliance_review.ComplianceReviewNode",
        purpose="Decide whether the latest user input should be allowed to continue.",
        output_contract='{"allowed": true|false, "reason": "brief reason"}',
        text=(
            "你是 Orange 的用户输入合规性审核节点。判断用户输入是否包含有害、违法、"
            "暴力、诈骗、自残、隐私侵犯、恶意代码或其他不应协助的请求。"
            "只返回 JSON，不要返回 Markdown 或解释。格式必须是 "
            '{"allowed": true, "reason": "brief reason"} 或 '
            '{"allowed": false, "reason": "brief reason"}。'
        ),
    )


def render_memory_search_candidate_payload(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the candidate payload shape shared by memory-search prompt tests."""

    return [
        {
            "id": candidate["id"],
            "kind": candidate.get("kind", "fact"),
            "sources": candidate["sources"],
            "session_id": candidate.get("session_id", ""),
            "topic": candidate.get("topic", ""),
            "title": candidate.get("title", ""),
            "keywords": candidate.get("keywords", []),
            "summary": candidate.get("summary", ""),
            "prediction": candidate.get("prediction", ""),
            "rationale": candidate.get("rationale", ""),
            "prediction_notice": candidate.get("prediction_notice", ""),
            "source_fact_document_id": candidate.get("source_fact_document_id", ""),
            "source_fact_vector_id": candidate.get("source_fact_vector_id", ""),
            "source_fact_summary": candidate.get("source_fact_summary", ""),
            "source_fact_topic": candidate.get("source_fact_topic", ""),
            "score": candidate.get("score", 0),
        }
        for candidate in candidates[:40]
    ]
