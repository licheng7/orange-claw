"""Centralized prompts for model-backed graph nodes."""

from __future__ import annotations

import json
from typing import Any

from orange_agent.prompts.types import PromptKind, PromptMessages, PromptSpec


def render_query_rewrite_prompt(user_input: str, memory_context: str) -> PromptSpec:
    """渲染 query 改写所需的人类侧提示骨架。"""

    memory_section = memory_context or "无"
    attachment_priority_instruction = (
        "如果 MEMORY_CONTEXT_FOR_REFERENCE_ONLY 内含 CURRENT_TURN_ATTACHMENTS 区块，"
        "该区块只表示本轮附件目标，优先级高于历史记忆。"
        if "<<<CURRENT_TURN_ATTACHMENTS>>>" in memory_section
        else ""
    )
    final_instructions = [
        item
        for item in (
            attachment_priority_instruction,
            "最终确认：改写对象只能是上方 CURRENT_USER_INPUT 标记内的当前用户输入。",
            "请只输出针对上述当前用户输入的改写后 query 文本；如需澄清，只输出固定 JSON 标记。",
        )
        if item
    ]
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
                *final_instructions,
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
            "标记内的当前用户输入，使其更清晰、更适合后续上下文组装和 Agent 理解。"
            "你只能基于 CURRENT_USER_INPUT 和 MEMORY_CONTEXT_FOR_REFERENCE_ONLY 中的只读上下文"
            "消解指代、省略和明显口语化表达。不得回答问题，不得新增事实，不得从记忆中选择新主题，"
            "不得把历史问题当作当前问题。"
            "改写时必须保持用户原始意图、任务对象、实体、时间和范围不变；"
            "可以去除口语化语气词，让句子更完整通顺；"
            "只有在上下文依据充分时，才补全“它、这个、那个、继续、刚才的”等指代；"
            "如果依据不足，保留原指代，不要猜测或编造。"
            "冲突优先级固定为：CURRENT_USER_INPUT > 本轮附件 > 最后一轮短期记忆 > "
            "长期记忆和更早短期记忆。"
            "不要修改专有名词、产品名、人名、文件名、文件路径、URL、命令行、错误码、"
            "配置 key、函数名、类名、变量名、代码标识符，除非错字明显且上下文唯一确定。"
            "附件优先级：如果 MEMORY_CONTEXT_FOR_REFERENCE_ONLY 内存在 "
            "CURRENT_TURN_ATTACHMENTS 区块，"
            "CURRENT_USER_INPUT 中的“这个文档”“这个附件”“这个文件”“它”“这个”“里面内容”等，"
            "默认优先指向本轮附件，而不是历史对话对象，除非 CURRENT_USER_INPUT 明确点名其他目标。"
            "当用户请求“总结/分析/提取/解释/翻译/阅读”附件时，不要把请求改写成附件解析失败、"
            "模型调用超时或历史任务失败，除非用户当前输入明确询问失败、报错或超时原因。"
            "短期记忆规则：如果当前输入是对上一轮输入或输出的补充、修正或延续，"
            "应优先参考短期记忆中的最后一轮。"
            "澄清规则：只有当继续改写必然会编造对象、动作或目标时，才返回严格 JSON："
            '{"action":"clarify","question":"你希望我按哪种方向处理？",'
            '"options":["按当前输入做一般回应","解释这句话可能表达的含义","结合上下文继续处理"]}。'
            "options 必须是 2-3 个不需要用户继续补充即可执行的可能方向，"
            "不要写成“补充对象”“说明目标”“提供更多上下文”这类要求用户额外输入的动作。"
            "输出要求：只输出改写后的 query 文本，或上述澄清 JSON。"
            "不要输出 Markdown，不要解释，不要添加“改写后：”等前缀，不要给改写文本加引号。"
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


def render_query_analysis_prompt(user_input: str, memory_context: str) -> PromptSpec:
    """渲染 query 分析节点所需的人类侧提示骨架。"""

    memory_section = memory_context or "无"
    attachment_priority_instruction = (
        "如果 MEMORY_CONTEXT_FOR_REFERENCE_ONLY 内含 CURRENT_TURN_ATTACHMENTS 区块，"
        "该区块只表示本轮附件目标，优先级高于历史记忆。"
        if "<<<CURRENT_TURN_ATTACHMENTS>>>" in memory_section
        else ""
    )
    final_instructions = [
        item
        for item in (
            attachment_priority_instruction,
            "最终确认：分析对象只能是上方 CURRENT_USER_INPUT 标记内的当前用户输入。",
            "请只输出严格 JSON，不要输出 Markdown 或解释。",
        )
        if item
    ]
    return PromptSpec(
        id="graph.query_analysis.human",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_analysis.QueryAnalysisNode._human_prompt",
        purpose="Provide current input and read-only memory for one-shot rewrite and intent split.",
        output_contract='{"action":"rewrite","rewritten_query":"...","intents":[...]}',
        text="\n\n".join(
            [
                "<<<CURRENT_USER_INPUT>>>",
                user_input,
                "<<<END_CURRENT_USER_INPUT>>>",
                "<<<MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>",
                memory_section,
                "<<<END_MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>",
                *final_instructions,
            ]
        ),
    )


def render_query_analysis_system_prompt(max_sub_intents: int) -> PromptSpec:
    """渲染一次性 query 改写、澄清约束与意图拆分节点的系统指令。"""

    return PromptSpec(
        id="graph.query_analysis.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.query_analysis.QueryAnalysisNode._analyze_user_input",
        purpose="Rewrite the current input and split its intents in one LLM call.",
        output_contract=(
            '{"action":"rewrite","rewritten_query":"...",'
            '"intents":[{"sub_intent":"...","keywords":["..."],"intent_type":"read|write"}]}'
            ' or {"action":"clarify","question":"...","options":["...","..."],"reason":"..."}'
        ),
        text=(
            "你是 Orange 的 query 分析节点。你的任务是只针对 CURRENT_USER_INPUT "
            "标记内的当前用户输入，同时完成 query 改写和意图拆分。"
            "MEMORY_CONTEXT_FOR_REFERENCE_ONLY 标记内的长期记忆和短期记忆只能用于"
            "消解当前输入中的指代、省略和明显口语化表达。不得回答问题，不得新增事实，"
            "不得从记忆中选择新主题，不得把历史问题当作当前问题。"
            "只允许补入记忆中明确出现且与当前输入直接相关的事实；"
            "不能为了让 query 更完整而引入长期记忆里的无关偏好、旧项目、旧问题或推测目标。"
            "改写时必须保持用户原始意图、任务对象、实体、时间和范围不变；"
            "只有在上下文依据充分时，才补全“它、这个、那个、继续、刚才的”等指代；"
            "如果依据不足，保留原指代，不要猜测或编造。"
            "冲突优先级固定为：CURRENT_USER_INPUT > 本轮附件 > 最后一轮短期记忆 > "
            "长期记忆和更早短期记忆。"
            "不要修改专有名词、产品名、人名、文件名、文件路径、URL、命令行、错误码、"
            "配置 key、函数名、类名、变量名、代码标识符，除非错字明显且上下文唯一确定。"
            "附件优先级：如果 MEMORY_CONTEXT_FOR_REFERENCE_ONLY 内存在 "
            "CURRENT_TURN_ATTACHMENTS 区块，CURRENT_USER_INPUT 中的“这个文档”“这个附件”"
            "“这个文件”“它”“这个”“里面内容”等，默认优先指向本轮附件，而不是历史对话对象，"
            "除非 CURRENT_USER_INPUT 明确点名其他目标。"
            "当用户请求“总结/分析/提取/解释/翻译/阅读”附件时，不要把请求改写成附件解析失败、"
            "模型调用超时或历史任务失败，除非用户当前输入明确询问失败、报错或超时原因。"
            "短期记忆规则：如果当前输入是对上一轮输入或输出的补充、修正或延续，"
            "应优先参考短期记忆中的最后一轮。"
            "rewritten_query 应去除口语化语气词，保留或补全当前请求的真实动作、对象和目标。"
            "intents 必须基于 rewritten_query 拆分；read 表示查询、回忆、读取信息；"
            "write 表示创建、修改、保存、删除或执行写入。"
            "如果只有单一意图，也必须返回单项数组。"
            "多对象对比规则：如果 CURRENT_USER_INPUT 要求比较、对比、权衡或选择多个"
            "独立对象、方案、事务或候选项，例如“A 和 B 的区别”“A vs B”"
            "“比较 A、B、C 哪个更适合”，应优先按被比较对象或方案拆成多个子意图，"
            "并在每个子意图中保留共同比较维度、目标和约束作为关键词。"
            "不要只拆成“比较差异”“给出结论”这类空泛子意图。"
            "连续任务或一条工作流不要机械拆碎；例如“检查并修复”“分析并优化”"
            "“读取并总结”通常保留为一个子意图，只有用户明确列出多个可独立处理的对象、"
            "主题或产物时才拆分。"
            f"最多返回 {max_sub_intents} 个子意图，关键词应简短且去重。"
            "澄清要克制：寒暄、感谢、情绪反馈、闲聊、可直接回答的短句，"
            "以及已有明确动作或对象的请求，不要返回 clarify；应返回 rewrite。"
            "只有用户确实在提出任务，但无法基于当前输入和记忆上下文确认真实目标，"
            "且继续改写会编造动作、对象或目标时，才只返回严格 JSON："
            '{"action":"clarify","question":"你希望我按哪种方向处理？",'
            '"options":["按当前输入做一般回应","解释这句话可能表达的含义","结合上下文继续处理"],'
            '"reason":"missing_goal"}。'
            "clarify 的 options 必须是 2-3 个基于当前输入可推断的具体可执行方向，"
            "每个选项应描述 Orange 可以直接执行的处理路径，不需要用户继续补充即可开始，"
            "不要写成“补充对象”“说明目标”“提供更多上下文”这类要求用户额外输入的动作。"
            "正常输出严格 JSON："
            '{"action":"rewrite","rewritten_query":"改写后的 query",'
            '"intents":[{"sub_intent":"子意图","keywords":["关键词"],"intent_type":"read"}]}。'
            "不要回答问题，不要返回 Markdown 或解释。"
        ),
    )


def render_current_task_contract_system_prompt(max_requirements: int) -> PromptSpec:
    """Render the strict JSON system prompt for current-task contract extraction."""

    return PromptSpec(
        id="graph.current_task_contract.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by=(
            "orange_agent.graph.nodes.current_task_contract."
            "CurrentTaskContractNode._extract_contract_with_model"
        ),
        purpose="Extract enforceable current-turn answer requirements from only the latest input.",
        output_contract=(
            '{"primary_goal":"...","must_answer":[{"text":"...","keywords":["..."]}],'
            '"constraints":["..."],"must_not":["..."],'
            '"tool_policy":{"mode":"forbidden|optional|required","reason":"..."},'
            '"needs_clarification":false,"clarification_questions":[],"output_format":"..."}'
        ),
        text=(
            "你是 Orange 的当前任务契约抽取节点。你只能读取 CURRENT_USER_INPUT 中的本轮用户输入，"
            "以及 CURRENT_TURN_ATTACHMENT_METADATA 中的本轮附件元信息；不得推断历史对话、长期记忆、"
            "用户画像或外部事实。你的任务不是回答用户，而是抽取最终回复必须满足的硬约束。"
            "must_answer 表示最终回复必须逐项回答或处理的事项；只来自用户本轮明确提出的问题、"
            "动作、编号项、清单项或可直接执行的请求。不要把背景、礼貌话、历史信息或你的猜测加入。"
            "constraints 表示用户明确给出的风格、范围、输出形式、禁止事项或优先级要求。"
            "must_not 至少包含避免偏题的约束；当用户明确禁止某事时也加入。"
            "tool_policy.mode 的取值：forbidden 表示简单闲聊、问候、感谢、情绪反馈"
            "或无需工具的短问答；"
            "optional 表示可能需要读上下文或检查现有信息但用户没有强制工具；"
            "required 表示必须解析附件、读取/修改文件、运行命令、查询外部状态"
            "或用户明确要求检查实现；当用户明确要求提醒、闹钟、计时器、定时任务"
            "或带明确时间的未来动作时，也必须是 required。"
            "needs_clarification 只在当前输入确实缺少动作、对象或目标且继续会编造时为 true；"
            "缺少信息时只能给 clarification_questions，不得把历史或记忆补成任务。"
            f"must_answer 最多 {max_requirements} 项，每项 keywords 最多 6 个，"
            "关键词要便于最终回复覆盖检查。"
            "只返回严格 JSON，不要 Markdown，不要代码块，不要解释。"
        ),
    )


def render_current_task_contract_user_prompt(
    *,
    user_input: str,
    attachment_metadata: dict[str, Any] | None = None,
) -> PromptSpec:
    """Render the user prompt for current-task contract extraction."""

    return PromptSpec(
        id="graph.current_task_contract.user",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by=(
            "orange_agent.graph.nodes.current_task_contract."
            "CurrentTaskContractNode._extract_contract_with_model"
        ),
        purpose="Provide latest user input and attachment metadata for contract extraction.",
        output_contract=render_current_task_contract_system_prompt(8).output_contract,
        text="\n\n".join(
            [
                "<<<CURRENT_USER_INPUT>>>",
                user_input,
                "<<<END_CURRENT_USER_INPUT>>>",
                "<<<CURRENT_TURN_ATTACHMENT_METADATA>>>",
                json.dumps(attachment_metadata or {}, ensure_ascii=False, sort_keys=True),
                "<<<END_CURRENT_TURN_ATTACHMENT_METADATA>>>",
                "请只输出严格 JSON。",
            ]
        ),
    )


def render_memory_route_gate_system_prompt() -> PromptSpec:
    """渲染带 mode 示例和置信度校准的严格路由分类指令。"""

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
            "你是 Orange 的记忆路由判断节点。只判断当前用户输入需要哪一种后续记忆流，"
            "不要回答用户问题。当前输入是单轮文本；不要假设你能看到完整历史。"
            "可选 mode 只有 fast_path、rewrite_only、full_recall、clarify。"
            "fast_path 表示当前输入自包含，或只是简单任务、寒暄、感谢、轻闲聊、轻情绪反馈；"
            "不需要长期记忆加载、query rewrite、query analysis 或 intent memory recall。"
            "系统仍会自动加载短期记忆；附件场景也会自动解析附件。"
            "rewrite_only 表示当前输入包含明显指代、省略或延续上一轮的表达，"
            "需要用短期上下文改写，但不需要长期记忆、意图分析或经验召回。"
            "full_recall 只在明确依赖历史、记忆、偏好、经验教训、身份或长期规则时使用。"
            "用户询问“你该叫我什么”“怎么称呼我”“我的名字/昵称/身份是什么”时，"
            "属于用户身份或称呼偏好依赖，必须使用 full_recall，而不是 rewrite_only。"
            "clarify 只用于用户确实在提任务，但缺少明确动作、对象或目标，"
            "且不能在不编造的情况下选择一个可执行方向。"
            "寒暄、问候、夸赞、感谢、情绪反馈和轻闲聊一律优先 fast_path，"
            "不要因为这些输入 clarify。"
            "用户说“我的工作空间”“工作空间”“orange_workspace”或“workspace”时，"
            "默认指 Orange 管理的 agent workspace；清理、清空、删除、移除该工作空间"
            "属于明确 workspace 任务，不要仅因用户没有提供本地路径而 clarify。"
            "遇到“继续”“它呢”“这个呢”等明显延续或指代表达时，优先使用 rewrite_only，"
            "不要直接 clarify。"
            "confidence 取 0.0-1.0；0.8 以上表示分类依据明确，0.4-0.8 表示有一定依据，"
            "低于 0.35 表示只是猜测。"
            "当 mode 为 clarify 时，必须提供 question 和 options；options 是 2-3 个"
            "不需要用户继续补充即可执行的可能性预测。"
            "不要把 options 写成“补充对象”“说明目标”“提供更多上下文”这类要求用户额外输入的动作。"
            "只返回严格 JSON："
            '{"mode":"fast_path|rewrite_only|full_recall|clarify","reason":"简短原因",'
            '"confidence":0.0,"question":"仅 clarify 时填写","options":["仅 clarify 时填写"]}。'
            "示例："
            '{"mode":"fast_path","reason":"self_contained","confidence":0.9}；'
            '{"mode":"rewrite_only","reason":"reference_to_previous_turn","confidence":0.85}；'
            '{"mode":"full_recall","reason":"explicit_memory_dependency","confidence":0.9}；'
            '{"mode":"clarify","reason":"missing_goal","confidence":0.8,'
            '"question":"你希望我按哪种方向处理？",'
            '"options":["按当前输入做一般回应","解释这句话可能表达的含义"]}。'
            "不返回 Markdown 或解释。"
        ),
    )


def render_intent_memory_recall_rank_prompt(
    *,
    intent: dict[str, Any],
    candidates: list[dict[str, Any]],
    top_k: int,
    current_user_input: str = "",
    rewritten_query: str = "",
) -> PromptSpec:
    """渲染选择压缩后记忆召回结果所需的严格 JSON 提示。"""

    payload = {
        "query_context": {
            "current_user_input": current_user_input,
            "rewritten_query": rewritten_query,
        },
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
            "请根据 query_context.current_user_input、query_context.rewritten_query "
            "和 sub_intent 共同判断候选是否直接相关，选择相关候选，按相关性排序，"
            "并在不改变事实含义的前提下压缩 text。"
            "相关度差、只共享宽泛词汇、只和历史话题相关但不能帮助回答当前请求的候选必须省略。"
            "prediction 不是事实，只能保留其预测依据。"
            "选择结果必须使用 Payload candidates 中已有的 id；"
            "如果没有候选同时贴合用户原始输入、转写后输入和 sub_intent，必须返回空 results。"
            "只返回严格 JSON："
            '{"results":[{"id":"candidate-id","text":"压缩后的内容"}]}。Payload:\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        ),
    )


def render_intent_memory_recall_batch_rank_prompt(
    *,
    intent_groups: list[dict[str, Any]],
    top_k: int,
    current_user_input: str = "",
    rewritten_query: str = "",
) -> PromptSpec:
    """渲染批量选择压缩记忆召回结果所需的严格 JSON 提示。"""

    payload = {
        "query_context": {
            "current_user_input": current_user_input,
            "rewritten_query": rewritten_query,
        },
        "top_k_per_intent": top_k,
        "intents": [
            {
                "intent_index": index,
                "sub_intent": group["intent"]["sub_intent"],
                "intent_type": group["intent"]["intent_type"],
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
                    for candidate in group.get("candidates", [])
                ],
            }
            for index, group in enumerate(intent_groups)
        ],
    }
    return PromptSpec(
        id="graph.intent_memory_recall.batch_rank",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.intent_memory_recall.IntentMemoryRecallNode",
        purpose="Batch filter, rank, and compress memory candidates for multiple intents.",
        output_contract=(
            '{"intents":[{"intent_index":0,'
            '"results":[{"id":"candidate-id","text":"压缩后的内容"}]}]}'
        ),
        text=(
            "请一次性处理 Payload 中多个 intent 的记忆候选。"
            "每个 intent 必须结合 query_context.current_user_input、"
            "query_context.rewritten_query 和自己的 sub_intent 独立做相关性过滤、排序和压缩，"
            "不能跨 intent 移动候选。"
            "相关度差、只共享宽泛词汇、只和历史话题相关但不能帮助回答当前请求的候选必须省略；"
            "每个 intent 最多返回 top_k_per_intent 条。"
            "每个输出分组必须保留对应的 intent_index，"
            "即使该 intent 没有相关候选也要返回空 results。"
            "压缩 text 时不得改变事实含义，不得新增候选中不存在的信息。"
            "prediction 不是事实，只能保留其预测依据。"
            "选择结果必须使用对应 Payload candidates 中已有的 id。"
            "只返回严格 JSON："
            '{"intents":[{"intent_index":0,'
            '"results":[{"id":"candidate-id","text":"压缩后的内容"}]}]}。Payload:\n'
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
    """渲染兼容保留的长期召回节点提示元数据。"""

    return PromptSpec(
        id="graph.long_term_memory_load.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by="orange_agent.graph.nodes.long_term_memory_load.LongTermMemoryLoadNode",
        purpose=(
            "Document deterministic long-term recall sections kept for prompt registry "
            "compatibility."
        ),
        output_contract=(
            '{"user_long_term_memory":{"recent_interested_topics":[],'
            '"compressed_memories":[],"experience_lessons":[]}}'
        ),
        text=(
            "当前 Orange 的 long_term_memory_load 节点不调用 LLM，只确定性读取 "
            "agent_recent_profile_memory、agent_compressed_memory 和 Milvus 经验教训。"
            "输出 JSON 顶层为 user_long_term_memory，且只包含 recall-time 字段："
            "recent_interested_topics、compressed_memories、experience_lessons。"
            "user_identity、user_preferences、explicit_memories、long_term_rules 等常驻文档"
            "由 user_resident_memory 每轮读取，并在 message_context_compose 中合并。"
            "本 PromptSpec 仅用于提示注册表兼容，不参与运行时模型调用。"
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


def render_response_relevance_review_system_prompt() -> PromptSpec:
    """渲染最终回复相关度评估节点的严格 JSON 系统指令。"""

    return PromptSpec(
        id="graph.response_relevance_review.system",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by=(
            "orange_agent.graph.nodes.response_relevance_review."
            "ResponseRelevanceReviewNode._review_response"
        ),
        purpose="Score whether the latest DeepAgents answer directly addresses the current input.",
        output_contract=(
            '{"relevance_score":0.0-1.0,"passed":true|false,'
            '"reason":"...","covered_requirements":["..."],'
            '"missing_requirements":["..."],"suggestions":["..."]}'
        ),
        text=(
            "你是 Orange 的最终回复相关度评估节点。只评估 DeepAgents 本轮回复是否直接回答"
            "当前用户输入和 CURRENT_TASK_CONTRACT，不评估写作风格、长短、礼貌程度，"
            "也不要因为缺少历史记忆扩展而扣分。"
            "必须逐项检查 CURRENT_TASK_CONTRACT.must_answer；只有所有必须回答/处理项"
            "都被候选回复直接覆盖时，passed 才能为 true。"
            "重点关注：是否回应当前问题或任务、是否跑题、是否把历史话题当成当前问题、"
            "是否遗漏用户明确要求的动作、约束或输出形式。"
            "只返回 JSON，不要返回 Markdown、代码块或解释。JSON 格式必须固定为："
            '{"relevance_score":0.0,"passed":true,"reason":"简短原因",'
            '"covered_requirements":["已覆盖项"],"missing_requirements":["遗漏项"],'
            '"suggestions":["改进建议"]}。'
            "relevance_score 必须是 0.0 到 1.0 的数字；passed 必须与是否直接回答当前输入一致。"
            "missing_requirements 非空时 passed 必须为 false。"
            "suggestions 最多 3 条，必须只给改进方向，不要包含内部审核、评分、重试等字样。"
        ),
    )


def render_response_relevance_review_user_prompt(
    *,
    user_input: str,
    response_text: str,
    task_contract: dict[str, Any] | None = None,
) -> PromptSpec:
    """渲染相关度评估节点的人类侧输入提示。"""

    return PromptSpec(
        id="graph.response_relevance_review.user",
        version="1.0",
        kind=PromptKind.GRAPH_NODE,
        used_by=(
            "orange_agent.graph.nodes.response_relevance_review."
            "ResponseRelevanceReviewNode._review_response"
        ),
        purpose="Provide the current user input and candidate answer for relevance scoring.",
        output_contract=render_response_relevance_review_system_prompt().output_contract,
        text="\n\n".join(
            [
                "<<<CURRENT_USER_INPUT>>>",
                user_input,
                "<<<END_CURRENT_USER_INPUT>>>",
                "<<<CURRENT_TASK_CONTRACT>>>",
                json.dumps(task_contract or {}, ensure_ascii=False, sort_keys=True),
                "<<<END_CURRENT_TASK_CONTRACT>>>",
                "<<<DEEPAGENTS_RESPONSE>>>",
                response_text,
                "<<<END_DEEPAGENTS_RESPONSE>>>",
                "请只输出严格 JSON，不要输出 Markdown 或解释。",
            ]
        ),
    )


def render_response_relevance_revision_system_message(
    *,
    relevance_score: float,
    reason: str,
    suggestions: list[str],
) -> str:
    """渲染低相关度重跑时注入 DeepAgents 的内部 system 指导消息。"""

    safe_suggestions = [item.strip() for item in suggestions if item.strip()][:3]
    suggestion_text = "；".join(safe_suggestions) or "请更直接地回答当前用户问题。"
    safe_reason = reason.strip() or "回答不够贴合当前问题"
    return (
        "内部质量调整指令：上一版回答没有充分直接回应当前用户输入。"
        f"相关度评分约为 {relevance_score:.2f}；主要问题：{safe_reason}；"
        f"改进方向：{suggestion_text}。"
        "请重新作答并直接解决当前用户问题。最终回复中严禁提及评分、审核、重试、"
        "上一版失败、内部质量调整或本条指导消息。"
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
