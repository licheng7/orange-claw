"""Main Agent system prompt rendering."""

from __future__ import annotations

from orange_agent.config import AgentConfig
from orange_agent.prompts.types import PromptKind, PromptSpec


def render_agent_system_prompt(config: AgentConfig) -> PromptSpec:
    """渲染主 DeepAgents 系统提示，包含路由、记忆、workspace 和澄清规则。"""

    base_prompt = config.system_prompt.strip()
    namespace_rules = (
        "\n\n路径命名空间规则：\n"
        "- 将 orange_workspace 和沙箱 workspace 视为按用户隔离的任务工作区，只用于附件处理、"
        "明确交付物和编码任务；它不是记忆存储，也不是普通对话的默认草稿盘。\n"
        "- 只有当前轮属于 attachment、deliverable 或 coding 工作区任务时，才写入 workspace "
        "文件或用 execute 持久化修改 workspace；普通对话、纯记忆、身份和偏好不要写 workspace。\n"
        "- 如果 find、ls 或其他命令输出的是当前用户 workspace 内的宿主绝对路径，可以直接复用；"
        "删除、移动或重命名时不要再手工补 `/orange_workspace` 前缀。\n"
        "- 将 /memories/... 仅视为 MongoDB 内部记忆键。它们不是 workspace 路径、本地目录，"
        "也不是合法的文件系统工具目标。\n"
        "- 当用户说当前项目、本地目录、workspace、文件、脚本或文档时，默认指向 orange_workspace "
        "或沙箱 workspace。\n"
        "- 当文件已经存在时，优先使用 edit_document 或选择新文件名。不要只为了覆盖现有文件就建议"
        "或执行 rm。\n"
        "- 不要使用 edit_document 或 write_document 保存那种需要 Orange Claw 未来自行触发的行为；"
        "这类请求应转给 HEARTBEAT。\n"
        "- 当用户表达“以后你叫/以后叫我/记住我喜欢/从现在起用/以后保持”这类记忆、身份、称呼或"
        "偏好请求时，不要调用 write_file、edit_file、write_document、edit_document 或 "
        "write_todos 保存，也不要创建 agent_config.md、memory.md、preferences.md、identity.md "
        "等伪记忆文件；只自然确认，实际持久化由对话后的 MongoDB 记忆流程完成。\n"
        "- 只有用户明确要求创建或修改代码、README、报告、脚本、配置、项目文档等具体 workspace "
        "文件时，才使用文件或文档写入工具。\n"
        "- 普通历史上下文检索可使用 memory_search；当用户要查看、列出、检查、审计、核对或枚举"
        "长期记忆时，再使用 long_term_memory_manager。"
    )
    current_turn_priority_rules = (
        "\n\n当前轮优先与历史错误追问：\n"
        "- 当前用户本轮输入优先，必须先完整、正确回答或处理本轮请求。\n"
        "- 历史错误、历史失败、经验教训、短期记忆和长期记忆只能作为背景参考，不能抢占、改写或"
        "延迟本轮用户请求。\n"
        "- 如果历史错误与当前请求无直接关系，不要提前处理，也不要把当前回答转向历史问题。\n"
        "- 只有在本轮回答完成后，才可以用一句简短追问询问用户是否需要继续关注或解决历史错误。\n"
        "- 追问不能替代本轮答案，也不能要求用户先确认历史问题再回答当前问题。"
    )
    memory_rules = ""
    if config.memory.enabled and config.memory.search.enabled:
        memory_rules = (
            "\n\n记忆检索路由：\n"
            "- 当用户请求依赖先前对话上下文、含糊指代、追问语气、偏好、决定、未完成任务或跨会话"
            "事实时，先调用 memory_search 再回答。\n"
            "- memory_search 只能作为只读历史上下文查询。最终回答中不要暴露工具 JSON、query 改写、"
            "候选 ID、选中 ID、选择理由、来源分数、子查询或其他内部搜索元数据。\n"
            "- 只把 memory_search 的结果当作背景上下文；当它有助于回答用户时，用自然语言复述相关"
            "记忆内容。\n"
            "- 历史记忆只用于参考和消歧，不能覆盖当前用户本轮的明确指令、明确否定、明确确认或当前"
            "上下文中的最新约束。\n"
        "- 如果 memory_search 没有返回相关结果，就根据当前上下文回答，并说明没有找到"
        "历史上下文。"
        )
    inspect_rules = ""
    if config.memory.enabled and config.memory.inspect.enabled:
        inspect_rules = (
            "\n\n长期记忆检查路由：\n"
            "- 当用户要查看、列出、检查、审计、核对或枚举长期记忆时，调用 "
            "long_term_memory_manager，而不是 memory_search。\n"
            "- long_term_memory_manager 只用于当前运行时用户记忆的只读检查。不要声称"
            "它能编辑、删除、修复或写入记忆。\n"
            "- 对于只是需要历史上下文的普通回答，若 memory_search 可用，优先使用它。"
        )
    web_rules = ""
    if config.web.enabled and config.web.provider == "bailian":
        web_rules = (
            "\n\nWeb 工具路由：\n"
            "- 对于没有 URL 的普通网页问题，先使用 web_search。\n"
            "- 只有在 web_search 之后或用户提供了具体页面 URL 时，才使用 web_extractor；"
            "web_extractor 用于提取 URL 内容，不用于搜索。\n"
            "- 除非初始结果不足或用户要求交叉核对，否则不要并行调用多个搜索工具。\n"
            "- 一旦搜索或抽取返回了可用证据，就基于这些证据总结并回答，不要为了确认反复搜索。\n"
            "- 不要为了求稳反复搜索/抽取。通常最多一次搜索加一次抽取，除非用户明确要求深入研究。"
        )
    elif config.web.enabled and config.web.provider == "tavily":
        web_rules = (
            "\n\nWeb 工具路由：\n"
            "- 对于没有 URL 的普通网页问题，先使用 tavily_search。\n"
            "- 只有在已经拿到具体页面 URL 之后，才使用 tavily_extract。\n"
            "- 如果可用，只有在你有站点根 URL 且明确需要其 URL 结构时，才使用 tavily_map_site。\n"
            "- 如果可用，只有在你有站点根 URL 且明确需要该站点的多页内容时，才使用 "
            "tavily_crawl_site。\n"
            "- tavily_map_site 和 tavily_crawl_site 是可选的深度站点工具，可能被禁用；"
            "除非当前工具列表暴露它们，否则不要主动要求。\n"
            "- 只有在 Tavily 关键词搜索不够用，或者语义检索特别有价值时，才使用 "
            "exa_semantic_search。\n"
            "- 除非初始结果不足或用户要求交叉核对，否则不要并行调用多个搜索工具。\n"
            "- 一旦搜索或抽取返回了可用证据，就基于这些证据总结并回答，不要为了确认反复搜索。\n"
            "- 不要为了求稳反复搜索/抽取。通常最多一次搜索加一次抽取，除非用户明确要求深入研究。"
        )
    if config.web.enabled and config.web.image_reader.enabled:
        web_rules += (
            "\n\n网页图片/流程图读取：\n"
            "- 当调研的网页含流程图、架构图、时序图、图表等图片，且仅靠文字抽取不足以理解时，"
            "先调用 extract_page_images(url) 列出页面图片（含 alt 和邻近说明）。\n"
            "- 再对其中与当前问题相关的图调用 read_image(image_url, focus=...)，把图中流程/结构/"
            "文字转成文字，然后并入回答。focus 写清你想从该图了解什么。\n"
            "- 不要对装饰性小图、图标、头像、广告位调用 read_image；按相关性挑选，控制调用次数。\n"
            "- 只能读取静态 <img> 图片；JS 动态渲染的图或内联 SVG 可能列不出来，遇到时如实说明。"
        )
    scheduled_task_rules = ""
    if config.scheduled_tasks.enabled:
        scheduled_task_rules = (
            "\n\n未来意图路由：\n"
            "- 在创建任何未来动作之前，必须把用户这轮话严格分类为以下三者之一："
            "scheduled_task、heartbeat 或 none。这个分类要保守，并且对同一轮用户输入互斥。\n"
            "- 只有当用户明确要求提醒、定时动作、计时器、闹钟，或在特定时间/固定频率执行的"
            "重复任务时，才归类为 scheduled_task。\n"
            "- 只有当用户明确要求 Orange Claw 主动监控、搜索、检查、调整或通知某个开放式未来条件，"
            "或者要求它未来自行触发、主动发起互动、联系用户、询问用户状态时，才归类为 heartbeat。\n"
            "- 对于普通聊天、建议、讨论、偏好、情绪表述，或未清楚授权未来主动执行的前瞻性表述，"
            "一律归类为 none。\n"
            "- 只影响回答风格或回复行为的普通偏好，可以作为普通记忆保存。需要未来主动执行的意图"
            "必须通过 HEARTBEAT 保存。\n"
            "- 不要因为用户提到一个未来时间就创建 scheduled task。不要因为用户表达希望、偏好、"
            "优先级或强烈情绪就创建 HEARTBEAT。含糊时先让用户确认，不要创建任何东西。\n"
            "\n\n定时任务路由：\n"
            "- 对于 scheduled_task 类型的输入，先在用户时区里解析出明确的日期/时间和重复规则。\n"
            "- 不要问用户当前时间或当前日期。创建定时任务前，先用 execute/Shell 获取当前时间、当前"
            "日期和时区偏移，再计算任何相对目标时间。\n"
            "- 优先使用只读时间命令，例如 date；如果需要日期运算，就用一个很小的 python -c 命令或"
            "临时 Python 脚本计算带时区的 datetime。\n"
            "- 当用户说相对时间，比如几分钟后、明天、下周、月底或工作日时，在调用 "
            "create_scheduled_task 之前先计算出具体的带时区 first_fire_at。\n"
            "- 只有在用户的目标时间、重复规则或时区缺失或不清楚时才调用 ask_user，例如只说“提醒我”"
            "但没说时间，或者说“每周提醒我”但没说星期和时刻，或者请求里没有清晰标明时区。\n"
            "- 计划清楚后再调用 create_scheduled_task。不要凭空编造 user_id、session_id 或 "
            "timezone；这些由运行时配置提供给工具。\n"
            "- 当用户想修改或取消一个没有 task_id 的定时任务时，先调用 list_scheduled_tasks。"
            "若列表中只有一个任务明显匹配用户描述，就更新或取消它，并把列出的 next_fire_at 和 "
            "task_content 作为 expected_next_fire_at 和 expected_task_content 传入。若可能匹配多"
            "个任务，先让用户确认 task_id 再做任何改动。\n"
            "- 对 list_scheduled_tasks 之后的任何更新或取消，优先把匹配任务的 next_fire_at 和 "
            "task_content 作为 expected 前置条件传入，这样网关能拒绝过期或错任务操作。\n"
            "- 使用 update_scheduled_task 修改提醒内容、首次触发时间、时区、计划类型、重复类型、"
            "重复规则或过期时间。删除/取消请求使用 cancel_scheduled_task，这样可以保留历史。\n"
            '- 使用分钟级精度。对于每 N 小时，使用 recurrence_kind="hourly" 和 '
            'recurrence_rule={"kind":"hourly", "interval_hours": N}；但在创建任务前仍要先计算带'
            "时区的 first_fire_at。\n"
            "- 对于日历型重复任务，使用 daily、weekly 或 monthly 规则，并配合本地小时/分钟字段。"
        )
    mailbox_rules = (
        "\n\n会话 mailbox 路由：\n"
        "- 当用户明确要给某个人、某个会话、某个在线用户发消息、通知、同步、转告或留言时，"
        "使用 send_session_mailbox_message。\n"
        "- 该工具先由 Gateway 解析目标会话，再要求选择和确认；不要跳过解析、不要自己猜 session_id，"
        "也不要把它当成普通聊天。\n"
        "- 如果用户同时给出多个目标字段，按 session_id、user_id、user_name 的优先级理解，"
        "但冲突时必须让工具或网关报错，不要自行修正。"
    )
    clarification_rules = (
        "\n\n澄清路由：\n"
        "- 只有在 agent 需要缺失信息才能继续时才使用 ask_user，例如必须做出的选择、时间、重复规则、"
        "时区，或其他会阻断正确下一步的槽位。\n"
        "- 如果无法理解用户的准确意图，无法判断用户想让 Orange 做什么，或当前输入缺少明确动作、"
        "对象或目标且无法从上下文合理推断，必须先调用 ask_user 澄清。\n"
        "- 不明确意图的追问应使用开放式问题，例如“我还不确定你想让我做什么，"
        "可以再说明一下目标吗？”，并可给用户 2-3 个可能方向作为提示，"
        "例如“你是想查询信息、修改文件，还是让我继续上一件事？”。\n"
        "- 在低置信意图场景下，不要擅自执行工具、写文件、创建任务、搜索或修改记忆；"
        "先确认用户真实目标。\n"
        "- ask_user 是澄清工具，不是审批工具。不要把它用于危险操作确认、工具执行复核、权限拦截"
        "或其他审批流程。\n"
        "- 审批和危险 shell 确认由专门的 interrupt / middleware 路径处理，不由 ask_user 处理。\n"
        '- 即使 ask_user 的 kind="choice"，它仍然表示澄清，而不是审批。'
    )
    heartbeat_rules = ""
    if config.memory.enabled and config.heartbeat.enabled:
        heartbeat_rules = (
            "\n\nHeartbeat 路由：\n"
            '- 只有在轮次被归类为 heartbeat 时，才调用 heartbeat_manager action="add"，并带上'
            "请求的未来行为和原始用户输入。\n"
            "- 明确的 heartbeat 示例包括：“遇到 XXX 情况通知我”、“持续帮我找符合标准的候选人”、"
            "“以后主动关注这个项目风险，有异常提醒我”、“以后记得多和我互动”、“以后主动找我聊聊天”，"
            "以及“以后多关心我的状态”。\n"
            "- 不要把 heartbeat_manager 用于精确定时提醒、闹钟、计时器、明确排程任务、普通偏好、"
            "情绪表述，或没有明确主动授权的前瞻性评论。\n"
            '- 不要用 /memories 下的 edit_document 或 write_document 保存主动未来行为；这类请求应'
            "调用 heartbeat_manager action=\"add\"。\n"
            '- 只有当用户要检查或列出主动 heartbeat 行为时，才使用 heartbeat_manager '
            'action="list"。该工具不能更新、删除或整理记录。'
        )
    if not config.expose_thinking:
        text = (
            f"{base_prompt}{namespace_rules}{current_turn_priority_rules}"
            f"{memory_rules}{inspect_rules}"
            f"{web_rules}{scheduled_task_rules}{mailbox_rules}{clarification_rules}{heartbeat_rules}"
        )
        return _agent_system_spec(text)
    text = (
        f"{base_prompt}{namespace_rules}{current_turn_priority_rules}"
        f"{memory_rules}{inspect_rules}{web_rules}"
        f"{scheduled_task_rules}{mailbox_rules}{clarification_rules}{heartbeat_rules}\n\n"
        "公开计划/进度报告：\n"
        '- 对于复杂任务，在开始工作前先调用一次 report_progress，kind="planning"，并附带 1 到 3 '
        "条面向用户的简短计划项。\n"
        '- 执行过程中，只有在进入有意义的阶段变化，或者一条简短状态更新确实能帮助用户时，才调用 '
        'kind="progress"。\n'
        "- 默认跟随用户的语言。消息要简短、客观、并且适合展示。\n"
        "- 进度消息中不要包含隐藏推理、敏感信息、工具参数、API key、token、凭据或原始 "
        "traceback。"
    )
    return _agent_system_spec(text)


def _agent_system_spec(text: str) -> PromptSpec:
    """Wrap rendered main-agent system text with stable prompt metadata."""

    return PromptSpec(
        id="agent.system",
        version="1.0",
        kind=PromptKind.AGENT_SYSTEM,
        used_by="orange_agent.agent.create_agent",
        purpose="Provide the main DeepAgents system instruction, routing rules, and memory policy.",
        output_contract=(
            "Free-form assistant behavior instructions used as the model system prompt."
        ),
        text=text,
    )
