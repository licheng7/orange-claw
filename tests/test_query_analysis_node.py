import pytest
from orange_agent.config import QueryAnalysisNodeConfig
from orange_agent.graph.clarification import (
    DEFAULT_CLARIFICATION_OPTIONS,
    FREEFORM_CLARIFICATION_OPTION,
)
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_analysis import QueryAnalysisNode
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
)
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.user_resident_memory import (
    RESIDENT_EXPLICIT_MEMORIES_STATE_KEY,
    RESIDENT_LONG_TERM_RULES_STATE_KEY,
    RESIDENT_RECENT_INTERESTS_STATE_KEY,
    RESIDENT_USER_IDENTITY_STATE_KEY,
    RESIDENT_USER_PREFERENCES_STATE_KEY,
    merge_resident_long_term_memory,
)
from orange_agent.prompts.graph_nodes import render_query_analysis_prompt


class FakeAnalysisMessage:
    """Simple chat response object with content."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeAnalysisModel:
    """Fake async query-analysis model for node behavior tests."""

    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        """Store scripted content or exception and initialize call capture."""

        self.content = content or (
            '{"action":"rewrite","rewritten_query":"查询 pytest 记忆",'
            '"intents":[{"sub_intent":"查询 pytest 记忆","keywords":["pytest"],'
            '"intent_type":"read"}]}'
        )
        self.exc = exc
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted analysis response."""

        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return FakeAnalysisMessage(self.content)


@pytest.mark.asyncio
async def test_query_analysis_returns_rewrite_and_intents() -> None:
    model = FakeAnalysisModel()
    node = QueryAnalysisNode(_enabled_config(), model=model)

    result = await node(_state("查 pytest"))

    assert result == {
        QUERY_REWRITE_STATE_KEY: "查询 pytest 记忆",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
        "intent_split_result": [
            {
                "sub_intent": "查询 pytest 记忆",
                "keywords": ["pytest"],
                "intent_type": "read",
            }
        ],
    }
    assert len(model.calls) == 1
    assert "<<<CURRENT_USER_INPUT>>>" in model.calls[0][1].content


@pytest.mark.asyncio
async def test_query_analysis_returns_clarification_request() -> None:
    """Clarification options should be executable predictions plus free-form entry."""

    model = FakeAnalysisModel(
        '{"action":"clarify","question":"你想处理哪个对象？",'
        '"options":["补充对象","说明目标"],"reason":"missing_object"}'
    )
    node = QueryAnalysisNode(_enabled_config(), model=model)

    result = await node(_state("帮我弄一下"))

    assert result == {
        QUERY_REWRITE_STATE_KEY: "帮我弄一下",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "clarify",
        "intent_split_result": [],
        "clarification_request": {
            "interrupt_id": result["clarification_request"]["interrupt_id"],
            "question": "你想处理哪个对象？",
            "options": [
                *DEFAULT_CLARIFICATION_OPTIONS,
                FREEFORM_CLARIFICATION_OPTION,
            ],
            "source": "query_analysis",
            "reason": "missing_object",
        },
    }


@pytest.mark.asyncio
async def test_query_analysis_falls_back_on_model_failure_or_bad_json() -> None:
    failing_node = QueryAnalysisNode(
        _enabled_config(),
        model=FakeAnalysisModel(exc=RuntimeError("analysis failed")),
    )
    malformed_node = QueryAnalysisNode(_enabled_config(), model=FakeAnalysisModel("not json"))

    failing = await failing_node(_state("hello"))
    malformed = await malformed_node(_state("hello"))

    expected = {
        QUERY_REWRITE_STATE_KEY: "hello",
        "intent_split_result": [
            {"sub_intent": "hello", "keywords": [], "intent_type": "read"}
        ],
    }
    assert failing == {**expected, QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "model_error"}
    assert malformed == {**expected, QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "parse_error"}


@pytest.mark.asyncio
async def test_query_analysis_low_overlap_falls_back_to_original_input() -> None:
    model = FakeAnalysisModel(
        '{"action":"rewrite","rewritten_query":"总结 Redis checkpoint 迁移",'
        '"intents":[{"sub_intent":"总结 Redis checkpoint 迁移","keywords":["Redis"]}]}'
    )
    node = QueryAnalysisNode(_enabled_config(), model=model)

    result = await node(_state("帮我查上海明天天气"))

    assert result == {
        QUERY_REWRITE_STATE_KEY: "帮我查上海明天天气",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "low_overlap",
        "intent_split_result": [
            {
                "sub_intent": "帮我查上海明天天气",
                "keywords": [],
                "intent_type": "read",
            }
        ],
    }


@pytest.mark.asyncio
async def test_query_analysis_reference_input_can_use_memory_context() -> None:
    model = FakeAnalysisModel(
        '{"action":"rewrite","rewritten_query":"查询 Orange Claw 的配置",'
        '"intents":[{"sub_intent":"查询 Orange Claw 的配置","keywords":["Orange Claw"]}]}'
    )
    node = QueryAnalysisNode(_enabled_config(), model=model)

    result = await node(_state("它呢"))

    assert result[QUERY_REWRITE_STATE_KEY] == "查询 Orange Claw 的配置"
    assert result[QUERY_REWRITE_FALLBACK_REASON_STATE_KEY] == ""


@pytest.mark.asyncio
async def test_query_analysis_skips_when_route_is_not_full_recall() -> None:
    model = FakeAnalysisModel()
    node = QueryAnalysisNode(_enabled_config(), model=model)
    state = _state("继续")
    state[MEMORY_ROUTE_RESULT_STATE_KEY] = {
        "mode": "rewrite_only",
        "reason": "test",
        "confidence": 1.0,
    }

    result = await node(state)

    assert result == {
        QUERY_REWRITE_STATE_KEY: "继续",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "memory_route_not_full_recall",
        INTENT_SPLIT_STATE_KEY: [],
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_query_analysis_unknown_route_defaults_to_full_recall() -> None:
    """Unknown route modes should use the same full_recall fallback as the runtime."""

    model = FakeAnalysisModel()
    node = QueryAnalysisNode(_enabled_config(), model=model)
    state = _state("查 pytest")
    state[MEMORY_ROUTE_RESULT_STATE_KEY] = {
        "mode": "bogus_mode",
        "reason": "test",
        "confidence": 1.0,
    }

    result = await node(state)

    assert result[QUERY_REWRITE_STATE_KEY] == "查询 pytest 记忆"
    assert result[QUERY_REWRITE_FALLBACK_REASON_STATE_KEY] == ""
    assert result[INTENT_SPLIT_STATE_KEY] == [
        {"sub_intent": "查询 pytest 记忆", "keywords": ["pytest"], "intent_type": "read"}
    ]
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_query_analysis_prompt_trims_old_memory_without_extra_model_call() -> None:
    model = FakeAnalysisModel()
    node = QueryAnalysisNode(_enabled_config(context_window=760), model=model)

    await node(
        {
            **_state("帮我查 pytest"),
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [{"turn_id": "old", "user_message": "旧短期记忆" * 80}],
                "recent_turns": [
                    {"turn_id": "last", "user_message": "最后短期记忆 pytest"}
                ],
            },
        }
    )

    prompt = model.calls[0][1].content
    assert len(model.calls) == 1
    assert "最后短期记忆 pytest" in prompt
    assert "旧短期记忆" not in prompt


@pytest.mark.asyncio
async def test_query_analysis_merges_resident_long_term_memory_sections() -> None:
    """Resident long-term sections should be visible in analysis prompts."""

    model = FakeAnalysisModel()
    node = QueryAnalysisNode(_enabled_config(), model=model)

    await node(
        {
            **_state("帮我查 pytest"),
            RESIDENT_USER_IDENTITY_STATE_KEY: [{"assistant_name": "小橘子"}],
            RESIDENT_USER_PREFERENCES_STATE_KEY: [{"text": "concise answers"}],
            RESIDENT_RECENT_INTERESTS_STATE_KEY: [{"text": "bubble sort"}],
            RESIDENT_EXPLICIT_MEMORIES_STATE_KEY: [{"text": "remember the plan"}],
            RESIDENT_LONG_TERM_RULES_STATE_KEY: [{"text": "always explain tradeoffs"}],
        }
    )

    prompt = model.calls[0][1].content
    assert "小橘子" in prompt
    assert "concise answers" in prompt
    assert "bubble sort" in prompt
    assert "remember the plan" in prompt
    assert "always explain tradeoffs" in prompt


@pytest.mark.asyncio
async def test_query_analysis_prompt_marks_attachment_as_reference_target() -> None:
    """Attachment metadata should tell analysis that document references mean this upload."""

    model = FakeAnalysisModel(
        '{"action":"rewrite","rewritten_query":"总结本轮附件 report.pdf",'
        '"intents":[{"sub_intent":"总结本轮附件 report.pdf","keywords":["report.pdf"]}]}'
    )
    node = QueryAnalysisNode(_enabled_config(), model=model)

    await node(
        {
            **_state("总结这个文档"),
            "attachment_context": {
                "filename": "report.pdf",
                "mime_type": "application/pdf",
                "size_bytes": 1234,
            },
        }
    )

    prompt = model.calls[0][1].content
    assert "附件上下文" in prompt
    assert "<<<CURRENT_TURN_ATTACHMENTS>>>" in prompt
    assert "<<<END_CURRENT_TURN_ATTACHMENTS>>>" in prompt
    assert "report.pdf" in prompt
    assert "这个文档" in prompt
    assert "优先理解为本轮附件" in prompt
    assert "任务对象就是本轮附件本身" in prompt
    assert "历史对话中的对象" in prompt


@pytest.mark.asyncio
async def test_query_analysis_falls_back_when_attachment_summary_drifts_to_failure() -> None:
    """Attachment summarize requests must not become stale failure analysis."""

    model = FakeAnalysisModel(
        '{"action":"rewrite","rewritten_query":"总结附件解析失败原因，模型调用超时",'
        '"intents":[{"sub_intent":"总结附件解析失败原因","keywords":["附件"]}]}'
    )
    node = QueryAnalysisNode(_enabled_config(), model=model)

    result = await node(
        {
            **_state("总结这个文档"),
            "attachment_context": {
                "filename": "report.pdf",
                "mime_type": "application/pdf",
                "size_bytes": 1234,
            },
        }
    )

    assert result == {
        QUERY_REWRITE_STATE_KEY: "总结这个文档",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "attachment_failure_drift",
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "总结这个文档", "keywords": [], "intent_type": "read"}
        ],
    }


@pytest.mark.asyncio
async def test_query_analysis_falls_back_for_implicit_attachment_summary_failure_drift() -> None:
    """Attachment summarize requests may omit the target when the upload is current."""

    model = FakeAnalysisModel(
        '{"action":"rewrite","rewritten_query":"总结附件解析失败原因，Request timed out",'
        '"intents":[{"sub_intent":"总结附件解析失败原因","keywords":["附件"]}]}'
    )
    node = QueryAnalysisNode(_enabled_config(), model=model)

    result = await node(
        {
            **_state("总结一下"),
            "attachment_context": {
                "filename": "report.pdf",
                "mime_type": "application/pdf",
                "size_bytes": 1234,
            },
        }
    )

    assert result == {
        QUERY_REWRITE_STATE_KEY: "总结一下",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "attachment_failure_drift",
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "总结一下", "keywords": [], "intent_type": "read"}
        ],
    }


def test_query_analysis_prompt_length_accounts_for_attachment_priority_instruction() -> None:
    """Attachment memory adds a final instruction that must be counted in budgets."""

    node = QueryAnalysisNode(_enabled_config())
    user_input = "总结这个文档"
    plain_memory = "附件上下文：\n无"
    attachment_memory = "\n".join(
        [
            "附件上下文：",
            "<<<CURRENT_TURN_ATTACHMENTS>>>",
            "文件名：report.pdf",
            "<<<END_CURRENT_TURN_ATTACHMENTS>>>",
        ]
    )

    assert node._prompt_length(user_input, plain_memory) == len(
        render_query_analysis_prompt(user_input, plain_memory).text
    )
    assert node._prompt_length(user_input, attachment_memory) == len(
        render_query_analysis_prompt(user_input, attachment_memory).text
    )


def test_merge_resident_long_term_memory_keeps_resident_sections_first() -> None:
    """Resident sections should overwrite stable recall sections and prefix recent topics."""

    merged = merge_resident_long_term_memory(
        {
            "user_identity": [{"assistant_name": "旧助手"}],
            "recent_interested_topics": [{"text": "recalled topic"}],
            "compressed_memories": [{"text": "compressed"}],
        },
        {
            RESIDENT_USER_IDENTITY_STATE_KEY: [{"assistant_name": "小橘子"}],
            RESIDENT_USER_PREFERENCES_STATE_KEY: [{"text": "concise answers"}],
            RESIDENT_RECENT_INTERESTS_STATE_KEY: [{"text": "bubble sort"}],
            RESIDENT_EXPLICIT_MEMORIES_STATE_KEY: [{"text": "remember the plan"}],
            RESIDENT_LONG_TERM_RULES_STATE_KEY: [{"text": "always explain tradeoffs"}],
        },
    )

    assert merged["user_identity"] == [{"assistant_name": "小橘子"}]
    assert merged["user_preferences"] == [{"text": "concise answers"}]
    assert merged["recent_interested_topics"] == [
        {"text": "bubble sort"},
        {"text": "recalled topic"},
    ]
    assert merged["compressed_memories"] == [{"text": "compressed"}]
    assert merged["long_term_rules"] == [{"text": "always explain tradeoffs"}]


def _state(user_input: str) -> dict[str, object]:
    """Return a minimal full_recall graph state for query analysis tests."""

    return {
        "messages": [{"role": "user", "content": user_input}],
        MEMORY_ROUTE_RESULT_STATE_KEY: {
            "mode": "full_recall",
            "reason": "test",
            "confidence": 1.0,
        },
    }


def _enabled_config(context_window: int = 4096) -> QueryAnalysisNodeConfig:
    """Return a valid enabled query analysis config for tests."""

    return QueryAnalysisNodeConfig(
        enabled=True,
        model="analysis-model",
        address="analysis-service",
        url="https://analysis.example.test/v1",
        api_key="analysis-key",
        context_window=context_window,
        max_sub_intents=3,
    )
