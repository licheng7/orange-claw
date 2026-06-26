import pytest
from orange_agent.config import IntentSplitNodeConfig
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY, IntentSplitNode
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY


class FakeSplitMessage:
    """Simple chat response object with content."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeSplitModel:
    """Fake async split model for node behavior tests."""

    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        """Store scripted response content or exception."""

        self.content = content
        self.exc = exc
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted split result."""

        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return FakeSplitMessage(self.content or '[{"查询天气": ["天气"]}]')


@pytest.mark.asyncio
async def test_intent_split_returns_single_intent_array() -> None:
    model = FakeSplitModel(
        '[{"sub_intent":"查询今天北京天气","keywords":["北京","天气"],"intent_type":"read"}]'
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "查询今天北京天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {
                "sub_intent": "查询今天北京天气",
                "keywords": ["北京", "天气"],
                "intent_type": "read",
            }
        ]
    }
    assert model.calls


@pytest.mark.asyncio
async def test_intent_split_prefers_query_rewrite_result() -> None:
    model = FakeSplitModel(
        '[{"sub_intent":"查询明天上海天气","keywords":["上海","天气"],"intent_type":"read"}]'
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "查天气"}],
            "query_rewrite_result": "查询明天上海天气",
        }
    )

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {
                "sub_intent": "查询明天上海天气",
                "keywords": ["上海", "天气"],
                "intent_type": "read",
            }
        ]
    }
    assert model.calls[0][1].content == "查询明天上海天气"


@pytest.mark.asyncio
async def test_intent_split_splits_compound_intent_and_keywords() -> None:
    model = FakeSplitModel(
        """
[
  {"sub_intent": "查天气", "keywords": ["天气", "北京", "天气", ""], "intent_type": "read"},
  {"sub_intent": "订明早闹钟", "keywords": ["闹钟", "明早"], "intent_type": "write"}
]
"""
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node(
        {"messages": [{"role": "human", "content": "查天气，然后订明早闹钟"}]}
    )

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": ["天气", "北京"], "intent_type": "read"},
            {
                "sub_intent": "订明早闹钟",
                "keywords": ["闹钟", "明早"],
                "intent_type": "write",
            },
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_normalizes_legacy_single_key_json() -> None:
    model = FakeSplitModel('[{"查天气": ["天气", "北京", "天气"]}]')
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "human", "content": "查天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": ["天气", "北京"], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_trims_to_max_sub_intents() -> None:
    model = FakeSplitModel(
        '[{"一": ["a"]}, {"二": ["b"]}, {"三": ["c"]}]',
    )
    node = IntentSplitNode(_enabled_config(max_sub_intents=2), model=model)

    result = await node({"messages": [{"role": "user", "content": "一二三"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "一", "keywords": ["a"], "intent_type": "read"},
            {"sub_intent": "二", "keywords": ["b"], "intent_type": "read"},
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_disabled_returns_single_input_without_calling_model() -> None:
    model = FakeSplitModel('[{"不应调用": ["x"]}]')
    node = IntentSplitNode(
        IntentSplitNodeConfig(enabled=False, context_window=10, max_sub_intents=5),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "原始输入"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "原始输入", "keywords": [], "intent_type": "read"}
        ]
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_intent_split_disabled_returns_rewrite_without_calling_model() -> None:
    model = FakeSplitModel('[{"不应调用": ["x"]}]')
    node = IntentSplitNode(
        IntentSplitNodeConfig(enabled=False, context_window=10, max_sub_intents=5),
        model=model,
    )

    result = await node(
        {
            "messages": [{"role": "user", "content": "原始输入"}],
            "query_rewrite_result": "改写后的 query",
        }
    )

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "改写后的 query", "keywords": [], "intent_type": "read"}
        ]
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_intent_split_empty_input_returns_empty_result() -> None:
    model = FakeSplitModel('[{"不应调用": ["x"]}]')
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "assistant", "content": "hello"}]})

    assert result == {INTENT_SPLIT_STATE_KEY: []}
    assert model.calls == []


@pytest.mark.asyncio
async def test_intent_split_skips_when_memory_route_is_not_full_recall() -> None:
    model = FakeSplitModel('[{"sub_intent":"不应调用"}]')
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "继续"}],
            MEMORY_ROUTE_RESULT_STATE_KEY: {
                "mode": "rewrite_only",
                "reason": "test",
                "confidence": 1.0,
            },
        }
    )

    assert result == {INTENT_SPLIT_STATE_KEY: []}
    assert model.calls == []


@pytest.mark.asyncio
async def test_intent_split_falls_back_on_model_failure_or_bad_json() -> None:
    failing_node = IntentSplitNode(
        _enabled_config(),
        model=FakeSplitModel(exc=RuntimeError("split failed")),
    )
    malformed_node = IntentSplitNode(_enabled_config(), model=FakeSplitModel("not json"))

    failing_result = await failing_node({"messages": [{"role": "user", "content": "hello"}]})
    malformed_result = await malformed_node(
        {"messages": [{"role": "user", "content": "hello"}]}
    )

    assert failing_result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "hello", "keywords": [], "intent_type": "read"}
        ]
    }
    assert malformed_result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "hello", "keywords": [], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_falls_back_to_rewrite_on_model_failure_or_bad_json() -> None:
    failing_node = IntentSplitNode(
        _enabled_config(),
        model=FakeSplitModel(exc=RuntimeError("split failed")),
    )
    malformed_node = IntentSplitNode(_enabled_config(), model=FakeSplitModel("not json"))
    state = {
        "messages": [{"role": "user", "content": "hello"}],
        "query_rewrite_result": "rewritten hello",
    }

    failing_result = await failing_node(state)
    malformed_result = await malformed_node(state)

    assert failing_result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "rewritten hello", "keywords": [], "intent_type": "read"}
        ]
    }
    assert malformed_result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "rewritten hello", "keywords": [], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_parses_markdown_fenced_json() -> None:
    model = FakeSplitModel(
        '```json\n[{"sub_intent":"查天气","keywords":["天气"],"intent_type":"read"}]\n```'
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "查天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": ["天气"], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_parses_python_literal_response() -> None:
    model = FakeSplitModel(
        """[
    {'sub_intent': '查天气', 'keywords': ['天气'], 'intent_type': 'read'}
]"""
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "查天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": ["天气"], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_parses_bare_keys_response() -> None:
    model = FakeSplitModel(
        '[{sub_intent: "查天气", keywords: ["天气"], intent_type: "read"}]'
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "查天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": ["天气"], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_extracts_json_from_explanatory_text() -> None:
    model = FakeSplitModel(
        '下面是拆分结果：\n[{"sub_intent":"查天气","keywords":["天气"],"intent_type":"read"}]\n谢谢'
    )
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "查天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": ["天气"], "intent_type": "read"}
        ]
    }


@pytest.mark.asyncio
async def test_intent_split_logs_compact_warning_for_unparseable_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("WARNING", logger="orange_agent")
    model = FakeSplitModel("not json at all")
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "查天气"}]})

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "查天气", "keywords": [], "intent_type": "read"}
        ]
    }
    assert any(
        "agent.graph.intent_split.parse_failed" in record.message for record in caplog.records
    )
    assert all(record.exc_info is None for record in caplog.records)
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrite_value", ["", "   ", None, ["bad"]])
async def test_intent_split_ignores_unusable_query_rewrite_result(rewrite_value) -> None:  # noqa: ANN001
    model = FakeSplitModel('[{"原始输入": ["原始"]}]')
    node = IntentSplitNode(_enabled_config(), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "原始输入"}],
            "query_rewrite_result": rewrite_value,
        }
    )

    assert result == {
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "原始输入", "keywords": ["原始"], "intent_type": "read"}
        ]
    }
    assert model.calls[0][1].content == "原始输入"


@pytest.mark.asyncio
async def test_intent_split_truncates_user_input() -> None:
    model = FakeSplitModel('[{"01234": ["0"]}]')
    node = IntentSplitNode(_enabled_config(context_window=5), model=model)

    await node(
        {
            "messages": [{"role": "user", "content": "not used"}],
            "query_rewrite_result": "0123456789",
        }
    )

    assert model.calls[0][1].content == "01234"


def _enabled_config(
    context_window: int = 100,
    max_sub_intents: int = 5,
) -> IntentSplitNodeConfig:
    """Return a valid enabled intent split config for tests."""

    return IntentSplitNodeConfig(
        enabled=True,
        model="split-model",
        address="split-service",
        url="https://split.example.test/v1",
        api_key="split-key",
        context_window=context_window,
        max_sub_intents=max_sub_intents,
    )
