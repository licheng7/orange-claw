import pytest
from orange_agent.config import QueryRewriteNodeConfig
from orange_agent.graph.nodes.long_term_memory_load import USER_LONG_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
    QueryRewriteNode,
)
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY


class FakeRewriteMessage:
    """Simple chat response object with content."""

    def __init__(self, content) -> None:  # noqa: ANN001
        """Store fake model content."""

        self.content = content


class FakeRewriteModel:
    """Fake async rewrite model for node behavior tests."""

    def __init__(self, content="改写后的查询", exc: Exception | None = None) -> None:  # noqa: ANN001
        """Store scripted response content or exception."""

        self.contents = list(content) if isinstance(content, list) else [content]
        self.exc = exc
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted rewrite result."""

        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        index = min(len(self.calls) - 1, len(self.contents) - 1)
        return FakeRewriteMessage(self.contents[index])


@pytest.mark.asyncio
async def test_query_rewrite_disabled_returns_original_input_without_calling_model() -> None:
    model = FakeRewriteModel("不应调用")
    node = QueryRewriteNode(
        QueryRewriteNodeConfig(enabled=False, context_window=10),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "呃 帮我查一下它"}]})

    assert result == {
        QUERY_REWRITE_STATE_KEY: "呃 帮我查一下它",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "disabled",
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_query_rewrite_unconfigured_returns_original_input_without_calling_model() -> None:
    model = FakeRewriteModel("不应调用")
    node = QueryRewriteNode(QueryRewriteNodeConfig(enabled=True), model=model)

    result = await node({"messages": [{"role": "user", "content": "原始输入"}]})

    assert result == {
        QUERY_REWRITE_STATE_KEY: "原始输入",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "unconfigured",
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_query_rewrite_empty_input_returns_empty_string() -> None:
    model = FakeRewriteModel("不应调用")
    node = QueryRewriteNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "assistant", "content": "hello"}]})

    assert result == {
        QUERY_REWRITE_STATE_KEY: "",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_query_rewrite_returns_model_text() -> None:
    model = FakeRewriteModel("查询 Orange Claw 的配置")
    node = QueryRewriteNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "human", "content": "嗯 查下它的配置"}]})

    assert result == {
        QUERY_REWRITE_STATE_KEY: "查询 Orange Claw 的配置",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
    }
    assert model.calls


@pytest.mark.asyncio
async def test_query_rewrite_falls_back_on_failure_empty_or_non_text_response() -> None:
    state = {"messages": [{"role": "user", "content": "原始输入"}]}
    failing_node = QueryRewriteNode(
        _enabled_config(),
        model=FakeRewriteModel(exc=RuntimeError("rewrite failed")),
    )
    empty_node = QueryRewriteNode(_enabled_config(), model=FakeRewriteModel("  "))
    non_text_node = QueryRewriteNode(_enabled_config(), model=FakeRewriteModel({"text": "bad"}))

    failing_result = await failing_node(state)
    empty_result = await empty_node(state)
    non_text_result = await non_text_node(state)

    assert failing_result == {
        QUERY_REWRITE_STATE_KEY: "原始输入",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "model_error",
    }
    assert empty_result == {
        QUERY_REWRITE_STATE_KEY: "原始输入",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "empty_output",
    }
    assert non_text_result == {
        QUERY_REWRITE_STATE_KEY: "原始输入",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "empty_output",
    }


@pytest.mark.asyncio
async def test_query_rewrite_prompt_keeps_current_input_when_memory_exceeds_window() -> None:
    model = FakeRewriteModel(["压缩记忆", "改写"])
    node = QueryRewriteNode(_enabled_config(context_window=120), model=model)
    current_input = "当前输入0123456789" * 20

    await node(
        {
            "messages": [{"role": "user", "content": current_input}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [],
                "recent_turns": [
                    {"turn_id": "turn-1", "user_message": "短期内容" * 200}
                ],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "长期偏好" * 200}],
                "long_term_rules": [],
                "recent_interested_topics": [],
                "explicit_memories": [],
                "compressed_memories": [],
            },
        }
    )

    prompt = model.calls[-1][1].content
    assert prompt.startswith("<<<CURRENT_USER_INPUT>>>")
    assert current_input in prompt
    assert "<<<END_CURRENT_USER_INPUT>>>" in prompt
    assert "<<<MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>" in prompt
    assert "最终确认：改写对象只能是上方 CURRENT_USER_INPUT 标记内的当前用户输入。" in prompt
    assert prompt.endswith("请只输出针对上述当前用户输入的改写后 query 文本。")


@pytest.mark.asyncio
async def test_query_rewrite_prompt_drops_old_short_turns_before_last_turn() -> None:
    model = FakeRewriteModel("查询上海天气")
    node = QueryRewriteNode(_enabled_config(context_window=540), model=model)

    await node(
        {
            "messages": [{"role": "user", "content": "帮我查上海天气"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [
                    {"turn_id": "old-1", "user_message": "最旧短期记忆" * 20},
                    {"turn_id": "old-2", "user_message": "较新短期记忆" * 2},
                ],
                "recent_turns": [
                    {"turn_id": "last-1", "user_message": "最后一轮短期记忆"}
                ],
            },
        }
    )

    prompt = model.calls[0][1].content
    assert "最旧短期记忆" not in prompt
    assert "较新短期记忆" in prompt
    assert "最后一轮短期记忆" in prompt


@pytest.mark.asyncio
async def test_query_rewrite_prompt_preserves_complete_long_memory_before_compression() -> None:
    model = FakeRewriteModel("查询上海天气")
    node = QueryRewriteNode(_enabled_config(context_window=700), model=model)

    await node(
        {
            "messages": [{"role": "user", "content": "帮我查上海天气"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [{"turn_id": "old-1", "user_message": "旧短期记忆" * 30}],
                "recent_turns": [{"turn_id": "last-1", "user_message": "最后短期记忆"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "长期偏好完整保留-A" * 8}],
                "long_term_rules": [],
                "recent_interested_topics": [],
                "explicit_memories": [],
                "compressed_memories": [],
            },
        }
    )

    prompt = model.calls[0][1].content
    assert "旧短期记忆" not in prompt
    assert "最后短期记忆" in prompt
    assert "长期偏好完整保留-A" * 8 in prompt
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_query_rewrite_compresses_memory_when_protected_parts_exceed_window() -> None:
    model = FakeRewriteModel(["压缩后的偏好", "查询上海天气"])
    node = QueryRewriteNode(_enabled_config(context_window=650), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "帮我查上海天气"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [{"turn_id": "old-1", "user_message": "旧短期记忆"}],
                "recent_turns": [{"turn_id": "last-1", "user_message": "最后短期记忆"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "长期偏好必须先完整进入压缩输入" * 25}],
                "long_term_rules": [],
                "recent_interested_topics": [],
                "explicit_memories": [],
                "compressed_memories": [],
            },
        }
    )

    compression_prompt = model.calls[0][1].content
    rewrite_prompt = model.calls[1][1].content
    assert result == {
        QUERY_REWRITE_STATE_KEY: "查询上海天气",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
    }
    assert "<<<MEMORY_TO_COMPRESS>>>" in compression_prompt
    assert "长期偏好必须先完整进入压缩输入" * 25 in compression_prompt
    assert "旧短期记忆" in compression_prompt
    assert "最后短期记忆" not in compression_prompt
    assert "压缩后的偏好" in rewrite_prompt
    assert "最后短期记忆" in rewrite_prompt


@pytest.mark.asyncio
async def test_query_rewrite_falls_back_when_memory_compression_is_empty() -> None:
    model = FakeRewriteModel(["   ", "不应正式改写"])
    node = QueryRewriteNode(_enabled_config(context_window=560), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "原始输入"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "recent_turns": [{"turn_id": "last-1", "user_message": "最后短期记忆"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "长期偏好" * 80}],
                "long_term_rules": [],
                "recent_interested_topics": [],
                "explicit_memories": [],
                "compressed_memories": [],
            },
        }
    )

    assert result == {
        QUERY_REWRITE_STATE_KEY: "原始输入",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "memory_compression_failed",
    }
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_query_rewrite_trims_only_compressed_memory_when_compression_is_too_long() -> None:
    compressed = "压缩输出" * 200
    model = FakeRewriteModel([compressed, "改写原始输入"])
    node = QueryRewriteNode(_enabled_config(context_window=650), model=model)
    current_input = "原始输入"

    await node(
        {
            "messages": [{"role": "user", "content": current_input}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "recent_turns": [
                    {"turn_id": "last-1", "user_message": "必须保留最后一轮短记忆"}
                ],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "长期偏好" * 80}],
                "long_term_rules": [],
                "recent_interested_topics": [],
                "explicit_memories": [],
                "compressed_memories": [],
            },
        }
    )

    rewrite_prompt = model.calls[1][1].content
    assert current_input in rewrite_prompt
    assert "必须保留最后一轮短记忆" in rewrite_prompt
    assert "压缩输出" in rewrite_prompt
    assert compressed not in rewrite_prompt


@pytest.mark.asyncio
async def test_query_rewrite_prompt_orders_current_input_before_bounded_memory() -> None:
    model = FakeRewriteModel("查询上海天气")
    node = QueryRewriteNode(_enabled_config(context_window=1000), model=model)

    await node(
        {
            "messages": [{"role": "user", "content": "帮我查上海天气"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [],
                "recent_turns": [{"turn_id": "turn-1", "user_message": "短期内容"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "长期偏好"}],
                "long_term_rules": [],
                "recent_interested_topics": [],
                "explicit_memories": [],
                "compressed_memories": [],
            },
        }
    )

    prompt = model.calls[0][1].content
    assert prompt.index("<<<CURRENT_USER_INPUT>>>") < prompt.index(
        "<<<MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>"
    )
    assert "短期内容" in prompt
    assert "长期偏好" in prompt
    assert prompt.endswith("请只输出针对上述当前用户输入的改写后 query 文本。")


@pytest.mark.asyncio
async def test_query_rewrite_falls_back_when_model_returns_unrelated_memory_topic() -> None:
    model = FakeRewriteModel("总结上次讨论的 Redis checkpoint 迁移方案")
    node = QueryRewriteNode(_enabled_config(), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "帮我查上海明天天气"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [],
                "recent_turns": [{"turn_id": "turn-1", "user_message": "Redis checkpoint"}],
            },
        }
    )

    assert result == {
        QUERY_REWRITE_STATE_KEY: "帮我查上海明天天气",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "low_overlap",
    }


@pytest.mark.asyncio
async def test_query_rewrite_keeps_reasonable_rewrite_with_overlap() -> None:
    model = FakeRewriteModel("查询上海明天天气")
    node = QueryRewriteNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "帮我查上海天气"}]})

    assert result == {
        QUERY_REWRITE_STATE_KEY: "查询上海明天天气",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
    }


@pytest.mark.asyncio
async def test_query_rewrite_allows_short_reference_inputs_to_use_memory() -> None:
    model = FakeRewriteModel("查询 Orange Claw 的配置")
    node = QueryRewriteNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "它呢"}]})

    assert result == {
        QUERY_REWRITE_STATE_KEY: "查询 Orange Claw 的配置",
        QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
    }


def _enabled_config(context_window: int = 1000) -> QueryRewriteNodeConfig:
    """Return a valid enabled query rewrite config for tests."""

    return QueryRewriteNodeConfig(
        enabled=True,
        model="rewrite-model",
        address="rewrite-service",
        url="https://rewrite.example.test/v1",
        api_key="rewrite-key",
        context_window=context_window,
    )
