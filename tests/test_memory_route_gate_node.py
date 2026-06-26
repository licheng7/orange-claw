import pytest
from orange_agent.config import MemoryRouteGateNodeConfig
from orange_agent.graph.nodes.memory_route_gate import (
    MEMORY_ROUTE_RESULT_STATE_KEY,
    MemoryRouteGateNode,
)


class FakeRouteMessage:
    """Simple fake chat response object with content."""

    def __init__(self, content) -> None:  # noqa: ANN001
        """Store fake route model content."""

        self.content = content


class FakeRouteModel:
    """Fake async route model for memory route gate tests."""

    def __init__(self, content, exc: Exception | None = None) -> None:  # noqa: ANN001
        """Store scripted model response or exception."""

        self.content = content
        self.exc = exc
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record classifier messages and return the scripted response."""

        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return FakeRouteMessage(self.content)


@pytest.mark.asyncio
async def test_memory_route_gate_routes_empty_input_to_fast_path() -> None:
    node = MemoryRouteGateNode(MemoryRouteGateNodeConfig())

    result = await node({"messages": [{"role": "user", "content": ""}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "empty_input"


@pytest.mark.asyncio
async def test_memory_route_gate_ignores_legacy_disabled_config() -> None:
    model = FakeRouteModel('{"mode":"fast_path","reason":"unused","confidence":0.9}')
    config = MemoryRouteGateNodeConfig.model_validate(
        {
            "enabled": False,
            "model": "route-model",
            "url": "https://route.example.test/v1",
            "api_key": "route-key",
        }
    )
    node = MemoryRouteGateNode(config, model=model)

    result = await node({"messages": [{"role": "user", "content": "你好"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "unused"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_memory_route_gate_forces_deep_reasoning_without_model() -> None:
    model = FakeRouteModel('{"mode":"fast_path","reason":"unused","confidence":0.9}')
    node = MemoryRouteGateNode(
        MemoryRouteGateNodeConfig(deep_reasoning_mode=True),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "你好"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "forced_deep_reasoning"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["confidence"] == 1.0
    assert model.calls == []


@pytest.mark.asyncio
async def test_memory_route_gate_forces_fast_path_without_model() -> None:
    model = FakeRouteModel('{"mode":"full_recall","reason":"unused","confidence":0.9}')
    node = MemoryRouteGateNode(
        MemoryRouteGateNodeConfig(deep_reasoning_mode=False),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "总结之前的经验教训"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "forced_fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["confidence"] == 1.0
    assert model.calls == []


@pytest.mark.asyncio
async def test_memory_route_gate_forced_fast_path_ignores_legacy_disabled_config() -> None:
    model = FakeRouteModel('{"mode":"fast_path","reason":"unused","confidence":0.9}')
    node = MemoryRouteGateNode(
        MemoryRouteGateNodeConfig.model_validate(
            {"enabled": False, "deep_reasoning_mode": False}
        ),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "总结之前的经验教训"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "forced_fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["confidence"] == 1.0
    assert model.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_input", "model_content", "expected_mode"),
    [
        (
            "你好",
            '{"mode":"full_recall","reason":"model_prefers_recall","confidence":0.7}',
            "full_recall",
        ),
        (
            "总结之前的经验教训",
            '{"mode":"fast_path","reason":"model_prefers_fast","confidence":0.8}',
            "fast_path",
        ),
        (
            "继续刚才那个",
            '{"mode":"full_recall","reason":"model_prefers_full","confidence":0.9}',
            "full_recall",
        ),
    ],
)
async def test_memory_route_gate_model_route_overrides_keyword_fallback(
    user_input: str,
    model_content: str,
    expected_mode: str,
) -> None:
    model = FakeRouteModel(model_content)
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": user_input}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == expected_mode
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_memory_route_gate_model_exception_falls_back_to_reference_marker() -> None:
    model = FakeRouteModel(
        '{"mode":"fast_path","reason":"unused","confidence":0.9}',
        exc=RuntimeError("route failed"),
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "继续刚才那个"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "rewrite_only"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fallback_reference_marker"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_memory_route_gate_model_clarify_preserves_question_and_options() -> None:
    model = FakeRouteModel(
        '{"mode":"clarify","reason":"missing_goal","confidence":0.8,'
        '"question":"你想让我做什么？","options":["解释一下","写成文档","继续分析"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "那个"}]})

    route = result[MEMORY_ROUTE_RESULT_STATE_KEY]
    assert route["mode"] == "clarify"
    assert route["question"] == "你想让我做什么？"
    assert route["options"] == ["解释一下", "写成文档", "继续分析"]
    assert result["clarification_request"] == {
        "question": "你想让我做什么？",
        "options": ["解释一下", "写成文档", "继续分析"],
        "source": "memory_route_gate",
        "reason": "missing_goal",
    }


@pytest.mark.asyncio
async def test_memory_route_gate_clarify_uses_defaults_for_invalid_question_or_options() -> None:
    model = FakeRouteModel(
        '{"mode":"clarify","reason":"ambiguous","confidence":0.5,'
        '"question":" ","options":["只有一个"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "随便"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "clarify"
    assert result["clarification_request"]["question"] == "你希望我具体帮你做什么？"
    assert result["clarification_request"]["options"] == [
        "说明要完成的任务",
        "补充对象或目标",
        "提供更多上下文",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("user_input", ["继续", "它呢", "这个呢"])
async def test_memory_route_gate_reference_inputs_still_rewrite_only_without_model(
    user_input: str,
) -> None:
    node = MemoryRouteGateNode(MemoryRouteGateNodeConfig())

    result = await node({"messages": [{"role": "user", "content": user_input}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "rewrite_only"


@pytest.mark.asyncio
async def test_memory_route_gate_invalid_json_falls_back_to_history_marker() -> None:
    model = FakeRouteModel("not json")
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "总结之前的经验教训"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fallback_history_marker"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_memory_route_gate_unconfigured_model_falls_back_to_social_fast_path() -> None:
    node = MemoryRouteGateNode(MemoryRouteGateNodeConfig())

    result = await node({"messages": [{"role": "user", "content": "你好"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fallback_social_short_input"


@pytest.mark.asyncio
async def test_memory_route_gate_model_failure_without_keyword_defaults_to_full_recall() -> None:
    model = FakeRouteModel(
        '{"mode":"fast_path","reason":"unused","confidence":0.9}',
        exc=RuntimeError("route failed"),
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "帮我分析这个方案"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fallback_default_full_recall"
    assert len(model.calls) == 1


def _enabled_model_config() -> MemoryRouteGateNodeConfig:
    """Return a configured memory route gate node config for model-backed tests."""

    return MemoryRouteGateNodeConfig(
        model="route-model",
        url="https://route.example.test/v1",
        api_key="route-key",
    )


@pytest.mark.asyncio
async def test_memory_route_gate_low_confidence_upgrades_to_clarify() -> None:
    """A confident-but-low model route is upgraded to clarify so we ask the user."""

    model = FakeRouteModel('{"mode":"full_recall","reason":"unsure","confidence":0.2}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "那个东西"}]})

    route = result[MEMORY_ROUTE_RESULT_STATE_KEY]
    assert route["mode"] == "clarify"
    assert route["reason"] == "low_confidence_full_recall"
    assert result["clarification_request"]["question"] == "你希望我具体帮你做什么？"
    assert result["clarification_request"]["source"] == "memory_route_gate"


@pytest.mark.asyncio
async def test_memory_route_gate_confidence_above_threshold_keeps_mode() -> None:
    """A route at or above the confidence threshold is honored, not downgraded."""

    model = FakeRouteModel('{"mode":"full_recall","reason":"clear","confidence":0.4}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "总结之前的经验"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert "clarification_request" not in result


@pytest.mark.asyncio
async def test_memory_route_gate_low_confidence_clarify_disabled_keeps_mode() -> None:
    """With the switch off, low confidence does not trigger a clarification."""

    model = FakeRouteModel('{"mode":"rewrite_only","reason":"unsure","confidence":0.1}')
    config = MemoryRouteGateNodeConfig(
        model="route-model",
        url="https://route.example.test/v1",
        api_key="route-key",
        clarify_on_low_confidence=False,
    )
    node = MemoryRouteGateNode(config, model=model)

    result = await node({"messages": [{"role": "user", "content": "它呢"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "rewrite_only"
    assert "clarification_request" not in result


@pytest.mark.asyncio
async def test_memory_route_gate_parses_fenced_json_route() -> None:
    """A markdown-fenced JSON route is parsed instead of falling back to keywords."""

    model = FakeRouteModel(
        '```json\n{"mode":"full_recall","reason":"fenced","confidence":0.9}\n```'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "帮我分析这个方案"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fenced"


@pytest.mark.asyncio
async def test_memory_route_gate_builds_model_with_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The classifier client is constructed with the configured timeout and no retries."""

    import orange_agent.graph.nodes.memory_route_gate.memory_route_gate_node as node_module

    captured: dict[str, object] = {}

    class _FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        async def ainvoke(self, _messages: object) -> object:
            return FakeRouteMessage('{"mode":"full_recall","reason":"ok","confidence":0.9}')

    monkeypatch.setattr(node_module, "ChatOpenAI", _FakeChatOpenAI)

    config = MemoryRouteGateNodeConfig(
        model="route-model",
        url="https://route.example.test/v1",
        api_key="route-key",
        model_timeout_seconds=4.0,
    )
    node = MemoryRouteGateNode(config)

    await node({"messages": [{"role": "user", "content": "帮我分析这个方案"}]})

    assert captured["timeout"] == 4.0
    assert captured["max_retries"] == 0
