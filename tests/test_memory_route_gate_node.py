import pytest
from orange_agent.config import MemoryRouteGateNodeConfig
from orange_agent.graph.clarification import (
    DEFAULT_CLARIFICATION_OPTIONS,
    FREEFORM_CLARIFICATION_OPTION,
)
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
@pytest.mark.parametrize(
    "user_input",
    ["你好", "谢谢", "你讲的很棒啊", "哈哈，太好了"],
)
async def test_memory_route_gate_chitchat_inputs_prefer_fast_path(
    user_input: str,
) -> None:
    """Chitchat and praise should bypass clarification and take the fast path."""

    model = FakeRouteModel(
        '{"mode":"clarify","reason":"need_details","confidence":0.8,'
        '"question":"你想让我做什么？","options":["说明任务","补充对象","提供上下文"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": user_input}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "social_short_input"
    assert "clarification_request" not in result
    assert len(model.calls) == 1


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
            "今天天气怎么样？",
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
    """A configured model's route is honored over keyword fallback when no guard applies.

    Inputs here carry no identity/history/reference markers (or the model already routes
    high enough), so the deterministic guards do not override the model.
    """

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
    """Route clarify keeps executable predictions and appends free-form entry."""

    model = FakeRouteModel(
        '{"mode":"clarify","reason":"missing_goal","confidence":0.8,'
        '"question":"你想让我做什么？","options":["解释一下","写成文档","继续分析"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "那个"}]})

    route = result[MEMORY_ROUTE_RESULT_STATE_KEY]
    assert route["mode"] == "clarify"
    assert route["question"] == "你想让我做什么？"
    assert route["options"] == [
        "解释一下",
        "写成文档",
        "继续分析",
        FREEFORM_CLARIFICATION_OPTION,
    ]
    clarification = result["clarification_request"]
    assert str(clarification["interrupt_id"]).strip() != ""
    assert clarification["question"] == "你想让我做什么？"
    assert clarification["options"] == route["options"]
    assert clarification["source"] == "memory_route_gate"
    assert clarification["reason"] == "missing_goal"


@pytest.mark.asyncio
async def test_memory_route_gate_model_clarify_for_task_input_keeps_clarify() -> None:
    """A task-like turn with missing goal should still be allowed to clarify."""

    model = FakeRouteModel(
        '{"mode":"clarify","reason":"missing_goal","confidence":0.8,'
        '"question":"你希望我具体帮你做什么？","options":["说明任务","补充对象","提供上下文"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "帮我处理一下"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "clarify"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "missing_goal"
    assert result["clarification_request"]["question"] == "你希望我具体帮你做什么？"
    assert result["clarification_request"]["options"] == [
        *DEFAULT_CLARIFICATION_OPTIONS,
        FREEFORM_CLARIFICATION_OPTION,
    ]
    assert len(model.calls) == 1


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
        *DEFAULT_CLARIFICATION_OPTIONS,
        FREEFORM_CLARIFICATION_OPTION,
    ]


@pytest.mark.asyncio
async def test_memory_route_gate_attachment_context_suppresses_clarify() -> None:
    """Attachments should keep the memory route on fast_path instead of interrupting."""

    model = FakeRouteModel(
        '{"mode":"clarify","reason":"need_details","confidence":0.8,'
        '"question":"你想让我做什么？","options":["解释一下","写成文档","继续分析"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node(
        {
            "trace_id": "trace-1",
            "session_id": "session-1",
            "user_id": "user-1",
            "messages": [{"role": "user", "content": "帮我看看这个附件"}],
            "attachment_context": {"filename": "note.txt"},
        }
    )

    route = result[MEMORY_ROUTE_RESULT_STATE_KEY]
    assert route["mode"] == "fast_path"
    assert route["reason"] == "attachment_present_clarify_guard"
    assert "clarification_request" not in result


@pytest.mark.asyncio
async def test_memory_route_gate_workspace_cleanup_suppresses_model_clarify() -> None:
    """Orange workspace cleanup should not ask for a path before reaching execution."""

    model = FakeRouteModel(
        '{"mode":"clarify","reason":"missing_path","confidence":0.8,'
        '"question":"你要清理哪个路径？","options":["提供路径","取消"]}'
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "现在帮我清理下我的工作空间"}]})

    route = result[MEMORY_ROUTE_RESULT_STATE_KEY]
    assert route["mode"] == "fast_path"
    assert route["reason"] == "orange_workspace_write_request_guard"
    assert "clarification_request" not in result
    assert len(model.calls) == 1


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
async def test_memory_route_gate_model_failure_without_keyword_defaults_to_fast_path() -> None:
    """A classifier failure on signal-free input defaults to fast_path, not the slow path."""

    model = FakeRouteModel(
        '{"mode":"fast_path","reason":"unused","confidence":0.9}',
        exc=RuntimeError("route failed"),
    )
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "帮我分析这个方案"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fallback_default_fast_path"
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_input",
    ["你叫什么名字？", "你是谁", "你以后就叫 性感的橘橘橘", "你不是叫性感的橘橘橘么？"],
)
async def test_memory_route_gate_identity_guard_overrides_model_fast_path(
    user_input: str,
) -> None:
    """Identity-sensitive turns must never take the memory-skipping fast_path.

    Regression: the classifier judged "你叫什么名字"/"你是谁" as a self-contained
    fast_path request, which skipped short-term memory and made the assistant forget a
    name the user assigned earlier in the same session.
    """

    model = FakeRouteModel('{"mode":"fast_path","reason":"self_contained","confidence":0.95}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": user_input}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "identity_reference_guard"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_memory_route_gate_identity_guard_keeps_non_fast_path_mode() -> None:
    """A non-fast_path identity decision (already loads memory) is left untouched."""

    model = FakeRouteModel('{"mode":"full_recall","reason":"needs_recall","confidence":0.9}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "你叫什么名字？"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "needs_recall"


@pytest.mark.asyncio
async def test_memory_route_gate_identity_reference_without_model() -> None:
    """Without a classifier, identity questions take the deterministic full_recall rule."""

    node = MemoryRouteGateNode(MemoryRouteGateNodeConfig())

    result = await node({"messages": [{"role": "user", "content": "你叫什么名字？"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "fallback_identity_reference"


@pytest.mark.asyncio
async def test_memory_route_gate_forced_fast_path_skips_identity_guard() -> None:
    """An explicit forced fast_path config still wins over the identity guard."""

    node = MemoryRouteGateNode(MemoryRouteGateNodeConfig(deep_reasoning_mode=False))

    result = await node({"messages": [{"role": "user", "content": "你叫什么名字？"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "forced_fast_path"


@pytest.mark.asyncio
async def test_memory_route_gate_identity_guard_upgrades_model_rewrite_only() -> None:
    """Identity now also upgrades a model rewrite_only (which skips long-term) to full_recall."""

    model = FakeRouteModel('{"mode":"rewrite_only","reason":"ref","confidence":0.9}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "你叫什么名字？"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "identity_reference_guard"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_input",
    [
        "所以 你该叫我什么？",
        "你应该怎么称呼我？",
        "我的昵称是什么？",
    ],
)
async def test_memory_route_gate_user_address_inputs_need_full_recall(
    user_input: str,
) -> None:
    """User address and nickname questions require long-term identity/preferences."""

    model = FakeRouteModel('{"mode":"rewrite_only","reason":"ref","confidence":0.9}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": user_input}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "identity_reference_guard"


@pytest.mark.asyncio
async def test_memory_route_gate_history_guard_overrides_model_fast_path() -> None:
    """A history marker overrides a model fast_path downgrade to full_recall."""

    model = FakeRouteModel('{"mode":"fast_path","reason":"self_contained","confidence":0.95}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "你还记得我之前的偏好吗"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "history_marker_guard"


@pytest.mark.asyncio
async def test_memory_route_gate_reference_guard_overrides_model_fast_path() -> None:
    """A bare reference overrides a model fast_path downgrade to rewrite_only."""

    model = FakeRouteModel('{"mode":"fast_path","reason":"self_contained","confidence":0.95}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "继续"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "rewrite_only"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "reference_marker_guard"


@pytest.mark.asyncio
async def test_memory_route_gate_guards_leave_plain_fast_path_untouched() -> None:
    """A genuinely self-contained fast_path with no markers is not upgraded."""

    model = FakeRouteModel('{"mode":"fast_path","reason":"simple","confidence":0.95}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "把这段翻译成英文：你好"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "fast_path"
    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["reason"] == "simple"


def _enabled_model_config() -> MemoryRouteGateNodeConfig:
    """Return a configured memory route gate node config for model-backed tests."""

    return MemoryRouteGateNodeConfig(
        model="route-model",
        url="https://route.example.test/v1",
        api_key="route-key",
    )


@pytest.mark.asyncio
async def test_memory_route_gate_low_confidence_falls_back_to_fast_path() -> None:
    """A low-confidence non-clarify route falls back to fast_path, not a user interrupt.

    Low routing confidence means the classifier is unsure which memory mode fits; that is
    not the same as the user's intent being ambiguous, so it must not interrupt the user.
    """

    model = FakeRouteModel('{"mode":"full_recall","reason":"unsure","confidence":0.2}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "帮我整理一下"}]})

    route = result[MEMORY_ROUTE_RESULT_STATE_KEY]
    assert route["mode"] == "fast_path"
    assert route["reason"] == "low_confidence_fast_path_from_full_recall"
    assert "clarification_request" not in result


@pytest.mark.asyncio
async def test_memory_route_gate_confidence_above_threshold_keeps_mode() -> None:
    """A route at or above the confidence threshold is honored, not downgraded."""

    model = FakeRouteModel('{"mode":"full_recall","reason":"clear","confidence":0.4}')
    node = MemoryRouteGateNode(_enabled_model_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "总结之前的经验"}]})

    assert result[MEMORY_ROUTE_RESULT_STATE_KEY]["mode"] == "full_recall"
    assert "clarification_request" not in result


@pytest.mark.asyncio
async def test_memory_route_gate_low_confidence_fallback_disabled_keeps_mode() -> None:
    """With the switch off, low confidence keeps the model's mode (no fast_path fallback)."""

    model = FakeRouteModel('{"mode":"rewrite_only","reason":"unsure","confidence":0.1}')
    config = MemoryRouteGateNodeConfig(
        model="route-model",
        url="https://route.example.test/v1",
        api_key="route-key",
        low_confidence_fast_path=False,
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
    """The classifier client is constructed with the configured timeout and retries."""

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
        model_max_retries=2,
    )
    node = MemoryRouteGateNode(config)

    await node({"messages": [{"role": "user", "content": "帮我分析这个方案"}]})

    assert captured["timeout"] == 4.0
    assert captured["max_retries"] == 2


def test_memory_route_gate_config_defaults_model_max_retries_to_one() -> None:
    """The classifier defaults to one retry to absorb occasional ReadTimeout flakiness."""

    assert MemoryRouteGateNodeConfig().model_max_retries == 1
