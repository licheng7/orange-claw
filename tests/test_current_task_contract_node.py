import pytest
from orange_agent.config import CurrentTaskContractNodeConfig
from orange_agent.graph.nodes.current_task_contract import (
    CURRENT_TASK_CONTRACT_STATE_KEY,
    CurrentTaskContractNode,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY


class FakeContractMessage:
    """Simple fake chat response containing model contract JSON."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeContractModel:
    """Fake async model for current task contract extraction tests."""

    def __init__(self, content: str) -> None:
        """Store scripted content and initialize call capture."""

        self.content = content
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record prompt messages and return the scripted content."""

        self.calls.append(messages)
        return FakeContractMessage(self.content)


@pytest.mark.asyncio
async def test_current_task_contract_splits_current_requirements() -> None:
    """Contract node turns the latest user input into explicit must-answer items."""

    node = CurrentTaskContractNode(CurrentTaskContractNodeConfig())

    result = await node(
        {
            "messages": [
                {"role": "user", "content": "旧问题"},
                {
                    "role": "user",
                    "content": "1、3、4 直接优化；6 详细解释；7 回答是否都走 SubAgent",
                },
            ],
            MEMORY_ROUTE_RESULT_STATE_KEY: {
                "mode": "full_recall",
                "reason": "unit-test",
            },
        }
    )

    contract = result[CURRENT_TASK_CONTRACT_STATE_KEY]
    assert contract["contract_version"] == 2
    assert contract["must_answer"] == [
        "1、3、4 直接优化",
        "6 详细解释",
        "7 回答是否都走 SubAgent",
    ]
    assert contract["must_answer_items"][0]["keywords"]
    assert contract["constraints"] == ["1、3、4 直接优化", "6 详细解释"]
    assert contract["output_format"] == "detailed_explanation"
    assert contract["tool_policy"]["mode"] == "optional"
    assert contract["memory_route_mode"] == "full_recall"


@pytest.mark.asyncio
async def test_current_task_contract_uses_llm_structured_extraction() -> None:
    """Enabled contract model can extract structured must-answer and tool policy."""

    model = FakeContractModel(
        """
        {"primary_goal":"检查等待队列设计",
         "must_answer":[
           {"text":"说明等待队列可展开收起","keywords":["等待队列","展开","收起"]},
           {"text":"展示第一条排队输入摘要","keywords":["第一条","排队输入","摘要"]}
         ],
         "constraints":["过长可截断"],
         "must_not":["不要引入历史任务"],
         "tool_policy":{"mode":"required","reason":"需要修改工程代码"},
         "needs_clarification":false,
         "clarification_questions":[],
         "output_format":"concise"}
        """
    )
    node = CurrentTaskContractNode(_llm_config(), model=model)

    result = await node(
        {
            "messages": [
                {"role": "user", "content": "旧问题别看"},
                {"role": "user", "content": "等待队列加展开提示；展示第一条排队input摘要"},
            ],
        }
    )

    contract = result[CURRENT_TASK_CONTRACT_STATE_KEY]
    assert contract["contract_source"] == "llm"
    assert contract["must_answer"] == [
        "说明等待队列可展开收起",
        "展示第一条排队输入摘要",
    ]
    assert contract["must_answer_items"][0]["keywords"] == ["等待队列", "展开", "收起"]
    assert contract["tool_policy"] == {"mode": "required", "reason": "需要修改工程代码"}
    assert "旧问题别看" not in model.calls[0][1].content


@pytest.mark.asyncio
async def test_current_task_contract_falls_back_when_llm_output_is_invalid() -> None:
    """Bad model output leaves a deterministic contract instead of an empty one."""

    node = CurrentTaskContractNode(_llm_config(), model=FakeContractModel("not json"))

    result = await node({"messages": [{"role": "user", "content": "解释 query_rewrite"}]})

    contract = result[CURRENT_TASK_CONTRACT_STATE_KEY]
    assert contract["contract_source"] == "deterministic_llm_fallback"
    assert contract["must_answer"] == ["解释 query_rewrite"]


@pytest.mark.asyncio
async def test_current_task_contract_requires_tools_for_timed_reminder() -> None:
    """Timed reminder requests must not be suppressed as short self-contained chat."""

    node = CurrentTaskContractNode(CurrentTaskContractNodeConfig())

    result = await node({"messages": [{"role": "user", "content": "一分钟后提醒我喝水"}]})

    contract = result[CURRENT_TASK_CONTRACT_STATE_KEY]
    assert contract["tool_policy"] == {
        "mode": "required",
        "reason": "scheduled_task_requested",
    }
    assert contract["must_answer_items"][0]["requires_current_turn_answer"] is True


@pytest.mark.asyncio
async def test_current_task_contract_keeps_tools_available_for_ambiguous_reminder() -> None:
    """Reminder intents without time should allow clarification instead of no-tool routing."""

    node = CurrentTaskContractNode(CurrentTaskContractNodeConfig())

    result = await node({"messages": [{"role": "user", "content": "提醒我喝水"}]})

    contract = result[CURRENT_TASK_CONTRACT_STATE_KEY]
    assert contract["tool_policy"] == {
        "mode": "optional",
        "reason": "future_action_may_need_clarification",
    }


@pytest.mark.asyncio
async def test_current_task_contract_disabled_returns_empty_contract() -> None:
    """Disabled contract node leaves downstream behavior unchanged."""

    node = CurrentTaskContractNode(CurrentTaskContractNodeConfig(enabled=False))

    result = await node({"messages": [{"role": "user", "content": "hello"}]})

    assert result == {CURRENT_TASK_CONTRACT_STATE_KEY: {}}


def _llm_config() -> CurrentTaskContractNodeConfig:
    """Return a configured contract node model config for tests."""

    return CurrentTaskContractNodeConfig(
        llm_enabled=True,
        model="contract-model",
        url="https://contract.example.test/v1",
        api_key="contract-key",
    )
