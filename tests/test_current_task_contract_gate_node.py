import pytest
from orange_agent.config import CurrentTaskContractGateNodeConfig
from orange_agent.graph.nodes.current_task_contract import CURRENT_TASK_CONTRACT_STATE_KEY
from orange_agent.graph.nodes.current_task_contract_gate import (
    CURRENT_TASK_CONTRACT_GATE_STATE_KEY,
    CurrentTaskContractGateNode,
)


@pytest.mark.asyncio
async def test_current_task_contract_gate_passes_when_requirements_are_covered() -> None:
    """Gate passes when the candidate answer covers every current requirement."""

    node = CurrentTaskContractGateNode(CurrentTaskContractGateNodeConfig())

    result = await node(
        {
            CURRENT_TASK_CONTRACT_STATE_KEY: _contract(),
            "_last_deepagents_response": "Redis 队列需要幂等去重，附件解析失败时要返回缺口说明。",
        }
    )

    gate = result[CURRENT_TASK_CONTRACT_GATE_STATE_KEY]
    assert gate["passed"]
    assert gate["action"] == "emit"
    assert gate["missing_requirements"] == []


@pytest.mark.asyncio
async def test_current_task_contract_gate_revises_when_requirement_is_missing() -> None:
    """Gate blocks a candidate that only answers part of the current contract."""

    node = CurrentTaskContractGateNode(CurrentTaskContractGateNodeConfig())

    result = await node(
        {
            CURRENT_TASK_CONTRACT_STATE_KEY: _contract(),
            "_last_deepagents_response": "Redis 队列需要幂等去重。",
        }
    )

    gate = result[CURRENT_TASK_CONTRACT_GATE_STATE_KEY]
    assert not gate["passed"]
    assert gate["action"] == "revise"
    assert gate["missing_requirements"] == ["说明附件解析失败不能反复回放"]


@pytest.mark.asyncio
async def test_current_task_contract_gate_returns_safe_response_after_revision_limit() -> None:
    """Explicit fail-closed gate returns a deterministic response after retry limit."""

    node = CurrentTaskContractGateNode(
        CurrentTaskContractGateNodeConfig(max_revision_attempts=1, fail_closed=True)
    )

    result = await node(
        {
            CURRENT_TASK_CONTRACT_STATE_KEY: _contract(),
            "_last_deepagents_response": "Redis 队列需要幂等去重。",
            "_current_task_contract_gate_revision_attempts": 1,
        }
    )

    gate = result[CURRENT_TASK_CONTRACT_GATE_STATE_KEY]
    assert not gate["passed"]
    assert gate["action"] == "safe_response"
    assert "说明附件解析失败不能反复回放" in gate["safe_response"]
    assert "上一版回复没有可靠覆盖当前任务要求" not in gate["safe_response"]


@pytest.mark.asyncio
async def test_current_task_contract_gate_emits_after_revision_limit_by_default() -> None:
    """Default gate fails open after retry limit to avoid suppressing plausible answers."""

    node = CurrentTaskContractGateNode(
        CurrentTaskContractGateNodeConfig(max_revision_attempts=1)
    )

    result = await node(
        {
            CURRENT_TASK_CONTRACT_STATE_KEY: _contract(),
            "_last_deepagents_response": "Redis 队列需要幂等去重。",
            "_current_task_contract_gate_revision_attempts": 1,
        }
    )

    gate = result[CURRENT_TASK_CONTRACT_GATE_STATE_KEY]
    assert gate["passed"]
    assert gate["action"] == "emit"
    assert gate["missing_requirements"] == ["说明附件解析失败不能反复回放"]


def _contract() -> dict[str, object]:
    """Return a structured current-task contract for gate tests."""

    return {
        "must_answer_items": [
            {
                "id": "req_1",
                "text": "说明 Redis 队列需要幂等去重",
                "keywords": ["Redis", "队列", "幂等"],
            },
            {
                "id": "req_2",
                "text": "说明附件解析失败不能反复回放",
                "keywords": ["附件", "解析失败", "反复回放"],
            },
        ],
        "needs_clarification": False,
    }
