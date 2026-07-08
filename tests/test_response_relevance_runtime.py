import json
from types import SimpleNamespace
from typing import Any

import pytest
from orange_agent.config import (
    ComplianceReviewNodeConfig,
    CurrentTaskContractGateNodeConfig,
    GraphConfig,
    GraphNodesConfig,
    MemoryRouteGateNodeConfig,
    ResponseRelevanceReviewNodeConfig,
    ShortTermMemoryLoadNodeConfig,
)
from orange_agent.graph.runtime import build_orange_graph_runtime


class ScriptedDeepAgentsRuntime:
    """Fake DeepAgents runtime that returns one scripted answer per call."""

    def __init__(self, answers: list[str]) -> None:
        """Store scripted answers and initialize call captures."""

        self.answers = answers
        self.stream_inputs: list[dict[str, Any]] = []
        self.invoke_inputs: list[dict[str, Any]] = []

    async def astream_events(
        self,
        input,  # noqa: ANN001,A002
        config=None,  # noqa: ANN001
        context=None,  # noqa: ANN001
        version="v2",
    ):
        """Record streaming input and emit the next scripted answer as one chunk."""

        self.stream_inputs.append(
            {"input": input, "config": config, "context": context, "version": version}
        )
        answer = self.answers[len(self.stream_inputs) - 1]
        yield {
            "event": "on_chat_model_stream",
            "data": {"chunk": SimpleNamespace(content=answer)},
        }

    async def ainvoke(self, input, config=None):  # noqa: ANN001,A002
        """Record invoke input and return the next scripted answer as final messages."""

        self.invoke_inputs.append({"input": input, "config": config})
        answer = self.answers[len(self.invoke_inputs) - 1]
        return {
            "deepagents_step_count": 11,
            "messages": [
                *input.get("messages", []),
                {"role": "assistant", "content": answer},
            ]
        }


class ScriptedReviewModel:
    """Fake relevance review model that returns one scripted JSON result per call."""

    def __init__(self, results: list[str]) -> None:
        """Store scripted review responses and initialize call capture."""

        self.results = results
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record review prompt messages and return the next scripted response."""

        self.calls.append(messages)
        return SimpleNamespace(content=self.results[len(self.calls) - 1])


class FinalOnlyDeepAgentsRuntime(ScriptedDeepAgentsRuntime):
    """Fake DeepAgents runtime that emits only final chain output events."""

    async def astream_events(
        self,
        input,  # noqa: ANN001,A002
        config=None,  # noqa: ANN001
        context=None,  # noqa: ANN001
        version="v2",
    ):
        """Record streaming input and emit the next answer in on_chain_end output."""

        self.stream_inputs.append(
            {"input": input, "config": config, "context": context, "version": version}
        )
        answer = self.answers[len(self.stream_inputs) - 1]
        yield {
            "event": "on_chain_end",
            "data": {
                "output": {
                    "messages": [
                        *input.get("messages", []),
                        {"role": "assistant", "content": answer},
                    ]
                }
            },
        }


class StartEventDeepAgentsRuntime(ScriptedDeepAgentsRuntime):
    """Fake DeepAgents runtime that exposes raw start-event inputs."""

    async def astream_events(
        self,
        input,  # noqa: ANN001,A002
        config=None,  # noqa: ANN001
        context=None,  # noqa: ANN001
        version="v2",
    ):
        """Record streaming input and emit start events before the answer chunk."""

        self.stream_inputs.append(
            {"input": input, "config": config, "context": context, "version": version}
        )
        answer = self.answers[len(self.stream_inputs) - 1]
        event_payload = {
            "messages": list(input.get("messages", [])),
            "nested": {"messages": list(input.get("messages", []))},
        }
        yield {
            "event": "on_chain_start",
            "data": {"input": event_payload},
        }
        yield {
            "event": "on_chat_model_start",
            "data": {
                "input": event_payload,
                "output": {"messages": list(input.get("messages", []))},
            },
        }
        yield {
            "event": "on_chat_model_stream",
            "data": {"chunk": SimpleNamespace(content=answer)},
        }


@pytest.mark.asyncio
async def test_stream_relevance_review_passes_first_round() -> None:
    """A high relevance score streams the first DeepAgents answer after review."""

    deepagents = ScriptedDeepAgentsRuntime(["first answer"])
    review_model = ScriptedReviewModel([_review_json(0.95, True)])
    runtime = _runtime(deepagents, review_model)

    events = [event async for event in runtime.astream_events(_input())]

    assert _stream_text(events) == "first answer"
    assert len(deepagents.stream_inputs) == 1
    assert len(review_model.calls) == 1


@pytest.mark.asyncio
async def test_stream_relevance_review_skips_when_deepagents_steps_under_threshold() -> None:
    """Enabled response review skips simple DeepAgents rounds below the step threshold."""

    deepagents = ScriptedDeepAgentsRuntime(["first answer"])
    review_model = ScriptedReviewModel([_review_json(0.2, False)])
    runtime = _runtime(deepagents, review_model, min_deepagents_steps=10)

    events = [event async for event in runtime.astream_events(_input())]

    assert _stream_text(events) == "first answer"
    assert len(deepagents.stream_inputs) == 1
    assert review_model.calls == []


@pytest.mark.asyncio
async def test_stream_relevance_review_discards_low_score_round() -> None:
    """A low score retries DeepAgents and emits only the passing revision."""

    deepagents = ScriptedDeepAgentsRuntime(["bad first", "better second"])
    review_model = ScriptedReviewModel([
        _review_json(0.2, False, suggestions=["回答当前问题"]),
        _review_json(0.91, True),
    ])
    runtime = _runtime(deepagents, review_model)

    events = [event async for event in runtime.astream_events(_input())]

    assert _stream_text(events) == "better second"
    assert "bad first" not in str(events)
    assert "relevance_score" not in str(events)
    assert "suggestions" not in str(events)
    assert len(deepagents.stream_inputs) == 2
    second_messages = deepagents.stream_inputs[1]["input"]["messages"]
    assert any(
        message.get("role") == "system"
        and "内部质量调整指令" in str(message.get("content", ""))
        for message in second_messages
        if isinstance(message, dict)
    )
    assert second_messages[-1] == {"role": "user", "content": "hello"}


@pytest.mark.asyncio
async def test_stream_relevance_review_sanitizes_start_event_inputs() -> None:
    """Passing revision start events do not expose hidden revision guidance."""

    deepagents = StartEventDeepAgentsRuntime(["bad first", "better second"])
    review_model = ScriptedReviewModel([
        _review_json(0.2, False, suggestions=["回答当前问题"]),
        _review_json(0.91, True),
    ])
    runtime = _runtime(deepagents, review_model)

    events = [event async for event in runtime.astream_events(_input())]

    start_events = [
        event
        for event in events
        if event.get("event") in {"on_chat_model_start", "on_chain_start"}
    ]
    assert _stream_text(events) == "better second"
    assert len(deepagents.stream_inputs) == 2
    assert "内部质量调整指令" in str(deepagents.stream_inputs[1])
    assert start_events
    assert "内部质量调整指令" not in str(start_events)


@pytest.mark.asyncio
async def test_stream_relevance_review_sanitizes_final_message_events() -> None:
    """Final-only runtime events do not replay hidden revision guidance."""

    deepagents = FinalOnlyDeepAgentsRuntime(["bad first", "better second"])
    review_model = ScriptedReviewModel([
        _review_json(0.2, False, suggestions=["回答当前问题"]),
        _review_json(0.91, True),
    ])
    runtime = _runtime(deepagents, review_model)

    events = [event async for event in runtime.astream_events(_input())]

    event_text = str(events)
    assert "better second" in event_text
    assert "bad first" not in event_text
    assert "内部质量调整指令" not in event_text
    assert "relevance_score" not in event_text


@pytest.mark.asyncio
async def test_stream_relevance_review_stops_scoring_at_revision_limit() -> None:
    """Two low scores lead to a third DeepAgents call that is emitted without review."""

    deepagents = ScriptedDeepAgentsRuntime(["bad one", "bad two", "final three"])
    review_model = ScriptedReviewModel([
        _review_json(0.2, False),
        _review_json(0.3, False),
    ])
    runtime = _runtime(deepagents, review_model)

    events = [event async for event in runtime.astream_events(_input())]

    assert _stream_text(events) == "final three"
    assert len(deepagents.stream_inputs) == 3
    assert len(review_model.calls) == 2


@pytest.mark.asyncio
async def test_stream_relevance_review_zero_revision_attempts_still_reviews() -> None:
    """Zero revision attempts still reviews once and emits the first answer."""

    deepagents = ScriptedDeepAgentsRuntime(["low answer"])
    review_model = ScriptedReviewModel([_review_json(0.2, False)])
    runtime = _runtime(deepagents, review_model, max_revision_attempts=0)

    events = [event async for event in runtime.astream_events(_input())]

    assert _stream_text(events) == "low answer"
    assert len(deepagents.stream_inputs) == 1
    assert len(review_model.calls) == 1
    assert "内部质量调整指令" not in str(events)


@pytest.mark.asyncio
async def test_non_stream_relevance_review_retries_and_cleans_internal_guidance() -> None:
    """Non-stream graph invocation retries low-score answers without leaking guidance."""

    deepagents = ScriptedDeepAgentsRuntime(["bad first", "better second"])
    review_model = ScriptedReviewModel([
        _review_json(0.2, False, suggestions=["回答当前问题"]),
        _review_json(0.91, True),
    ])
    runtime = _runtime(deepagents, review_model)

    result = await runtime.ainvoke(_input())

    assert len(deepagents.invoke_inputs) == 2
    assert len(review_model.calls) == 2
    assert result["messages"][-1] == {"role": "assistant", "content": "better second"}
    result_text = str(result)
    assert "内部质量调整指令" not in result_text
    assert "relevance_score" not in result_text
    assert "suggestions" not in result_text


@pytest.mark.asyncio
async def test_non_stream_zero_revision_attempts_still_reviews_once() -> None:
    """Non-stream invocation reviews once when low scores cannot trigger revisions."""

    deepagents = ScriptedDeepAgentsRuntime(["low answer"])
    review_model = ScriptedReviewModel([_review_json(0.2, False)])
    runtime = _runtime(deepagents, review_model, max_revision_attempts=0)

    result = await runtime.ainvoke(_input())

    assert len(deepagents.invoke_inputs) == 1
    assert len(review_model.calls) == 1
    assert result["messages"][-1] == {"role": "assistant", "content": "low answer"}
    assert "内部质量调整指令" not in str(result)
    assert "relevance_score" not in str(result)


@pytest.mark.asyncio
async def test_stream_contract_gate_discards_missing_answer_and_retries() -> None:
    """Streaming hard gate buffers a bad first answer and emits only the fixed retry."""

    deepagents = ScriptedDeepAgentsRuntime([
        "说明 Redis 队列需要幂等去重。",
        "说明 Redis 队列需要幂等去重；说明附件解析失败不能反复回放。",
    ])
    runtime = _contract_gate_runtime(deepagents)

    events = [event async for event in runtime.astream_events(_contract_input())]

    assert _stream_text(events) == "说明 Redis 队列需要幂等去重；说明附件解析失败不能反复回放。"
    assert len(deepagents.stream_inputs) == 2
    assert "内部当前任务契约修正指令" in str(deepagents.stream_inputs[1])
    assert "内部当前任务契约修正指令" not in str(events)


@pytest.mark.asyncio
async def test_non_stream_contract_gate_retries_before_final_result() -> None:
    """Non-stream graph invocation also reruns DeepAgents on hard-gate failure."""

    deepagents = ScriptedDeepAgentsRuntime([
        "说明 Redis 队列需要幂等去重。",
        "说明 Redis 队列需要幂等去重；说明附件解析失败不能反复回放。",
    ])
    runtime = _contract_gate_runtime(deepagents)

    result = await runtime.ainvoke(_contract_input())

    assert len(deepagents.invoke_inputs) == 2
    assert result["messages"][-1] == {
        "role": "assistant",
        "content": "说明 Redis 队列需要幂等去重；说明附件解析失败不能反复回放。",
    }
    assert "内部当前任务契约修正指令" not in str(result)


def _runtime(
    deepagents: ScriptedDeepAgentsRuntime,
    review_model: ScriptedReviewModel,
    *,
    max_revision_attempts: int = 2,
    min_deepagents_steps: int = 0,
):
    """Build a graph runtime with fast-path loading and response review settings."""

    review_config = ResponseRelevanceReviewNodeConfig(
        enabled=True,
        model="review-model",
        address="review-service",
        url="https://review.example.test/v1",
        api_key="review-key",
        min_relevance_score=0.7,
        min_deepagents_steps=min_deepagents_steps,
        max_revision_attempts=max_revision_attempts,
        context_window=1000,
        review_timeout_seconds=10,
        review_retry_attempts=0,
    )
    runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents,
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                compliance_review=ComplianceReviewNodeConfig(enabled=False),
                current_task_contract_gate=CurrentTaskContractGateNodeConfig(enabled=False),
                memory_route_gate=MemoryRouteGateNodeConfig(deep_reasoning_mode=False),
                short_term_memory_load=ShortTermMemoryLoadNodeConfig(enabled=False),
                response_relevance_review=review_config,
            )
        ),
    )
    runtime.response_relevance_review_node._model = review_model
    return runtime


def _contract_gate_runtime(deepagents: ScriptedDeepAgentsRuntime):
    """Build a graph runtime with current-task contract hard gate enabled."""

    return build_orange_graph_runtime(
        deepagents_runtime=deepagents,
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                compliance_review=ComplianceReviewNodeConfig(enabled=False),
                memory_route_gate=MemoryRouteGateNodeConfig(deep_reasoning_mode=False),
                short_term_memory_load=ShortTermMemoryLoadNodeConfig(enabled=False),
                current_task_contract_gate=CurrentTaskContractGateNodeConfig(
                    enabled=True,
                    max_revision_attempts=1,
                    min_keyword_hits=1,
                ),
            )
        ),
    )


def _input() -> dict[str, Any]:
    """Return a minimal graph input carrying the current user message."""

    return {"messages": [{"role": "user", "content": "hello"}]}


def _contract_input() -> dict[str, Any]:
    """Return a graph input with two explicit current-turn requirements."""

    return {
        "messages": [
            {
                "role": "user",
                "content": "说明 Redis 队列需要幂等去重；说明附件解析失败不能反复回放",
            }
        ]
    }


def _stream_text(events: list[dict[str, Any]]) -> str:
    """Return concatenated text chunks from DeepAgents stream events."""

    parts: list[str] = []
    for event in events:
        if event.get("event") != "on_chat_model_stream":
            continue
        chunk = event.get("data", {}).get("chunk")
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            parts.append(content)
    return "".join(parts)


def _review_json(
    score: float,
    passed: bool,
    *,
    suggestions: list[str] | None = None,
) -> str:
    """Render a relevance review JSON response for scripted model tests."""

    return (
        "{"
        f'"relevance_score": {score}, '
        f'"passed": {str(passed).lower()}, '
        '"reason": "reason", '
        f'"suggestions": {json.dumps(suggestions or [], ensure_ascii=False)}'
        "}"
    )
