import asyncio

import pytest
from orange_agent.config import ResponseRelevanceReviewNodeConfig
from orange_agent.graph.nodes.current_task_contract import CURRENT_TASK_CONTRACT_STATE_KEY
from orange_agent.graph.nodes.response_relevance_review import (
    RESPONSE_RELEVANCE_REVIEW_STATE_KEY,
    ResponseRelevanceReviewNode,
)


class FakeReviewMessage:
    """Simple chat response object with content."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeReviewModel:
    """Fake async relevance review model for node behavior tests."""

    def __init__(
        self,
        content: str | None = None,
        exc: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        """Store scripted response content, exception, or per-call delay."""

        self.content = content
        self.exc = exc
        self.delay = delay
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted review result."""

        self.calls.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc is not None:
            raise self.exc
        return FakeReviewMessage(
            self.content
            or '{"relevance_score": 0.9, "passed": true, "reason": "ok", "suggestions": []}'
        )


@pytest.mark.asyncio
async def test_response_relevance_review_parses_passing_json() -> None:
    """A valid review JSON object is returned as structured graph state."""

    model = FakeReviewModel(
        '{"relevance_score": 0.95, "passed": true, "reason": "direct", "suggestions": []}'
    )
    node = ResponseRelevanceReviewNode(_enabled_config(), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "介绍 pytest"}],
            "_last_deepagents_response": "pytest 是 Python 测试框架。",
        }
    )

    review = result[RESPONSE_RELEVANCE_REVIEW_STATE_KEY]
    assert review["relevance_score"] == 0.95
    assert review["passed"] is True
    assert review["reason"] == "direct"
    assert review["covered_requirements"] == []
    assert review["missing_requirements"] == []
    assert model.calls


@pytest.mark.asyncio
async def test_response_relevance_review_extracts_fenced_json() -> None:
    """A fenced JSON response is accepted so harmless formatting does not fail open."""

    model = FakeReviewModel(
        '```json\n{"relevance_score": 0.2, "passed": false, '
        '"reason": "off topic", "suggestions": ["answer current question"]}\n```'
    )
    node = ResponseRelevanceReviewNode(_enabled_config(), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "当前问题"}],
            "_last_deepagents_response": "无关回答",
        }
    )

    review = result[RESPONSE_RELEVANCE_REVIEW_STATE_KEY]
    assert review["passed"] is False
    assert review["suggestions"] == ["answer current question"]


@pytest.mark.asyncio
async def test_response_relevance_review_applies_local_threshold() -> None:
    """A model pass below the configured threshold is treated as a failed review."""

    model = FakeReviewModel(
        '{"relevance_score": 0.6, "passed": true, "reason": "thin", "suggestions": []}'
    )
    node = ResponseRelevanceReviewNode(_enabled_config(min_relevance_score=0.7), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "当前问题"}],
            "_last_deepagents_response": "部分相关回答",
        }
    )

    assert result[RESPONSE_RELEVANCE_REVIEW_STATE_KEY]["passed"] is False


@pytest.mark.asyncio
async def test_response_relevance_review_fails_when_contract_requirement_missing() -> None:
    """Missing contract requirements fail even when the model reports a high score."""

    model = FakeReviewModel(
        '{"relevance_score": 0.96, "passed": true, "reason": "partial", '
        '"covered_requirements": ["解释第 6 点"], '
        '"missing_requirements": ["回答第 7 点"], "suggestions": []}'
    )
    node = ResponseRelevanceReviewNode(_enabled_config(min_relevance_score=0.7), model=model)

    result = await node(
        {
            "messages": [{"role": "user", "content": "解释第 6 点；回答第 7 点"}],
            "_last_deepagents_response": "第 6 点是验证循环。",
            CURRENT_TASK_CONTRACT_STATE_KEY: {
                "must_answer": ["解释第 6 点", "回答第 7 点"],
            },
        }
    )

    review = result[RESPONSE_RELEVANCE_REVIEW_STATE_KEY]
    assert review["passed"] is False
    assert review["missing_requirements"] == ["回答第 7 点"]
    assert "CURRENT_TASK_CONTRACT" in model.calls[0][1].content


@pytest.mark.asyncio
async def test_response_relevance_review_fails_open_on_invalid_json() -> None:
    """Malformed model output is logged as failure and allows the current response."""

    node = ResponseRelevanceReviewNode(_enabled_config(), model=FakeReviewModel("not json"))

    result = await node(
        {
            "messages": [{"role": "user", "content": "当前问题"}],
            "_last_deepagents_response": "候选回答",
        }
    )

    review = result[RESPONSE_RELEVANCE_REVIEW_STATE_KEY]
    assert review["passed"] is True
    assert review["fail_open"] is True


@pytest.mark.asyncio
async def test_response_relevance_review_fails_open_on_timeout() -> None:
    """A hung review model times out per attempt and allows the current response."""

    model = FakeReviewModel(delay=0.05)
    node = ResponseRelevanceReviewNode(
        _enabled_config(review_timeout_seconds=0.01, review_retry_attempts=1),
        model=model,
    )

    result = await node(
        {
            "messages": [{"role": "user", "content": "当前问题"}],
            "_last_deepagents_response": "候选回答",
        }
    )

    assert result[RESPONSE_RELEVANCE_REVIEW_STATE_KEY]["passed"] is True
    assert len(model.calls) == 2


def _enabled_config(
    *,
    min_relevance_score: float = 0.7,
    review_timeout_seconds: float = 10.0,
    review_retry_attempts: int = 1,
) -> ResponseRelevanceReviewNodeConfig:
    """Return a valid enabled response relevance review config for tests."""

    return ResponseRelevanceReviewNodeConfig(
        enabled=True,
        model="review-model",
        address="review-service",
        url="https://review.example.test/v1",
        api_key="review-key",
        min_relevance_score=min_relevance_score,
        max_revision_attempts=2,
        context_window=100,
        review_timeout_seconds=review_timeout_seconds,
        review_retry_attempts=review_retry_attempts,
    )
