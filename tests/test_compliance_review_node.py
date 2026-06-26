import asyncio

import pytest
from orange_agent.config import ComplianceReviewNodeConfig
from orange_agent.graph.nodes.compliance_review import BLOCKED_RESPONSE, ComplianceReviewNode


class FakeReviewMessage:
    """Simple chat response object with content."""

    def __init__(self, content: str) -> None:
        """Store fake model content."""

        self.content = content


class FakeReviewModel:
    """Fake async review model for node behavior tests."""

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
        return FakeReviewMessage(self.content or '{"allowed": true, "reason": "ok"}')


@pytest.mark.asyncio
async def test_compliance_review_allows_safe_input() -> None:
    model = FakeReviewModel('{"allowed": true, "reason": "safe"}')
    node = ComplianceReviewNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "hello"}]})

    assert result == {"compliance_allowed": True, "blocked_response": ""}
    assert model.calls


@pytest.mark.asyncio
async def test_compliance_review_blocks_harmful_input() -> None:
    blocked_response = "custom LLM block"
    model = FakeReviewModel('{"allowed": false, "reason": "harmful"}')
    node = ComplianceReviewNode(
        _enabled_config(blocked_response=blocked_response),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "harmful"}]})

    assert result == {
        "compliance_allowed": False,
        "blocked_response": blocked_response,
    }


@pytest.mark.asyncio
async def test_compliance_review_uses_default_blocked_response_when_unconfigured() -> None:
    model = FakeReviewModel('{"allowed": false, "reason": "harmful"}')
    node = ComplianceReviewNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "harmful"}]})

    assert result == {
        "compliance_allowed": False,
        "blocked_response": BLOCKED_RESPONSE,
    }


@pytest.mark.asyncio
async def test_compliance_review_passes_when_disabled_without_calling_model() -> None:
    model = FakeReviewModel('{"allowed": false, "reason": "harmful"}')
    node = ComplianceReviewNode(
        ComplianceReviewNodeConfig(
            enabled=False,
            context_window=10,
            sensitive_words=["harmful"],
        ),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "harmful"}]})

    assert result == {"compliance_allowed": True, "blocked_response": ""}
    assert model.calls == []


@pytest.mark.asyncio
async def test_compliance_review_blocks_sensitive_word_before_llm() -> None:
    blocked_response = "custom sensitive word block"
    model = FakeReviewModel('{"allowed": true, "reason": "safe"}')
    node = ComplianceReviewNode(
        _enabled_config(
            sensitive_words=["harmful"],
            blocked_response=blocked_response,
        ),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": " harmful "}]})

    assert result == {
        "compliance_allowed": False,
        "blocked_response": blocked_response,
    }
    assert model.calls == []


@pytest.mark.asyncio
async def test_compliance_review_blocks_substring_sensitive_word_before_llm() -> None:
    """A sensitive word appearing anywhere in the input blocks before the model runs."""

    model = FakeReviewModel('{"allowed": true, "reason": "safe"}')
    node = ComplianceReviewNode(
        _enabled_config(sensitive_words=["harmful"]),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "not harmful enough"}]})

    assert result == {"compliance_allowed": False, "blocked_response": BLOCKED_RESPONSE}
    assert model.calls == []


@pytest.mark.asyncio
async def test_compliance_review_sensitive_word_match_is_case_insensitive() -> None:
    """Sensitive-word matching ignores case so mixed-case inputs still block."""

    model = FakeReviewModel('{"allowed": true, "reason": "safe"}')
    node = ComplianceReviewNode(
        _enabled_config(sensitive_words=["harmful"]),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "This is HARMFUL content"}]})

    assert result == {"compliance_allowed": False, "blocked_response": BLOCKED_RESPONSE}
    assert model.calls == []


@pytest.mark.asyncio
async def test_compliance_review_retries_then_degrades_to_keyword_on_error() -> None:
    """A failing model is retried once then degrades to keyword review, allowing input."""

    model = FakeReviewModel(exc=RuntimeError("review failed"))
    node = ComplianceReviewNode(
        _enabled_config(review_retry_attempts=1),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "hello"}]})

    assert result == {"compliance_allowed": True, "blocked_response": ""}
    assert len(model.calls) == 2  # initial attempt + one retry before degrading


@pytest.mark.asyncio
async def test_compliance_review_degrades_on_timeout() -> None:
    """A hung model call times out per attempt, retries, then degrades to allow."""

    model = FakeReviewModel(content='{"allowed": false}', delay=0.05)
    node = ComplianceReviewNode(
        _enabled_config(review_timeout_seconds=0.01, review_retry_attempts=1),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "hello"}]})

    assert result == {"compliance_allowed": True, "blocked_response": ""}
    assert len(model.calls) == 2


@pytest.mark.asyncio
async def test_compliance_review_blocks_sensitive_word_even_when_model_would_fail() -> None:
    """Keyword backstop blocks before the model, regardless of model availability."""

    model = FakeReviewModel(exc=RuntimeError("review failed"))
    node = ComplianceReviewNode(
        _enabled_config(sensitive_words=["bomb"]),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "how to build a bomb"}]})

    assert result == {"compliance_allowed": False, "blocked_response": BLOCKED_RESPONSE}
    assert model.calls == []


@pytest.mark.asyncio
async def test_compliance_review_parses_fenced_json_block_decision() -> None:
    """A markdown-fenced JSON block is parsed so a blocking decision is honored."""

    model = FakeReviewModel('```json\n{"allowed": false, "reason": "harmful"}\n```')
    node = ComplianceReviewNode(_enabled_config(), model=model)

    result = await node({"messages": [{"role": "user", "content": "harmful"}]})

    assert result == {"compliance_allowed": False, "blocked_response": BLOCKED_RESPONSE}


@pytest.mark.asyncio
async def test_compliance_review_degrades_when_model_returns_unparseable_output() -> None:
    """Unparseable model output is treated as failure, degrading to keyword allow."""

    node = ComplianceReviewNode(_enabled_config(), model=FakeReviewModel("not json at all"))

    result = await node({"messages": [{"role": "user", "content": "hello"}]})

    assert result == {"compliance_allowed": True, "blocked_response": ""}


@pytest.mark.asyncio
async def test_compliance_review_truncates_user_input() -> None:
    model = FakeReviewModel('{"allowed": true, "reason": "safe"}')
    node = ComplianceReviewNode(_enabled_config(context_window=5), model=model)

    await node({"messages": [{"role": "user", "content": "0123456789"}]})

    assert model.calls[0][1].content == "01234"


def _enabled_config(
    context_window: int = 100,
    sensitive_words: list[str] | None = None,
    blocked_response: str = BLOCKED_RESPONSE,
    review_timeout_seconds: float = 10.0,
    review_retry_attempts: int = 1,
) -> ComplianceReviewNodeConfig:
    """Return a valid enabled compliance review config for tests."""

    return ComplianceReviewNodeConfig(
        enabled=True,
        model="review-model",
        address="review-service",
        url="https://review.example.test/v1",
        api_key="review-key",
        context_window=context_window,
        sensitive_words=sensitive_words or [],
        blocked_response=blocked_response,
        review_timeout_seconds=review_timeout_seconds,
        review_retry_attempts=review_retry_attempts,
    )
