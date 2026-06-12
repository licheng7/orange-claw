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

    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        """Store scripted response content or exception."""

        self.content = content
        self.exc = exc
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the scripted review result."""

        self.calls.append(messages)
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
async def test_compliance_review_uses_exact_sensitive_word_match() -> None:
    model = FakeReviewModel('{"allowed": true, "reason": "safe"}')
    node = ComplianceReviewNode(
        _enabled_config(sensitive_words=["harmful"]),
        model=model,
    )

    result = await node({"messages": [{"role": "user", "content": "not harmful enough"}]})

    assert result == {"compliance_allowed": True, "blocked_response": ""}
    assert model.calls


@pytest.mark.asyncio
async def test_compliance_review_passes_when_model_fails_or_returns_bad_json() -> None:
    failing_node = ComplianceReviewNode(
        _enabled_config(),
        model=FakeReviewModel(exc=RuntimeError("review failed")),
    )
    malformed_node = ComplianceReviewNode(_enabled_config(), model=FakeReviewModel("not json"))

    failing_result = await failing_node({"messages": [{"role": "user", "content": "hello"}]})
    malformed_result = await malformed_node({"messages": [{"role": "user", "content": "hello"}]})

    assert failing_result == {"compliance_allowed": True, "blocked_response": ""}
    assert malformed_result == {"compliance_allowed": True, "blocked_response": ""}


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
    )
