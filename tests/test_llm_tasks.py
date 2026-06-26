import asyncio
import logging
from types import SimpleNamespace
from typing import Any

from orange_agent.llm_tasks import LlmTaskContext, LlmTaskOptions, LlmTaskRunner


class FakeMessage:
    """Minimal message object with LangChain-like content."""

    def __init__(self, content: str) -> None:
        """Store assistant content for response extraction."""

        self.content = content


class FakeJsonModel:
    """Fake model that returns queued responses or raises queued exceptions."""

    def __init__(self, responses: list[Any]) -> None:
        """Store queued responses and capture prompts."""

        self.responses = responses
        self.prompts: list[Any] = []

    def invoke(self, prompt: Any) -> Any:
        """Return or raise the next queued sync response."""

        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def ainvoke(self, prompt: Any) -> Any:
        """Return or raise the next queued async response."""

        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class StatusError(RuntimeError):
    """Exception carrying an HTTP-like status code for retry classification."""

    def __init__(self, status_code: int) -> None:
        """Store a provider status code on the fake exception."""

        self.status_code = status_code
        super().__init__(f"status {status_code}")


def test_llm_task_parses_json_and_reports_metadata() -> None:
    """Verify successful JSON parsing returns value and execution metadata."""

    model = FakeJsonModel([FakeMessage('{"ok": true}')])

    result = LlmTaskRunner(model).invoke_json(
        prompt="Return JSON.",
        options=LlmTaskOptions(name="unit_json"),
        validator=lambda parsed: parsed,
    )

    assert result.value == {"ok": True}
    assert result.attempts == 1
    assert not result.used_fallback
    assert result.error_type is None
    assert not result.repair_attempted


def test_llm_task_repairs_invalid_json_once() -> None:
    """Verify invalid JSON triggers one repair call on the same model."""

    model = FakeJsonModel(["not json", '{"ok": true}'])

    result = LlmTaskRunner(model).invoke_json(
        prompt="Return JSON with ok.",
        options=LlmTaskOptions(name="unit_repair", repair_json=True),
        validator=lambda parsed: parsed,
    )

    assert result.value == {"ok": True}
    assert result.repair_attempted
    assert len(model.prompts) == 2
    assert "Invalid response:\nnot json" in model.prompts[1]


def test_llm_task_uses_fallback_after_repair_failure() -> None:
    """Verify fallback receives failed JSON tasks after repair cannot parse."""

    model = FakeJsonModel(["not json", "still not json"])

    result = LlmTaskRunner(model).invoke_json(
        prompt="Return JSON.",
        options=LlmTaskOptions(name="unit_fallback", repair_json=True),
        validator=lambda parsed: parsed,
        fallback=lambda exc: {"fallback": type(exc).__name__},
    )

    assert result.value == {"fallback": "LlmTaskInvocationError"}
    assert result.used_fallback
    assert result.repair_attempted


def test_llm_task_retries_timeout_like_errors() -> None:
    """Verify retryable timeout errors consume retry budget before success."""

    model = FakeJsonModel([TimeoutError("timed out"), '{"ok": true}'])

    result = LlmTaskRunner(model).invoke_json(
        prompt="Return JSON.",
        options=LlmTaskOptions(name="unit_retry", retry_attempts=1),
        validator=lambda parsed: parsed,
    )

    assert result.value == {"ok": True}
    assert result.attempts == 2


def test_llm_task_does_not_retry_auth_errors() -> None:
    """Verify 401/403 style errors are treated as non-retryable."""

    model = FakeJsonModel([StatusError(401), '{"ok": true}'])

    result = LlmTaskRunner(model).invoke_json(
        prompt="Return JSON.",
        options=LlmTaskOptions(name="unit_auth", retry_attempts=3),
        validator=lambda parsed: parsed,
        fallback=lambda exc: {"fallback": type(exc).__name__},
    )

    assert result.value == {"fallback": "StatusError"}
    assert result.attempts == 1
    assert len(model.prompts) == 1


def test_llm_task_validator_failure_uses_fallback_without_retry() -> None:
    """Verify business validation failures do not retry but can use fallback."""

    model = FakeJsonModel(['{"ok": false}'])

    def validator(parsed: dict[str, Any]) -> dict[str, Any]:
        """Reject parsed JSON when the required flag is absent."""

        if parsed.get("ok") is not True:
            raise ValueError("ok must be true")
        return parsed

    result = LlmTaskRunner(model).invoke_json(
        prompt="Return JSON.",
        options=LlmTaskOptions(name="unit_validator", retry_attempts=3),
        validator=validator,
        fallback=lambda exc: {"fallback": type(exc).__name__},
    )

    assert result.value == {"fallback": "LlmTaskValidationError"}
    assert result.attempts == 1


def test_llm_task_logs_sanitized_metadata_without_prompt_or_secret(caplog) -> None:  # noqa: ANN001
    """Verify runner logs task metadata without prompt text or secret values."""

    model = FakeJsonModel(['{"ok": true}'])
    secret_prompt = "Return JSON with secret-key."

    with caplog.at_level(logging.INFO, logger="orange_agent"):
        LlmTaskRunner(model).invoke_json(
            prompt=secret_prompt,
            options=LlmTaskOptions(name="unit_log"),
            context=LlmTaskContext(trace_id="trace-1", user_id="user-1", session_id="session-1"),
            validator=lambda parsed: parsed,
        )

    assert "task_name=unit_log" in caplog.text
    assert "user_id=user-1" in caplog.text
    assert "secret-key" not in caplog.text
    assert secret_prompt not in caplog.text


def test_llm_task_async_json_supports_sync_only_model() -> None:
    """Verify async JSON calls can execute sync-only model adapters in a thread."""

    class SyncOnlyModel:
        """Sync-only fake model for async runner compatibility."""

        def invoke(self, prompt: Any) -> Any:  # noqa: ARG002
            """Return a fake OpenAI-compatible JSON response."""

            return SimpleNamespace(content='{"ok": true}')

    result = asyncio.run(
        LlmTaskRunner(SyncOnlyModel()).ainvoke_json(
            prompt="Return JSON.",
            options=LlmTaskOptions(name="unit_async"),
            validator=lambda parsed: parsed,
        )
    )

    assert result.value == {"ok": True}
