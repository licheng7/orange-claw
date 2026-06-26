"""Reusable runner for bounded non-agent LLM tasks."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from orange_agent.prompts.repair import render_json_repair_prompt

logger = logging.getLogger("orange_agent")

T = TypeVar("T")

_JSON_REPAIR_RESPONSE_LIMIT = 4000


class LlmTaskInvocationError(RuntimeError):
    """Raised when a task cannot produce a value and has no fallback."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: dict[str, Any] | None = None,
        repair_attempted: bool = False,
        repair_failed: bool = False,
    ) -> None:
        """Store sanitized diagnostics for callers that need compatibility errors."""

        self.base_message = message
        self.diagnostics = diagnostics or {}
        self.repair_attempted = repair_attempted
        self.repair_failed = repair_failed
        rendered = json.dumps(self.diagnostics, sort_keys=True)
        super().__init__(f"{message} response_diagnostics={rendered}")


class LlmTaskValidationError(ValueError):
    """Marks validator rejection as non-retryable business validation failure."""


@dataclass(frozen=True)
class LlmTaskOptions:
    """Configuration controlling timeout, retry, and repair behavior for one LLM task."""

    name: str
    timeout_seconds: float | None = None
    retry_attempts: int = 0
    repair_json: bool = True
    total_timeout_seconds: float | None = None
    retry_backoff_seconds: float = 0.0


@dataclass(frozen=True)
class LlmTaskContext:
    """Observation-only identifiers attached to task logs."""

    trace_id: str = ""
    user_id: str = ""
    session_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LlmTaskResult(Generic[T]):
    """Value plus sanitized execution metadata returned by LLM task invocations."""

    value: T
    used_fallback: bool
    attempts: int
    elapsed_ms: int
    error_type: str | None
    repair_attempted: bool


@dataclass
class _AttemptState:
    """Mutable counters collected while a task attempt loop runs."""

    attempts: int = 0
    repair_attempted: bool = False
    last_error: BaseException | None = None
    last_error_type: str | None = None
    last_diagnostics: dict[str, Any] = field(default_factory=dict)


class LlmTaskRunner:
    """Run a single prompt or message list through a model with shared guardrails."""

    def __init__(self, model: Any) -> None:
        """Store the model adapter used by subsequent text or JSON invocations."""

        self._model = model

    def invoke_text(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        options: LlmTaskOptions,
        context: LlmTaskContext | None = None,
        fallback: Callable[[BaseException], str] | None = None,
    ) -> LlmTaskResult[str]:
        """Synchronously invoke a text task and optionally return fallback text."""

        started = time.monotonic()
        state = _AttemptState()
        context = context or LlmTaskContext()
        try:
            value = self._invoke_with_retries(
                lambda: self._invoke_text_once(prompt=prompt, messages=messages),
                options=options,
                state=state,
                started=started,
            )
            result = LlmTaskResult(
                value=value,
                used_fallback=False,
                attempts=state.attempts,
                elapsed_ms=_elapsed_ms(started),
                error_type=None,
                repair_attempted=state.repair_attempted,
            )
            self._log_result(options, context, result, status="success")
            return result
        except Exception as exc:
            return self._fallback_or_raise(exc, fallback, options, context, state, started)

    def invoke_json(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        options: LlmTaskOptions,
        validator: Callable[[dict[str, Any]], T],
        context: LlmTaskContext | None = None,
        fallback: Callable[[BaseException], T] | None = None,
    ) -> LlmTaskResult[T]:
        """Synchronously invoke a JSON task, validate it, and apply fallback if supplied."""

        started = time.monotonic()
        state = _AttemptState()
        context = context or LlmTaskContext()
        try:
            value = self._invoke_with_retries(
                lambda: self._invoke_json_once(
                    prompt=prompt,
                    messages=messages,
                    options=options,
                    validator=validator,
                    state=state,
                ),
                options=options,
                state=state,
                started=started,
            )
            result = LlmTaskResult(
                value=value,
                used_fallback=False,
                attempts=state.attempts,
                elapsed_ms=_elapsed_ms(started),
                error_type=None,
                repair_attempted=state.repair_attempted,
            )
            self._log_result(options, context, result, status="success")
            return result
        except Exception as exc:
            return self._fallback_or_raise(exc, fallback, options, context, state, started)

    async def ainvoke_text(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        options: LlmTaskOptions,
        context: LlmTaskContext | None = None,
        fallback: Callable[[BaseException], str] | None = None,
    ) -> LlmTaskResult[str]:
        """Asynchronously invoke a text task and optionally return fallback text."""

        started = time.monotonic()
        state = _AttemptState()
        context = context or LlmTaskContext()
        try:
            value = await self._ainvoke_with_retries(
                lambda: self._ainvoke_text_once(prompt=prompt, messages=messages),
                options=options,
                state=state,
                started=started,
            )
            result = LlmTaskResult(
                value=value,
                used_fallback=False,
                attempts=state.attempts,
                elapsed_ms=_elapsed_ms(started),
                error_type=None,
                repair_attempted=state.repair_attempted,
            )
            self._log_result(options, context, result, status="success")
            return result
        except Exception as exc:
            return self._fallback_or_raise(exc, fallback, options, context, state, started)

    async def ainvoke_json(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        options: LlmTaskOptions,
        validator: Callable[[dict[str, Any]], T],
        context: LlmTaskContext | None = None,
        fallback: Callable[[BaseException], T] | None = None,
    ) -> LlmTaskResult[T]:
        """Asynchronously invoke a JSON task, validate it, and apply fallback if supplied."""

        started = time.monotonic()
        state = _AttemptState()
        context = context or LlmTaskContext()
        try:
            value = await self._ainvoke_with_retries(
                lambda: self._ainvoke_json_once(
                    prompt=prompt,
                    messages=messages,
                    options=options,
                    validator=validator,
                    state=state,
                ),
                options=options,
                state=state,
                started=started,
            )
            result = LlmTaskResult(
                value=value,
                used_fallback=False,
                attempts=state.attempts,
                elapsed_ms=_elapsed_ms(started),
                error_type=None,
                repair_attempted=state.repair_attempted,
            )
            self._log_result(options, context, result, status="success")
            return result
        except Exception as exc:
            return self._fallback_or_raise(exc, fallback, options, context, state, started)

    def _invoke_with_retries(
        self,
        operation: Callable[[], T],
        *,
        options: LlmTaskOptions,
        state: _AttemptState,
        started: float,
    ) -> T:
        """Run a synchronous operation until it succeeds or retry budget is exhausted."""

        max_attempts = max(1, options.retry_attempts + 1)
        while state.attempts < max_attempts:
            state.attempts += 1
            try:
                return _call_with_timeout(operation, options.timeout_seconds)
            except Exception as exc:
                self._record_error(state, exc)
                if not self._should_retry(exc, state.attempts, max_attempts, options, started):
                    raise
                _sleep_before_retry(options.retry_backoff_seconds)
        raise state.last_error or RuntimeError("LLM task failed without an error.")

    async def _ainvoke_with_retries(
        self,
        operation: Callable[[], Any],
        *,
        options: LlmTaskOptions,
        state: _AttemptState,
        started: float,
    ) -> T:
        """Run an async operation until it succeeds or retry budget is exhausted."""

        max_attempts = max(1, options.retry_attempts + 1)
        while state.attempts < max_attempts:
            state.attempts += 1
            try:
                return await _acall_with_timeout(operation, options.timeout_seconds)
            except Exception as exc:
                self._record_error(state, exc)
                if not self._should_retry(exc, state.attempts, max_attempts, options, started):
                    raise
                if options.retry_backoff_seconds > 0:
                    await asyncio.sleep(options.retry_backoff_seconds)
        raise state.last_error or RuntimeError("LLM task failed without an error.")

    def _invoke_json_once(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        options: LlmTaskOptions,
        validator: Callable[[dict[str, Any]], T],
        state: _AttemptState,
    ) -> T:
        """Invoke a synchronous model once and parse/validate JSON output."""

        response = self._invoke_model(prompt=prompt, messages=messages)
        return self._parse_validate_or_repair(
            response=response,
            prompt=prompt,
            messages=messages,
            options=options,
            validator=validator,
            state=state,
            async_mode=False,
        )

    async def _ainvoke_json_once(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        options: LlmTaskOptions,
        validator: Callable[[dict[str, Any]], T],
        state: _AttemptState,
    ) -> T:
        """Invoke an async model once and parse/validate JSON output."""

        response = await self._ainvoke_model(prompt=prompt, messages=messages)
        return await self._aparse_validate_or_repair(
            response=response,
            prompt=prompt,
            messages=messages,
            options=options,
            validator=validator,
            state=state,
        )

    def _parse_validate_or_repair(
        self,
        *,
        response: Any,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        options: LlmTaskOptions,
        validator: Callable[[dict[str, Any]], T],
        state: _AttemptState,
        async_mode: bool,
    ) -> T:
        """Parse a model response as JSON, repair once when configured, then validate."""

        del async_mode
        diagnostics = _response_diagnostics(response)
        try:
            content = _response_content(response)
            diagnostics["content_chars"] = len(content) if isinstance(content, str) else None
        except ValueError as exc:
            raise _json_error(str(exc), diagnostics, state, repair_attempted=False) from exc
        if not isinstance(content, str) or not content.strip():
            raise _json_error(
                "LLM response content must be non-empty text.",
                diagnostics,
                state,
                repair_attempted=False,
            )
        try:
            parsed = _parse_json_object(content)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            if not options.repair_json:
                raise _json_error(str(exc), diagnostics, state, repair_attempted=False) from exc
            parsed = self._repair_json(
                prompt=prompt,
                messages=messages,
                invalid_response=_safe_response_content(response),
                original_error=str(exc),
                diagnostics=diagnostics,
                state=state,
            )
        try:
            return validator(parsed)
        except LlmTaskValidationError:
            raise
        except Exception as exc:
            raise LlmTaskValidationError(str(exc)) from exc

    async def _aparse_validate_or_repair(
        self,
        *,
        response: Any,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        options: LlmTaskOptions,
        validator: Callable[[dict[str, Any]], T],
        state: _AttemptState,
    ) -> T:
        """Async variant of response parsing with optional JSON repair."""

        diagnostics = _response_diagnostics(response)
        try:
            content = _response_content(response)
            diagnostics["content_chars"] = len(content) if isinstance(content, str) else None
        except ValueError as exc:
            raise _json_error(str(exc), diagnostics, state, repair_attempted=False) from exc
        if not isinstance(content, str) or not content.strip():
            raise _json_error(
                "LLM response content must be non-empty text.",
                diagnostics,
                state,
                repair_attempted=False,
            )
        try:
            parsed = _parse_json_object(content)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            if not options.repair_json:
                raise _json_error(str(exc), diagnostics, state, repair_attempted=False) from exc
            parsed = await self._arepair_json(
                prompt=prompt,
                messages=messages,
                invalid_response=_safe_response_content(response),
                original_error=str(exc),
                diagnostics=diagnostics,
                state=state,
            )
        try:
            return validator(parsed)
        except LlmTaskValidationError:
            raise
        except Exception as exc:
            raise LlmTaskValidationError(str(exc)) from exc

    def _repair_json(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        invalid_response: str,
        original_error: str,
        diagnostics: dict[str, Any],
        state: _AttemptState,
    ) -> dict[str, Any]:
        """Make one synchronous repair call and parse the repaired JSON object."""

        state.repair_attempted = True
        repair_response = self._invoke_model(
            prompt=_json_repair_prompt(prompt, messages, invalid_response),
            messages=None,
        )
        return _parse_repair_response(
            repair_response=repair_response,
            original_error=original_error,
            diagnostics=diagnostics,
            state=state,
        )

    async def _arepair_json(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        invalid_response: str,
        original_error: str,
        diagnostics: dict[str, Any],
        state: _AttemptState,
    ) -> dict[str, Any]:
        """Make one async repair call and parse the repaired JSON object."""

        state.repair_attempted = True
        repair_response = await self._ainvoke_model(
            prompt=_json_repair_prompt(prompt, messages, invalid_response),
            messages=None,
        )
        return _parse_repair_response(
            repair_response=repair_response,
            original_error=original_error,
            diagnostics=diagnostics,
            state=state,
        )

    def _invoke_text_once(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
    ) -> str:
        """Invoke the model once and extract non-empty text."""

        response = self._invoke_model(prompt=prompt, messages=messages)
        content = _response_content(response)
        if not content.strip():
            raise LlmTaskInvocationError(
                "LLM response content must be non-empty text.",
                diagnostics={
                    **_response_diagnostics(response),
                    "repair_attempted": False,
                    "repair_failed": False,
                },
            )
        return content

    async def _ainvoke_text_once(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
    ) -> str:
        """Invoke the async model once and extract non-empty text."""

        response = await self._ainvoke_model(prompt=prompt, messages=messages)
        content = _response_content(response)
        if not content.strip():
            raise LlmTaskInvocationError(
                "LLM response content must be non-empty text.",
                diagnostics={
                    **_response_diagnostics(response),
                    "repair_attempted": False,
                    "repair_failed": False,
                },
            )
        return content

    def _invoke_model(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
    ) -> Any:
        """Dispatch a synchronous call to the configured model adapter."""

        if self._model is None:
            raise RuntimeError("Chat model is required for LLM task invocation.")
        payload = _single_payload(prompt=prompt, messages=messages)
        invoker = getattr(self._model, "invoke", None)
        if callable(invoker):
            return invoker(payload)
        plain_invoker = getattr(self._model, "invoke_plain", None)
        if callable(plain_invoker):
            return plain_invoker(payload)
        raise RuntimeError("LLM task model does not support invoke.")

    async def _ainvoke_model(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
    ) -> Any:
        """Dispatch an async call, falling back to a thread for sync-only adapters."""

        if self._model is None:
            raise RuntimeError("Chat model is required for LLM task invocation.")
        payload = _single_payload(prompt=prompt, messages=messages)
        ainvoker = getattr(self._model, "ainvoke", None)
        if callable(ainvoker):
            return await ainvoker(payload)
        invoker = getattr(self._model, "invoke", None)
        if callable(invoker):
            return await asyncio.to_thread(invoker, payload)
        plain_invoker = getattr(self._model, "invoke_plain", None)
        if callable(plain_invoker):
            return await asyncio.to_thread(plain_invoker, payload)
        raise RuntimeError("LLM task model does not support invoke or ainvoke.")

    def _fallback_or_raise(
        self,
        exc: BaseException,
        fallback: Callable[[BaseException], T] | None,
        options: LlmTaskOptions,
        context: LlmTaskContext,
        state: _AttemptState,
        started: float,
    ) -> LlmTaskResult[T]:
        """Return a fallback result when available, otherwise raise the original error."""

        self._record_error(state, exc)
        if fallback is None:
            self._log_failure(options, context, state, started)
            raise exc
        value = fallback(exc)
        result = LlmTaskResult(
            value=value,
            used_fallback=True,
            attempts=max(1, state.attempts),
            elapsed_ms=_elapsed_ms(started),
            error_type=type(exc).__name__,
            repair_attempted=state.repair_attempted,
        )
        self._log_result(options, context, result, status="fallback")
        return result

    def _record_error(self, state: _AttemptState, exc: BaseException) -> None:
        """Record the last error and diagnostics without exposing prompt text."""

        state.last_error = exc
        state.last_error_type = type(exc).__name__
        diagnostics = getattr(exc, "diagnostics", None)
        if isinstance(diagnostics, dict):
            state.last_diagnostics = diagnostics
        if bool(getattr(exc, "repair_attempted", False)):
            state.repair_attempted = True

    def _should_retry(
        self,
        exc: BaseException,
        attempt: int,
        max_attempts: int,
        options: LlmTaskOptions,
        started: float,
    ) -> bool:
        """Return whether the error is retryable and budget remains."""

        if attempt >= max_attempts:
            return False
        if options.total_timeout_seconds is not None:
            if time.monotonic() - started >= options.total_timeout_seconds:
                return False
        return _is_retryable_error(exc)

    def _log_result(
        self,
        options: LlmTaskOptions,
        context: LlmTaskContext,
        result: LlmTaskResult[Any],
        *,
        status: str,
    ) -> None:
        """Write sanitized task outcome metadata to the shared agent logger."""

        logger.info(
            "agent.llm_task task_name=%s user_id=%s session_id=%s trace_id=%s "
            "attempt=%s elapsed_ms=%s status=%s error_type=%s used_fallback=%s "
            "repair_attempted=%s",
            options.name,
            context.user_id,
            context.session_id,
            context.trace_id,
            result.attempts,
            result.elapsed_ms,
            status,
            result.error_type or "",
            result.used_fallback,
            result.repair_attempted,
        )

    def _log_failure(
        self,
        options: LlmTaskOptions,
        context: LlmTaskContext,
        state: _AttemptState,
        started: float,
    ) -> None:
        """Write sanitized task failure metadata before surfacing an exception."""

        logger.warning(
            "agent.llm_task task_name=%s user_id=%s session_id=%s trace_id=%s "
            "attempt=%s elapsed_ms=%s status=failed error_type=%s used_fallback=False "
            "repair_attempted=%s",
            options.name,
            context.user_id,
            context.session_id,
            context.trace_id,
            max(1, state.attempts),
            _elapsed_ms(started),
            state.last_error_type or "",
            state.repair_attempted,
        )


def _single_payload(
    *,
    prompt: str | None,
    messages: list[dict[str, Any]] | None,
) -> str | list[dict[str, Any]]:
    """Return the one supported model payload while rejecting ambiguous inputs."""

    if prompt is not None and messages is not None:
        raise ValueError("Provide prompt or messages, not both.")
    if messages is not None:
        return messages
    if prompt is None:
        raise ValueError("LLM task requires prompt or messages.")
    return prompt


def _call_with_timeout(operation: Callable[[], T], timeout_seconds: float | None) -> T:
    """Run a sync operation, using a worker thread only when a timeout is requested."""

    if timeout_seconds is None:
        return operation()
    async def _runner() -> T:
        return await asyncio.wait_for(asyncio.to_thread(operation), timeout=timeout_seconds)

    return _run_coro_from_sync(_runner())


async def _acall_with_timeout(operation: Callable[[], Any], timeout_seconds: float | None) -> Any:
    """Run an async operation with an optional per-attempt timeout."""

    maybe_awaitable = operation()
    if not inspect.isawaitable(maybe_awaitable):
        return maybe_awaitable
    if timeout_seconds is None:
        return await maybe_awaitable
    return await asyncio.wait_for(maybe_awaitable, timeout=timeout_seconds)


def _run_coro_from_sync(coro: Any) -> Any:
    """Run a coroutine from sync code and reject active-loop sync timeout usage."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError("Synchronous LLM task timeouts cannot run inside an active event loop.")


def _sleep_before_retry(delay: float) -> None:
    """Sleep between retry attempts when a positive backoff is configured."""

    if delay > 0:
        time.sleep(delay)


def _elapsed_ms(started: float) -> int:
    """Return elapsed wall-clock milliseconds since a monotonic start."""

    return max(0, round((time.monotonic() - started) * 1000))


def _is_retryable_error(exc: BaseException) -> bool:
    """Classify transient provider, network, timeout, and empty-response failures."""

    if isinstance(exc, (LlmTaskValidationError, json.JSONDecodeError)):
        return False
    status_code = _status_code(exc)
    if status_code in {400, 401, 403}:
        return False
    if status_code == 429 or (status_code is not None and 500 <= status_code <= 599):
        return True
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    text = str(exc).lower()
    if "must be non-empty text" in text or "empty" in text:
        return True
    retry_markers = (
        "timeout",
        "timed out",
        "connection",
        "temporarily",
        "rate limit",
        "429",
        "5xx",
        "server error",
        "service unavailable",
    )
    return any(marker in text for marker in retry_markers)


def _status_code(exc: BaseException) -> int | None:
    """Extract an HTTP-like status code from common SDK exception shapes."""

    for attribute in ("status_code", "status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    for attribute in ("status_code", "status"):
        value = getattr(response, attribute, None)
        if isinstance(value, int):
            return value
    return None


def _json_error(
    message: str,
    diagnostics: dict[str, Any],
    state: _AttemptState,
    *,
    repair_attempted: bool,
) -> LlmTaskInvocationError:
    """Build a JSON invocation error with compatibility diagnostics."""

    state.repair_attempted = state.repair_attempted or repair_attempted
    return LlmTaskInvocationError(
        message,
        diagnostics={
            **diagnostics,
            "repair_attempted": repair_attempted,
            "repair_failed": False,
        },
        repair_attempted=repair_attempted,
        repair_failed=False,
    )


def _parse_repair_response(
    *,
    repair_response: Any,
    original_error: str,
    diagnostics: dict[str, Any],
    state: _AttemptState,
) -> dict[str, Any]:
    """Parse repaired JSON and raise a diagnostic error when repair is unusable."""

    repair_diagnostics = _response_diagnostics(repair_response)
    try:
        repair_content = _response_content(repair_response)
        repair_diagnostics["content_chars"] = (
            len(repair_content) if isinstance(repair_content, str) else None
        )
        return _parse_non_empty_json_object(repair_content)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        state.repair_attempted = True
        raise LlmTaskInvocationError(
            original_error,
            diagnostics={
                **diagnostics,
                "repair_attempted": True,
                "repair_failed": True,
                "repair_response": {
                    **repair_diagnostics,
                    "error": str(exc),
                },
            },
            repair_attempted=True,
            repair_failed=True,
        ) from exc


def _safe_response_content(response: Any) -> str:
    """Return response text for repair prompts without raising from bad shapes."""

    try:
        return _response_content(response)
    except Exception:
        return ""


def _json_repair_prompt(
    original_prompt: str | None,
    original_messages: list[dict[str, Any]] | None,
    invalid_response: str,
) -> str:
    """Return the centralized JSON repair prompt text for legacy callers."""

    return render_json_repair_prompt(
        original_prompt=original_prompt,
        messages=original_messages,
        invalid_response=invalid_response,
        response_limit=_JSON_REPAIR_RESPONSE_LIMIT,
    ).text


def _response_diagnostics(response: Any) -> dict[str, Any]:
    """Return safe response-shape diagnostics without logging model payloads."""

    diagnostics: dict[str, Any] = {
        "response_type": type(response).__name__,
        "has_model_dump": False,
        "top_level_keys": [],
        "choices_count": None,
        "finish_reason": None,
        "message_keys": [],
        "content_chars": None,
    }

    dumped: dict[str, Any] | None = None
    raw_response = response
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        diagnostics["has_model_dump"] = True
        maybe_dumped = model_dump()
        if isinstance(maybe_dumped, dict):
            dumped = maybe_dumped
            raw_response = maybe_dumped

    if isinstance(raw_response, str):
        diagnostics["content_chars"] = len(_response_content(raw_response))
        return diagnostics

    if isinstance(raw_response, dict):
        diagnostics["top_level_keys"] = list(raw_response.keys())
        _populate_choice_diagnostics(diagnostics, raw_response.get("choices"))
        return diagnostics

    choices = getattr(raw_response, "choices", None)
    if choices is not None:
        if dumped is not None:
            diagnostics["top_level_keys"] = list(dumped.keys())
        _populate_choice_diagnostics(diagnostics, choices)
        return diagnostics

    content = getattr(raw_response, "content", None)
    if content is not None:
        diagnostics["content_chars"] = len(_content_to_text(content))
    return diagnostics


def _populate_choice_diagnostics(diagnostics: dict[str, Any], choices: Any) -> None:
    """Record first-choice summary fields from an OpenAI-compatible response shape."""

    if not isinstance(choices, list):
        return
    diagnostics["choices_count"] = len(choices)
    if not choices:
        return
    first_choice = choices[0]
    if isinstance(first_choice, dict):
        diagnostics["finish_reason"] = first_choice.get("finish_reason")
        message = first_choice.get("message")
    else:
        diagnostics["finish_reason"] = getattr(first_choice, "finish_reason", None)
        message = getattr(first_choice, "message", None)
    if isinstance(message, dict):
        diagnostics["message_keys"] = list(message.keys())
    elif message is not None:
        diagnostics["message_keys"] = []
    else:
        diagnostics["message_keys"] = []
    content = _content_from_choice(first_choice)
    if content is not None:
        diagnostics["content_chars"] = len(_content_to_text(content))


def _response_content(response: Any) -> str:
    """Extract assistant text from LangChain, OpenAI SDK, dict, or raw string responses."""

    if isinstance(response, str):
        return _content_from_sse_text(response)
    if isinstance(response, dict):
        return _content_from_openai_dict(response)

    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return _content_from_openai_dict(dumped)

    choices = getattr(response, "choices", None)
    if choices is not None:
        return _content_from_choices(choices)

    content = getattr(response, "content", response)
    return _content_to_text(content)


def _content_from_openai_dict(response: dict[str, Any]) -> str:
    """Extract message content from an OpenAI-compatible response dictionary."""

    choices = response.get("choices")
    if choices is None:
        raise ValueError("LLM response dictionary must contain choices.")
    return _content_from_choices(choices)


def _content_from_choices(choices: Any) -> str:
    """Extract first-choice message content from OpenAI-compatible choices."""

    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM response choices must be a non-empty list.")
    first_choice = choices[0]
    content = _content_from_choice(first_choice)
    if content is None:
        raise ValueError("LLM response first choice must contain a message.")
    return _content_to_text(content)


def _content_from_choice(choice: Any) -> Any:
    """Return content-like text from a chat completion choice or stream chunk."""

    if isinstance(choice, dict):
        message = choice.get("message")
        delta = choice.get("delta")
        text = choice.get("text")
    else:
        message = getattr(choice, "message", None)
        delta = getattr(choice, "delta", None)
        text = getattr(choice, "text", None)
    for container in (message, delta):
        if isinstance(container, dict) and "content" in container:
            return container["content"]
        if container is not None and hasattr(container, "content"):
            return container.content
    if text is not None:
        return text
    return None


def _content_from_sse_text(text: str) -> str:
    """Collapse OpenAI-compatible SSE data chunks into assistant text when present."""

    payloads = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload = stripped[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        payloads.append(payload)
    if not payloads:
        return text

    parts: list[str] = []
    for payload in payloads:
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        for choice in choices:
            content = _content_from_choice(choice)
            if content is not None:
                parts.append(_content_to_text(content))
    return "".join(parts)


def _content_to_text(content: Any) -> str:
    """Normalize string or multimodal content parts into plain text."""

    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return str(content)


def _parse_non_empty_json_object(content: str) -> dict[str, Any]:
    """Parse non-empty assistant text into a JSON object."""

    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM response content must be non-empty text.")
    return _parse_json_object(content)


def _parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating one surrounding markdown code fence."""

    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object.")
    return parsed
