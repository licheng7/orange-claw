"""Durable long-term memory writer for completed first-login onboarding."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from orange_common.onboarding import identity_field_keys

from orange_agent.config import AgentConfig, OnboardingNormalizationConfig
from orange_agent.llm_tasks import (
    LlmTaskContext,
    LlmTaskInvocationError,
    LlmTaskOptions,
    LlmTaskRunner,
)
from orange_agent.long_term_memory import USER_IDENTITY_KEY
from orange_agent.memory_store import user_memory_namespace
from orange_agent.prompts.onboarding import render_onboarding_normalization_prompt

ONBOARDING_SOURCE = "onboarding"
ONBOARDING_MEMORY_FIELDS = identity_field_keys()
logger = logging.getLogger("orange_agent")


@dataclass(frozen=True)
class OnboardingMemoryWrite:
    """Structured onboarding data ready to merge into user long-term memory."""

    user_id: str
    session_id: str
    onboarding_id: str
    onboarding_data: dict[str, Any]
    execution_id: str | None = None
    idempotency_data: dict[str, Any] | None = None


@dataclass(frozen=True)
class UserIdentityInit:
    """Identity memory initialization request for a newly created Gateway user."""

    user_id: str
    session_id: str
    source: str = "gateway_user_created"
    execution_id: str | None = None


class IdempotentWriteConflict(RuntimeError):
    """Raised when an execution ID is replayed with different write content."""


async def initialize_user_identity(
    *,
    config: AgentConfig,
    memory_store: Any,
    init: UserIdentityInit,
) -> dict[str, Any]:
    """Create or repair the fixed-key identity document without overwriting values."""

    if not config.memory.enabled:
        raise RuntimeError("Agent memory is disabled.")
    if memory_store is None:
        raise RuntimeError("Agent memory store is not configured.")

    namespace = user_memory_namespace(config.memory.namespace_prefix, init.user_id)
    current_item = await asyncio.to_thread(memory_store.get, namespace, USER_IDENTITY_KEY)
    document = _identity_document_from_item(current_item)
    payload_fingerprint = _identity_init_fingerprint(init)
    replay = _idempotent_replay(document, init.execution_id, payload_fingerprint)
    if replay is not None:
        return replay
    current_fields = _identity_fields(document.get("fields"))
    fixed_fields = _fixed_identity_fields(current_fields)
    updated_document = {
        "version": 1,
        "type": "user_identity",
        "updated_at": _utc_now(),
        "fields": fixed_fields,
        "session_id": init.session_id,
        "source": init.source,
    }
    _attach_idempotency(updated_document, init.execution_id, payload_fingerprint)
    onboarding_id = str(document.get("onboarding_id") or "").strip()
    if onboarding_id:
        updated_document["onboarding_id"] = onboarding_id
    await asyncio.to_thread(
        memory_store.put,
        namespace,
        USER_IDENTITY_KEY,
        _store_value(updated_document),
    )
    return {"status": "ok", "key": USER_IDENTITY_KEY, "entries": len(fixed_fields)}


async def write_onboarding_identity(
    *,
    config: AgentConfig,
    memory_store: Any,
    write: OnboardingMemoryWrite,
    normalizer_model: Any | None = None,
) -> dict[str, Any]:
    """Normalize and merge onboarding fields into the user's identity memory key."""

    if not config.memory.enabled:
        raise RuntimeError("Agent memory is disabled.")
    if memory_store is None:
        raise RuntimeError("Agent memory store is not configured.")

    write = _write_with_idempotency_data(write)
    replay = await find_onboarding_identity_replay(
        config=config,
        memory_store=memory_store,
        write=write,
    )
    if replay is not None:
        return replay

    normalized_write = await normalize_onboarding_write(
        config=config,
        write=write,
        model=normalizer_model,
    )
    return await write_onboarding_identity_with_data(
        config=config,
        memory_store=memory_store,
        write=normalized_write,
    )


async def write_onboarding_identity_with_data(
    *,
    config: AgentConfig,
    memory_store: Any,
    write: OnboardingMemoryWrite,
) -> dict[str, Any]:
    """Merge already-normalized onboarding fields into the user's identity memory key."""

    if not config.memory.enabled:
        raise RuntimeError("Agent memory is disabled.")
    if memory_store is None:
        raise RuntimeError("Agent memory store is not configured.")

    namespace = user_memory_namespace(config.memory.namespace_prefix, write.user_id)
    current_item = await asyncio.to_thread(memory_store.get, namespace, USER_IDENTITY_KEY)
    document = _identity_document_from_item(current_item)
    cleaned_data = _deterministic_onboarding_data(write.onboarding_data)
    payload_fingerprint = _onboarding_write_fingerprint(write)
    replay = _idempotent_replay(document, write.execution_id, payload_fingerprint)
    if replay is not None:
        return replay
    fields = _fixed_identity_fields(
        {
            **_identity_fields(document.get("fields")),
            **cleaned_data,
        }
    )
    updated_document = {
        "version": 1,
        "type": "user_identity",
        "updated_at": _utc_now(),
        "fields": fields,
        "onboarding_id": write.onboarding_id,
        "session_id": write.session_id,
        "source": ONBOARDING_SOURCE,
    }
    _attach_idempotency(updated_document, write.execution_id, payload_fingerprint)
    if write.execution_id:
        updated_document["execution_onboarding_data"] = cleaned_data
    await asyncio.to_thread(
        memory_store.put,
        namespace,
        USER_IDENTITY_KEY,
        _store_value(updated_document),
    )
    return {"status": "ok", "key": USER_IDENTITY_KEY, "entries": len(fields)}


async def find_onboarding_identity_replay(
    *,
    config: AgentConfig,
    memory_store: Any,
    write: OnboardingMemoryWrite,
) -> dict[str, Any] | None:
    """Return an existing onboarding write result for duplicate execution IDs."""

    if not write.execution_id:
        return None
    if not config.memory.enabled:
        raise RuntimeError("Agent memory is disabled.")
    if memory_store is None:
        raise RuntimeError("Agent memory store is not configured.")
    namespace = user_memory_namespace(config.memory.namespace_prefix, write.user_id)
    current_item = await asyncio.to_thread(memory_store.get, namespace, USER_IDENTITY_KEY)
    document = _identity_document_from_item(current_item)
    return _idempotent_replay(
        document,
        write.execution_id,
        _onboarding_write_fingerprint(write),
    )


async def normalize_onboarding_write(
    *,
    config: AgentConfig,
    write: OnboardingMemoryWrite,
    model: Any | None = None,
) -> OnboardingMemoryWrite:
    """Return an onboarding write using LLM-cleaned data or deterministic fallback data."""

    fallback_data = _deterministic_onboarding_data(write.onboarding_data)
    normalization_config = config.memory.onboarding_normalization
    if not normalization_config.enabled:
        return _write_with_data(write, fallback_data)
    if model is None and not normalization_config.is_model_configured():
        return _write_with_data(write, fallback_data)
    try:
        normalized_data = await OnboardingDataNormalizer(
            normalization_config,
            model=model,
        ).normalize(write.onboarding_data)
    except Exception as exc:
        logger.warning(
            "agent.onboarding_memory.normalization_failed user_id=%s session_id=%s error=%s",
            write.user_id,
            write.session_id,
            type(exc).__name__,
        )
        return _write_with_data(write, fallback_data)
    if normalized_data is None:
        return _write_with_data(write, fallback_data)
    return _write_with_data(write, normalized_data)


async def normalize_onboarding_data_strict(
    *,
    config: AgentConfig,
    onboarding_data: dict[str, Any],
    model: Any | None = None,
) -> dict[str, str]:
    """Return LLM-cleaned onboarding data and raise when normalization cannot run."""

    normalization_config = config.memory.onboarding_normalization
    if not normalization_config.enabled:
        raise RuntimeError("Onboarding normalization is disabled.")
    if model is None and not normalization_config.is_model_configured():
        raise RuntimeError("Onboarding normalization model is not configured.")
    normalized_data = await OnboardingDataNormalizer(
        normalization_config,
        model=model,
    ).normalize(onboarding_data)
    if normalized_data is None:
        raise RuntimeError("Onboarding normalization returned no data.")
    return normalized_data


class OnboardingDataNormalizer:
    """LLM-backed cleanup adapter for first-login onboarding answers."""

    def __init__(
        self,
        config: OnboardingNormalizationConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store normalizer config and an optional test/model adapter."""

        self._config = config
        self._model = model

    async def normalize(self, onboarding_data: dict[str, Any]) -> dict[str, str] | None:
        """Ask the model for strict JSON and return filtered known onboarding fields."""

        prompt = _normalization_prompt(
            _deterministic_onboarding_data(onboarding_data),
            context_window=self._config.context_window,
        )
        try:
            result = await LlmTaskRunner(self._model_for_normalization()).ainvoke_json(
                prompt=prompt,
                options=LlmTaskOptions(
                    name="onboarding_normalization",
                    timeout_seconds=self._config.timeout_seconds,
                    retry_attempts=0,
                    repair_json=True,
                ),
                context=LlmTaskContext(),
                validator=lambda parsed: _deterministic_onboarding_data(parsed),
            )
        except LlmTaskInvocationError as exc:
            raise ValueError(exc.base_message) from exc
        return result.value

    def _invoke_model_text(self, prompt: str) -> str:
        """Call the configured model directly for legacy tests and adapters."""

        model = self._model_for_normalization()
        invoker = getattr(model, "invoke", None)
        if callable(invoker):
            return _response_text(invoker(prompt))
        plain_invoker = getattr(model, "invoke_plain", None)
        if callable(plain_invoker):
            return _response_text(plain_invoker(prompt))
        raise RuntimeError("Onboarding normalization model does not support invoke.")

    def _model_for_normalization(self) -> Any:
        """Return the configured model, building the default adapter when needed."""

        model = self._model
        if model is None:
            model = self._build_default_model()
            self._model = model
        return model

    def _build_default_model(self) -> Any:
        """Create a minimal OpenAI-compatible chat client for normalization calls."""

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai is required for onboarding normalization.") from exc
        if not self._config.is_model_configured():
            raise RuntimeError("Onboarding normalization model is not configured.")
        return _OpenAIOnboardingNormalizerModel(
            client=OpenAI(
                api_key=self._config.api_key.get_secret_value() if self._config.api_key else "",
                base_url=self._config.url,
            ),
            model=str(self._config.model),
        )


class _OpenAIOnboardingNormalizerModel:
    """Small OpenAI-compatible adapter used only by onboarding normalization."""

    def __init__(self, *, client: Any, model: str) -> None:
        """Store the SDK client and model name for a single chat completion call."""

        self._client = client
        self._model = model

    def invoke(self, prompt: str) -> Any:
        """Call chat completions with JSON mode and return the provider response."""

        return self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )


def _write_with_data(
    write: OnboardingMemoryWrite,
    onboarding_data: dict[str, Any],
) -> OnboardingMemoryWrite:
    """Return a copy of an onboarding write with replacement memory data."""

    return OnboardingMemoryWrite(
        user_id=write.user_id,
        session_id=write.session_id,
        onboarding_id=write.onboarding_id,
        onboarding_data=onboarding_data,
        execution_id=write.execution_id,
        idempotency_data=write.idempotency_data,
    )


def _write_with_idempotency_data(write: OnboardingMemoryWrite) -> OnboardingMemoryWrite:
    """Preserve the caller payload as the stable idempotency comparison input."""

    if not write.execution_id or write.idempotency_data is not None:
        return write
    return OnboardingMemoryWrite(
        user_id=write.user_id,
        session_id=write.session_id,
        onboarding_id=write.onboarding_id,
        onboarding_data=write.onboarding_data,
        execution_id=write.execution_id,
        idempotency_data=write.onboarding_data,
    )


def _deterministic_onboarding_data(onboarding_data: Any) -> dict[str, str]:
    """Return trimmed fixed identity fields without applying inference or model cleanup."""

    if not isinstance(onboarding_data, dict):
        return {}
    cleaned: dict[str, str] = {}
    for field_name in ONBOARDING_MEMORY_FIELDS:
        value = str(onboarding_data.get(field_name) or "").strip()
        if value:
            cleaned[field_name] = value
    return cleaned


def _normalization_prompt(onboarding_data: dict[str, str], *, context_window: int) -> str:
    """Return centralized onboarding normalization prompt text for legacy callers."""

    return render_onboarding_normalization_prompt(
        onboarding_data,
        fields=ONBOARDING_MEMORY_FIELDS,
        context_window=context_window,
    ).text


def _parse_normalization_response(raw_response: str) -> dict[str, Any]:
    """Parse model JSON text and reject non-object normalization responses."""

    content = raw_response.strip()
    if content.startswith("```"):
        content = _strip_fenced_json(content)
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Onboarding normalization response must be a JSON object.")
    return parsed


def _strip_fenced_json(content: str) -> str:
    """Remove a markdown code fence around a JSON response when providers add one."""

    lines = content.splitlines()
    if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return content


def _response_text(response: Any) -> str:
    """Extract assistant text from common LangChain and OpenAI response shapes."""

    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    choices = getattr(response, "choices", None)
    if choices:
        first = choices[0]
        message = getattr(first, "message", None)
        message_content = getattr(message, "content", None)
        if isinstance(message_content, str):
            return message_content
    if isinstance(response, dict):
        dict_content = response.get("content")
        if isinstance(dict_content, str):
            return dict_content
        dict_choices = response.get("choices")
        if isinstance(dict_choices, list) and dict_choices:
            message = dict_choices[0].get("message") if isinstance(dict_choices[0], dict) else None
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
    return str(response)


def _identity_document_from_item(item: Any) -> dict[str, Any]:
    """Parse stored user identity fields and tolerate missing or legacy content."""

    if item is None:
        return {"version": 1, "type": "user_identity", "updated_at": _utc_now(), "fields": {}}
    value = getattr(item, "value", item)
    if not isinstance(value, dict):
        return {"version": 1, "type": "user_identity", "updated_at": _utc_now(), "fields": {}}
    content = value.get("content")
    if isinstance(content, list):
        content = "\n".join(str(line) for line in content)
    if not isinstance(content, str) or not content.strip():
        return {"version": 1, "type": "user_identity", "updated_at": _utc_now(), "fields": {}}
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"version": 1, "type": "user_identity", "updated_at": _utc_now(), "fields": {}}
    if not isinstance(parsed, dict):
        return {"version": 1, "type": "user_identity", "updated_at": _utc_now(), "fields": {}}
    return {
        "version": 1,
        "type": "user_identity",
        "updated_at": str(parsed.get("updated_at") or _utc_now()),
        "fields": _identity_fields(parsed.get("fields")),
        "onboarding_id": str(parsed.get("onboarding_id") or "").strip(),
        "session_id": str(parsed.get("session_id") or "").strip(),
        "source": str(parsed.get("source") or "").strip(),
        "execution_id": str(parsed.get("execution_id") or "").strip(),
        "execution_fingerprint": str(parsed.get("execution_fingerprint") or "").strip(),
        "execution_onboarding_data": _identity_fields(parsed.get("execution_onboarding_data")),
    }


def _idempotent_replay(
    document: dict[str, Any],
    execution_id: str | None,
    payload_fingerprint: str,
) -> dict[str, Any] | None:
    """Return the existing write result for duplicate execution IDs or raise conflict."""

    normalized_execution_id = str(execution_id or "").strip()
    if not normalized_execution_id:
        return None
    existing_execution_id = str(document.get("execution_id") or "").strip()
    if existing_execution_id != normalized_execution_id:
        return None
    existing_fingerprint = str(document.get("execution_fingerprint") or "").strip()
    if existing_fingerprint and existing_fingerprint != payload_fingerprint:
        raise IdempotentWriteConflict("Execution ID already exists with different payload.")
    result = {
        "status": "ok",
        "key": USER_IDENTITY_KEY,
        "entries": len(_fixed_identity_fields(_identity_fields(document.get("fields")))),
    }
    onboarding_data = _identity_fields(document.get("execution_onboarding_data"))
    if onboarding_data:
        result["onboarding_data"] = onboarding_data
    return result


def _attach_idempotency(
    document: dict[str, Any],
    execution_id: str | None,
    payload_fingerprint: str,
) -> None:
    """Attach execution metadata used to detect duplicate persistent writes."""

    normalized_execution_id = str(execution_id or "").strip()
    if not normalized_execution_id:
        return
    document["execution_id"] = normalized_execution_id
    document["execution_fingerprint"] = payload_fingerprint


def _onboarding_write_fingerprint(write: OnboardingMemoryWrite) -> str:
    """Return a stable fingerprint for an onboarding memory write payload."""

    return _stable_fingerprint(
        {
            "operation": "onboarding_identity_write",
            "user_id": write.user_id,
            "session_id": write.session_id,
            "onboarding_id": write.onboarding_id,
            "onboarding_data": write.idempotency_data
            if write.idempotency_data is not None
            else write.onboarding_data,
        }
    )


def _identity_init_fingerprint(init: UserIdentityInit) -> str:
    """Return a stable fingerprint for a user identity initialization request."""

    return _stable_fingerprint(
        {
            "operation": "user_identity_init",
            "user_id": init.user_id,
            "session_id": init.session_id,
            "source": init.source,
        }
    )


def _stable_fingerprint(payload: dict[str, Any]) -> str:
    """Hash sorted JSON so equivalent write payloads share one idempotency key."""

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _identity_fields(value: Any) -> dict[str, str]:
    """Return trimmed known identity fields, preserving empty values for fixed keys."""

    if not isinstance(value, dict):
        return {}
    fields: dict[str, str] = {}
    for field_name in ONBOARDING_MEMORY_FIELDS:
        if field_name in value:
            fields[field_name] = str(value.get(field_name) or "").strip()
    return fields


def _fixed_identity_fields(values: dict[str, Any] | None = None) -> dict[str, str]:
    """Return all fixed identity keys with only their string values replaced."""

    source = values if isinstance(values, dict) else {}
    return {
        field_name: str(source.get(field_name) or "").strip()
        for field_name in ONBOARDING_MEMORY_FIELDS
    }


def _store_value(document: dict[str, Any]) -> dict[str, str]:
    """Wrap a memory document in DeepAgents filesystem-compatible store value."""

    return {
        "content": json.dumps(document, ensure_ascii=False, separators=(",", ":")),
        "encoding": "utf-8",
        "kind": "long_term_memory",
    }


def _utc_now() -> str:
    """Return the current UTC timestamp as ISO text."""

    return datetime.now(UTC).isoformat()
