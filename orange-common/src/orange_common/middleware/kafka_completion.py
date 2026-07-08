"""Kafka completion middleware for agent execution callbacks."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Protocol

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)


class KafkaCompletionPublisher(Protocol):
    """Protocol for async JSON Kafka publishers used by completion middleware."""

    async def send(self, topic: str, *, key: str, value: dict[str, Any]) -> None:
        """Publish one keyed completion event to Kafka."""


@dataclass(frozen=True, slots=True)
class KafkaCompletionEvent:
    """Carry one agent completion payload ready for Kafka publishing."""

    topic: str
    key: str
    value: dict[str, Any]


class KafkaAgentCompletionMiddleware(AgentMiddleware[Any, Any, Any]):
    """Publish agent completion results to Kafka after a successful run.

    The middleware uses `after_agent`/`aafter_agent`, so it only emits on
    normal completion. Error and cancellation paths should be handled by a
    higher-level wrapper if those outcomes also need delivery.
    """

    tools: list[Any] = []

    def __init__(
        self,
        *,
        publisher: KafkaCompletionPublisher,
        topic: str,
        key_field: str = "session_id",
    ) -> None:
        """Store the publisher, topic, and message key field for later use."""

        normalized_topic = topic.strip()
        if not normalized_topic:
            raise ValueError("topic must not be empty.")
        normalized_key_field = key_field.strip()
        if not normalized_key_field:
            raise ValueError("key_field must not be empty.")
        self._publisher = publisher
        self._topic = normalized_topic
        self._key_field = normalized_key_field

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Publish the final agent state synchronously after a successful turn."""

        self._publish_completion(state, runtime)
        return None

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Publish the final agent state asynchronously after a successful turn."""

        await self._apublish_completion(state, runtime)
        return None

    def _publish_completion(self, state: Any, runtime: Any) -> None:
        """Publish a completion payload using the synchronous call boundary."""

        payload = self._build_payload(state, runtime)
        if payload is None:
            return
        try:
            self._send_completion(payload)
        except Exception:
            logger.exception("Failed to publish agent completion Kafka event.")

    async def _apublish_completion(self, state: Any, runtime: Any) -> None:
        """Publish a completion payload using the async call boundary."""

        payload = self._build_payload(state, runtime)
        if payload is None:
            return
        try:
            await self._publisher.send(payload.topic, key=payload.key, value=payload.value)
        except Exception:
            logger.exception("Failed to publish agent completion Kafka event.")

    def _send_completion(self, payload: KafkaCompletionEvent) -> None:
        """Dispatch one completion event in sync or running-loop contexts."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._publisher.send(payload.topic, key=payload.key, value=payload.value))
            return
        task = asyncio.create_task(
            self._publisher.send(payload.topic, key=payload.key, value=payload.value)
        )
        task.add_done_callback(_log_task_failure)

    def _build_payload(self, state: Any, runtime: Any) -> KafkaCompletionEvent | None:
        """Build a keyed Kafka payload from agent state and runtime metadata."""

        key = _runtime_value(runtime, self._key_field)
        if not key:
            return None
        value = {
            "status": "completed",
            "messages": _serialize_messages(_state_messages(state)),
            "structured_response": _maybe_get(state, "structured_response"),
            "runtime": {
                "user_id": _runtime_value(runtime, "user_id"),
                "session_id": _runtime_value(runtime, "session_id"),
                "thread_id": _runtime_value(runtime, "thread_id"),
                "trace_id": _runtime_value(runtime, "trace_id"),
            },
        }
        return KafkaCompletionEvent(topic=self._topic, key=key, value=value)


def _runtime_value(runtime: Any, key: str) -> str:
    """Read a request-scoped text field from runtime context or metadata."""

    if isinstance(runtime, dict):
        direct = runtime.get(key)
        if direct:
            return str(direct)
        configurable = runtime.get("configurable")
        if isinstance(configurable, dict) and configurable.get(key):
            return str(configurable[key])
    candidates = [
        getattr(runtime, "context", None),
        getattr(runtime, "config", None),
        getattr(runtime, "metadata", None),
    ]
    for candidate in candidates:
        value = _mapping_value(candidate, key)
        if value:
            return value
    return ""


def _mapping_value(value: Any, key: str) -> str:
    """Read one nested text value from mapping-like metadata."""

    if not isinstance(value, dict):
        return ""
    direct = value.get(key)
    if direct:
        return str(direct)
    configurable = value.get("configurable")
    if isinstance(configurable, dict) and configurable.get(key):
        return str(configurable[key])
    return ""


def _serialize_messages(messages: Any) -> list[dict[str, Any]]:
    """Serialize agent messages into a JSON-friendly structure."""

    serialized: list[dict[str, Any]] = []
    for message in messages or []:
        serialized.append(
            {
                "type": type(message).__name__,
                "content": getattr(message, "content", str(message)),
                "name": getattr(message, "name", None),
            }
        )
    return serialized


def _maybe_get(state: Any, key: str) -> Any:
    """Read one state value from dict-like or attribute-like agent state."""

    if isinstance(state, dict):
        return state.get(key)
    return getattr(state, key, None)


def _state_messages(state: Any) -> list[Any]:
    """Return the agent messages from a dict-like or attribute-like state object."""

    if isinstance(state, dict):
        messages = state.get("messages")
    else:
        messages = getattr(state, "messages", None)
    if isinstance(messages, list):
        return messages
    return list(messages or [])


def _log_task_failure(task: asyncio.Task[Any]) -> None:
    """Log background completion-publish failures from sync fallback dispatch."""

    try:
        task.result()
    except Exception:  # noqa: BLE001 - we only need a log line here
        logger.exception("Failed to publish agent completion Kafka event.")
