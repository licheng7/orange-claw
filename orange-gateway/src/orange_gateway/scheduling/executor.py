"""Scheduler task executor protocols and Gateway-backed execution implementation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import httpx

from orange_gateway.scheduling.errors import ScheduledTaskExecutionError
from orange_gateway.scheduling.recurrence import scheduled_task_agent_message
from orange_gateway.scheduling.utils import _required_text

DEFAULT_GATEWAY_TIMEOUT_SECONDS = 10.0


class TaskExecutor(Protocol):
    """Executor interface used by scheduler workers to trigger business work."""

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any] | None:
        """Execute one claimed scheduled task run and optionally return run metadata."""


class TaskCompletionPublisher(Protocol):
    """Publisher interface used to emit best-effort completion notifications."""

    async def publish_completed(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Publish one task completion notification."""


class ActiveSessionStore(Protocol):
    """Session store interface used by scheduler heartbeat scans."""

    def list_active_sessions(self) -> list[dict[str, Any]]:
        """Return currently active gateway sessions without mutating them."""


class NoopTaskExecutor:
    """Task executor that records successful trigger flow without side effects."""

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any] | None:
        """Return successfully without performing business-specific work."""

        return None


class AgentTaskExecutor:
    """Execute scheduled tasks by writing a scheduler-originated turn into Gateway ingress."""

    def __init__(
        self,
        *,
        gateway_url: str | None = None,
        agent_url: str | None = None,
        ingress_poster: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        timeout_seconds: float = DEFAULT_GATEWAY_TIMEOUT_SECONDS,
    ) -> None:
        """Store the Gateway endpoint and poster used for scheduled task delivery.

        When no ingress_poster is injected, deliveries go through a single lazily-created
        httpx.AsyncClient that is reused across runs (connection pooling / keep-alive) instead of
        opening a fresh connection per task; call aclose() on shutdown to release it.
        """

        resolved_gateway_url = gateway_url or agent_url
        if resolved_gateway_url is None:
            raise ValueError("gateway_url is required.")
        self._gateway_url = resolved_gateway_url
        self._ingress_poster = ingress_poster
        self._timeout_seconds = timeout_seconds
        self._client: httpx.AsyncClient | None = None
        self._client_lock = asyncio.Lock()

    async def _post_message(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Deliver one ingress message via the injected poster or the shared pooled client."""

        if self._ingress_poster is not None:
            return await self._ingress_poster(url, payload)
        client = await self._get_client()
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ScheduledTaskExecutionError("Gateway scheduled task response was not an object.")
        return data

    async def _get_client(self) -> httpx.AsyncClient:
        """Return the shared AsyncClient, creating it once under a lock for concurrent runs."""

        if self._client is None:
            async with self._client_lock:
                if self._client is None:
                    self._client = httpx.AsyncClient(timeout=self._timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        """Close the shared HTTP client if one was created. Safe to call multiple times."""

        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        """Post the scheduled task into Gateway ingress and return delivery metadata."""

        trace_id = f"scheduler-{run['run_id']}"
        session_id = _required_text(
            str(task.get("source_session_id") or task.get("target_session_id") or "default")
        )
        source_channel = _required_text(str(task.get("source_channel") or "tui"))
        payload = {
            "type": "chat.message",
            "session_id": session_id,
            "user_id": task["user_id"],
            "trace_id": trace_id,
            "message": scheduled_task_agent_message(task, run),
            "source": source_channel,
            "metadata": {
                "execution_source": "scheduler",
                "task_id": str(task["task_id"]),
                "run_id": str(run["run_id"]),
            },
            "execution_id": str(run.get("execution_id") or run["run_id"]),
        }
        timezone = task.get("timezone")
        if isinstance(timezone, str) and timezone.strip():
            payload["timezone"] = timezone.strip()
        target_url = self._gateway_url.rstrip("/") + "/v1/internal/channels/messages"
        response = await self._post_message(target_url, payload)
        if not isinstance(response, dict):
            raise ScheduledTaskExecutionError(
                "Gateway scheduled task response was not an object.",
                run_metadata={
                    "target_session_id": session_id,
                    "agent_trace_id": trace_id,
                    "agent_final_event": "invalid_response",
                    "agent_output_preview": "",
                    "agent_error_message": "invalid_response",
                },
            )
        if str(response.get("status") or "").strip() not in {"accepted", "completed"}:
            raise ScheduledTaskExecutionError(
                f"Gateway scheduled task delivery returned {response.get('status')!r}.",
                run_metadata={
                    "target_session_id": session_id,
                    "agent_trace_id": trace_id,
                    "agent_final_event": str(response.get("status") or "unknown"),
                    "agent_output_preview": "",
                    "agent_error_message": str(response.get("status") or "unknown"),
                },
            )
        return {
            "target_session_id": session_id,
            "agent_trace_id": trace_id,
            "agent_final_event": "delivered",
            "agent_output_preview": "",
            "agent_error_message": "",
        }


async def post_gateway_channel_message(
    url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST one internal channel message to Gateway and return the decoded response."""

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
    if not isinstance(data, dict):
        raise ScheduledTaskExecutionError("Gateway scheduled task response was not an object.")
    return data


class NoopTaskCompletionPublisher:
    """Completion publisher that intentionally performs no work."""

    async def publish_completed(
        self,
        *,
        task: dict[str, Any],
        run: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> None:
        """Return without publishing a completion event."""

        return None
