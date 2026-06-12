"""Client utilities for consuming Orange Agent SSE streams."""

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

_AGENT_STREAM_TIMEOUT = httpx.Timeout(
    timeout=None,
    connect=10.0,
    write=30.0,
    pool=30.0,
)
logger = logging.getLogger("orange_gateway")


class AgentStreamError(RuntimeError):
    """Raised when the gateway cannot consume an agent stream."""


class AgentMemoryError(RuntimeError):
    """Raised when the gateway cannot write structured agent memory."""


class AgentCancelError(RuntimeError):
    """Raised when the gateway cannot cancel an agent stream."""


def parse_sse_events(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse simple custom SSE event blocks into event/data pairs."""

    events: list[tuple[str, dict[str, Any]]] = []
    event_name: str | None = None
    data: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if event_name and data is not None:
                events.append((event_name, data))
            event_name = None
            data = None
            continue

        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            try:
                parsed_data = json.loads(line.removeprefix("data:").strip())
            except json.JSONDecodeError as exc:
                raise AgentStreamError("Agent returned invalid SSE JSON data.") from exc
            if not isinstance(parsed_data, dict):
                raise AgentStreamError("Agent returned non-object SSE data.")
            data = parsed_data

    if event_name and data is not None:
        events.append((event_name, data))

    return events


async def stream_agent_events(
    agent_url: str,
    payload: dict[str, Any],
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """POST to the agent SSE endpoint and yield parsed events without read timeouts."""

    stream_url = agent_url.rstrip("/") + "/v1/chat/stream"
    trace_id = str(payload.get("trace_id") or "")
    session_id = str(payload.get("session_id") or "default")
    user_id = str(payload.get("user_id") or "")
    started_at = time.perf_counter()
    first_event_seen = False
    logger.info(
        "gateway.agent.http_start trace_id=%s session_id=%s user_id=%s url=%s",
        trace_id,
        session_id,
        user_id,
        stream_url,
    )

    try:
        async with httpx.AsyncClient(timeout=_AGENT_STREAM_TIMEOUT) as client:
            async with client.stream("POST", stream_url, json=payload) as response:
                logger.info(
                    ("gateway.agent.http_headers trace_id=%s session_id=%s user_id=%s "
                    "elapsed_ms=%s status_code=%s"),
                    trace_id,
                    session_id,
                    user_id,
                    _elapsed_ms(started_at),
                    getattr(response, "status_code", ""),
                )
                response.raise_for_status()
                buffer = ""
                async for chunk in response.aiter_text():
                    buffer += chunk
                    while "\n\n" in buffer:
                        block, buffer = buffer.split("\n\n", 1)
                        for event in parse_sse_events(block + "\n\n"):
                            if not first_event_seen:
                                first_event_seen = True
                                first_event_message = (
                                    "gateway.agent.http_first_event trace_id=%s "
                                    "session_id=%s user_id=%s elapsed_ms=%s event=%s"
                                )
                                logger.info(
                                    first_event_message,
                                    trace_id,
                                    session_id,
                                    user_id,
                                    _elapsed_ms(started_at),
                                    event[0],
                                )
                            logger.info(
                                ("gateway.agent.http_event trace_id=%s session_id=%s user_id=%s "
                                "elapsed_ms=%s event=%s keys=%s"),
                                trace_id,
                                str(event[1].get("session_id") or session_id),
                                user_id,
                                _elapsed_ms(started_at),
                                event[0],
                                sorted(event[1]),
                            )
                            yield event

                if buffer.strip():
                    for event in parse_sse_events(buffer):
                        if not first_event_seen:
                            first_event_seen = True
                            first_event_message = (
                                "gateway.agent.http_first_event trace_id=%s "
                                "session_id=%s user_id=%s elapsed_ms=%s event=%s"
                            )
                            logger.info(
                                first_event_message,
                                trace_id,
                                session_id,
                                user_id,
                                _elapsed_ms(started_at),
                                event[0],
                            )
                        logger.info(
                            ("gateway.agent.http_event trace_id=%s session_id=%s user_id=%s "
                                "elapsed_ms=%s event=%s keys=%s"),
                            trace_id,
                            str(event[1].get("session_id") or session_id),
                            user_id,
                            _elapsed_ms(started_at),
                            event[0],
                            sorted(event[1]),
                        )
                        yield event
                logger.info(
                    "gateway.agent.http_done trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
                    trace_id,
                    session_id,
                    user_id,
                    _elapsed_ms(started_at),
                )
    except httpx.HTTPError as exc:
        logger.exception(
            "gateway.agent.http_error trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
            trace_id,
            session_id,
            user_id,
            _elapsed_ms(started_at),
        )
        raise AgentStreamError(f"Agent stream request failed: {exc}") from exc


async def write_onboarding_memory(agent_url: str, payload: dict[str, Any]) -> None:
    """POST completed onboarding data to the agent memory endpoint."""

    memory_url = agent_url.rstrip("/") + "/v1/memory/onboarding"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(memory_url, json=payload)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        message = _response_error_message(exc.response)
        raise AgentMemoryError(message) from exc
    except httpx.HTTPError as exc:
        raise AgentMemoryError(f"Agent memory request failed: {exc}") from exc


async def cancel_agent_session(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST a session cancellation request to the agent and return its response JSON."""

    cancel_url = agent_url.rstrip("/") + "/v1/chat/cancel"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(cancel_url, json=payload)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        message = _response_error_message(exc.response)
        raise AgentCancelError(message) from exc
    except httpx.HTTPError as exc:
        raise AgentCancelError(f"Agent cancel request failed: {exc}") from exc
    try:
        result = response.json()
    except ValueError as exc:
        raise AgentCancelError("Agent cancel response was not valid JSON.") from exc
    if not isinstance(result, dict):
        raise AgentCancelError("Agent cancel response was not an object.")
    return result


def _response_error_message(response: httpx.Response) -> str:
    """Return a safe error message from an agent HTTP error response."""

    try:
        payload = response.json()
    except ValueError:
        payload = {}
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return f"Agent memory request failed with HTTP {response.status_code}."


def _elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))
