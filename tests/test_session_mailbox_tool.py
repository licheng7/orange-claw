from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from orange_agent.config import AgentConfig
from orange_agent.tools.session_mailbox import (
    SESSION_MAILBOX_MESSAGE_TOOL_NAME,
    SessionMailboxMessageTool,
)


class FakeResponse:
    """Minimal HTTPX response double for mailbox tool tests."""

    def __init__(self, payload: dict[str, object]) -> None:
        """Store a JSON payload returned by the fake Gateway."""

        self._payload = payload

    def raise_for_status(self) -> None:
        """Return successfully for the fake response."""

        return None

    def json(self) -> dict[str, object]:
        """Return the stored payload."""

        return self._payload


class FakeClient:
    """Minimal HTTPX client double that records posts."""

    def __init__(self, *, resolve_payload: dict[str, object], send_payload: dict[str, object]) -> None:
        """Store fake Gateway responses for both mailbox HTTP calls."""

        self.resolve_payload = resolve_payload
        self.send_payload = send_payload
        self.posts: list[dict[str, object]] = []

    def __enter__(self) -> "FakeClient":
        """Return self as a context-managed HTTP client."""

        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001, ANN002, ANN003
        """Close the fake client context."""

        return None

    def post(self, url: str, json: dict[str, object]) -> FakeResponse:
        """Record the outgoing request and return the matching fake response."""

        self.posts.append({"url": url, "json": json})
        if url.endswith("/resolve-target"):
            return FakeResponse(self.resolve_payload)
        if url.endswith("/messages"):
            return FakeResponse(self.send_payload)
        raise AssertionError(f"Unexpected URL: {url}")


def _tool_config() -> AgentConfig:
    """Return a minimal agent config for session mailbox tool tests."""

    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        scheduled_tasks={"gateway_url": "http://gateway.test", "request_timeout_seconds": 5},
        skills={"paths": []},
    )


def test_session_mailbox_tool_resolves_selects_and_sends(monkeypatch) -> None:
    """Verify the mailbox tool asks for target selection, approves, and sends once."""

    fake_client = FakeClient(
        resolve_payload={
            "candidates": [
                {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "user_name": "张三",
                    "source": "user_name",
                },
                {
                    "user_id": "user-1",
                    "session_id": "session-2",
                    "user_name": "张三",
                    "source": "user_name",
                },
            ]
        },
        send_payload={"status": "delivered", "message_id": "message-1"},
    )
    interrupts: list[dict[str, object]] = []
    monkeypatch.setattr("orange_agent.tools.session_mailbox.httpx.Client", lambda **kwargs: fake_client)
    monkeypatch.setattr(
        "orange_agent.tools.session_mailbox.interrupt",
        lambda payload: interrupts.append(payload) or ("2" if len(interrupts) == 1 else "approve"),
    )

    tool = SessionMailboxMessageTool(config=_tool_config()).as_tool()
    result = tool.invoke(
        {
            "message": "请看一下这个消息",
            "user_name": " 张 三 ",
        },
        config={"configurable": {"user_id": "sender-1", "session_id": "sender-session-1"}},
    )

    assert SESSION_MAILBOX_MESSAGE_TOOL_NAME in result
    assert '"status": "ok"' in result
    assert len(interrupts) == 2
    assert interrupts[0]["kind"] == "choice"
    assert interrupts[1]["kind"] == "choice"
    assert fake_client.posts[0]["url"].endswith("/resolve-target")
    assert fake_client.posts[1]["url"].endswith("/messages")
    assert fake_client.posts[1]["json"]["recipient_session_id"] == "session-2"
    assert fake_client.posts[1]["json"]["body"] == {"content": "请看一下这个消息"}


def test_session_mailbox_tool_rejects_after_confirmation(monkeypatch) -> None:
    """Verify the mailbox tool stops before sending when confirmation is rejected."""

    fake_client = FakeClient(
        resolve_payload={
            "candidates": [
                {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "user_name": "张三",
                    "source": "session_id",
                }
            ]
        },
        send_payload={"status": "delivered", "message_id": "message-1"},
    )
    interrupts: list[dict[str, object]] = []
    monkeypatch.setattr("orange_agent.tools.session_mailbox.httpx.Client", lambda **kwargs: fake_client)
    monkeypatch.setattr(
        "orange_agent.tools.session_mailbox.interrupt",
        lambda payload: interrupts.append(payload) or "reject",
    )

    tool = SessionMailboxMessageTool(config=_tool_config()).as_tool()
    result = tool.invoke(
        {
            "message": "请看一下这个消息",
            "session_id": "session-1",
        },
        config={"configurable": {"user_id": "sender-1", "session_id": "sender-session-1"}},
    )

    assert '"status": "error"' in result
    assert "rejected" in result
    assert len(interrupts) == 1
    assert len(fake_client.posts) == 1
    assert fake_client.posts[0]["url"].endswith("/resolve-target")

