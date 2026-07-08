"""DeepAgents-visible mailbox message tool for sending to resolved sessions."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from orange_agent.config import AgentConfig

logger = logging.getLogger("orange_agent")

SESSION_MAILBOX_MESSAGE_TOOL_NAME = "send_session_mailbox_message"
SESSION_MAILBOX_RESOLVE_TARGET_PATH = "/v1/internal/session-mailbox/resolve-target"
SESSION_MAILBOX_SEND_PATH = "/v1/session-mailbox/messages"


class SessionMailboxMessageArgs(BaseModel):
    """Public argument schema for sending a mailbox message."""

    message: str = Field(description="Message body to send to the selected session.")
    user_id: str | None = Field(
        default=None,
        description="Optional target user ID when the recipient is known by account.",
    )
    user_name: str | None = Field(
        default=None,
        description="Optional target user name when the recipient is known by profile name.",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional target session ID when the recipient session is known exactly.",
    )


@dataclass(frozen=True)
class SessionMailboxTargetCandidate:
    """One resolved mailbox target candidate returned by the Gateway resolver."""

    user_id: str
    session_id: str
    user_name: str | None = None
    source: str = "session_id"

    def as_dict(self) -> dict[str, Any]:
        """Return a serializable view for logging and interrupts."""

        payload: dict[str, Any] = {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "source": self.source,
        }
        if self.user_name is not None:
            payload["user_name"] = self.user_name
        return payload


class SessionMailboxMessageTool:
    """Resolve a recipient session and send one mailbox message after confirmation."""

    def __init__(self, *, config: AgentConfig) -> None:
        """Store the gateway connection details used for target resolution and send."""

        self._config = config

    def as_tool(self) -> BaseTool:
        """Return the structured mailbox message tool."""

        tool = self

        def send_session_mailbox_message(
            message: str,
            user_id: str | None = None,
            user_name: str | None = None,
            session_id: str | None = None,
            config: RunnableConfig = None,  # type: ignore[assignment]
        ) -> str:
            """Send a message to one resolved Gateway session mailbox.

            Use this when the user wants to notify, sync with, or tell a specific
            person or session something. Resolve the target through the Gateway
            before sending. If multiple sessions match, ask the user to choose the
            exact target first. After the target is unique, require an explicit
            send confirmation with interrupt(kind="choice") before delivery.
            Do not invent sender identity; the current user_id and session_id come
            from runtime configuration.
            """

            return tool.run(
                message=message,
                user_id=user_id,
                user_name=user_name,
                session_id=session_id,
                runtime=config,
            )

        return StructuredTool.from_function(
            send_session_mailbox_message,
            name=SESSION_MAILBOX_MESSAGE_TOOL_NAME,
            description=send_session_mailbox_message.__doc__,
            args_schema=SessionMailboxMessageArgs,
        )

    def run(
        self,
        *,
        message: str,
        user_id: str | None,
        user_name: str | None,
        session_id: str | None,
        runtime: Any | None,
    ) -> str:
        """Resolve a target, confirm delivery, and return a compact JSON result."""

        try:
            return self._run(
                message=message,
                user_id=user_id,
                user_name=user_name,
                session_id=session_id,
                runtime=runtime,
            )
        except ValueError as exc:
            return _json_result({"status": "error", "error": str(exc)})
        except httpx.HTTPError as exc:
            logger.exception("agent.session_mailbox.resolve_or_send_failed")
            return _json_result({"status": "error", "error": type(exc).__name__})

    def _run(
        self,
        *,
        message: str,
        user_id: str | None,
        user_name: str | None,
        session_id: str | None,
        runtime: Any | None,
    ) -> str:
        """Resolve one recipient target and send after explicit approval."""

        normalized_message = _required_text(message, "message")
        context = _runtime_context(runtime)
        candidates = self._resolve_candidates(
            session_id=session_id,
            user_id=user_id,
            user_name=user_name,
        )
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            chosen = self._prompt_target_selection(candidates)
        self._confirm_send(chosen, normalized_message)
        response = self._send_message(
            sender_user_id=context["user_id"],
            sender_session_id=context["session_id"],
            recipient=chosen,
            message=normalized_message,
        )
        return _json_result(
            {
                "status": "ok",
                "tool": SESSION_MAILBOX_MESSAGE_TOOL_NAME,
                "sender_user_id": context["user_id"],
                "sender_session_id": context["session_id"],
                "recipient": chosen.as_dict(),
                "send_status": response.get("status", ""),
                "message_id": response.get("message_id"),
                "notification_message_id": response.get("notification_message_id"),
                "detail": response.get("detail", ""),
            }
        )

    def _resolve_candidates(
        self,
        *,
        session_id: str | None,
        user_id: str | None,
        user_name: str | None,
    ) -> list[SessionMailboxTargetCandidate]:
        """Ask the Gateway to resolve the target identities into mailbox candidates."""

        base_url = _required_text(self._config.scheduled_tasks.gateway_url, "gateway_url")
        timeout_seconds = self._config.scheduled_tasks.request_timeout_seconds
        payload = {
            "session_id": _normalized_text(session_id),
            "user_id": _normalized_text(user_id),
            "user_name": _normalized_text(user_name),
        }
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(
                f"{base_url.rstrip('/')}{SESSION_MAILBOX_RESOLVE_TARGET_PATH}",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        candidates = _candidates_from_payload(data)
        if not candidates:
            raise ValueError(str(data.get("detail") or "No mailbox target resolved."))
        return candidates

    def _prompt_target_selection(
        self,
        candidates: list[SessionMailboxTargetCandidate],
    ) -> SessionMailboxTargetCandidate:
        """Ask the user to choose one target when multiple sessions match."""

        options = [_candidate_label(candidate, index) for index, candidate in enumerate(candidates, 1)]
        answer = interrupt(
            {
                "kind": "choice",
                "tool": SESSION_MAILBOX_MESSAGE_TOOL_NAME,
                "message": "找到多个可投递目标，请选择要发送到的会话。",
                "options": options,
                "candidates": [candidate.as_dict() for candidate in candidates],
            }
        )
        selected_index = _choice_index(answer, options)
        if selected_index is None:
            raise ValueError("Target selection was not confirmed.")
        return candidates[selected_index]

    def _confirm_send(
        self,
        candidate: SessionMailboxTargetCandidate,
        message: str,
    ) -> None:
        """Require an explicit send confirmation before delivering the mailbox message."""

        answer = interrupt(
            {
                "kind": "choice",
                "tool": SESSION_MAILBOX_MESSAGE_TOOL_NAME,
                "message": (
                    "确认发送会话消息。\n"
                    f"目标: {_candidate_summary(candidate)}\n"
                    f"消息: {message}"
                ),
                "options": ["approve", "reject"],
                "target": candidate.as_dict(),
            }
        )
        if not _is_approval(answer):
            raise ValueError("Message send was rejected.")

    def _send_message(
        self,
        *,
        sender_user_id: str,
        sender_session_id: str,
        recipient: SessionMailboxTargetCandidate,
        message: str,
    ) -> dict[str, Any]:
        """Send the resolved mailbox message through the Gateway HTTP API."""

        base_url = _required_text(self._config.scheduled_tasks.gateway_url, "gateway_url")
        timeout_seconds = self._config.scheduled_tasks.request_timeout_seconds
        payload = {
            "sender_user_id": sender_user_id,
            "sender_session_id": sender_session_id,
            "recipient_user_id": recipient.user_id,
            "recipient_session_id": recipient.session_id,
            "body": {"content": message},
        }
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(
                f"{base_url.rstrip('/')}{SESSION_MAILBOX_SEND_PATH}",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Gateway returned an invalid mailbox send response.")
        return data


def _runtime_context(runtime: Any | None) -> dict[str, str]:
    """Read user/session identity from RunnableConfig-like runtime data."""

    return {
        "user_id": _config_text(runtime, "user_id"),
        "session_id": _config_text(runtime, "session_id", fallback="default"),
    }


def _config_text(runtime: Any | None, key: str, *, fallback: str = "") -> str:
    """Return a request-scoped config value from configurable first, then metadata."""

    value: Any = None
    if isinstance(runtime, dict):
        configurable = runtime.get("configurable")
        if isinstance(configurable, dict) and key in configurable:
            value = configurable[key]
        else:
            metadata = runtime.get("metadata")
            if isinstance(metadata, dict):
                value = metadata.get(key)
    text = str(fallback if value is None else value).strip()
    if key != "session_id" and not text:
        raise ValueError(f"{key} is required.")
    if key == "session_id" and not text:
        return "default"
    return text


def _required_text(value: Any, field_name: str) -> str:
    """Return stripped required text for tool inputs and config values."""

    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"{field_name} is required.")
    return text


def _normalized_text(value: Any) -> str | None:
    """Return a stripped optional text value or ``None`` when empty."""

    text = "" if value is None else str(value).strip()
    return text or None


def _candidates_from_payload(payload: Any) -> list[SessionMailboxTargetCandidate]:
    """Convert resolver JSON into typed candidate records."""

    if not isinstance(payload, dict):
        return []
    candidates: list[SessionMailboxTargetCandidate] = []
    for item in payload.get("candidates", []):
        if not isinstance(item, dict):
            continue
        user_id = str(item.get("user_id") or "").strip()
        session_id = str(item.get("session_id") or "").strip()
        if not user_id or not session_id:
            continue
        candidates.append(
            SessionMailboxTargetCandidate(
                user_id=user_id,
                session_id=session_id,
                user_name=_normalized_text(item.get("user_name")),
                source=str(item.get("source") or "session_id"),
            )
        )
    return candidates


def _candidate_label(candidate: SessionMailboxTargetCandidate, index: int) -> str:
    """Build a human-readable label for one resolved mailbox target candidate."""

    parts = [
        f"{index}.",
        candidate.user_name or candidate.user_id,
        f"user_id={candidate.user_id}",
        f"session_id={candidate.session_id}",
    ]
    return " | ".join(parts)


def _candidate_summary(candidate: SessionMailboxTargetCandidate) -> str:
    """Return a short summary string for confirmation prompts."""

    return f"{candidate.user_name or candidate.user_id} / {candidate.user_id} / {candidate.session_id}"


def _choice_index(answer: Any, options: list[str]) -> int | None:
    """Resolve an interrupt answer to a zero-based option index."""

    if isinstance(answer, dict):
        answer = answer.get("choice", answer.get("answer", answer.get("value", "")))
    normalized = str(answer or "").strip()
    if not normalized:
        return None
    if normalized.isdigit():
        index = int(normalized) - 1
        if 0 <= index < len(options):
            return index
    for index, option in enumerate(options):
        if normalized == option:
            return index
    return None


def _is_approval(answer: Any) -> bool:
    """Return whether an interrupt response explicitly approves send delivery."""

    if isinstance(answer, dict):
        answer = answer.get("choice", answer.get("answer", answer.get("value", "")))
    normalized = str(answer or "").strip().lower()
    if not normalized:
        return False
    if normalized in {"1", "approve", "yes", "y", "confirm", "confirmed", "同意", "批准", "确认", "确定"}:
        return True
    if normalized in {"2", "reject", "no", "n", "取消", "拒绝", "放弃"}:
        return False
    return False


def _json_result(payload: dict[str, Any]) -> str:
    """Serialize a tool result without ASCII escaping Chinese text."""

    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
