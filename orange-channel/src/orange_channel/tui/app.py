"""Terminal and Textual chat interfaces for the Orange channel TUI."""

import asyncio
import json
import logging
import os
import platform
import random
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO
from urllib.parse import urlsplit, urlunsplit

import httpx
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Label, ListItem, ListView, Static, TextArea

from orange_channel.tui import user_identity
from orange_channel.tui.attachments import (
    AttachmentError,
    ChatAttachmentManager,
)
from orange_channel.tui.config import TuiChannelConfig
from orange_channel.tui.welcome import WELCOME_MESSAGES

DEFAULT_SESSION_ID = "default"
CLEAR_SCREEN = "\033[2J\033[H"
ORANGE_LABEL = "orange"
USER_LABEL = "user"
TURN_MARKER_STYLE = "dim italic"
# Redact common credential shapes before rendering to terminal/logs:
# known API-key prefixes (sk-/tvly-/exa-/xai-/Bearer tokens) and
# key=value secrets (token/key/secret/password/authorization=...).
SECRET_PATTERN = re.compile(
    r"\b(?:sk|tvly|exa|xai)-[A-Za-z0-9_-]{3,}"
    r"|\bBearer\s+[A-Za-z0-9._-]{8,}"
    r"|\b(?:api[_-]?key|access[_-]?token|secret|password|authorization)"
    r"\s*[=:]\s*\"?[A-Za-z0-9._-]{6,}\"?",
    re.IGNORECASE,
)
logger = logging.getLogger("orange_channel.tui")
VISIBLE_CHAT_TURN_LIMIT = 5
STARTUP_LOGO_REVEAL_DURATION_SECONDS = 0.8
STARTUP_LOGO_REVEAL_STEPS = 48
STARTUP_LOGO_REVEAL_GLOW_WIDTH = 14
TEXTUAL_MOUSE_REPORTING_ENABLED = False
STARTUP_LOGO = r"""
  ____                                 _____ _   _ ___
 / __ \ _ __ __ _ _ __   __ _  ___   |_   _| | | |_ _|
| |  | | '__/ _` | '_ \ / _` |/ _ \    | | | | | || |
| |__| | | | (_| | | | | (_| |  __/    | | | |_| || |
 \____/|_|  \__,_|_| |_|\__, |\___|    |_|  \___/|___|
                        |___/     [ORANGE-CHANNEL-TUI]
""".strip()


@dataclass(frozen=True)
class SlashCommand:
    """Describe a slash command shared by help, handlers, and UI suggestions."""

    name: str
    description: str
    is_remote: bool = False


SLASH_COMMANDS = (
    SlashCommand("/help", "Show this help."),
    SlashCommand("/clear", "Clear the terminal."),
    SlashCommand("/status", "Show gateway connection details."),
    SlashCommand("/keys", "Show recent key events."),
    SlashCommand("/attach", "Attach one local file path for the next message."),
    SlashCommand("/cancel", "Cancel the running agent message."),
    SlashCommand("/new-session", "Start a fresh gateway session.", is_remote=True),
    SlashCommand("/exit", "Exit orange-channel tui."),
    SlashCommand("/quit", "Exit orange-channel tui."),
)
TERMINAL_SLASH_COMMANDS = tuple(
    command for command in SLASH_COMMANDS if command.name != "/cancel"
)
REMOTE_GATEWAY_COMMANDS = {command.name for command in SLASH_COMMANDS if command.is_remote}
QUEUE_EVENT_TYPES = {"chat.queued", "queue.position_changed", "chat.dequeued"}
NOTICE_MESSAGE = "回答已完成，无需取消。"
FREEFORM_ASK_OPTION = "其他，我自己输入"


def format_trace_progress(payload: dict[str, Any]) -> str | None:
    """Return transcript-safe public trace text, filtering heartbeat-only traces."""

    if payload.get("type") != "chat.trace" or payload.get("kind") == "waiting_for_model":
        return None
    if payload.get("kind") == "plan_update":
        return _format_plan_update_progress(payload)
    message = redact_display_secrets(str(payload.get("message", ""))).strip()
    if not message:
        return None
    return f"progress> {message}"


def _format_plan_update_progress(payload: dict[str, Any]) -> str | None:
    """Return a transcript-safe multi-line plan update from a chat.trace payload."""

    message = redact_display_secrets(str(payload.get("message", ""))).strip()
    todos = _normalize_trace_todos(payload.get("todos"))
    if not message and not todos:
        return None
    lines = [f"progress> {message or '执行计划已更新'}"]
    for todo in todos:
        lines.append(f"plan> [{todo['status']}] {todo['content']}")
    return "\n".join(lines)


def _normalize_trace_todos(raw_todos: Any) -> list[dict[str, str]]:
    """Return sanitized plan items from a trace payload's public todos field."""

    if not isinstance(raw_todos, list):
        return []
    todos: list[dict[str, str]] = []
    for raw_item in raw_todos:
        if not isinstance(raw_item, dict):
            continue
        content = redact_display_secrets(str(raw_item.get("content", ""))).strip()
        if not content:
            continue
        status = str(raw_item.get("status", "pending")).strip()
        if status not in {"pending", "in_progress", "completed"}:
            status = "pending"
        todos.append({"content": content, "status": status})
    return todos


def _trace_status_from_text(text: str) -> str:
    """Return the first trace line without the transcript prefix for status display."""

    first_line = text.splitlines()[0] if text else ""
    return redact_display_secrets(first_line.removeprefix("progress> ").strip())


def build_help_text(commands: tuple[SlashCommand, ...] = SLASH_COMMANDS) -> str:
    """Build command help from the shared command definitions."""

    name_width = max(len(command.name) for command in commands)
    lines = ["Available commands:"]
    lines.extend(
        f"{command.name:<{name_width}}  {command.description}" for command in commands
    )
    return "\n".join(lines) + "\n"


HELP_TEXT = build_help_text(TERMINAL_SLASH_COMMANDS)
TEXTUAL_HELP_TEXT = build_help_text(SLASH_COMMANDS)


def slash_command_suggestions(content: str) -> list[SlashCommand]:
    """Return slash command suggestions for slash-prefixed input."""

    if not content.startswith("/"):
        return []
    command_prefix = content.split(maxsplit=1)[0].lower()
    return [
        command
        for command in SLASH_COMMANDS
        if command.name.startswith(command_prefix)
    ]


class ChatWebSocket:
    """Protocol-like runtime surface used by the terminal REPL."""

    async def send(self, message: str) -> None:
        raise NotImplementedError

    async def recv(self) -> str:
        raise NotImplementedError


class WebSocketConnector:
    """Protocol-like async context manager returned by websockets.connect."""

    async def __aenter__(self) -> ChatWebSocket:
        raise NotImplementedError

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        raise NotImplementedError


InputFunc = Callable[[str], str]


@dataclass(frozen=True)
class SlashCommandResult:
    handled: bool
    should_exit: bool = False


class CommandListItem(ListItem):
    """Suggestion list item that keeps the selected slash command attached."""

    def __init__(self, command: SlashCommand) -> None:
        self.command = command
        super().__init__(Label(f"{command.name}  {command.description}"))


def text_area_bindings_without_paste() -> list[Binding]:
    """Return base TextArea bindings without the clipboard paste action.

    Terminal bracketed paste is handled by Paste events, so keeping TextArea's
    Ctrl+V paste action would insert the same clipboard text a second time.
    """

    return [binding for binding in TextArea.BINDINGS if binding.action != "paste"]


class ChatInput(TextArea, inherit_bindings=False):
    """Codex-style chat input that grows for manual newlines."""

    MIN_VISUAL_HEIGHT = 3
    MAX_TEXT_LINES = 6
    SUBMIT_KEYS = {"enter", "ctrl+enter"}
    INSERT_NEWLINE_KEYS = {
        "shift+enter",
        "meta+enter",
        "alt+enter",
        "ctrl+j",
        "shift+\r",
    }
    RAW_CARRIAGE_RETURN_KEY = "\r"

    BINDINGS = [
        *text_area_bindings_without_paste(),
        Binding("enter", "submit", "Send", show=False),
        Binding("ctrl+enter", "submit", "Send", show=False),
        Binding(
            "shift+enter",
            "insert_newline",
            "Insert newline",
            show=False,
            priority=True,
        ),
        Binding(
            "meta+enter",
            "insert_newline",
            "Insert newline",
            show=False,
            priority=True,
        ),
        Binding(
            "alt+enter",
            "insert_newline",
            "Insert newline",
            show=False,
            priority=True,
        ),
        Binding(
            "ctrl+j",
            "insert_newline",
            "Insert newline",
            show=False,
            priority=True,
        ),
        Binding("tab", "complete_suggestion", "Complete suggestion", show=False),
    ]

    class Submitted(Message):
        """Message emitted when the user confirms the current input."""

        def __init__(self, sender: "ChatInput") -> None:
            self.input = sender
            super().__init__()

    class SuggestionCompleted(Message):
        """Message emitted when the user accepts the highlighted suggestion."""

        def __init__(self, sender: "ChatInput") -> None:
            self.input = sender
            super().__init__()

    class KeyObserved(Message):
        """Message emitted with the raw key metadata received by the input."""

        def __init__(self, sender: "ChatInput", key: str, character: str | None) -> None:
            self.input = sender
            self.key = key
            self.character = character
            super().__init__()

    def action_submit(self) -> None:
        """Post a submit event without changing the current text."""

        self.post_message(self.Submitted(self))

    def on_mount(self) -> None:
        """Apply the default single-line visual height when the input mounts."""

        self._resize_to_text()

    def on_text_area_changed(self, event: "TextArea.Changed") -> None:
        """Re-fit height on any document change, including deletions.

        ``insert``/``load_text`` already resize on additions, but deletions
        (backspace, delete, cut, undo) flow through TextArea's own edit
        actions. Handling the Changed message lets the box shrink back when
        the user removes lines, not just grow when they add them.
        """

        self._resize_to_text()

    async def _on_key(self, event: events.Key) -> None:
        """Route submit and newline shortcut keys before TextArea defaults run."""

        self.post_message(self.KeyObserved(self, event.key, event.character))
        if self._is_submit_key(event):
            event.stop()
            event.prevent_default()
            self.action_submit()
            return
        if self._is_insert_newline_key(event):
            event.stop()
            event.prevent_default()
            self.action_insert_newline()
            return
        await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        """Insert terminal paste text once and defer path attachment parsing to submit."""

        event.stop()
        event.prevent_default()
        await TextArea._on_paste(self, event)

    def _is_submit_key(self, event: events.Key) -> bool:
        """Return whether the key event should submit the current input."""

        return event.key in self.SUBMIT_KEYS

    def _is_insert_newline_key(self, event: events.Key) -> bool:
        """Return whether the key event should insert a manual newline.

        Some macOS terminals encode Option+Enter as a raw carriage-return key.
        Plain Enter is intentionally not matched here because Textual reports it
        as key="enter" with character="\r".
        """

        return event.key in self.INSERT_NEWLINE_KEYS or (
            event.key == self.RAW_CARRIAGE_RETURN_KEY
            and event.character == self.RAW_CARRIAGE_RETURN_KEY
        )

    def action_insert_newline(self) -> None:
        """Insert a newline at the cursor without submitting the input."""

        self.insert("\n")

    def action_complete_suggestion(self) -> None:
        """Post a suggestion completion event without inserting a tab."""

        self.post_message(self.SuggestionCompleted(self))

    def load_text(self, text: str) -> None:
        """Replace the input content and resize for the new visual line count."""

        super().load_text(text)
        self._resize_to_text()

    def insert(
        self,
        text: str,
        location: tuple[int, int] | None = None,
        *,
        maintain_selection_offset: bool = True,
    ) -> object:
        """Insert text into the input and resize when line count changes."""

        result = super().insert(
            text,
            location,
            maintain_selection_offset=maintain_selection_offset,
        )
        self._resize_to_text()
        return result

    def _resize_to_text(self) -> None:
        """Grow height to fit visual (wrapped) lines, up to MAX_TEXT_LINES.

        Prefers the wrapped-document height so long soft-wrapped lines also grow
        the box; falls back to counting manual newlines before the widget knows
        its width. Beyond MAX_TEXT_LINES the box stays fixed and scrolls.
        """

        visual_lines = self._visual_line_count()
        text_lines = min(max(visual_lines, 1), self.MAX_TEXT_LINES)
        self.styles.height = self.MIN_VISUAL_HEIGHT + text_lines - 1

    def _visual_line_count(self) -> int:
        """Return the number of visual lines, accounting for soft wrapping."""

        wrapped = getattr(self, "wrapped_document", None)
        height = getattr(wrapped, "height", 0) if wrapped is not None else 0
        if isinstance(height, int) and height > 0:
            return height
        return self.text.count("\n") + 1

    def _on_resize(self) -> None:
        """Re-fit height when a width change re-wraps the current text."""

        super()._on_resize()
        self._resize_to_text()


class ChoicePrompt(Static, can_focus=True):
    """Interactive single-choice prompt for gateway ``chat.ask`` (kind=choice).

    Renders a highlighted option list navigated with up/down (and j/k), jumped to
    with number keys, and confirmed with Enter — a Claude-Code-style chooser. On
    confirm it posts :class:`Selected` with the chosen option text and interrupt id.
    The special free-form option is handled by the app without sending that label.
    """

    BINDINGS = [
        Binding("up", "cursor_up", "Up", show=False),
        Binding("k", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("j", "cursor_down", "Down", show=False),
        Binding("enter", "confirm", "Select", show=False),
    ]

    class Selected(Message):
        """Posted when the user confirms a choice option."""

        def __init__(self, sender: "ChoicePrompt", option: str, interrupt_id: str | None) -> None:
            self.prompt = sender
            self.option = option
            self.interrupt_id = interrupt_id
            super().__init__()

    def __init__(
        self,
        *,
        question: str,
        options: list[str],
        interrupt_id: str | None,
    ) -> None:
        """Store the question, options, and interrupt id for the choice prompt."""

        super().__init__(classes="message choice-prompt")
        self._question = question
        self._options = options
        self._interrupt_id = interrupt_id
        self._selected = 0
        self._resolved = False

    def on_mount(self) -> None:
        """Render the initial highlighted option list and take focus."""

        self._render_options()
        self.focus()

    def action_cursor_up(self) -> None:
        """Move the highlight to the previous option, wrapping to the end."""

        if not self._options:
            return
        self._selected = (self._selected - 1) % len(self._options)
        self._render_options()

    def action_cursor_down(self) -> None:
        """Move the highlight to the next option, wrapping to the start."""

        if not self._options:
            return
        self._selected = (self._selected + 1) % len(self._options)
        self._render_options()

    async def _on_key(self, event: events.Key) -> None:
        """Allow number keys 1-9 to jump directly to and select an option."""

        if event.character and event.character.isdigit() and event.character != "0":
            index = int(event.character) - 1
            if 0 <= index < len(self._options):
                event.stop()
                event.prevent_default()
                self._selected = index
                self._render_options()
                self.action_confirm()
            return
        await super()._on_key(event)

    def action_confirm(self) -> None:
        """Post the selected option once, ignoring repeat confirmations."""

        if self._resolved or not self._options:
            return
        self._resolved = True
        self.post_message(self.Selected(self, self._options[self._selected], self._interrupt_id))

    def _render_options(self) -> None:
        """Render the question and options with the current highlight as Text."""

        body = Text()
        body.append(f"{ORANGE_LABEL}? ", style="bold")
        body.append(redact_display_secrets(self._question))
        body.append("\n")
        for index, option in enumerate(self._options):
            marker = "❯" if index == self._selected else " "
            line_style = "bold" if index == self._selected else "dim"
            body.append("\n")
            body.append(
                f"{marker} {index + 1}. {redact_display_secrets(str(option))}",
                style=line_style,
            )
        body.append("\n\n")
        body.append("↑/↓ 选择 · 数字直选 · Enter 确认", style="dim italic")
        self.update(body)


def gateway_url_to_ws_url(gateway_url: str) -> str:
    """Convert a gateway base URL into the chat WebSocket URL."""

    parsed = urlsplit(gateway_url)
    if parsed.scheme not in {"http", "https", "ws", "wss"}:
        raise ValueError("gateway_url must use http, https, ws, or wss.")

    scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
    path = parsed.path.rstrip("/")
    if not path or path == "/":
        path = "/v1/ws"
    elif path != "/v1/ws" and not path.endswith("/v1/ws"):
        path = f"{path}/v1/ws"

    return urlunsplit((scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def websocket_connect_kwargs(websocket_url: str) -> dict[str, Any]:
    """Return WebSocket connect kwargs, disabling proxies for local gateway URLs."""

    hostname = urlsplit(websocket_url).hostname
    if hostname in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}:
        return {"proxy": None}
    return {}


def gateway_url_to_cancel_url(gateway_url: str) -> str:
    """Convert a gateway base URL into the HTTP chat cancellation endpoint."""

    parsed = urlsplit(gateway_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("gateway_url must use http or https for cancellation.")

    path = parsed.path.rstrip("/")
    if not path or path == "/":
        path = "/v1/chat/cancel"
    elif path != "/v1/chat/cancel" and not path.endswith("/v1/chat/cancel"):
        path = f"{path}/v1/chat/cancel"

    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


async def cancel_chat_session(
    gateway_url: str,
    *,
    session_id: str,
    user_id: str,
    trace_id: str,
) -> dict[str, Any]:
    """POST a session cancellation request to the gateway and return response JSON."""

    payload = {
        "session_id": session_id,
        "user_id": user_id,
        "trace_id": trace_id,
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(gateway_url_to_cancel_url(gateway_url), json=payload)
        response.raise_for_status()
        result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Gateway cancel response was not an object.")
    return result


def coerce_gateway_error_message(payload: dict[str, Any]) -> str:
    """Return a displayable gateway error message."""

    message = payload.get("message")
    if isinstance(message, str) and message.strip():
        return redact_display_secrets(message.strip())
    return "Gateway returned an error without details."


def format_gateway_error_message(payload: dict[str, Any]) -> str:
    """Return a TUI error line body with a trace ID when one is available."""

    message = coerce_gateway_error_message(payload)
    trace_id = payload.get("trace_id")
    if isinstance(trace_id, str) and trace_id.strip():
        return f"{message} (trace_id={redact_display_secrets(trace_id.strip())})"
    return message


def redact_display_secrets(message: str) -> str:
    """Redact known API key shapes before rendering terminal or Textual errors."""

    return SECRET_PATTERN.sub("[redacted]", message)


def build_chat_message(
    content: str,
    session_id: str = DEFAULT_SESSION_ID,
    user_id: str | None = None,
    reply_to_interrupt_id: str | None = None,
    trace_id: str | None = None,
    attachments: list[dict[str, object]] | None = None,
) -> str:
    """Return the gateway chat message payload, using the device user ID by default."""

    trace_id = trace_id or new_trace_id()
    resolved_user_id = (
        user_id if user_id is not None else user_identity.load_or_create_device_user_id()
    )
    payload = {
        "type": "chat.message",
        "session_id": session_id,
        "user_id": resolved_user_id,
        "trace_id": trace_id,
        "content": content,
        "source": "tui",
        "timezone": _local_timezone_name(),
        "terminal": {
            "client": "orange-channel-tui",
            "platform": platform.platform(),
        },
    }
    if reply_to_interrupt_id is not None:
        payload["reply_to_interrupt_id"] = reply_to_interrupt_id
    if attachments:
        payload["attachments"] = attachments
    return json.dumps(payload)


def build_client_hello_message(
    *,
    session_id: str = DEFAULT_SESSION_ID,
    user_id: str | None = None,
) -> str:
    """Return the gateway hello payload used to register this TUI WebSocket."""

    resolved_user_id = (
        user_id if user_id is not None else user_identity.load_or_create_device_user_id()
    )
    return json.dumps(
        {
            "type": "client.hello",
            "session_id": session_id,
            "user_id": resolved_user_id,
            "source": "tui",
            "terminal": {
                "client": "orange-channel-tui",
                "platform": platform.platform(),
            },
        }
    )


def build_onboarding_reply_message(
    *,
    content: str,
    session_id: str,
    user_id: str,
    onboarding_id: str,
    step: str,
) -> str:
    """Return the gateway onboarding reply payload for the active first-login step."""

    return json.dumps(
        {
            "type": "onboarding.reply",
            "session_id": session_id,
            "user_id": user_id,
            "onboarding_id": onboarding_id,
            "step": step,
            "content": content,
        }
    )


def new_trace_id() -> str:
    """Return a diagnostic trace ID for one user-submitted chat turn."""

    return f"oc-{uuid.uuid4()}"


def _local_timezone_name() -> str:
    """Return the local timezone name when available, otherwise UTC."""

    environment_timezone = os.environ.get("TZ")
    if environment_timezone and environment_timezone.strip():
        return environment_timezone.strip()
    local_timezone = datetime.now().astimezone().tzinfo
    for attribute in ("key", "zone"):
        value = getattr(local_timezone, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    localtime_path = Path("/etc/localtime")
    if localtime_path.exists():
        try:
            resolved = localtime_path.resolve()
        except OSError:
            resolved = localtime_path
        parts = resolved.parts
        if "zoneinfo" in parts:
            index = parts.index("zoneinfo")
            timezone = "/".join(parts[index + 1 :])
            if timezone:
                return timezone
    return "UTC"


def _preview(value: str, limit: int = 120) -> str:
    """Return a compact preview suitable for INFO logs."""

    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


def handle_slash_command(
    content: str,
    *,
    gateway_url: str,
    websocket_url: str,
    connected: bool,
    output: TextIO = sys.stdout,
) -> SlashCommandResult:
    """Handle a local slash command, returning whether it consumed the input."""

    if not content.startswith("/"):
        return SlashCommandResult(handled=False)

    command = content.split(maxsplit=1)[0].lower()
    if command in REMOTE_GATEWAY_COMMANDS:
        return SlashCommandResult(handled=False)

    if command == "/help":
        output.write(HELP_TEXT)
    elif command == "/clear":
        output.write(CLEAR_SCREEN)
    elif command == "/status":
        connection_status = "connected" if connected else "disconnected"
        output.write(
            redact_display_secrets(
                f"gateway: {gateway_url}\n"
                f"websocket: {websocket_url}\n"
                f"status: {connection_status}\n"
            )
        )
    elif command == "/keys":
        output.write("recent key events are only available in the Textual interface.\n")
    elif command in {"/exit", "/quit"}:
        output.flush()
        return SlashCommandResult(handled=True, should_exit=True)
    else:
        output.write(f"error> unknown command: {command}\n")

    output.flush()
    return SlashCommandResult(handled=True)


async def read_terminal_line(prompt: str, input_func: InputFunc = input) -> str:
    """Read a terminal line in the foreground so Ctrl+C exits cleanly."""

    return input_func(prompt)


async def stream_chat_response(
    websocket: ChatWebSocket,
    output: TextIO = sys.stdout,
    *,
    trace_id: str | None = None,
    started_at: float | None = None,
) -> str | None:
    """Print one gateway chat response with public non-heartbeat traces on separate lines."""

    agent_line_started = False
    first_delta_seen = False

    while True:
        raw_message = await websocket.recv()
        try:
            payload = json.loads(raw_message)
        except json.JSONDecodeError:
            output.write(f"error> invalid gateway message: {redact_display_secrets(raw_message)}\n")
            output.flush()
            continue

        message_type = payload.get("type")
        event_trace_id = (
            payload.get("trace_id")
            if isinstance(payload.get("trace_id"), str)
            else trace_id
        )
        logger.info(
            "tui.gateway.event trace_id=%s session_id=%s event=%s keys=%s",
            event_trace_id or "",
            payload.get("session_id", DEFAULT_SESSION_ID),
            message_type,
            sorted(payload),
        )
        if message_type in QUEUE_EVENT_TYPES:
            continue
        if message_type == "chat.started":
            continue
        if message_type == "chat.delta":
            if not first_delta_seen:
                first_delta_seen = True
                logger.info(
                    ("tui.output.first_delta trace_id=%s session_id=%s "
                    "elapsed_ms=%s chars=%s preview=%r"),
                    event_trace_id or "",
                    payload.get("session_id", DEFAULT_SESSION_ID),
                    _elapsed_ms(started_at) if started_at is not None else "",
                    len(str(payload.get("content", ""))),
                    _preview(str(payload.get("content", ""))),
                )
            if not agent_line_started:
                agent_line_started = True
                output.write(f"{ORANGE_LABEL}> ")
            output.write(redact_display_secrets(str(payload.get("content", ""))))
            output.flush()
        elif message_type == "chat.trace":
            trace_text = format_trace_progress(payload)
            if trace_text is None:
                continue
            if agent_line_started:
                output.write("\n")
                agent_line_started = False
            output.write(f"{trace_text}\n")
            output.flush()
        elif message_type == "chat.done":
            logger.info(
                "tui.output.done trace_id=%s session_id=%s elapsed_ms=%s",
                event_trace_id or "",
                payload.get("session_id", DEFAULT_SESSION_ID),
                _elapsed_ms(started_at) if started_at is not None else "",
            )
            if agent_line_started:
                output.write("\n")
                output.flush()
            return None
        elif message_type == "chat.canceled":
            logger.info(
                "tui.output.canceled trace_id=%s session_id=%s elapsed_ms=%s",
                event_trace_id or "",
                payload.get("session_id", DEFAULT_SESSION_ID),
                _elapsed_ms(started_at) if started_at is not None else "",
            )
            if agent_line_started:
                output.write("\n")
            output.write(f"{ORANGE_LABEL}> canceled\n")
            output.flush()
            return None
        elif message_type == "chat.ask":
            logger.info(
                "tui.output.ask trace_id=%s session_id=%s elapsed_ms=%s kind=%s",
                event_trace_id or "",
                payload.get("session_id", DEFAULT_SESSION_ID),
                _elapsed_ms(started_at) if started_at is not None else "",
                payload.get("kind", "question"),
            )
            if agent_line_started:
                output.write("\n")
            output.write(
                f"{ORANGE_LABEL}? {redact_display_secrets(str(payload.get('message', '')))}\n"
            )
            if payload.get("kind") == "choice":
                options = payload.get("options", [])
                if isinstance(options, list):
                    for index, option in enumerate(options, start=1):
                        output.write(f"  {index}. {redact_display_secrets(str(option))}\n")
            output.flush()
            interrupt_id = payload.get("interrupt_id")
            return interrupt_id if isinstance(interrupt_id, str) and interrupt_id else None
        elif message_type == "chat.error":
            logger.info(
                "tui.output.error trace_id=%s session_id=%s elapsed_ms=%s",
                event_trace_id or "",
                payload.get("session_id", DEFAULT_SESSION_ID),
                _elapsed_ms(started_at) if started_at is not None else "",
            )
            if agent_line_started:
                output.write("\n")
            output.write(f"error> {format_gateway_error_message(payload)}\n")
            output.flush()
            return None
        elif message_type == "chat.notice":
            logger.info(
                "tui.output.notice trace_id=%s session_id=%s elapsed_ms=%s",
                event_trace_id or "",
                payload.get("session_id", DEFAULT_SESSION_ID),
                _elapsed_ms(started_at) if started_at is not None else "",
            )
            if agent_line_started:
                output.write("\n")
            notice = redact_display_secrets(
                str(payload.get("message") or NOTICE_MESSAGE)
            ).strip()
            output.write(f"{ORANGE_LABEL}> {notice}\n")
            output.flush()
            return None
        elif message_type == "scheduled_task.completed":
            if agent_line_started:
                output.write("\n")
                agent_line_started = False
            content = redact_display_secrets(str(payload.get("content", ""))).strip()
            if not content:
                continue
            output.write(f"{ORANGE_LABEL}> {content}\n")
            output.flush()
            continue
        elif message_type == "session.created":
            output.write(f"session> created {payload.get('session_id', '')}\n")
            output.flush()
            return None


def format_gateway_event(
    payload: dict[str, Any],
    *,
    agent_content: str,
    agent_active: bool,
) -> tuple[str | None, str, bool, str | None]:
    """Convert a gateway event into UI text without folding trace into agent content."""

    message_type = payload.get("type")
    if message_type in QUEUE_EVENT_TYPES:
        return None, agent_content, agent_active, None
    if message_type == "chat.started":
        return "progress> 正在努力思考中...", "", True, None
    if message_type == "chat.delta":
        next_content = f"{agent_content}{payload.get('content', '')}"
        return f"{ORANGE_LABEL}> {next_content}", next_content, True, None
    if message_type == "chat.trace":
        return format_trace_progress(payload), agent_content, agent_active, None
    if message_type == "chat.reasoning":
        reasoning = redact_display_secrets(str(payload.get("content", ""))).strip()
        if not reasoning:
            return None, agent_content, agent_active, None
        return reasoning, agent_content, agent_active, None
    if message_type == "chat.done":
        text = f"{ORANGE_LABEL}> {agent_content}" if agent_active else f"{ORANGE_LABEL}> "
        return text, "", False, None
    if message_type == "chat.canceled":
        return f"{ORANGE_LABEL}> canceled", "", False, None
    if message_type == "chat.ask":
        options = payload.get("options", [])
        lines = [f"{ORANGE_LABEL}? {redact_display_secrets(str(payload.get('message', '')))}"]
        if payload.get("kind") == "choice" and isinstance(options, list):
            lines.extend(
                f"  {index}. {redact_display_secrets(str(option))}"
                for index, option in enumerate(options, start=1)
            )
        interrupt_id = payload.get("interrupt_id")
        return (
            "\n".join(lines),
            "",
            False,
            interrupt_id if isinstance(interrupt_id, str) and interrupt_id else None,
        )
    if message_type == "chat.error":
        return f"error> {format_gateway_error_message(payload)}", "", False, None
    if message_type == "chat.notice":
        notice = redact_display_secrets(
            str(payload.get("message") or NOTICE_MESSAGE)
        ).strip()
        return f"{ORANGE_LABEL}> {notice}", "", False, None
    if message_type == "scheduled_task.completed":
        content = redact_display_secrets(str(payload.get("content", ""))).strip()
        if not content:
            return None, "", False, None
        return f"{ORANGE_LABEL}> {content}", "", False, None
    if message_type == "session.created":
        return f"session> created {payload.get('session_id', '')}", "", False, None
    return None, agent_content, agent_active, None


def format_queue_event(payload: dict[str, Any]) -> str | None:
    """Return no visible text because queue events are internal TUI state."""

    return None


async def run_terminal_repl(
    *,
    gateway_url: str,
    websocket_url: str,
    websocket: ChatWebSocket,
    user_id: str | None = None,
    input_func: InputFunc = input,
    output: TextIO = sys.stdout,
) -> None:
    """Run the connected terminal REPL with chat attachment extraction enabled."""

    resolved_user_id = (
        user_id if user_id is not None else user_identity.load_or_create_device_user_id()
    )
    attachments = ChatAttachmentManager()
    output.write(f"connected {websocket_url}\n")
    output.flush()
    await websocket.send(
        build_client_hello_message(session_id=DEFAULT_SESSION_ID, user_id=resolved_user_id)
    )
    pending_interrupt_id: str | None = None

    while True:
        try:
            content = (await read_terminal_line(f"{USER_LABEL}> ", input_func)).strip()
        except (EOFError, KeyboardInterrupt):
            output.write("\n")
            output.flush()
            return

        if not content:
            continue

        try:
            submission = attachments.prepare_submission(content)
        except AttachmentError as exc:
            output.write(f"error> {exc}\n")
            output.flush()
            continue

        if submission.content == content:
            command_result = handle_slash_command(
                submission.content,
                gateway_url=gateway_url,
                websocket_url=websocket_url,
                connected=True,
                output=output,
            )
            if command_result.should_exit:
                return
            if command_result.handled:
                continue
        send_content = submission.content or "请解析附件内容。"
        reply_to_interrupt_id = pending_interrupt_id
        pending_interrupt_id = None
        trace_id = new_trace_id()
        started_at = time.perf_counter()
        logger.info(
            "tui.input.submit trace_id=%s session_id=%s user_id=%s chars=%s preview=%r",
            trace_id,
            DEFAULT_SESSION_ID,
            resolved_user_id,
            len(content),
            _preview(content),
        )
        await websocket.send(
            build_chat_message(
                send_content,
                user_id=resolved_user_id,
                reply_to_interrupt_id=reply_to_interrupt_id,
                trace_id=trace_id,
                attachments=submission.attachments,
            )
        )
        attachments.clear()
        logger.info(
            "tui.websocket.send trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
            trace_id,
            DEFAULT_SESSION_ID,
            resolved_user_id,
            _elapsed_ms(started_at),
        )
        pending_interrupt_id = await stream_chat_response(
            websocket,
            output,
            trace_id=trace_id,
            started_at=started_at,
        )


class OrangeTuiApp(App[None]):
    """Textual full-screen chat client for the Orange Gateway."""

    ENABLE_COMMAND_PALETTE = False

    CSS = """
    Screen {
        layout: vertical;
    }

    #transcript {
        height: 1fr;
        padding: 1;
    }

    .message {
        width: 100%;
        margin-bottom: 1;
    }

    .user-message {
        color: $text;
    }

    .agent-message {
        color: $success;
    }

    .system-message {
        color: $accent;
    }

    .logo-message {
        color: $accent;
    }

    .trace-message {
        color: $text-muted;
        text-style: dim italic;
        margin-bottom: 0;
    }

    .error-message {
        color: $error;
    }

    .warning-message {
        color: yellow;
    }

    .turn-divider {
        width: 100%;
        height: 1;
        content-align: left middle;
        color: $text-muted;
        text-style: dim italic;
        margin: 1 0;
    }

    #slash-suggestions {
        height: auto;
        max-height: 8;
        border: solid $accent;
        margin: 0 1;
    }

    #status {
        height: 1;
        padding: 0 1;
        color: $text-muted;
    }

    #input-row {
        height: auto;
        margin: 0 1;
    }

    #input-label {
        width: 2;
        height: 3;
        content-align: left middle;
        color: $text-muted;
    }

    #input {
        height: 3;
        width: 1fr;
        margin: 0 1 0 0;
        border: solid $primary;
    }

    #input-hint {
        height: 1;
        margin: 0 1 0 3;
        color: $text-muted;
        text-style: dim;
    }

    #attachment-status {
        height: 1;
        margin: 0 1 0 3;
        color: $accent;
    }
    """

    BINDINGS = [
        Binding("escape", "hide_suggestions", "Hide suggestions", show=False),
        Binding("ctrl+c", "quit", "Quit", show=False),
        Binding("ctrl+x", "clear_attachment", "Clear attachment", show=False),
    ]

    def __init__(
        self,
        config: TuiChannelConfig | None = None,
        connector_factory: Callable[[str], WebSocketConnector] | None = None,
        canceler: Callable[..., Any] | None = None,
    ) -> None:
        """Initialize the Textual app and optional gateway connector."""

        super().__init__()
        self.config = config or TuiChannelConfig()
        self.gateway_url = str(self.config.gateway_url)
        self.websocket_url = gateway_url_to_ws_url(self.gateway_url)
        self.connector_factory = connector_factory
        self.canceler = canceler or cancel_chat_session
        self.websocket: ChatWebSocket | None = None
        self.connected = False
        self.pending_interrupt_id: str | None = None
        self._current_session_id = DEFAULT_SESSION_ID
        self._active_chat_session_id: str | None = None
        self._active_chat_trace_id: str | None = None
        self._connection_task: asyncio.Task[None] | None = None
        self._thinking_message: Static | None = None
        self._thinking_message_is_placeholder = False
        # Single active thinking/progress row for the current turn. It is updated
        # in place with the latest reasoning or progress text and removed when the
        # final answer starts or the turn reaches a terminal event, so the
        # transcript does not accumulate old progress lines.
        self._thinking_stream: list[tuple[str, str | None, str]] = []
        self._agent_message: Static | None = None
        self._agent_message_is_placeholder = False
        self._agent_content = ""
        # Incremental renderable for the streaming answer: deltas are appended to
        # this Text instead of rebuilding+reparsing the full string each tick.
        self._agent_text: Text | None = None
        self._agent_active = False
        self._chat_pending = False
        self._cancel_pending = False
        self._trace_status: str | None = None
        self._recent_keys: list[str] = []
        self._trace_started_at: dict[str, float] = {}
        self._trace_first_delta_seen: set[str] = set()
        self._terminal_trace_ids: set[str] = set()
        self._welcome_message_appended = False
        self._welcome_message_widget: Static | None = None
        self._startup_logo_timer: Timer | None = None
        self._attachments = ChatAttachmentManager()
        self._active_onboarding: dict[str, str] | None = None
        self._gateway_onboarding_seen = False
        # Active interactive choice prompt (gateway chat.ask kind=choice), if any.
        self._active_choice_prompt: ChoicePrompt | None = None
        self._visible_chat_turns: list[list[Static]] = []
        self._current_chat_turn_widgets: list[Static] | None = None

    def compose(self) -> ComposeResult:
        """Compose the transcript, suggestions, status, and chat input widgets."""

        yield VerticalScroll(id="transcript")
        yield ListView(id="slash-suggestions")
        yield Static(id="status")
        with Horizontal(id="input-row"):
            yield Static(">", id="input-label")
            yield ChatInput(id="input", soft_wrap=True, show_line_numbers=False)
        yield Static(
            "Ctrl+J: newline | 粘贴路径发送或 /attach <path> | Esc: cancel running agent | "
            "/cancel: cancel running agent",
            id="input-hint",
        )
        yield Static("", id="attachment-status")

    def run(self, *args: Any, **kwargs: Any) -> None:
        """Run Textual with mouse reporting disabled so terminals may insert paths."""

        try:
            kwargs.setdefault("mouse", TEXTUAL_MOUSE_REPORTING_ENABLED)
            return super().run(*args, **kwargs)
        except KeyboardInterrupt:
            print()
            return None

    async def on_mount(self) -> None:
        """Render the startup logo, focus input, and start the gateway connection task."""

        self.query_one("#slash-suggestions", ListView).display = False
        self.query_one("#input", ChatInput).focus()
        self._update_status()
        self._append_startup_logo()
        self._connection_task = asyncio.create_task(self._connect_gateway())

    async def on_unmount(self) -> None:
        """Cancel the gateway receive task during app shutdown."""

        if self._connection_task is not None:
            self._connection_task.cancel()
            try:
                await self._connection_task
            except asyncio.CancelledError:
                pass
        if self._startup_logo_timer is not None:
            self._startup_logo_timer.stop()

    async def _connect_gateway(self) -> None:
        """Keep a gateway WebSocket connected until retries are exhausted or app exits."""

        connector_factory = self.connector_factory
        if connector_factory is None:
            try:
                import websockets
            except ImportError as exc:
                self._append_message(
                    "error> websockets is required to run the orange-channel TUI CLI.",
                    "error-message",
                )
                raise RuntimeError(
                    "websockets is required to run the orange-channel TUI CLI."
                ) from exc
            connector_factory = websockets.connect

        retries_used = 0
        while True:
            try:
                if self.connector_factory is None:
                    connector = connector_factory(
                        self.websocket_url,
                        **websocket_connect_kwargs(self.websocket_url),
                    )
                else:
                    connector = connector_factory(self.websocket_url)
                async with connector as websocket:
                    self.websocket = websocket
                    self.connected = True
                    retries_used = 0
                    await self._send_client_hello(websocket)
                    self._update_status()
                    self._append_message(f"connected {self.websocket_url}", "system-message")
                    if not self._welcome_message_appended:
                        self._welcome_message_widget = self._append_welcome_message()
                        self._welcome_message_appended = True
                    await self._receive_gateway_events(websocket)
            except asyncio.CancelledError:
                self.websocket = None
                self.connected = False
                self._update_status()
                raise
            except Exception as exc:  # noqa: BLE001 - display runtime connection failures in the UI.
                self._append_message(
                    f"error> connection error: {redact_display_secrets(str(exc))}",
                    "error-message",
                )

            self.websocket = None
            self.connected = False
            self._handle_gateway_disconnect()
            self._update_status()
            if retries_used >= self.config.gateway_retry_attempts:
                self._append_message(
                    (
                        "error> gateway connection failed after "
                        f"{retries_used} retry attempts; exiting"
                    ),
                    "error-message",
                )
                self.exit()
                return
            retries_used += 1

            self._append_message(
                f"reconnecting in {self.config.gateway_retry_interval_seconds:g}s...",
                "system-message",
            )
            await asyncio.sleep(self.config.gateway_retry_interval_seconds)

    async def _receive_gateway_events(self, websocket: ChatWebSocket) -> None:
        """Read gateway events and render them into the transcript."""

        while True:
            raw_message = await websocket.recv()
            try:
                payload = json.loads(raw_message)
            except json.JSONDecodeError:
                self._append_message(
                    f"error> invalid gateway message: {raw_message}",
                    "error-message",
                )
                continue

            self._log_gateway_event(payload)
            if self._should_ignore_progress_event(payload):
                continue
            self._sync_session_state(payload)
            self._handle_trace_status(payload)
            if self._handle_onboarding_event(payload):
                continue
            text, self._agent_content, self._agent_active, interrupt_id = format_gateway_event(
                payload,
                agent_content=self._agent_content,
                agent_active=self._agent_active,
            )
            self._mark_terminal_trace_event(payload)
            if interrupt_id is not None:
                self.pending_interrupt_id = interrupt_id
            if text is not None:
                delta_content = (
                    str(payload.get("content", ""))
                    if payload.get("type") == "chat.delta"
                    else None
                )
                self._render_gateway_text(
                    payload.get("type"), text, delta=delta_content, payload=payload
                )

    def _handle_onboarding_event(self, payload: dict[str, Any]) -> bool:
        """Render onboarding events and maintain reply-routing state."""

        message_type = payload.get("type")
        if message_type == "onboarding.started":
            self._gateway_onboarding_seen = True
            self._remove_local_welcome_message()
            self._append_message(
                f"{ORANGE_LABEL}> {redact_display_secrets(str(payload.get('message', '')))}",
                "agent-message",
            )
            return True
        if message_type == "onboarding.ask":
            self._active_onboarding = {
                "session_id": str(payload.get("session_id") or self._current_session_id),
                "user_id": str(payload.get("user_id") or self.config.default_user_id),
                "onboarding_id": str(payload.get("onboarding_id") or ""),
                "step": str(payload.get("step") or ""),
            }
            self._append_message(
                f"{ORANGE_LABEL}? {redact_display_secrets(str(payload.get('message', '')))}",
                "system-message",
            )
            return True
        if message_type == "onboarding.completed":
            self._active_onboarding = None
            self._chat_pending = False
            self._cancel_pending = False
            self._append_message(
                f"{ORANGE_LABEL}> {redact_display_secrets(str(payload.get('message', '')))}",
                "agent-message",
            )
            return True
        if message_type == "onboarding.error":
            self._chat_pending = False
            self._cancel_pending = False
            self._append_message(
                f"error> {redact_display_secrets(str(payload.get('message', '')))}",
                "error-message",
            )
            return True
        return False

    async def _send_client_hello(self, websocket: ChatWebSocket) -> None:
        """Register the TUI WebSocket with Gateway for session-scoped pushes."""

        await websocket.send(
            build_client_hello_message(
                session_id=self._current_session_id,
                user_id=self.config.default_user_id,
            )
        )

    def _should_ignore_progress_event(self, payload: dict[str, Any]) -> bool:
        """Return True for progress events that cannot belong to the active chat turn."""

        if payload.get("type") not in {"chat.trace", "chat.reasoning"}:
            return False
        trace_id = payload.get("trace_id")
        if isinstance(trace_id, str) and trace_id.strip():
            normalized_trace_id = trace_id.strip()
            if normalized_trace_id in self._terminal_trace_ids:
                return True
            if normalized_trace_id in self._trace_first_delta_seen:
                return True
            if (
                self._active_chat_trace_id is not None
                and normalized_trace_id != self._active_chat_trace_id
            ):
                return True
            return not self._chat_pending and not self._agent_active
        return not self._chat_pending or self._answer_has_started()

    def _mark_terminal_trace_event(self, payload: dict[str, Any]) -> None:
        """Remember trace IDs whose chat turn has reached a terminal gateway event."""

        if payload.get("type") not in {
            "chat.done",
            "chat.canceled",
            "chat.error",
            "chat.notice",
            "scheduled_task.completed",
        }:
            return
        trace_id = payload.get("trace_id")
        if isinstance(trace_id, str) and trace_id.strip():
            self._terminal_trace_ids.add(trace_id.strip())

    def _sync_session_state(self, payload: dict[str, Any]) -> None:
        """Track concrete gateway session IDs for future and active chat turns."""

        session_id = payload.get("session_id")
        if isinstance(session_id, str) and session_id.strip():
            self._current_session_id = session_id.strip()
            if self._chat_pending and payload.get("type") == "chat.started":
                self._active_chat_session_id = session_id.strip()
                trace_id = payload.get("trace_id")
                if isinstance(trace_id, str) and trace_id.strip():
                    self._active_chat_trace_id = trace_id.strip()

    def _handle_trace_status(self, payload: dict[str, Any]) -> None:
        """Display trace events as transient status text and clear them on visible events."""

        message_type = payload.get("type")
        if message_type == "chat.trace":
            self._trace_status = redact_display_secrets(str(payload.get("message", "")))
            self._update_status()
            return
        if message_type in {
            "chat.delta",
            "chat.done",
            "chat.error",
            "chat.notice",
            "chat.ask",
            "chat.canceled",
            "chat.dequeued",
            "scheduled_task.completed",
        }:
            if self._trace_status is not None:
                self._trace_status = None
                self._update_status()

    def _log_gateway_event(self, payload: dict[str, Any]) -> None:
        """Log sanitized gateway event timing for the active Textual session."""

        message_type = payload.get("type")
        trace_id = payload.get("trace_id") if isinstance(payload.get("trace_id"), str) else ""
        session_id = payload.get("session_id", DEFAULT_SESSION_ID)
        started_at = self._trace_started_at.get(trace_id) if trace_id else None
        logger.info(
            "tui.gateway.event trace_id=%s session_id=%s event=%s keys=%s",
            trace_id,
            session_id,
            message_type,
            sorted(payload),
        )
        if message_type == "chat.delta" and trace_id not in self._trace_first_delta_seen:
            self._trace_first_delta_seen.add(trace_id)
            content = str(payload.get("content", ""))
            logger.info(
                ("tui.output.first_delta trace_id=%s session_id=%s "
                    "elapsed_ms=%s chars=%s preview=%r"),
                trace_id,
                session_id,
                _elapsed_ms(started_at) if started_at is not None else "",
                len(content),
                _preview(content),
            )
        elif message_type in {
            "chat.done",
            "chat.error",
            "chat.ask",
            "chat.canceled",
            "chat.notice",
            "scheduled_task.completed",
        }:
            logger.info(
                "tui.output.%s trace_id=%s session_id=%s elapsed_ms=%s",
                str(message_type).removeprefix("chat."),
                trace_id,
                session_id,
                _elapsed_ms(started_at) if started_at is not None else "",
            )
            if (
                message_type
                in {
                    "chat.done",
                    "chat.error",
                    "chat.ask",
                    "chat.canceled",
                    "chat.notice",
                    "scheduled_task.completed",
                }
                and trace_id
            ):
                self._trace_started_at.pop(trace_id, None)
                self._trace_first_delta_seen.discard(trace_id)

    def _append_welcome_message(self) -> Static:
        """Render a local assistant welcome without sending anything to the gateway."""

        return self._append_message(
            f"{ORANGE_LABEL}> {random.choice(WELCOME_MESSAGES)}",
            "agent-message",
        )

    def _remove_local_welcome_message(self) -> None:
        """Remove the local welcome once the gateway starts authoritative onboarding."""

        if self._welcome_message_widget is None:
            return
        self._welcome_message_widget.remove()
        self._welcome_message_widget = None

    def _append_startup_logo(self) -> Static:
        """Render the local startup logo as the first transcript message."""

        logo = self._append_message(
            self._format_startup_logo_frame(0),
            "system-message logo-message",
        )
        self._reveal_startup_logo(logo)
        return logo

    def _reveal_startup_logo(self, logo: Static) -> None:
        """Reveal the startup logo from left to right without blocking connection startup."""

        visible_chars = 0
        total_chars = len(STARTUP_LOGO)

        def render_next_frame() -> None:
            nonlocal visible_chars
            visible_chars = min(
                total_chars,
                visible_chars + max(1, total_chars // STARTUP_LOGO_REVEAL_STEPS),
            )
            logo.update(self._format_startup_logo_frame(visible_chars))
            if visible_chars >= total_chars and self._startup_logo_timer is not None:
                self._startup_logo_timer.stop()
                self._startup_logo_timer = None

        self._startup_logo_timer = self.set_interval(
            STARTUP_LOGO_REVEAL_DURATION_SECONDS / STARTUP_LOGO_REVEAL_STEPS,
            render_next_frame,
            name="startup-logo-reveal",
        )

    def _format_startup_logo_frame(self, visible_chars: int) -> Text:
        """Build one left-to-right reveal frame while preserving ASCII art layout."""

        visible_chars = max(0, min(visible_chars, len(STARTUP_LOGO)))
        stable_chars = max(0, visible_chars - STARTUP_LOGO_REVEAL_GLOW_WIDTH)
        frame = Text()
        frame.append(STARTUP_LOGO[:stable_chars])
        frame.append(STARTUP_LOGO[stable_chars:visible_chars], style="dim")
        frame.append(
            "".join(
                " " if character != "\n" else "\n"
                for character in STARTUP_LOGO[visible_chars:]
            )
        )
        return frame

    def _event_targets_active_chat(self, payload: dict[str, Any] | None) -> bool:
        """Return whether an event trace id belongs to the current active chat turn."""

        if payload is None or not self._active_chat_trace_id:
            return False
        trace_id = payload.get("trace_id")
        return isinstance(trace_id, str) and trace_id.strip() == self._active_chat_trace_id

    def _render_gateway_text(
        self,
        message_type: object,
        text: str,
        *,
        delta: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Render visible chat events with trace progress anchored before answer text.

        For ``chat.delta`` the raw ``delta`` is appended to an incremental Text
        renderable so streaming stays O(total length) instead of re-rendering the
        full accumulated answer on every chunk.
        """

        if message_type in {
            "chat.delta",
            "chat.done",
            "chat.error",
            "chat.notice",
            "chat.ask",
            "chat.canceled",
        }:
            if self._trace_status is not None:
                self._trace_status = None
                self._update_status()

        if message_type == "chat.started":
            self._thinking_stream = []
            self._track_current_chat_widget(
                self._ensure_thinking_message("progress> 正在努力思考中...")
            )
            self._agent_message_is_placeholder = False
            return

        if message_type in QUEUE_EVENT_TYPES:
            return

        if message_type in {"chat.delta", "chat.done"}:
            self._remove_thinking_message()
            if message_type == "chat.done" and self._agent_message is None:
                self._thinking_message = None
                self._thinking_message_is_placeholder = False
                self._chat_pending = False
                self._cancel_pending = False
                self._active_chat_session_id = None
                self._active_chat_trace_id = None
                self._finish_visible_chat_turn()
                return
            if self._agent_message is None:
                # First chunk: create the answer widget with an incremental Text
                # renderable. When the raw delta is supplied we build "label + delta"
                # and append future deltas; otherwise `text` is already the full
                # formatted line. Untrusted content is held as Text so embedded
                # markup is shown literally.
                if delta is not None:
                    self._agent_text = Text(f"{ORANGE_LABEL}> ")
                    self._agent_text.append(redact_display_secrets(delta))
                else:
                    self._agent_text = Text(redact_display_secrets(str(text)))
                self._agent_message = self._append_message(
                    self._agent_text,
                    "agent-message",
                    after=self._thinking_message,
                )
                self._track_current_chat_widget(self._agent_message)
            elif message_type == "chat.delta":
                # Append only the new delta to the existing renderable (O(delta)).
                if delta is not None:
                    if self._agent_text is None:
                        self._agent_text = Text(f"{ORANGE_LABEL}> ")
                    self._agent_text.append(redact_display_secrets(delta))
                    self._agent_message.update(self._agent_text)
                else:
                    self._agent_text = Text(redact_display_secrets(str(text)))
                    self._agent_message.update(self._agent_text)
            self._agent_message_is_placeholder = False
            if message_type == "chat.done":
                completed_message = self._agent_message
                self._agent_message = None
                self._agent_text = None
                self._agent_message_is_placeholder = False
                self._thinking_message = None
                self._thinking_message_is_placeholder = False
                self._chat_pending = False
                self._cancel_pending = False
                self._active_chat_session_id = None
                self._active_chat_trace_id = None
                self._track_current_chat_widget(
                    self._append_turn_divider(after=completed_message)
                )
                self._finish_visible_chat_turn()
            return

        if message_type == "chat.trace":
            if self._answer_has_started():
                return
            self._trace_status = _trace_status_from_text(text)
            self._update_status()
            if self._trace_status != "正在等待模型响应...":
                trace_group = None
                if payload is not None:
                    raw_group = payload.get("group")
                    if isinstance(raw_group, str) and raw_group.strip():
                        trace_group = raw_group.strip()
                display_text = redact_display_secrets(
                    text.removeprefix("progress> ").strip()
                )
                self._track_current_chat_widget(
                    self._append_thinking_stream("progress", display_text, trace_group)
                )
            return

        if message_type == "chat.reasoning":
            if self._answer_has_started():
                return
            self._track_current_chat_widget(
                self._append_thinking_stream("progress", text)
            )
            return

        if message_type == "chat.error":
            self._chat_pending = False
            self._cancel_pending = False
            self._active_chat_session_id = None
            self._active_chat_trace_id = None
            self._remove_agent_placeholder()
            self._remove_thinking_message()
            self._thinking_message = None
            self._thinking_message_is_placeholder = False
            self._agent_message = None
            self._agent_text = None
            self._agent_message_is_placeholder = False
            error_message = self._append_message(text, "error-message")
            self._track_current_chat_widget(error_message)
            self._track_current_chat_widget(self._append_turn_divider(after=error_message))
            self._finish_visible_chat_turn()
        elif message_type == "chat.notice":
            self._chat_pending = False
            self._cancel_pending = False
            self._active_chat_session_id = None
            self._active_chat_trace_id = None
            self._remove_agent_placeholder()
            self._remove_thinking_message()
            self._thinking_message = None
            self._thinking_message_is_placeholder = False
            self._agent_message = None
            self._agent_text = None
            self._agent_message_is_placeholder = False
            notice_message = self._append_message(text, "system-message")
            self._track_current_chat_widget(notice_message)
            self._track_current_chat_widget(self._append_turn_divider(after=notice_message))
            self._finish_visible_chat_turn()
        elif message_type == "chat.canceled":
            self._chat_pending = False
            self._cancel_pending = False
            self._active_chat_session_id = None
            self._active_chat_trace_id = None
            self._remove_agent_placeholder()
            self._remove_thinking_message()
            canceled_message = self._append_message(text, "system-message")
            self._thinking_message = None
            self._thinking_message_is_placeholder = False
            self._agent_message = None
            self._agent_message_is_placeholder = False
            self._track_current_chat_widget(canceled_message)
            self._track_current_chat_widget(self._append_turn_divider(after=canceled_message))
            self._finish_visible_chat_turn()
        elif message_type == "scheduled_task.completed":
            if (
                (self._chat_pending or self._agent_message is not None)
                and not self._event_targets_active_chat(payload)
            ):
                # Scheduler notifications can arrive while a user turn is streaming.
                # Render the reminder out-of-band without stealing that chat state.
                reminder_message = self._append_message(text, "agent-message")
                self._append_turn_divider(after=reminder_message)
                return
            self._chat_pending = False
            self._cancel_pending = False
            self._active_chat_session_id = None
            self._active_chat_trace_id = None
            self._remove_agent_placeholder()
            self._remove_thinking_message()
            self._thinking_message = None
            self._thinking_message_is_placeholder = False
            completed_message = self._agent_message
            self._agent_message = None
            self._agent_text = None
            self._agent_message_is_placeholder = False
            self._agent_content = ""
            self._agent_active = False
            if completed_message is not None:
                # Older gateways could stream scheduler deltas and then emit the same
                # final text as scheduled_task.completed. Treat completion as terminal
                # when the answer was already rendered.
                self._track_current_chat_widget(
                    self._append_turn_divider(after=completed_message)
                )
            else:
                reminder_message = self._append_message(text, "agent-message")
                self._track_current_chat_widget(reminder_message)
                self._track_current_chat_widget(
                    self._append_turn_divider(after=reminder_message)
                )
            self._finish_visible_chat_turn()
        else:
            if message_type in {"chat.ask", "session.created"}:
                self._chat_pending = False
                self._cancel_pending = False
                self._active_chat_session_id = None
                self._active_chat_trace_id = None
            if message_type == "chat.ask":
                self._remove_agent_placeholder()
                self._remove_thinking_message()
                self._thinking_message = None
                self._thinking_message_is_placeholder = False
            self._agent_message = None
            self._agent_message_is_placeholder = False
            if message_type == "chat.ask" and self._try_mount_choice_prompt(payload):
                return
            self._append_message(text, "system-message")

    def _try_mount_choice_prompt(self, payload: dict[str, Any] | None) -> bool:
        """Mount an interactive choice prompt for a kind=choice ask; return True if shown.

        Falls back to plain numbered text (return False) for non-choice asks or asks
        without a usable options list, so free-form interrupts still work by typing.
        """

        if not isinstance(payload, dict) or payload.get("kind") != "choice":
            return False
        options = payload.get("options")
        if not isinstance(options, list) or not options:
            return False
        option_texts = [str(option) for option in options]
        interrupt_id = payload.get("interrupt_id")
        prompt = ChoicePrompt(
            question=str(payload.get("message", "")),
            options=option_texts,
            interrupt_id=interrupt_id if isinstance(interrupt_id, str) and interrupt_id else None,
        )
        transcript = self.query_one("#transcript", VerticalScroll)
        transcript.mount(prompt)
        transcript.scroll_end(animate=False)
        self._active_choice_prompt = prompt
        # The choice widget owns the reply; route input away from free-form send.
        self.pending_interrupt_id = None
        self._set_input_enabled(False)
        return True

    def _set_input_enabled(self, enabled: bool) -> None:
        """Enable/disable the free-form chat input while a choice prompt is active."""

        chat_input = self.query_one("#input", ChatInput)
        chat_input.disabled = not enabled
        if enabled:
            chat_input.focus()

    async def on_choice_prompt_selected(self, event: ChoicePrompt.Selected) -> None:
        """Send the chosen option or reopen free-form input for custom replies."""

        event.stop()
        prompt = event.prompt
        if prompt is self._active_choice_prompt:
            self._active_choice_prompt = None
        self._set_input_enabled(True)
        if event.option == FREEFORM_ASK_OPTION:
            self.pending_interrupt_id = event.interrupt_id
            self._append_message("system> 请直接输入你的具体意图。", "system-message")
            return
        # Echo the user's selection into the transcript for history.
        self._append_message(f"{USER_LABEL}> {event.option}", "user-message")
        websocket = self.websocket
        if websocket is None:
            self._append_message("error> not connected to gateway", "error-message")
            return
        active_session_id = self._current_session_id
        self._chat_pending = True
        self._active_chat_session_id = active_session_id
        trace_id = new_trace_id()
        self._active_chat_trace_id = trace_id
        self._terminal_trace_ids.discard(trace_id)
        self._trace_started_at[trace_id] = time.perf_counter()
        try:
            await websocket.send(
                build_chat_message(
                    event.option,
                    session_id=active_session_id,
                    user_id=self.config.default_user_id,
                    reply_to_interrupt_id=event.interrupt_id,
                    trace_id=trace_id,
                )
            )
        except Exception:
            self._chat_pending = False
            self._active_chat_session_id = None
            self._active_chat_trace_id = None
            raise

    def _ensure_thinking_message(self, text: str) -> Static:
        """Create or refresh the current turn's default progress row."""

        if self._thinking_message is None:
            self._thinking_message = self._append_message(text, "trace-message")
        else:
            self._thinking_message.update(Text(redact_display_secrets(text)))
        self._thinking_message_is_placeholder = True
        return self._thinking_message

    def _update_thinking_message(self, text: str) -> Static:
        """Replace the current turn's thinking row with public trace progress."""

        if self._thinking_message is None:
            self._thinking_message = self._append_message(text, "trace-message")
        else:
            self._thinking_message.update(Text(redact_display_secrets(text)))
        self._thinking_message_is_placeholder = False
        return self._thinking_message

    def _remove_thinking_message(self) -> None:
        """Remove the current turn's progress row, placeholder or trace-derived."""

        self._thinking_stream = []
        if self._thinking_message is None:
            return
        self._thinking_message.remove()
        self._thinking_message = None
        self._thinking_message_is_placeholder = False

    def _answer_has_started(self) -> bool:
        """Return whether final assistant output is already visible for the active turn."""

        return self._agent_message is not None or bool(self._agent_content)

    def _append_thinking_stream(
        self, source: str, text: str, group: str | None = None
    ) -> Static:
        """Replace the active thinking row with the latest reasoning or progress text."""

        cleaned = redact_display_secrets(str(text)).strip()
        if cleaned:
            self._thinking_stream = [(source, group, cleaned)]
        rendered = self._render_thinking_stream()
        if self._thinking_message is None:
            self._thinking_message = self._append_message(rendered, "trace-message")
        else:
            self._thinking_message.update(rendered)
        self._thinking_message_is_placeholder = False
        return self._thinking_message

    def _render_thinking_stream(self) -> Text:
        """Render the latest thinking entry as a single visible progress line."""

        rendered = Text()
        if not self._thinking_stream:
            return rendered
        _source, _group, entry = self._thinking_stream[-1]
        rendered.append(f"progress> {entry}")
        return rendered

    def _remove_agent_placeholder(self) -> None:
        """Remove an unresolved waiting placeholder without touching real answer text."""

        if self._agent_message is None or not self._agent_message_is_placeholder:
            return
        self._agent_message.remove()
        self._agent_message = None
        self._agent_message_is_placeholder = False

    def _handle_gateway_disconnect(self) -> None:
        """Fail an in-flight chat locally when its WebSocket stream is lost."""

        if not self._chat_pending:
            self._reset_agent_stream_state()
            self._trace_status = None
            return

        self._chat_pending = False
        self._cancel_pending = False
        self._reset_agent_stream_state()
        self._trace_status = None
        self._track_current_chat_widget(
            self._append_message(
                "error> connection lost while agent was running; please resend if needed",
                "error-message",
            )
        )
        self._finish_visible_chat_turn()

    def _append_message(
        self,
        text: str | Text,
        css_class: str = "message",
        *,
        before: Static | None = None,
        after: Static | None = None,
    ) -> Static:
        """Add a message line to the transcript and keep the latest output visible."""

        transcript = self.query_one("#transcript", VerticalScroll)
        # Wrap plain strings in Text so Rich markup embedded in untrusted gateway
        # content (e.g. "[red]...[/red]") is rendered literally, not interpreted.
        content: Text = Text(redact_display_secrets(text)) if isinstance(text, str) else text
        message = Static(content, classes=f"message {css_class}")
        transcript.mount(message, before=before, after=after)
        transcript.scroll_end(animate=False)
        return message

    def _append_user_message_with_start_marker(self, content: str) -> Static:
        """Render submitted user input with a low-emphasis local start timestamp."""

        timestamp = datetime.now().strftime("%H:%M")
        message = Text(f"{USER_LABEL}> {redact_display_secrets(content)} ")
        message.append(f"----- {timestamp} start", style=TURN_MARKER_STYLE)
        return self._append_message(message, "user-message")

    def _begin_visible_chat_turn(self, user_message: Static) -> None:
        """Start tracking widgets for one ordinary user-submitted chat turn."""

        self._current_chat_turn_widgets = [user_message]

    def _track_current_chat_widget(self, widget: Static) -> None:
        """Remember a visible widget that belongs to the active ordinary chat turn."""

        if self._current_chat_turn_widgets is None:
            return
        if widget not in self._current_chat_turn_widgets:
            self._current_chat_turn_widgets.append(widget)

    def _finish_visible_chat_turn(self) -> None:
        """Commit the active ordinary chat turn and enforce the visible turn limit."""

        if self._current_chat_turn_widgets is None:
            return
        self._visible_chat_turns.append(self._current_chat_turn_widgets)
        self._current_chat_turn_widgets = None
        self._prune_visible_chat_turns()

    def _prune_visible_chat_turns(self) -> None:
        """Remove oldest completed chat turn widgets once the transcript exceeds the limit."""

        while len(self._visible_chat_turns) > VISIBLE_CHAT_TURN_LIMIT:
            expired_turn = self._visible_chat_turns.pop(0)
            for widget in expired_turn:
                if widget.parent is not None:
                    widget.remove()

    def _reset_visible_chat_turns(self) -> None:
        """Forget completed and in-progress chat turn widget references."""

        self._visible_chat_turns.clear()
        self._current_chat_turn_widgets = None

    def _append_turn_divider(self, *, after: Static | None = None) -> Static:
        """Add a subtle transcript divider after the completed assistant or error message."""

        transcript = self.query_one("#transcript", VerticalScroll)
        transcript_width = transcript.size.width or self.size.width or 80
        return self._append_message(
            self._format_turn_divider(transcript_width),
            "turn-divider",
            after=after,
        )

    def _format_turn_divider(self, width: int = 80) -> str:
        """Return a local-time marker padded with a low-emphasis trailing rule."""

        marker = f"{datetime.now().strftime('%H:%M')} complete"
        leading_rule = "----- "
        divider_start = f"{leading_rule}{marker} "
        trailing_width = max(1, width - len(divider_start))
        return f"{divider_start}{'-' * trailing_width}"

    def _clear_transcript(self) -> None:
        """Remove transcript messages and reset in-progress stream and trace state."""

        transcript = self.query_one("#transcript", VerticalScroll)
        transcript.remove_children()
        self._thinking_message = None
        self._thinking_message_is_placeholder = False
        self._agent_message = None
        self._agent_message_is_placeholder = False
        self._agent_content = ""
        self._agent_text = None
        self._agent_active = False
        self._chat_pending = False
        self._cancel_pending = False
        self._trace_status = None
        self._terminal_trace_ids.clear()
        self._reset_visible_chat_turns()
        self._update_status()

    def _update_status(self) -> None:
        """Render gateway, websocket, user, connection, and transient trace state."""

        connection_status = "connected" if self.connected else "disconnected"
        trace_status = f" | {self._trace_status}" if self._trace_status else ""
        try:
            self.query_one("#status", Static).update(
                redact_display_secrets(
                    f"user: {self.config.default_user_id} | status: {connection_status} | "
                    f"gateway: {self.gateway_url} | websocket: {self.websocket_url}"
                    f"{trace_status}"
                )
            )
        except NoMatches:
            return

    def _update_attachment_status(self) -> None:
        """Render the pending attachment summary beside the input area."""

        try:
            status = self.query_one("#attachment-status", Static)
        except NoMatches:
            return
        attachment = self._attachments.attachment
        if attachment is None:
            status.update("")
            return
        size_label = self._format_attachment_size(attachment.size_bytes)
        status.update(f"附件: {attachment.filename} ({size_label}) | Ctrl+X 清除")

    def _format_attachment_size(self, size_bytes: int) -> str:
        """Return a compact binary file size label for pending attachments."""

        if size_bytes < 1024:
            return f"{size_bytes} B"
        if size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KiB"
        return f"{size_bytes / (1024 * 1024):.1f} MiB"

    def on_chat_input_key_observed(self, event: ChatInput.KeyObserved) -> None:
        """Remember recent input key events for terminal shortcut diagnostics."""

        self._recent_keys.append(f"key={event.key!r} character={event.character!r}")
        self._recent_keys = self._recent_keys[-16:]

    async def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Refresh slash suggestions whenever the chat input changes."""

        if event.text_area.id == "input":
            await self._refresh_suggestions(event.text_area.text)

    async def _refresh_suggestions(self, content: str) -> None:
        """Show command candidates for slash-prefixed input."""

        try:
            suggestions = self.query_one("#slash-suggestions", ListView)
        except NoMatches:
            return
        await suggestions.clear()
        commands = slash_command_suggestions(content)
        suggestions.display = bool(commands)
        if not commands:
            return
        await suggestions.extend(CommandListItem(command) for command in commands)
        suggestions.index = 0

    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        """Fill the input with the selected slash command without executing it."""

        if event.list_view.id != "slash-suggestions":
            return
        self._complete_suggestion(event.item)

    def _complete_suggestion(self, item: ListItem | None) -> None:
        """Fill the chat input from a suggestion item when possible."""

        if isinstance(item, CommandListItem):
            chat_input = self.query_one("#input", ChatInput)
            chat_input.load_text(item.command.name)
            chat_input.focus()
            self.query_one("#slash-suggestions", ListView).display = False

    async def action_hide_suggestions(self) -> None:
        """Cancel a pending chat run or hide the slash suggestion list."""

        if self._chat_pending:
            await self._request_chat_cancel()
            return
        self.query_one("#slash-suggestions", ListView).display = False

    def action_clear_attachment(self) -> None:
        """Clear the pending attachment from the next chat message."""

        self._attachments.clear()
        self._update_attachment_status()

    def _hide_suggestions(self) -> None:
        """Hide the slash suggestion list without invoking chat cancellation."""

        self.query_one("#slash-suggestions", ListView).display = False

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        """Send the current input or execute a local slash command."""

        await self.submit_current_input()
        event.stop()

    def on_chat_input_suggestion_completed(self, event: ChatInput.SuggestionCompleted) -> None:
        """Accept the highlighted slash suggestion."""

        suggestions = self.query_one("#slash-suggestions", ListView)
        if suggestions.display:
            self._complete_suggestion(suggestions.highlighted_child)
            event.stop()

    async def submit_current_input(self) -> None:
        """Submit input, extracting one path-only attachment line when present."""

        chat_input = self.query_one("#input", ChatInput)
        content = chat_input.text.strip()
        if not content and not self._attachments.payloads():
            return

        if self._active_onboarding is not None:
            await self._submit_onboarding_reply(chat_input, content)
            return

        self._hide_suggestions()
        try:
            submission = await self._attachments.prepare_submission_async(content)
        except AttachmentError as exc:
            self._append_message(f"error> {exc}", "error-message")
            self._update_attachment_status()
            return

        if submission.content == content and await self._handle_textual_slash_command(
            submission.content
        ):
            chat_input.load_text("")
            return

        websocket = self.websocket
        if websocket is None:
            self._append_message("error> not connected to gateway", "error-message")
            return

        send_content = submission.content or "请解析附件内容。"
        display_content = submission.content
        if submission.attachments:
            display_content = (
                f"{submission.content}\n[附件: {submission.attachments[0]['filename']}]"
                if submission.content
                else f"[附件: {submission.attachments[0]['filename']}]"
            )
        self._begin_visible_chat_turn(
            self._append_user_message_with_start_marker(display_content)
        )
        chat_input.load_text("")
        self._chat_pending = True
        active_session_id = self._current_session_id
        self._active_chat_session_id = active_session_id
        reply_to_interrupt_id = self.pending_interrupt_id
        self.pending_interrupt_id = None
        trace_id = new_trace_id()
        self._active_chat_trace_id = trace_id
        self._terminal_trace_ids.discard(trace_id)
        started_at = time.perf_counter()
        self._trace_started_at[trace_id] = started_at
        logger.info(
            "tui.input.submit trace_id=%s session_id=%s user_id=%s chars=%s preview=%r",
            trace_id,
            active_session_id,
            self.config.default_user_id,
            len(send_content),
            _preview(send_content),
        )
        try:
            await websocket.send(
                build_chat_message(
                    send_content,
                    session_id=active_session_id,
                    user_id=self.config.default_user_id,
                    reply_to_interrupt_id=reply_to_interrupt_id,
                    trace_id=trace_id,
                    attachments=submission.attachments,
                )
            )
        except Exception:
            self._chat_pending = False
            self._active_chat_session_id = None
            self._active_chat_trace_id = None
            raise
        self._attachments.clear()
        self._update_attachment_status()
        logger.info(
            "tui.websocket.send trace_id=%s session_id=%s user_id=%s elapsed_ms=%s",
            trace_id,
            active_session_id,
            self.config.default_user_id,
            _elapsed_ms(started_at),
        )

    async def _submit_onboarding_reply(self, chat_input: ChatInput, content: str) -> None:
        """Send current input as an onboarding reply instead of a normal chat turn."""

        websocket = self.websocket
        if websocket is None:
            self._append_message("error> not connected to gateway", "error-message")
            return
        if self._attachments.payloads():
            self._append_message("error> onboarding 不支持附件输入", "error-message")
            return
        active = self._active_onboarding
        if active is None:
            return
        self._hide_suggestions()
        self._append_user_message_with_start_marker(content)
        chat_input.load_text("")
        await websocket.send(
            build_onboarding_reply_message(
                content=content,
                session_id=active["session_id"],
                user_id=active["user_id"],
                onboarding_id=active["onboarding_id"],
                step=active["step"],
            )
        )

    async def _handle_textual_slash_command(self, content: str) -> bool:
        """Run local slash command semantics and render local command output."""

        if not content:
            return False

        command = content.split(maxsplit=1)[0].lower()
        if command == "/help":
            self._append_message(TEXTUAL_HELP_TEXT.rstrip("\n"), "system-message")
            return True

        if command == "/cancel":
            if not self._chat_pending:
                self._append_message("error> 当前没有正在执行的消息", "error-message")
            else:
                await self._request_chat_cancel()
            return True

        if command == "/attach":
            await self._handle_attach_command(content)
            return True

        if command == "/keys":
            if self._recent_keys:
                self._append_message("recent keys:\n" + "\n".join(self._recent_keys))
            else:
                self._append_message("recent keys: none")
            return True

        output = StringIO()
        command_result = handle_slash_command(
            content,
            gateway_url=self.gateway_url,
            websocket_url=self.websocket_url,
            connected=self.connected,
            output=output,
        )
        if not command_result.handled:
            return False

        if command == "/clear":
            self._clear_transcript()
        else:
            text = output.getvalue().rstrip("\n")
            if text:
                css_class = "error-message" if text.startswith("error>") else "system-message"
                self._append_message(text, css_class)
        if command_result.should_exit:
            self.exit()
        return True

    async def _handle_attach_command(self, content: str) -> None:
        """Attach one local file path supplied to ``/attach`` and update input state."""

        argument = content.partition(" ")[2].strip()
        if not argument:
            self._append_message(
                "error> 用法：/attach <本地文件路径或 file:// URI>",
                "error-message",
            )
            return
        try:
            attachment = await self._attachments.attach_pasted_path_async(argument)
        except AttachmentError as exc:
            self._append_message(f"error> {exc}", "error-message")
            return
        self._append_message(f"附件已添加: {attachment.filename}", "system-message")
        self._update_attachment_status()

    async def _request_chat_cancel(self) -> None:
        """Send one HTTP cancellation request for the active Textual chat run."""

        if self._cancel_pending:
            return

        self._cancel_pending = True
        trace_id = new_trace_id()
        session_id = self._active_chat_session_id or self._current_session_id
        payload = {
            "session_id": session_id,
            "user_id": self.config.default_user_id,
            "trace_id": trace_id,
        }
        logger.info(
            "tui.cancel.request trace_id=%s session_id=%s user_id=%s",
            trace_id,
            payload["session_id"],
            payload["user_id"],
        )
        try:
            result = await self.canceler(self.gateway_url, **payload)
        except Exception as exc:  # noqa: BLE001 - render gateway/HTTP cancellation failures.
            self._chat_pending = False
            self._cancel_pending = False
            self._reset_agent_stream_state()
            self._append_message(
                f"error> cancel failed: {redact_display_secrets(str(exc))}",
                "error-message",
            )
            self._update_status()
            return

        status = str(result.get("status") or "")
        if status == "canceled":
            self._trace_status = "取消请求已发送"
            self._update_status()
            return

        self._chat_pending = False
        self._cancel_pending = False
        self._reset_agent_stream_state()
        session_id = redact_display_secrets(str(result.get("session_id") or payload["session_id"]))
        self._append_message(
            f"error> cancel failed: {status or 'unknown'} for session {session_id}",
            "error-message",
        )
        self._update_status()

    def _reset_agent_stream_state(self) -> None:
        """Detach any active agent stream state so later runs render independently."""

        self._remove_agent_placeholder()
        self._remove_thinking_message()
        self._thinking_message = None
        self._thinking_message_is_placeholder = False
        self._agent_message = None
        self._agent_message_is_placeholder = False
        self._agent_content = ""
        self._agent_text = None
        self._agent_active = False
        self._active_chat_session_id = None


class TerminalReplApp:
    """Minimal terminal REPL wrapper retained for tests and fallback use."""

    def __init__(self, config: TuiChannelConfig | None = None) -> None:
        """Store TUI configuration for the legacy terminal REPL."""

        self.config = config or TuiChannelConfig()

    def run(self) -> None:
        """Run the legacy terminal REPL and suppress Ctrl+C tracebacks."""

        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError(
                "websockets is required to run the orange-channel TUI CLI."
            ) from exc

        gateway_url = str(self.config.gateway_url)
        websocket_url = gateway_url_to_ws_url(gateway_url)

        try:
            asyncio.run(self._run_async(gateway_url, websocket_url, websockets.connect))
        except KeyboardInterrupt:
            print()

    async def _run_async(
        self,
        gateway_url: str,
        websocket_url: str,
        connector_factory: Callable[..., WebSocketConnector],
    ) -> None:
        """Run the terminal REPL with bounded gateway connection retries."""

        for attempt in range(0, self.config.gateway_retry_attempts + 1):
            try:
                connector = connector_factory(
                    websocket_url,
                    **websocket_connect_kwargs(websocket_url),
                )
                async with connector as websocket:
                    await run_terminal_repl(
                        gateway_url=gateway_url,
                        websocket_url=websocket_url,
                        websocket=websocket,
                        user_id=self.config.default_user_id,
                    )
                return
            except KeyboardInterrupt:
                print()
                return
            except Exception as exc:  # noqa: BLE001 - show runtime connection failures in the terminal.
                print(f"error> connection error: {redact_display_secrets(str(exc))}")
            if attempt >= self.config.gateway_retry_attempts:
                print(f"error> gateway connection failed after {attempt} retry attempts; exiting")
                return
            print(f"reconnecting in {self.config.gateway_retry_interval_seconds:g}s...")
            await asyncio.sleep(self.config.gateway_retry_interval_seconds)
