import asyncio
import json
import re
from io import StringIO

import pytest
from orange_channel.tui.app import (
    CLEAR_SCREEN,
    FREEFORM_ASK_OPTION,
    HELP_TEXT,
    REMOTE_GATEWAY_COMMANDS,
    SLASH_COMMANDS,
    STARTUP_LOGO,
    TEXTUAL_HELP_TEXT,
    TURN_MARKER_STYLE,
    ChatInput,
    ChoicePrompt,
    CommandListItem,
    OrangeTuiApp,
    TerminalReplApp,
    build_chat_message,
    build_client_hello_message,
    build_onboarding_reply_message,
    coerce_gateway_error_message,
    format_gateway_error_message,
    format_gateway_event,
    format_queue_event,
    format_trace_progress,
    gateway_url_to_cancel_url,
    gateway_url_to_ws_url,
    handle_slash_command,
    read_terminal_line,
    redact_display_secrets,
    run_terminal_repl,
    slash_command_suggestions,
    stream_chat_response,
    websocket_connect_kwargs,
)
from orange_channel.tui.attachments import (
    AttachmentError,
    ChatAttachmentManager,
    is_single_local_file_paste,
)
from orange_channel.tui.config import (
    TuiConfig,
    TuiConfigError,
    default_config_path,
    load_tui_config,
)
from orange_channel.tui.welcome import WELCOME_MESSAGES
from orange_common.attachments import MAX_ATTACHMENT_BYTES
from textual import events
from textual.widgets import Footer, ListView, Static

TEST_DEVICE_USER_ID = "device-00000000000000000000000000000000"


class FakeWebSocket:
    def __init__(self, messages: list[dict[str, object]]) -> None:
        self.messages = [json.dumps(message) for message in messages]
        self.sent: list[str] = []
        self.hello_sent: list[str] = []

    async def send(self, message: str) -> None:
        if json.loads(message).get("type") == "client.hello":
            self.hello_sent.append(message)
            return
        self.sent.append(message)

    async def recv(self) -> str:
        if not self.messages:
            raise AssertionError("No fake websocket messages remain.")
        return self.messages.pop(0)


class HoldingWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.hello_sent: list[str] = []

    async def send(self, message: str) -> None:
        if json.loads(message).get("type") == "client.hello":
            self.hello_sent.append(message)
            return
        self.sent.append(message)

    async def recv(self) -> str:
        await asyncio.Future()
        raise AssertionError("unreachable")


@pytest.fixture(autouse=True)
def _use_test_device_user_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep default TUI identity generation inside tests deterministic."""

    monkeypatch.setattr(
        "orange_channel.tui.user_identity.load_or_create_device_user_id",
        lambda: TEST_DEVICE_USER_ID,
    )


class ScriptedWebSocket:
    """Fake websocket that returns scripted messages or raises scripted exceptions."""

    def __init__(self, recv_results: list[dict[str, object] | BaseException]) -> None:
        """Store scripted receive results and outbound messages."""

        self.recv_results = [
            json.dumps(result) if isinstance(result, dict) else result
            for result in recv_results
        ]
        self.sent: list[str] = []
        self.hello_sent: list[str] = []

    async def send(self, message: str) -> None:
        """Record a message sent by the app."""

        if json.loads(message).get("type") == "client.hello":
            self.hello_sent.append(message)
            return
        self.sent.append(message)

    async def recv(self) -> str:
        """Return the next scripted result, waiting forever when the script is exhausted."""

        if not self.recv_results:
            await asyncio.Future()
            raise AssertionError("unreachable")
        result = self.recv_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class ControlledWebSocket:
    """Fake websocket whose receive side is driven explicitly by the test."""

    def __init__(self) -> None:
        """Initialize empty inbound and outbound queues."""

        self.sent: list[str] = []
        self.hello_sent: list[str] = []
        self.recv_queue: asyncio.Queue[str | BaseException] = asyncio.Queue()

    async def send(self, message: str) -> None:
        """Record a message sent by the app."""

        if json.loads(message).get("type") == "client.hello":
            self.hello_sent.append(message)
            return
        self.sent.append(message)

    async def recv(self) -> str:
        """Wait for the test to provide the next inbound result."""

        result = await self.recv_queue.get()
        if isinstance(result, BaseException):
            raise result
        return result

    async def push(self, message: dict[str, object]) -> None:
        """Queue one JSON gateway event for the app to receive."""

        await self.recv_queue.put(json.dumps(message))

    async def fail(self, exc: BaseException) -> None:
        """Queue one receive-side exception for the app to handle."""

        await self.recv_queue.put(exc)


class FakeConnector:
    def __init__(self, websocket: HoldingWebSocket) -> None:
        self.websocket = websocket
        self.url: str | None = None

    def __call__(self, url: str) -> "FakeConnector":
        self.url = url
        return self

    async def __aenter__(self) -> HoldingWebSocket:
        return self.websocket

    async def __aexit__(self, *args) -> None:  # noqa: ANN002
        return None


class SequenceConnector:
    """Async context manager for one scripted connector attempt."""

    def __init__(self, entry: object) -> None:
        """Store either a websocket-like object or an exception to raise on connect."""

        self.entry = entry

    async def __aenter__(self) -> object:
        """Return the websocket-like entry or raise the scripted connect failure."""

        if isinstance(self.entry, BaseException):
            raise self.entry
        return self.entry

    async def __aexit__(self, *args) -> None:  # noqa: ANN002
        """Exit the fake websocket context without suppressing exceptions."""

        return None


class SequenceConnectorFactory:
    """Return a sequence of fake connector attempts for reconnect tests."""

    def __init__(self, entries: list[object]) -> None:
        """Store connector entries and record every requested URL."""

        self.entries = entries
        self.urls: list[str] = []

    def __call__(self, url: str) -> SequenceConnector:
        """Return the next connector attempt for the requested URL."""

        self.urls.append(url)
        if not self.entries:
            raise AssertionError("No fake connector entries remain.")
        return SequenceConnector(self.entries.pop(0))


async def wait_until(predicate, timeout: float = 1.0) -> None:  # noqa: ANN001
    """Poll until a test condition is true or fail with a timeout."""

    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for condition.")
        await asyncio.sleep(0.01)


class RecordingCanceler:
    def __init__(self, response: dict[str, object] | None = None) -> None:
        self.response = response or {"status": "canceled", "session_id": "abc"}
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def __call__(self, gateway_url: str, **payload: object) -> dict[str, object]:
        self.calls.append((gateway_url, payload))
        return self.response


@pytest.mark.parametrize(
    ("websocket_url", "expected"),
    [
        ("ws://127.0.0.1:8080/v1/ws", {"proxy": None}),
        ("ws://localhost:8080/v1/ws", {"proxy": None}),
        ("ws://[::1]:8080/v1/ws", {"proxy": None}),
        ("wss://example.com/v1/ws", {}),
    ],
)
def test_websocket_connect_kwargs_disable_proxy_for_local_urls(
    websocket_url: str,
    expected: dict[str, object],
) -> None:
    assert websocket_connect_kwargs(websocket_url) == expected


@pytest.mark.parametrize(
    ("gateway_url", "expected"),
    [
        ("http://127.0.0.1:8080", "ws://127.0.0.1:8080/v1/ws"),
        ("https://example.com", "wss://example.com/v1/ws"),
        ("ws://example.com/v1/ws", "ws://example.com/v1/ws"),
        ("http://example.com/api", "ws://example.com/api/v1/ws"),
        ("http://example.com/api/", "ws://example.com/api/v1/ws"),
    ],
)
def test_gateway_url_to_ws_url(gateway_url: str, expected: str) -> None:
    assert gateway_url_to_ws_url(gateway_url) == expected


def test_gateway_url_to_ws_url_rejects_unsupported_scheme() -> None:
    with pytest.raises(ValueError, match="gateway_url must use"):
        gateway_url_to_ws_url("ftp://example.com")


def test_build_chat_message_includes_attachment_payload() -> None:
    attachment = {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "content_base64": "aGVsbG8=",
    }

    payload = json.loads(
        build_chat_message(
            "parse this",
            session_id="abc",
            user_id="user-1",
            trace_id="trace-1",
            attachments=[attachment],
        )
    )

    assert payload["attachments"] == [attachment]


def test_chat_attachment_manager_prepares_single_file_payload(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")
    manager = ChatAttachmentManager()

    attachment = manager.attach_pasted_path(str(path))

    assert attachment.filename == "note.txt"
    assert attachment.mime_type == "text/plain"
    assert attachment.size_bytes == 5
    assert attachment.content_base64 == "aGVsbG8="
    assert manager.payloads() == [attachment.to_payload()]


def test_chat_attachment_manager_prepares_file_uri_payload(tmp_path) -> None:  # noqa: ANN001
    """Verify terminal file URI paste text resolves to a local attachment."""

    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")
    manager = ChatAttachmentManager()

    attachment = manager.attach_pasted_path(path.as_uri())

    assert attachment.filename == "note.txt"
    assert attachment.content_base64 == "aGVsbG8="
    assert is_single_local_file_paste(path.as_uri())


def test_chat_attachment_manager_prepares_html_payload(tmp_path) -> None:  # noqa: ANN001
    """Verify local HTML files follow the shared attachment upload contract."""

    path = tmp_path / "page.html"
    path.write_text("<h1>hi</h1>", encoding="utf-8")
    manager = ChatAttachmentManager()

    attachment = manager.attach_pasted_path(str(path))

    assert attachment.filename == "page.html"
    assert attachment.mime_type == "text/html"
    assert attachment.size_bytes == 11
    assert attachment.content_base64 == "PGgxPmhpPC9oMT4="


def test_chat_attachment_manager_rejects_file_over_upload_limit(tmp_path) -> None:  # noqa: ANN001
    """Reject local files larger than the shared raw attachment byte limit."""

    path = tmp_path / "large.txt"
    path.write_bytes(b"x" * (MAX_ATTACHMENT_BYTES + 1))
    manager = ChatAttachmentManager()
    limit_mib = MAX_ATTACHMENT_BYTES // (1024 * 1024)

    with pytest.raises(AttachmentError, match=f"附件不能超过 {limit_mib} MiB"):
        manager.attach_pasted_path(str(path))


def test_chat_attachment_manager_extracts_mixed_input_path_and_question(tmp_path) -> None:  # noqa: ANN001
    """Verify a path-only line becomes an attachment and is removed from content."""

    path = tmp_path / "picture.jpg"
    path.write_bytes(b"image")
    manager = ChatAttachmentManager()

    submission = manager.prepare_submission(f"{path}\n这个图片讲了啥?")

    assert submission.content == "这个图片讲了啥?"
    assert submission.attachments == [
        {
            "filename": "picture.jpg",
            "mime_type": "image/jpeg",
            "size_bytes": 5,
            "content_base64": "aW1hZ2U=",
        }
    ]


def test_chat_attachment_manager_extracts_quoted_wechat_path(tmp_path) -> None:  # noqa: ANN001
    """Verify quoted path-only lines support spaces like WeChat local file paths."""

    path = tmp_path / "Application Support" / "3911781258055_.pic.jpg"
    path.parent.mkdir()
    path.write_bytes(b"image")
    manager = ChatAttachmentManager()

    submission = manager.prepare_submission(f"'{path}'\n这个图片讲了啥?")

    assert submission.content == "这个图片讲了啥?"
    assert submission.attachments[0]["filename"] == "3911781258055_.pic.jpg"


def test_chat_attachment_manager_extracts_percent_encoded_file_uri(tmp_path) -> None:  # noqa: ANN001
    """Verify file URIs decode percent-encoded spaces before attachment lookup."""

    path = tmp_path / "Application Support" / "3911781258055_.pic.jpg"
    path.parent.mkdir()
    path.write_bytes(b"image")
    manager = ChatAttachmentManager()

    submission = manager.prepare_submission(f"{path.as_uri()}\n这个图片讲了啥?")

    assert submission.content == "这个图片讲了啥?"
    assert submission.attachments[0]["filename"] == "3911781258055_.pic.jpg"
    assert is_single_local_file_paste(path.as_uri())


def test_chat_attachment_manager_extracts_backslash_escaped_path(tmp_path) -> None:  # noqa: ANN001
    """Verify shell-escaped path spaces are treated as one local file path."""

    path = tmp_path / "Application Support" / "note.txt"
    path.parent.mkdir()
    path.write_text("hello", encoding="utf-8")
    manager = ChatAttachmentManager()

    escaped_path = str(path).replace(" ", "\\ ")
    submission = manager.prepare_submission(f"{escaped_path}\nparse")

    assert submission.content == "parse"
    assert submission.attachments[0]["filename"] == "note.txt"


def test_chat_attachment_manager_rejects_multiple_mixed_input_paths(tmp_path) -> None:  # noqa: ANN001
    """Reject mixed input when it contains more than one path-only file line."""

    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")
    manager = ChatAttachmentManager()

    with pytest.raises(AttachmentError, match="一次只能附加 1 个文件"):
        manager.prepare_submission(f"{first}\n{second}\nparse")


def test_chat_attachment_manager_rejects_mixed_input_when_attachment_pending(
    tmp_path,
) -> None:  # noqa: ANN001
    """Reject input-path extraction when a separate pending attachment already exists."""

    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")
    manager = ChatAttachmentManager()
    manager.attach_pasted_path(str(first))

    with pytest.raises(AttachmentError, match="已有附件"):
        manager.prepare_submission(f"{second}\nparse")


def test_chat_attachment_manager_rejects_multiple_paths(tmp_path) -> None:  # noqa: ANN001
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")
    manager = ChatAttachmentManager()

    with pytest.raises(AttachmentError, match="一次只能"):
        manager.attach_pasted_path(f"{first} {second}")


def test_chat_attachment_manager_rejects_multiple_file_uris(tmp_path) -> None:  # noqa: ANN001
    """Reject terminal paste text that contains more than one file URI."""

    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")
    manager = ChatAttachmentManager()

    with pytest.raises(AttachmentError, match="一次只能"):
        manager.attach_pasted_path(f"{first.as_uri()} {second.as_uri()}")


def test_chat_attachment_manager_rejects_unsupported_extension(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "tool.exe"
    path.write_text("x", encoding="utf-8")
    manager = ChatAttachmentManager()

    with pytest.raises(AttachmentError, match="暂不支持"):
        manager.attach_pasted_path(str(path))


@pytest.mark.parametrize(
    ("gateway_url", "expected"),
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080/v1/chat/cancel"),
        ("https://example.com/api", "https://example.com/api/v1/chat/cancel"),
        ("https://example.com/v1/chat/cancel", "https://example.com/v1/chat/cancel"),
    ],
)
def test_gateway_url_to_cancel_url(gateway_url: str, expected: str) -> None:
    assert gateway_url_to_cancel_url(gateway_url) == expected


@pytest.mark.parametrize("message", ["", "   ", None])
def test_coerce_gateway_error_message_replaces_empty_message(message) -> None:  # noqa: ANN001
    assert coerce_gateway_error_message({"message": message}) == (
        "Gateway returned an error without details."
    )


def test_coerce_gateway_error_message_uses_gateway_message() -> None:
    assert coerce_gateway_error_message({"message": "agent unavailable"}) == "agent unavailable"


def test_coerce_gateway_error_message_redacts_api_keys() -> None:
    assert coerce_gateway_error_message(
        {"message": "tool failed with tvly-dev-test-secret"}
    ) == "tool failed with [redacted]"


def test_format_gateway_error_message_appends_trace_id() -> None:
    assert format_gateway_error_message(
        {"message": "agent unavailable", "trace_id": "oc-trace-1"}
    ) == "agent unavailable (trace_id=oc-trace-1)"


def test_redact_display_secrets_redacts_known_key_shapes() -> None:
    assert redact_display_secrets("bad sk-secret and tvly-dev-secret") == (
        "bad [redacted] and [redacted]"
    )


def test_build_chat_message_uses_gateway_wire_format(monkeypatch) -> None:  # noqa: ANN001
    """Verify default chat payloads use the persisted device user ID."""

    monkeypatch.setattr("orange_channel.tui.app.platform.platform", lambda: "test-platform")

    payload = json.loads(build_chat_message("hello"))
    assert payload.pop("trace_id").startswith("oc-")
    assert payload.pop("timezone")
    assert payload == {
        "type": "chat.message",
        "session_id": "default",
        "user_id": TEST_DEVICE_USER_ID,
        "content": "hello",
        "source": "tui",
        "terminal": {
            "client": "orange-channel-tui",
            "platform": "test-platform",
        },
    }


def test_build_client_hello_message_uses_gateway_wire_format(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr("platform.platform", lambda: "TestOS")

    payload = json.loads(
        build_client_hello_message(session_id="session-1", user_id="user-1")
    )

    assert payload == {
        "type": "client.hello",
        "session_id": "session-1",
        "user_id": "user-1",
        "source": "tui",
        "terminal": {"client": "orange-channel-tui", "platform": "TestOS"},
    }


def test_build_onboarding_reply_message_uses_gateway_wire_format() -> None:
    payload = json.loads(
        build_onboarding_reply_message(
            content="hello",
            session_id="session-1",
            user_id="user-1",
            onboarding_id="onboarding:user-1",
            step="greeting",
        )
    )

    assert payload == {
        "type": "onboarding.reply",
        "session_id": "session-1",
        "user_id": "user-1",
        "onboarding_id": "onboarding:user-1",
        "step": "greeting",
        "content": "hello",
    }


def test_tui_config_defaults_to_persistent_device_user_id() -> None:
    """Verify TUI config uses the local persisted identity by default."""

    assert TuiConfig().default_user_id == TEST_DEVICE_USER_ID


def test_tui_config_defaults_gateway_retry_settings() -> None:
    """Verify default gateway retry settings match the high-availability policy."""

    config = TuiConfig()

    assert config.gateway_retry_attempts == 20
    assert config.gateway_retry_interval_seconds == 3.0


def test_default_tui_config_path_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:  # noqa: ANN001
    """Verify TUI config discovery works when only templates are published."""

    module_file = tmp_path / "orange-channel" / "src" / "orange_channel" / "tui" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    template_path = tmp_path / "config" / "templates" / "orange-channel-tui.yaml"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("gateway_url: http://127.0.0.1:8080\n", encoding="utf-8")
    monkeypatch.setattr("orange_channel.tui.config.__file__", str(module_file))

    assert default_config_path() == template_path


def test_default_tui_config_path_does_not_fall_back_to_legacy_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:  # noqa: ANN001
    """Verify TUI defaults ignore the legacy monolithic config template."""

    module_file = tmp_path / "orange-channel" / "src" / "orange_channel" / "tui" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    legacy_template_path = tmp_path / "config" / "templates" / "orange-claw.yaml"
    legacy_template_path.parent.mkdir(parents=True)
    legacy_template_path.write_text("tui: {}\n", encoding="utf-8")
    monkeypatch.setattr("orange_channel.tui.config.__file__", str(module_file))

    assert default_config_path() == tmp_path / "config" / "orange-channel-tui.yaml"


def test_load_tui_config_reads_yaml(tmp_path) -> None:  # noqa: ANN001
    """Verify TUI YAML config is loaded from the channel config file."""

    config_path = tmp_path / "orange-channel-tui.yaml"
    config_path.write_text(
        """
gateway_url: "http://gateway.test"
gateway_retry_attempts: 7
gateway_retry_interval_seconds: 1.5
""",
        encoding="utf-8",
    )

    config = load_tui_config(config_path)

    assert str(config.gateway_url) == "http://gateway.test/"
    assert config.gateway_retry_attempts == 7
    assert config.gateway_retry_interval_seconds == 1.5
    assert config.default_user_id == TEST_DEVICE_USER_ID


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ("gateway_retry_attempts: 0", "gateway_retry_attempts"),
        ("gateway_retry_interval_seconds: 0", "gateway_retry_interval_seconds"),
        ("gateway_url: ''", "gateway_url"),
    ],
)
def test_load_tui_config_rejects_invalid_fields(tmp_path, body: str, field: str) -> None:  # noqa: ANN001
    """Verify invalid TUI YAML fields are reported as configuration errors."""

    config_path = tmp_path / "orange-channel-tui.yaml"
    config_path.write_text(
        f"""
{body}
""",
        encoding="utf-8",
    )

    with pytest.raises(TuiConfigError, match=field):
        load_tui_config(config_path)


def test_build_chat_message_accepts_trace_id() -> None:
    assert json.loads(build_chat_message("hello", trace_id="trace-1"))["trace_id"] == "trace-1"


def test_build_chat_message_accepts_user_id() -> None:
    assert json.loads(build_chat_message("hello", user_id="user-1"))["user_id"] == "user-1"


def test_build_chat_message_accepts_interrupt_reply_id() -> None:
    assert json.loads(
        build_chat_message(
            "A",
            user_id="user-1",
            reply_to_interrupt_id="interrupt-1",
        )
    )["reply_to_interrupt_id"] == "interrupt-1"


def test_help_command_prints_available_commands() -> None:
    output = StringIO()

    result = handle_slash_command(
        "/help",
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert result.handled
    assert not result.should_exit
    assert "/help" in output.getvalue()
    assert "/clear" in output.getvalue()
    assert "/status" in output.getvalue()
    assert "/keys" in output.getvalue()
    assert "/attach" in output.getvalue()
    assert "/cancel" not in output.getvalue()
    assert "/new-session" in output.getvalue()
    assert "/exit" in output.getvalue()


def test_help_text_is_built_from_shared_command_definitions() -> None:
    command_names = [command.name for command in SLASH_COMMANDS]

    assert command_names == [
        "/help",
        "/clear",
        "/status",
        "/keys",
        "/attach",
        "/cancel",
        "/new-session",
        "/exit",
        "/quit",
    ]
    assert "/cancel" not in HELP_TEXT
    assert "/cancel" in TEXTUAL_HELP_TEXT
    assert [name for name in command_names if name in TEXTUAL_HELP_TEXT] == command_names


def test_new_session_is_marked_as_remote_command() -> None:
    assert "/new-session" in REMOTE_GATEWAY_COMMANDS
    assert next(command for command in SLASH_COMMANDS if command.name == "/new-session").is_remote


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            "/",
            [
                "/help",
                "/clear",
                "/status",
                "/keys",
                "/attach",
                "/cancel",
                "/new-session",
                "/exit",
                "/quit",
            ],
        ),
        ("/a", ["/attach"]),
        ("/s", ["/status"]),
        ("/k", ["/keys"]),
        ("/c", ["/clear", "/cancel"]),
        ("/new", ["/new-session"]),
        ("hello", []),
    ],
)
def test_slash_command_suggestions_filter_by_prefix(
    content: str,
    expected: list[str],
) -> None:
    assert [command.name for command in slash_command_suggestions(content)] == expected


def test_clear_command_prints_ansi_clear_sequence() -> None:
    output = StringIO()

    result = handle_slash_command(
        "/clear",
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert result.handled
    assert not result.should_exit
    assert output.getvalue() == CLEAR_SCREEN


def test_status_command_prints_gateway_websocket_and_connection_state() -> None:
    output = StringIO()

    result = handle_slash_command(
        "/status",
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert result.handled
    assert not result.should_exit
    assert output.getvalue() == (
        "gateway: http://127.0.0.1:8080\n"
        "websocket: ws://127.0.0.1:8080/v1/ws\n"
        "status: connected\n"
    )


@pytest.mark.parametrize("command", ["/exit", "/quit"])
def test_exit_commands_request_shutdown(command: str) -> None:
    output = StringIO()

    result = handle_slash_command(
        command,
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert result.handled
    assert result.should_exit
    assert output.getvalue() == ""


def test_non_slash_input_is_not_handled_as_command() -> None:
    output = StringIO()

    result = handle_slash_command(
        "hello",
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert not result.handled
    assert not result.should_exit
    assert output.getvalue() == ""


def test_new_session_command_is_sent_to_gateway() -> None:
    output = StringIO()

    result = handle_slash_command(
        "/new-session",
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert not result.handled
    assert not result.should_exit
    assert output.getvalue() == ""


def test_cancel_command_is_terminal_unknown_command() -> None:
    output = StringIO()

    result = handle_slash_command(
        "/cancel",
        gateway_url="http://127.0.0.1:8080",
        websocket_url="ws://127.0.0.1:8080/v1/ws",
        connected=True,
        output=output,
    )

    assert result.handled
    assert not result.should_exit
    assert output.getvalue() == "error> unknown command: /cancel\n"


def test_stream_chat_response_prints_delta_chunks_on_one_agent_line() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "hello"},
            {"type": "chat.delta", "session_id": "default", "content": " world"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "orange> hello world\n"


def test_stream_chat_response_does_not_print_started_placeholder() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == ""


def test_stream_chat_response_prints_gateway_error() -> None:
    websocket = FakeWebSocket(
        [
            {
                "type": "chat.error",
                "session_id": "default",
                "trace_id": "oc-trace-1",
                "message": "服务暂时遇到问题，请稍后重试。",
            },
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == (
        "error> 服务暂时遇到问题，请稍后重试。 (trace_id=oc-trace-1)\n"
    )


def test_stream_chat_response_prints_notice_message() -> None:
    websocket = FakeWebSocket(
        [
            {
                "type": "chat.notice",
                "session_id": "default",
                "trace_id": "oc-trace-1",
                "message": "回答已完成，无需取消。",
            },
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "orange> 回答已完成，无需取消。\n"


def test_stream_chat_response_prints_canceled_message() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "partial"},
            {"type": "chat.canceled", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "orange> partial\norange> canceled\n"


def test_stream_chat_response_prints_trace_progress_line() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "hello"},
            {
                "type": "chat.trace",
                "session_id": "default",
                "kind": "tool_start",
                "message": "正在调用工具: lookup",
            },
            {"type": "chat.delta", "session_id": "default", "content": " world"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == (
        "orange> hello\n"
        "progress> 正在调用工具: lookup\n"
        "orange>  world\n"
    )


def test_stream_chat_response_prints_planning_trace_without_merging_content() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "hello"},
            {
                "type": "chat.trace",
                "session_id": "default",
                "kind": "planning",
                "message": "1. Inspect files",
            },
            {"type": "chat.delta", "session_id": "default", "content": " world"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "orange> hello\nprogress> 1. Inspect files\norange>  world\n"


def test_stream_chat_response_prints_graph_node_trace_without_merging_content() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {
                "type": "chat.trace",
                "session_id": "default",
                "kind": "graph_node_start",
                "message": "正在提取短期记忆",
            },
            {"type": "chat.delta", "session_id": "default", "content": "hello"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "progress> 正在提取短期记忆\norange> hello\n"


def test_stream_chat_response_ignores_waiting_trace_heartbeat() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {
                "type": "chat.trace",
                "session_id": "default",
                "kind": "waiting_for_model",
                "message": "正在等待模型响应...",
            },
            {"type": "chat.delta", "session_id": "default", "content": "hello"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "orange> hello\n"


def test_stream_chat_response_keeps_running_after_scheduled_task_completion() -> None:
    """Verify out-of-band scheduler notifications do not terminate a streaming turn."""

    websocket = FakeWebSocket(
        [
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "hello"},
            {"type": "scheduled_task.completed", "content": "该喝水啦"},
            {"type": "chat.delta", "session_id": "default", "content": " world"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "orange> hello\norange> 该喝水啦\norange>  world\n"


def test_stream_chat_response_prints_question_ask_event() -> None:
    websocket = FakeWebSocket(
        [
            {
                "type": "chat.ask",
                "session_id": "default",
                "interrupt_id": "interrupt-1",
                "kind": "question",
                "message": "What should I call it?",
                "options": [],
            },
        ]
    )
    output = StringIO()

    interrupt_id = asyncio.run(stream_chat_response(websocket, output))

    assert interrupt_id == "interrupt-1"
    assert output.getvalue() == "orange? What should I call it?\n"


def test_stream_chat_response_prints_choice_ask_event() -> None:
    websocket = FakeWebSocket(
        [
            {
                "type": "chat.ask",
                "session_id": "default",
                "interrupt_id": "interrupt-1",
                "kind": "choice",
                "message": "Pick one",
                "options": ["A", "B"],
            },
        ]
    )
    output = StringIO()

    interrupt_id = asyncio.run(stream_chat_response(websocket, output))

    assert interrupt_id == "interrupt-1"
    assert output.getvalue() == "orange? Pick one\n  1. A\n  2. B\n"


def test_stream_chat_response_prints_session_created_event() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "session.created", "session_id": "new-session-1"},
        ]
    )
    output = StringIO()

    asyncio.run(stream_chat_response(websocket, output))

    assert output.getvalue() == "session> created new-session-1\n"


def test_format_gateway_event_appends_streaming_agent_content() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {"type": "chat.delta", "content": "hello"},
        agent_content="",
        agent_active=True,
    )

    assert text == "orange> hello"
    assert agent_content == "hello"
    assert agent_active
    assert interrupt_id is None


def test_format_gateway_event_ignores_initial_queue_ack() -> None:
    """Verify queue acknowledgements do not render in the transcript."""
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.queued",
            "session_id": "default",
            "trace_id": "trace-1",
            "queue_position": 0,
        },
        agent_content="",
        agent_active=False,
    )

    assert text is None
    assert agent_content == ""
    assert agent_active is False
    assert interrupt_id is None
    assert format_queue_event({"type": "chat.dequeued"}) is None


def test_format_gateway_event_ignores_queue_updates() -> None:
    """Verify queue position updates remain internal and transcript-silent."""
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "queue.position_changed",
            "items": [{"trace_id": "trace-1", "queue_position": 2}],
        },
        agent_content="",
        agent_active=False,
    )

    assert text is None
    assert agent_content == ""
    assert agent_active is False
    assert interrupt_id is None


def test_format_gateway_event_shows_progress_text_after_started() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {"type": "chat.started"},
        agent_content="old",
        agent_active=False,
    )

    assert text == "progress> 正在努力思考中..."
    assert agent_content == ""
    assert agent_active
    assert interrupt_id is None


def test_format_trace_progress_filters_waiting_heartbeat() -> None:
    assert (
        format_trace_progress(
            {
                "type": "chat.trace",
                "kind": "waiting_for_model",
                "message": "正在等待模型响应...",
            }
        )
        is None
    )


def test_format_gateway_event_shows_trace_without_changing_agent_content() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.trace",
            "kind": "tool_start",
            "message": "正在调用工具: lookup",
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == "progress> 正在调用工具: lookup"
    assert agent_content == "hello"
    assert agent_active
    assert interrupt_id is None


def test_format_gateway_event_shows_planning_trace_without_changing_agent_content() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.trace",
            "kind": "planning",
            "message": "1. Inspect files",
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == "progress> 1. Inspect files"
    assert agent_content == "hello"
    assert agent_active
    assert interrupt_id is None


def test_format_gateway_event_shows_plan_update_todos() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.trace",
            "kind": "plan_update",
            "message": "执行计划更新：进行中：Inspect files",
            "todos": [
                {"content": "Inspect files", "status": "in_progress"},
                {"content": "Patch tests", "status": "pending"},
            ],
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == (
        "progress> 执行计划更新：进行中：Inspect files\n"
        "plan> [in_progress] Inspect files\n"
        "plan> [pending] Patch tests"
    )
    assert agent_content == "hello"
    assert agent_active
    assert interrupt_id is None


def test_format_gateway_event_shows_graph_node_trace_without_changing_agent_content() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.trace",
            "kind": "graph_node_start",
            "message": "正在提取短期记忆",
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == "progress> 正在提取短期记忆"
    assert agent_content == "hello"
    assert agent_active
    assert interrupt_id is None


def test_format_gateway_event_ignores_waiting_trace_without_changing_agent_content() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.trace",
            "kind": "waiting_for_model",
            "message": "正在等待模型响应...",
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text is None
    assert agent_content == "hello"
    assert agent_active
    assert interrupt_id is None


def test_format_gateway_event_preserves_gateway_event_display_semantics() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.ask",
            "interrupt_id": "interrupt-1",
            "kind": "choice",
            "message": "Pick one",
            "options": ["A", "B"],
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == "orange? Pick one\n  1. A\n  2. B"
    assert agent_content == ""
    assert not agent_active
    assert interrupt_id == "interrupt-1"


def test_format_gateway_event_displays_error_trace_id() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.error",
            "message": "服务暂时遇到问题，请稍后重试。",
            "trace_id": "oc-trace-1",
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == "error> 服务暂时遇到问题，请稍后重试。 (trace_id=oc-trace-1)"
    assert agent_content == ""
    assert not agent_active
    assert interrupt_id is None


def test_format_gateway_event_displays_notice_without_error_style() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {
            "type": "chat.notice",
            "message": "回答已完成，无需取消。",
            "trace_id": "oc-trace-1",
        },
        agent_content="hello",
        agent_active=True,
    )

    assert text == "orange> 回答已完成，无需取消。"
    assert agent_content == ""
    assert not agent_active
    assert interrupt_id is None


def test_format_gateway_event_displays_scheduled_task_completion() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {"type": "scheduled_task.completed", "content": "该喝水啦"},
        agent_content="partial",
        agent_active=True,
    )

    assert text == "orange> 该喝水啦"
    assert agent_content == ""
    assert not agent_active
    assert interrupt_id is None


def test_format_gateway_event_ignores_empty_scheduled_task_completion() -> None:
    """Verify empty scheduler completion notifications do not render blank output."""

    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {"type": "scheduled_task.completed", "content": ""},
        agent_content="partial",
        agent_active=True,
    )

    assert text is None
    assert agent_content == ""
    assert not agent_active
    assert interrupt_id is None


def test_format_gateway_event_displays_canceled_and_clears_active_state() -> None:
    text, agent_content, agent_active, interrupt_id = format_gateway_event(
        {"type": "chat.canceled"},
        agent_content="partial",
        agent_active=True,
    )

    assert text == "orange> canceled"
    assert agent_content == ""
    assert not agent_active
    assert interrupt_id is None


def test_read_terminal_line_uses_foreground_input() -> None:
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return "hello"

    content = asyncio.run(read_terminal_line("$ ", fake_input))

    assert content == "hello"
    assert prompts == ["$ "]


def test_terminal_repl_exits_cleanly_on_keyboard_interrupt() -> None:
    websocket = FakeWebSocket([])
    output = StringIO()

    def fake_input(prompt: str) -> str:  # noqa: ARG001
        raise KeyboardInterrupt

    asyncio.run(
        run_terminal_repl(
            gateway_url="http://127.0.0.1:8080",
            websocket_url="ws://127.0.0.1:8080/v1/ws",
            websocket=websocket,
            input_func=fake_input,
            output=output,
        )
    )

    assert websocket.sent == []
    assert output.getvalue() == "connected ws://127.0.0.1:8080/v1/ws\n\n"


def test_tui_app_run_suppresses_keyboard_interrupt_traceback(monkeypatch, capsys) -> None:  # noqa: ANN001
    def fake_textual_run(self, **kwargs) -> None:  # noqa: ANN001, ANN003
        raise KeyboardInterrupt

    monkeypatch.setattr("textual.app.App.run", fake_textual_run)

    OrangeTuiApp().run()

    assert capsys.readouterr().out == "\n"


def test_tui_app_run_disables_textual_mouse_reporting(monkeypatch) -> None:  # noqa: ANN001
    """Verify Textual is started without terminal mouse reporting by default."""

    run_kwargs: dict[str, object] = {}

    def fake_textual_run(self, **kwargs) -> None:  # noqa: ANN001, ANN003
        run_kwargs.update(kwargs)

    monkeypatch.setattr("textual.app.App.run", fake_textual_run)

    OrangeTuiApp().run()

    assert run_kwargs["mouse"] is False


def test_textual_app_disables_default_palette_and_footer() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            assert OrangeTuiApp.ENABLE_COMMAND_PALETTE is False
            assert not list(app.query(Footer))

    asyncio.run(run_test())


def test_textual_input_defaults_to_single_line_visual_height() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            assert chat_input.styles.height.value == ChatInput.MIN_VISUAL_HEIGHT

    asyncio.run(run_test())


def test_textual_suggestions_show_and_filter_commands() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("/")
            suggestions = app.query_one("#slash-suggestions", ListView)
            assert suggestions.display
            assert [
                child.command.name
                for child in suggestions.children
                if isinstance(child, CommandListItem)
            ] == [
                "/help",
                "/clear",
                "/status",
                "/keys",
                "/attach",
                "/cancel",
                "/new-session",
                "/exit",
                "/quit",
            ]

            await pilot.press("s")
            assert [
                child.command.name
                for child in suggestions.children
                if isinstance(child, CommandListItem)
            ] == ["/status"]

    asyncio.run(run_test())


def test_textual_suggestion_selection_fills_input_without_sending() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("/", "s")
            await pilot.press("tab")

            assert app.query_one("#input", ChatInput).text == "/status"
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_enter_sends_chat_message() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == ["hello"]
            assert app.query_one("#input", ChatInput).text == ""
            user_messages = [
                widget
                for widget in app.query(Static)
                if widget.has_class("user-message")
            ]
            assert len(user_messages) == 1
            user_content = str(user_messages[0].content)
            assert "user> hello" in user_content
            assert re.fullmatch(r"user> hello\s+----- \d{2}:\d{2} start", user_content)
            marker_match = re.search(r"----- \d{2}:\d{2} start", user_content)
            assert marker_match is not None
            assert [
                (span.start, span.end, span.style)
                for span in user_messages[0].content.spans
            ] == [(marker_match.start(), marker_match.end(), TURN_MARKER_STYLE)]

    asyncio.run(run_test())


def test_textual_onboarding_ask_routes_next_input_to_onboarding_reply() -> None:
    """Verify active onboarding sends onboarding.reply instead of chat.message."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(
            config=TuiConfig(default_user_id="user-1"),
            connector_factory=connector,
        )

        async with app.run_test():
            app._handle_onboarding_event(
                {
                    "type": "onboarding.ask",
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "onboarding_id": "onboarding:user-1",
                    "step": "greeting",
                    "message": "先打个招呼",
                }
            )
            app.query_one("#input", ChatInput).load_text("你好")
            await app.submit_current_input()

            assert [json.loads(message)["type"] for message in websocket.sent] == [
                "onboarding.reply"
            ]
            assert json.loads(websocket.sent[0]) == {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "greeting",
                "content": "你好",
            }

    asyncio.run(run_test())


def test_textual_onboarding_completed_restores_chat_submit() -> None:
    """Verify normal chat resumes after onboarding completion."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            app._handle_onboarding_event(
                {
                    "type": "onboarding.ask",
                    "session_id": "session-1",
                    "user_id": TEST_DEVICE_USER_ID,
                    "onboarding_id": "onboarding:user-1",
                    "step": "greeting",
                    "message": "先打个招呼",
                }
            )
            app._handle_onboarding_event(
                {
                    "type": "onboarding.completed",
                    "session_id": "session-1",
                    "user_id": TEST_DEVICE_USER_ID,
                    "onboarding_id": "onboarding:user-1",
                    "message": "初始化完成",
                }
            )
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")

            assert [json.loads(message)["type"] for message in websocket.sent] == [
                "chat.message"
            ]

    asyncio.run(run_test())


def test_textual_onboarding_error_keeps_onboarding_input_mode() -> None:
    """Verify onboarding errors are displayed without dropping the active step."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._handle_onboarding_event(
                {
                    "type": "onboarding.ask",
                    "session_id": "session-1",
                    "user_id": TEST_DEVICE_USER_ID,
                    "onboarding_id": "onboarding:user-1",
                    "step": "assistant_name",
                    "message": "你希望我叫什么",
                }
            )
            app._handle_onboarding_event(
                {
                    "type": "onboarding.error",
                    "session_id": "session-1",
                    "user_id": TEST_DEVICE_USER_ID,
                    "onboarding_id": "onboarding:user-1",
                    "message": "memory unavailable",
                }
            )
            app.query_one("#input", ChatInput).load_text("默认")
            await app.submit_current_input()

            assert json.loads(websocket.sent[0])["type"] == "onboarding.reply"
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> memory unavailable" in transcript_text

    asyncio.run(run_test())


def test_textual_submit_extracts_mixed_input_attachment(tmp_path) -> None:  # noqa: ANN001
    """Verify multiline path-plus-question input sends attachment wire payload."""

    path = tmp_path / "3911781258055_.pic.jpg"
    path.write_bytes(b"image")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app.query_one("#input", ChatInput).load_text(f"'{path}'\n这个图片讲了啥?")
            await app.submit_current_input()

            payload = json.loads(websocket.sent[0])
            assert payload["content"] == "这个图片讲了啥?"
            assert payload["attachments"] == [
                {
                    "filename": "3911781258055_.pic.jpg",
                    "mime_type": "image/jpeg",
                    "size_bytes": 5,
                    "content_base64": "aW1hZ2U=",
                }
            ]
            assert app.query_one("#input", ChatInput).text == ""

    asyncio.run(run_test())


def test_chat_input_bindings_omit_text_area_paste_action() -> None:
    """Verify ChatInput relies on terminal paste events instead of Ctrl+V paste."""

    assert all(binding.action != "paste" for binding in ChatInput.BINDINGS)


def test_chat_input_runtime_bindings_omit_text_area_paste_action() -> None:
    """Verify mounted ChatInput bindings do not restore TextArea paste handling."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            assert all(
                binding.action != "paste"
                for binding in chat_input._bindings.key_to_bindings.get("ctrl+v", [])
            )

    asyncio.run(run_test())


def test_textual_paste_event_inserts_text_once() -> None:
    """Verify terminal paste events insert normal text without duplication."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            await chat_input._on_message(events.Paste("hello"))

            assert chat_input.text == "hello"

    asyncio.run(run_test())


def test_textual_paste_event_inserts_single_local_file_path(tmp_path) -> None:  # noqa: ANN001
    """Verify local file path paste remains editable text until the user submits."""

    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            chat_input = app.query_one("#input", ChatInput)
            await chat_input._on_message(events.Paste(str(path)))
            await pilot.pause()

            assert chat_input.text == str(path)
            assert app._attachments.payloads() == []

    asyncio.run(run_test())


def test_textual_submit_extracts_dragged_path_attachment(tmp_path) -> None:  # noqa: ANN001
    """Verify path text inserted by terminal drag sends as an attachment on submit."""

    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text(str(path))
            await app.submit_current_input()

            payload = json.loads(websocket.sent[0])
            assert payload["content"] == "请解析附件内容。"
            assert payload["attachments"] == [
                {
                    "filename": "note.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "content_base64": "aGVsbG8=",
                }
            ]
            assert chat_input.text == ""
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "[附件: note.txt]" in transcript_text
            assert str(path) not in transcript_text

    asyncio.run(run_test())


def test_textual_attach_command_adds_pending_attachment(tmp_path) -> None:  # noqa: ANN001
    """Verify /attach provides a stable TUI attachment path entry point."""

    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text(f"/attach '{path}'")
            await app.submit_current_input()

            assert websocket.sent == []
            assert chat_input.text == ""
            assert app._attachments.payloads() == [
                {
                    "filename": "note.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "content_base64": "aGVsbG8=",
                }
            ]
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "附件已添加: note.txt" in transcript_text
            assert "附件: note.txt (5 B)" in str(
                app.query_one("#attachment-status", Static).content
            )

    asyncio.run(run_test())


def test_textual_attach_command_attachment_is_sent_with_next_message(tmp_path) -> None:  # noqa: ANN001
    """Verify a /attach file is uploaded with the next normal chat message."""

    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text(f"/attach {path}")
            await app.submit_current_input()
            chat_input.load_text("总结附件")
            await app.submit_current_input()

            payload = json.loads(websocket.sent[0])
            assert payload["content"] == "总结附件"
            assert payload["attachments"][0]["filename"] == "note.txt"
            assert app._attachments.payloads() == []

    asyncio.run(run_test())


def test_textual_attach_command_requires_path() -> None:
    """Verify /attach without a path gives a local usage error."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text("/attach")
            await app.submit_current_input()

            assert websocket.sent == []
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> 用法：/attach <本地文件路径或 file:// URI>" in transcript_text

    asyncio.run(run_test())


def test_textual_submit_rejects_multiple_mixed_input_paths(tmp_path) -> None:  # noqa: ANN001
    """Verify multiple path-only lines are rejected without sending a message."""

    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text(f"{first}\n{second}\nparse")
            await app.submit_current_input()

            assert websocket.sent == []
            assert chat_input.text == f"{first}\n{second}\nparse"
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> 一次只能附加 1 个文件。" in transcript_text

    asyncio.run(run_test())


def test_textual_second_submit_while_pending_is_sent_to_gateway() -> None:
    """Allow Gateway to queue follow-up input while a prior message is pending."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("f", "i", "r", "s", "t")
            await pilot.press("enter")
            await pilot.press("s", "e", "c", "o", "n", "d")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "first",
                "second",
            ]
            assert app.query_one("#input", ChatInput).text == ""
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "提示> 上一条消息还在处理中" not in transcript_text

    asyncio.run(run_test())


def test_textual_cancel_without_pending_message_shows_error() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler()
        app = OrangeTuiApp(connector_factory=connector, canceler=canceler)

        async with app.run_test() as pilot:
            app.query_one("#input", ChatInput).load_text("/cancel")
            await pilot.press("enter")

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> 当前没有正在执行的消息" in transcript_text
            assert canceler.calls == []

    asyncio.run(run_test())


def test_textual_cancel_pending_message_posts_current_session_payload() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler()
        app = OrangeTuiApp(
            config=TuiConfig(default_user_id="user-1"),
            connector_factory=connector,
            canceler=canceler,
        )

        async with app.run_test() as pilot:
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")
            app._sync_session_state({"type": "chat.started", "session_id": "session-1"})
            app.query_one("#input", ChatInput).load_text("/cancel")
            await pilot.press("enter")

            assert len(canceler.calls) == 1
            gateway_url, payload = canceler.calls[0]
            assert gateway_url == "http://127.0.0.1:8080"
            assert payload["session_id"] == "session-1"
            assert payload["user_id"] == "user-1"
            assert isinstance(payload["trace_id"], str)
            assert payload["trace_id"].startswith("oc-")
            assert app._chat_pending
            assert app._cancel_pending
            assert "取消请求已发送" in str(app.query_one("#status", Static).content)

    asyncio.run(run_test())


def test_textual_submit_uses_current_gateway_session() -> None:
    """Verify follow-up Textual messages keep the concrete gateway session ID."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(
            config=TuiConfig(default_user_id="user-1"),
            connector_factory=connector,
        )

        async with app.run_test() as pilot:
            app._sync_session_state({"type": "chat.started", "session_id": "session-1"})
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")

            assert json.loads(websocket.sent[0])["session_id"] == "session-1"

    asyncio.run(run_test())


def test_textual_cancel_uses_started_session_for_current_run() -> None:
    """Verify cancellation follows the concrete session returned for the active run."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler()
        app = OrangeTuiApp(
            config=TuiConfig(default_user_id="user-1"),
            connector_factory=connector,
            canceler=canceler,
        )

        async with app.run_test() as pilot:
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")
            assert json.loads(websocket.sent[0])["session_id"] == "default"

            app._sync_session_state({"type": "chat.started", "session_id": "session-1"})
            await pilot.press("escape")

            assert len(canceler.calls) == 1
            assert canceler.calls[0][1]["session_id"] == "session-1"

    asyncio.run(run_test())


def test_textual_escape_cancels_pending_message() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler()
        app = OrangeTuiApp(connector_factory=connector, canceler=canceler)

        async with app.run_test() as pilot:
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")
            await pilot.press("escape")

            assert len(canceler.calls) == 1

    asyncio.run(run_test())


def test_textual_escape_without_pending_message_hides_suggestions() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler()
        app = OrangeTuiApp(connector_factory=connector, canceler=canceler)

        async with app.run_test() as pilot:
            await pilot.press("/")
            suggestions = app.query_one("#slash-suggestions", ListView)
            assert suggestions.display

            await pilot.press("escape")

            assert not suggestions.display
            assert canceler.calls == []

    asyncio.run(run_test())


def test_textual_repeated_cancel_only_posts_once() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler()
        app = OrangeTuiApp(connector_factory=connector, canceler=canceler)

        async with app.run_test() as pilot:
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")
            await pilot.press("escape")
            await pilot.press("escape")
            app.query_one("#input", ChatInput).load_text("/cancel")
            await pilot.press("enter")

            assert len(canceler.calls) == 1

    asyncio.run(run_test())


def test_textual_cancel_not_found_shows_error_and_allows_next_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        canceler = RecordingCanceler(
            {"status": "not_found", "session_id": "session-1", "trace_id": "trace-1"}
        )
        app = OrangeTuiApp(connector_factory=connector, canceler=canceler)

        async with app.run_test() as pilot:
            await pilot.press("f", "i", "r", "s", "t")
            await pilot.press("enter")
            app._sync_session_state({"type": "chat.started", "session_id": "session-1"})
            await pilot.press("escape")

            assert not app._chat_pending
            assert not app._cancel_pending

            await pilot.press("s", "e", "c", "o", "n", "d")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "first",
                "second",
            ]
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> cancel failed: not_found for session session-1" in transcript_text

    asyncio.run(run_test())


def test_textual_cancel_exception_shows_error_and_allows_next_input() -> None:
    async def failing_canceler(gateway_url: str, **payload: object) -> dict[str, object]:  # noqa: ARG001
        raise RuntimeError("gateway unavailable")

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector, canceler=failing_canceler)

        async with app.run_test() as pilot:
            await pilot.press("f", "i", "r", "s", "t")
            await pilot.press("enter")
            await pilot.press("escape")
            await pilot.press("s", "e", "c", "o", "n", "d")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "first",
                "second",
            ]
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> cancel failed: gateway unavailable" in transcript_text

    asyncio.run(run_test())


def test_textual_done_clears_pending_submit_state() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("f", "i", "r", "s", "t")
            await pilot.press("enter")
            app._render_gateway_text("chat.done", "orange> ok")
            await pilot.press("s", "e", "c", "o", "n", "d")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "first",
                "second",
            ]

    asyncio.run(run_test())


def test_textual_gateway_events_update_session_and_clear_cancel_state() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._chat_pending = True
            app._cancel_pending = True
            app._sync_session_state({"type": "session.created", "session_id": "session-1"})
            app._sync_session_state({"type": "chat.started", "session_id": "session-2"})
            app._render_gateway_text("chat.canceled", "orange> canceled")

            assert app._current_session_id == "session-2"
            assert not app._chat_pending
            assert not app._cancel_pending
            assert any(
                str(widget.content) == "orange> canceled"
                for widget in app.query(Static)
            )

    asyncio.run(run_test())


def test_textual_notice_clears_cancel_pending_without_error_message() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._chat_pending = True
            app._cancel_pending = True
            app._active_chat_session_id = "session-1"
            app._render_gateway_text(
                "chat.notice",
                "orange> 回答已完成，无需取消。",
            )

            assert not app._chat_pending
            assert not app._cancel_pending
            assert app._active_chat_session_id is None
            assert any(
                str(widget.content) == "orange> 回答已完成，无需取消。"
                and widget.has_class("system-message")
                for widget in app.query(Static)
            )
            assert not any(
                str(widget.content) == "orange> 回答已完成，无需取消。"
                and widget.has_class("error-message")
                for widget in app.query(Static)
            )

    asyncio.run(run_test())


def test_textual_shift_enter_adds_newline_in_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "shift+enter", "t", "h", "e", "r", "e")

            assert app.query_one("#input", ChatInput).text == "hi\nthere"
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT + 1
            )
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_alt_enter_adds_newline_in_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "alt+enter", "t", "h", "e", "r", "e")

            assert app.query_one("#input", ChatInput).text == "hi\nthere"
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT + 1
            )
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_meta_enter_adds_newline_in_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "meta+enter", "t", "h", "e", "r", "e")

            assert app.query_one("#input", ChatInput).text == "hi\nthere"
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT + 1
            )
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_ctrl_j_adds_newline_in_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "ctrl+j", "t", "h", "e", "r", "e")

            assert app.query_one("#input", ChatInput).text == "hi\nthere"
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT + 1
            )
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_shift_carriage_return_adds_newline_in_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text("hi")
            chat_input.move_cursor((0, 2))
            await chat_input._on_key(events.Key("shift+\r", "\r"))
            chat_input.insert("there")

            assert chat_input.text == "hi\nthere"
            assert chat_input.styles.height.value == ChatInput.MIN_VISUAL_HEIGHT + 1
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_raw_carriage_return_key_adds_newline_in_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text("hi")
            chat_input.move_cursor((0, 2))
            await chat_input._on_key(events.Key("\r", "\r"))
            chat_input.insert("there")

            assert chat_input.text == "hi\nthere"
            assert chat_input.styles.height.value == ChatInput.MIN_VISUAL_HEIGHT + 1
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_enter_key_with_carriage_return_character_still_sends() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text("hello")
            await chat_input._on_key(events.Key("enter", "\r"))
            await pilot.pause()

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "hello"
            ]
            assert chat_input.text == ""
            assert chat_input.styles.height.value == ChatInput.MIN_VISUAL_HEIGHT

    asyncio.run(run_test())


def test_textual_input_height_caps_at_six_text_lines() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text("1\n2\n3\n4\n5\n6\n7")

            assert chat_input.styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT + ChatInput.MAX_TEXT_LINES - 1
            )

    asyncio.run(run_test())


def test_textual_input_shrinks_when_lines_are_deleted() -> None:
    """Deleting newlines shrinks the input back, not only growing on insert."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            chat_input = app.query_one("#input", ChatInput)
            chat_input.load_text("a\nb\nc\nd")
            await pilot.pause()

            assert chat_input.styles.height.value == ChatInput.MIN_VISUAL_HEIGHT + 3

            # Remove the trailing three lines, leaving a single line of text.
            chat_input.delete((0, 1), (3, 1))
            await pilot.pause()

            assert chat_input.text == "a"
            assert chat_input.styles.height.value == ChatInput.MIN_VISUAL_HEIGHT

    asyncio.run(run_test())


def test_textual_input_grows_for_soft_wrapped_long_line() -> None:
    """A long single line with no manual newline still grows the input height."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test(size=(40, 24)) as pilot:
            chat_input = app.query_one("#input", ChatInput)
            # No "\n", but long enough to wrap several visual lines at width 40.
            chat_input.load_text("x" * 200)
            await pilot.pause()

            # Soft-wrapped content must push height above the single-line minimum.
            assert chat_input.styles.height.value > ChatInput.MIN_VISUAL_HEIGHT
            # And still respect the cap.
            assert chat_input.styles.height.value <= (
                ChatInput.MIN_VISUAL_HEIGHT + ChatInput.MAX_TEXT_LINES - 1
            )

    asyncio.run(run_test())


def test_textual_ctrl_enter_remains_send_alias() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("ctrl+enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == ["hello"]
            assert app.query_one("#input", ChatInput).text == ""
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT
            )

    asyncio.run(run_test())


def test_textual_multiline_send_resets_input_height() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "shift+enter", "t", "h", "e", "r", "e")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "hi\nthere"
            ]
            assert app.query_one("#input", ChatInput).text == ""
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT
            )

    asyncio.run(run_test())


def test_textual_status_omits_input_shortcut_hint() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            status = str(app.query_one("#status", Static).content)

            assert "status:" in status
            assert status.startswith(f"user: {TEST_DEVICE_USER_ID}")
            assert "Enter: send" not in status
            assert "Ctrl+J" not in status

    asyncio.run(run_test())


def test_textual_input_hint_shows_shortcuts_below_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            input_row = app.query_one("#input-row")
            input_hint = app.query_one("#input-hint", Static)
            hint_text = str(input_hint.content)

            assert "Ctrl+J" in hint_text
            assert "粘贴路径发送或 /attach <path>" in hint_text
            assert "Esc" in hint_text
            assert "/cancel" in hint_text
            assert input_hint.parent is input_row.parent
            assert input_row.parent.children.index(input_hint) == (
                input_row.parent.children.index(input_row) + 1
            )
            assert input_hint.styles.margin.left == 3

    asyncio.run(run_test())


def test_textual_status_redacts_user_id_key_shape() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(
            config=TuiConfig(default_user_id="tvly-dev-test-secret"),
            connector_factory=connector,
        )

        async with app.run_test():
            status = str(app.query_one("#status", Static).content)

            assert "user: [redacted]" in status
            assert "tvly-dev-test-secret" not in status

    asyncio.run(run_test())


def test_textual_input_prompt_uses_compact_layout() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            input_label = app.query_one("#input-label", Static)
            chat_input = app.query_one("#input", ChatInput)

            assert str(input_label.content) == ">"
            assert input_label.styles.width.value == 2
            assert chat_input.styles.margin.right == 1

    asyncio.run(run_test())


def test_textual_welcome_message_renders_without_sending_to_gateway(monkeypatch) -> None:  # noqa: ANN001
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        welcome_message = WELCOME_MESSAGES[0]
        monkeypatch.setattr(
            "orange_channel.tui.app.random.choice",
            lambda messages: welcome_message,
        )
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.pause()

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            welcome_widgets = [
                widget
                for widget in app.query(Static)
                if str(widget.content) == f"orange> {welcome_message}"
            ]

            assert websocket.sent == []
            assert welcome_message in WELCOME_MESSAGES
            assert welcome_widgets
            assert all(widget.has_class("agent-message") for widget in welcome_widgets)
            assert f"user> {welcome_message}" not in transcript_text

    asyncio.run(run_test())


def test_textual_startup_logo_is_first_transcript_message(monkeypatch) -> None:  # noqa: ANN001
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        welcome_message = WELCOME_MESSAGES[0]
        monkeypatch.setattr(
            "orange_channel.tui.app.random.choice",
            lambda messages: welcome_message,
        )
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.pause()

            transcript = app.query_one("#transcript")
            messages = [
                widget
                for widget in transcript.query(Static)
                if widget.has_class("message")
            ]
            await wait_until(lambda: str(messages[0].content) == STARTUP_LOGO)
            message_text = [str(widget.content) for widget in messages]

            assert message_text[:3] == [
                STARTUP_LOGO,
                "connected ws://127.0.0.1:8080/v1/ws",
                f"orange> {welcome_message}",
            ]
            assert "[ORANGE-CHANNEL-TUI]" in message_text[0]
            assert messages[0].has_class("system-message")
            assert messages[0].has_class("logo-message")
            assert websocket.sent == []

    asyncio.run(run_test())


def test_textual_startup_logo_reveal_frame_preserves_layout() -> None:
    app = OrangeTuiApp()
    initial_frame = app._format_startup_logo_frame(0)
    partial_frame = app._format_startup_logo_frame(16)
    complete_frame = app._format_startup_logo_frame(len(STARTUP_LOGO))

    assert str(initial_frame) == "".join(
        " " if character != "\n" else "\n" for character in STARTUP_LOGO
    )
    assert str(partial_frame)[:16] == STARTUP_LOGO[:16]
    assert str(partial_frame)[16:] == "".join(
        " " if character != "\n" else "\n" for character in STARTUP_LOGO[16:]
    )
    assert str(complete_frame) == STARTUP_LOGO
    assert partial_frame.spans


def test_textual_reconnects_after_connected_websocket_disconnects() -> None:
    async def run_test() -> None:
        first = ScriptedWebSocket([ConnectionError("gateway restarted")])
        second = HoldingWebSocket()
        connector = SequenceConnectorFactory([first, second])
        app = OrangeTuiApp(
            config=TuiConfig(gateway_retry_interval_seconds=0.01),
            connector_factory=connector,
        )

        async with app.run_test():
            await wait_until(lambda: len(connector.urls) >= 2)
            await wait_until(lambda: app.websocket is second and app.connected)

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert connector.urls == [
                "ws://127.0.0.1:8080/v1/ws",
                "ws://127.0.0.1:8080/v1/ws",
            ]
            assert "error> connection error: gateway restarted" in transcript_text
            assert "reconnecting in 0.01s..." in transcript_text
            assert transcript_text.count("connected ws://127.0.0.1:8080/v1/ws") == 2

    asyncio.run(run_test())


def test_textual_reconnects_after_initial_connection_failure() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = SequenceConnectorFactory([ConnectionError("gateway unavailable"), websocket])
        app = OrangeTuiApp(
            config=TuiConfig(gateway_retry_interval_seconds=0.01),
            connector_factory=connector,
        )

        async with app.run_test():
            await wait_until(lambda: len(connector.urls) >= 2)
            await wait_until(lambda: app.websocket is websocket and app.connected)

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> connection error: gateway unavailable" in transcript_text
            assert "reconnecting in 0.01s..." in transcript_text
            assert "connected ws://127.0.0.1:8080/v1/ws" in transcript_text
            assert "status: connected" in str(app.query_one("#status", Static).content)

    asyncio.run(run_test())


def test_textual_exits_after_gateway_retry_attempts_exhausted() -> None:
    async def run_test() -> None:
        connector = SequenceConnectorFactory(
            [
                ConnectionError("gateway unavailable 1"),
                ConnectionError("gateway unavailable 2"),
                ConnectionError("gateway unavailable 3"),
            ]
        )
        app = OrangeTuiApp(
            config=TuiConfig(
                gateway_retry_attempts=2,
                gateway_retry_interval_seconds=0.01,
            ),
            connector_factory=connector,
        )

        async with app.run_test():
            await wait_until(lambda: app._connection_task is not None)
            await wait_until(lambda: app._connection_task.done())

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert len(connector.urls) == 3
            assert "error> connection error: gateway unavailable 1" in transcript_text
            assert "error> connection error: gateway unavailable 2" in transcript_text
            assert "error> connection error: gateway unavailable 3" in transcript_text
            assert "reconnecting in 0.01s..." in transcript_text
            assert "error> gateway connection failed after 2 retry attempts; exiting" in (
                transcript_text
            )

    asyncio.run(run_test())


def test_textual_disconnect_while_pending_clears_state_without_resending() -> None:
    async def run_test() -> None:
        first = ControlledWebSocket()
        second = HoldingWebSocket()
        connector = SequenceConnectorFactory([first, second])
        app = OrangeTuiApp(
            config=TuiConfig(gateway_retry_interval_seconds=0.01),
            connector_factory=connector,
        )

        async with app.run_test() as pilot:
            await wait_until(lambda: app.websocket is first and app.connected)
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")
            await first.push({"type": "chat.started", "session_id": "default"})
            await wait_until(lambda: app._thinking_message is not None)
            await first.fail(ConnectionError("stream lost"))
            await wait_until(lambda: len(connector.urls) >= 2)
            await wait_until(lambda: app.websocket is second and app.connected)

            transcript_items = [str(widget.content) for widget in app.query(Static)]
            transcript_text = "\n".join(transcript_items)
            assert [json.loads(message)["content"] for message in first.sent] == ["hello"]
            assert second.sent == []
            assert not app._chat_pending
            assert not app._cancel_pending
            assert app._agent_message is None
            assert not app._agent_message_is_placeholder
            assert app._thinking_message is None
            assert not app._thinking_message_is_placeholder
            assert app._agent_content == ""
            assert not app._agent_active
            assert "正在努力思考中" not in transcript_text
            assert app._trace_status is None
            assert (
                "error> connection lost while agent was running; please resend if needed"
                in transcript_items
            )

    asyncio.run(run_test())


def test_textual_unmount_cancels_reconnect_sleep_without_cancelled_error() -> None:
    async def run_test() -> None:
        connector = SequenceConnectorFactory([ConnectionError("gateway unavailable")])
        app = OrangeTuiApp(
            config=TuiConfig(gateway_retry_interval_seconds=60.0),
            connector_factory=connector,
        )

        async with app.run_test():
            await wait_until(lambda: len(connector.urls) == 1)
            await wait_until(
                lambda: "reconnecting in 60s..."
                in "\n".join(str(widget.content) for widget in app.query(Static))
            )

        assert app._connection_task is not None
        assert app._connection_task.done()
        assert app._connection_task.cancelled()

    asyncio.run(run_test())


def test_terminal_repl_retries_gateway_connection_until_attempts_exhausted(
    monkeypatch,
    capsys,
) -> None:  # noqa: ANN001
    """Verify the legacy terminal path uses the same bounded retry policy."""

    async def no_sleep(delay: float) -> None:
        """Avoid delaying terminal retry tests."""

        sleep_calls.append(delay)

    class FailingConnector:
        async def __aenter__(self) -> object:
            """Raise a deterministic connection failure for every attempt."""

            raise ConnectionError("gateway unavailable")

        async def __aexit__(self, *args) -> None:  # noqa: ANN002
            """Exit the fake connector without suppressing exceptions."""

            return None

    def connector_factory(*args, **kwargs) -> FailingConnector:  # noqa: ANN002, ANN003
        """Record each terminal connector attempt."""

        connector_calls.append((args, kwargs))
        return FailingConnector()

    connector_calls = []
    sleep_calls = []
    monkeypatch.setattr("orange_channel.tui.app.asyncio.sleep", no_sleep)
    app = TerminalReplApp(
        config=TuiConfig(
            gateway_retry_attempts=2,
            gateway_retry_interval_seconds=0.01,
        )
    )

    asyncio.run(
        app._run_async(
            "http://127.0.0.1:8080",
            "ws://127.0.0.1:8080/v1/ws",
            connector_factory,
        )
    )

    output = capsys.readouterr().out
    assert len(connector_calls) == 3
    assert sleep_calls == [0.01, 0.01]
    assert output.count("error> connection error: gateway unavailable") == 3
    assert "error> gateway connection failed after 2 retry attempts; exiting" in output


def test_textual_disconnected_submit_is_not_sent_and_keeps_input() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.connected)
            app.websocket = None
            app.connected = False
            app._update_status()

            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")

            assert websocket.sent == []
            assert app.query_one("#input", ChatInput).text == "hello"
            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "error> not connected to gateway" in transcript_text

    asyncio.run(run_test())


def test_textual_completed_orange_turn_adds_divider() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.delta", "orange> ok")
            app._render_gateway_text("chat.done", "orange> ok")

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            dividers = [
                str(widget.content)
                for widget in app.query(Static)
                if widget.has_class("turn-divider")
            ]

            assert "orange> ok" in transcript_text
            assert len(dividers) == 1
            assert re.fullmatch(r"----- \d{2}:\d{2} complete -+", dividers[0])

    asyncio.run(run_test())


def test_textual_completed_turn_divider_stays_after_completed_orange_message() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.delta", "orange> first")
            app._append_message("user> second", "user-message")
            app._render_gateway_text("chat.done", "orange> first")

            turn_contents = {"orange> first", "user> second"}
            transcript_items = []
            for widget in app.query(Static):
                content = str(widget.content)
                is_matching_divider = widget.has_class(
                    "turn-divider"
                ) and re.fullmatch(r"----- \d{2}:\d{2} complete -+", content)
                if content in turn_contents or is_matching_divider:
                    transcript_items.append(content)

            assert transcript_items == [
                "orange> first",
                transcript_items[1],
                "user> second",
            ]
            assert re.fullmatch(r"----- \d{2}:\d{2} complete -+", transcript_items[1])

    asyncio.run(run_test())


def test_textual_scheduled_task_completion_preserves_active_chat_stream() -> None:
    """Verify scheduler notifications do not clear the in-flight assistant response."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text(
                "chat.delta",
                "orange> hello",
                delta="hello",
            )
            app._render_gateway_text(
                "scheduled_task.completed",
                "orange> 该喝水啦",
            )
            app._render_gateway_text(
                "chat.delta",
                "orange> hello world",
                delta=" world",
            )
            app._render_gateway_text("chat.done", "orange> hello world")

            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "orange> hello world" in transcript_items
            assert "orange> 该喝水啦" in transcript_items
            assert app._agent_message is None
            assert app._thinking_message is None

    asyncio.run(run_test())


def test_textual_keeps_only_last_five_completed_chat_turns() -> None:
    """Six completed ordinary chat turns leave only turns two through six visible."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.connected)
            for index in range(1, 7):
                app.query_one("#input", ChatInput).load_text(f"turn {index}")
                await app.submit_current_input()
                app._render_gateway_text("chat.started", "orange> ")
                app._render_gateway_text("chat.delta", f"orange> answer {index}")
                app._render_gateway_text("chat.done", f"orange> answer {index}")
            await pilot.pause()

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            dividers = [
                widget for widget in app.query(Static) if widget.has_class("turn-divider")
            ]

            assert "user> turn 1" not in transcript_text
            assert "orange> answer 1" not in transcript_text
            for index in range(2, 7):
                assert f"user> turn {index}" in transcript_text
                assert f"orange> answer {index}" in transcript_text
            assert len(dividers) == 5

    asyncio.run(run_test())


def test_textual_does_not_prune_sixth_turn_until_terminal_event() -> None:
    """An in-flight sixth chat turn is kept visible until it reaches a terminal event."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.connected)
            for index in range(1, 6):
                app.query_one("#input", ChatInput).load_text(f"turn {index}")
                await app.submit_current_input()
                app._render_gateway_text("chat.delta", f"orange> answer {index}")
                app._render_gateway_text("chat.done", f"orange> answer {index}")

            app.query_one("#input", ChatInput).load_text("turn 6")
            await app.submit_current_input()
            app._render_gateway_text("chat.started", "orange> ")
            await pilot.pause()

            in_flight_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "user> turn 1" in in_flight_text
            assert "user> turn 6" in in_flight_text

            app._render_gateway_text("chat.delta", "orange> answer 6")
            app._render_gateway_text("chat.done", "orange> answer 6")
            await pilot.pause()

            completed_text = "\n".join(str(widget.content) for widget in app.query(Static))
            assert "user> turn 1" not in completed_text
            assert "orange> answer 1" not in completed_text
            assert "user> turn 6" in completed_text
            assert "orange> answer 6" in completed_text

    asyncio.run(run_test())


def test_textual_chat_turn_pruning_preserves_local_system_messages() -> None:
    """Connection, welcome, and local command output stay outside chat turn pruning."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.connected)
            app.query_one("#input", ChatInput).load_text("/status")
            await app.submit_current_input()

            for index in range(1, 7):
                app.query_one("#input", ChatInput).load_text(f"turn {index}")
                await app.submit_current_input()
                app._render_gateway_text("chat.delta", f"orange> answer {index}")
                app._render_gateway_text("chat.done", f"orange> answer {index}")
            await pilot.pause()

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))

            assert "connected ws://127.0.0.1:8080/v1/ws" in transcript_text
            assert "gateway: http://127.0.0.1:8080" in transcript_text
            assert any(message in transcript_text for message in WELCOME_MESSAGES)
            assert "user> turn 1" not in transcript_text
            assert "user> turn 2" in transcript_text

    asyncio.run(run_test())


def test_textual_clear_resets_visible_chat_turn_tracking() -> None:
    """After /clear, later completed turns are counted from the empty transcript."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.connected)
            for index in range(1, 6):
                app.query_one("#input", ChatInput).load_text(f"before {index}")
                await app.submit_current_input()
                app._render_gateway_text("chat.delta", f"orange> before answer {index}")
                app._render_gateway_text("chat.done", f"orange> before answer {index}")

            app.query_one("#input", ChatInput).load_text("/clear")
            await app.submit_current_input()

            for index in range(1, 6):
                app.query_one("#input", ChatInput).load_text(f"after {index}")
                await app.submit_current_input()
                app._render_gateway_text("chat.delta", f"orange> after answer {index}")
                app._render_gateway_text("chat.done", f"orange> after answer {index}")
            await pilot.pause()

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))

            assert "before 1" not in transcript_text
            for index in range(1, 6):
                assert f"user> after {index}" in transcript_text
                assert f"orange> after answer {index}" in transcript_text

    asyncio.run(run_test())


def test_textual_trace_updates_status_and_thinking_message() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.trace", "progress> 正在调用工具: lookup")

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "正在调用工具: lookup" in status
            assert "progress> 正在调用工具: lookup" in transcript_items
            assert "orange> 正在调用工具: lookup" not in transcript_items
            assert app._agent_content == ""

    asyncio.run(run_test())


def test_textual_memory_search_trace_updates_single_thinking_message() -> None:
    """Progress trace events overwrite one row instead of stacking transcript widgets."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.trace", "progress> 正在检索历史记忆...")
            app._render_gateway_text(
                "chat.trace",
                "progress> 历史记忆检索完成，找到 2 条相关记忆",
            )

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            # Status bar still shows only the latest trace line.
            assert "历史记忆检索完成，找到 2 条相关记忆" in status
            assert "progress> 正在检索历史记忆..." not in transcript_items
            assert "progress> 历史记忆检索完成，找到 2 条相关记忆" in transcript_items
            assert transcript_items.count("progress> 历史记忆检索完成，找到 2 条相关记忆") == 1

    asyncio.run(run_test())


def test_textual_plan_update_trace_renders_todo_lines() -> None:
    """Plan update traces render the DeepAgents todo snapshot in the thinking row."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)
        payload = {
            "type": "chat.trace",
            "kind": "plan_update",
            "message": "执行计划更新：进行中：Inspect files",
            "group": "plan",
            "todos": [
                {"content": "Inspect files", "status": "in_progress"},
                {"content": "Patch tests", "status": "pending"},
            ],
        }

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            text = format_trace_progress(payload)
            assert text is not None
            app._render_gateway_text("chat.trace", text, payload=payload)

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "执行计划更新：进行中：Inspect files" in status
            assert any("plan> [in_progress] Inspect files" in item for item in transcript_items)
            assert any("plan> [pending] Patch tests" in item for item in transcript_items)

    asyncio.run(run_test())


def test_textual_multiple_traces_fuse_into_single_thinking_message() -> None:
    """Repeated public traces overwrite the same single thinking row."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.trace", "progress> first")
            app._render_gateway_text("chat.trace", "progress> second")

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "second" in status
            assert "first" not in status
            assert "progress> first" not in transcript_items
            assert "progress> second" in transcript_items
            assert transcript_items.count("progress> second") == 1

    asyncio.run(run_test())


def test_textual_reasoning_and_trace_fuse_in_arrival_order() -> None:
    """Model reasoning and execution progress share one progress row."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.reasoning", "let me think")
            app._render_gateway_text("chat.trace", "progress> calling tool")
            app._render_gateway_text("chat.reasoning", "almost there")

            transcript_items = [str(widget.content) for widget in app.query(Static)]
            assert "progress> let me think" not in transcript_items
            assert "progress> calling tool" not in transcript_items
            assert "progress> almost there" in transcript_items
            assert transcript_items.count("progress> almost there") == 1

    asyncio.run(run_test())


def test_textual_waiting_trace_updates_status_without_transcript_messages() -> None:
    """Waiting trace events update one status line without adding transcript widgets."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.trace", "progress> 正在等待模型响应...")
            app._render_gateway_text("chat.trace", "progress> 正在等待模型响应...")

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "正在等待模型响应..." in status
            assert transcript_items.count("progress> 正在等待模型响应...") == 0

    asyncio.run(run_test())


def test_textual_started_creates_single_thinking_placeholder() -> None:
    """Repeated start events update one thinking placeholder instead of appending rows."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> 正在等待模型响应...")
            app._render_gateway_text("chat.started", "orange> 正在等待模型响应...")
            app._render_gateway_text("chat.started", "orange> 正在等待模型响应...")

            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert transcript_items.count("progress> 正在努力思考中...") == 1
            assert "orange> 正在努力思考中..." not in transcript_items
            assert "orange> 正在等待模型响应..." not in transcript_items

    asyncio.run(run_test())


def test_textual_delta_removes_thinking_placeholder() -> None:
    """The first delta hides progress because final assistant output is visible."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            app._render_gateway_text("chat.started", "orange> 正在等待模型响应...")
            app._render_gateway_text("chat.started", "orange> 正在等待模型响应...")
            app._render_gateway_text("chat.delta", "orange> answer")
            await pilot.pause()

            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "progress> 正在努力思考中..." not in transcript_items
            assert "orange> 正在努力思考中..." not in transcript_items
            assert transcript_items.count("orange> answer") == 1
            assert app._thinking_message is None
            assert not app._thinking_message_is_placeholder

    asyncio.run(run_test())


def test_textual_trace_before_delta_orders_thinking_answer_and_divider() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.trace", "progress> planning")
            app._render_gateway_text("chat.delta", "orange> answer")
            app._render_gateway_text("chat.done", "orange> answer")
            await pilot.pause()

            relevant_items = []
            for widget in app.query(Static):
                content = str(widget.content)
                if content in {"progress> planning", "orange> answer"} or widget.has_class(
                    "turn-divider"
                ):
                    relevant_items.append(content)

            assert relevant_items == [
                "orange> answer",
                relevant_items[1],
            ]
            assert re.fullmatch(r"----- \d{2}:\d{2} complete -+", relevant_items[1])

    asyncio.run(run_test())


def test_textual_trace_after_delta_does_not_restore_progress() -> None:
    """Progress arriving after final output starts stays hidden."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.delta", "orange> answer")
            app._render_gateway_text("chat.trace", "progress> late planning")
            app._render_gateway_text("chat.done", "orange> answer")

            relevant_items = []
            for widget in app.query(Static):
                content = str(widget.content)
                if (
                    content in {"progress> late planning", "orange> answer"}
                    or widget.has_class("turn-divider")
                ):
                    relevant_items.append(content)

            assert relevant_items == [
                "orange> answer",
                relevant_items[1],
            ]
            assert re.fullmatch(r"----- \d{2}:\d{2} complete -+", relevant_items[1])

    asyncio.run(run_test())


def test_textual_gateway_trace_persists_after_delta_without_merging() -> None:
    """Completed turns hide the progress row and keep only the answer plus divider."""

    async def run_test() -> None:
        websocket = ScriptedWebSocket(
            [
                {"type": "chat.started", "session_id": "default", "trace_id": "trace-1"},
                {
                    "type": "chat.trace",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "kind": "tool_start",
                    "message": "正在调用工具: lookup",
                },
                {
                    "type": "chat.delta",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "content": "answer",
                },
                {"type": "chat.done", "session_id": "default", "trace_id": "trace-1"},
            ]
        )
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: not app._chat_pending and websocket.recv_results == [])
            await pilot.pause()

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "正在调用工具: lookup" not in status
            assert "progress> 正在调用工具: lookup" not in transcript_items
            assert "orange> answer" in transcript_items
            assert "orange> progress> 正在调用工具: lookupanswer" not in transcript_items

    asyncio.run(run_test())


def test_textual_gateway_delta_hides_progress_before_done() -> None:
    """Final output start removes progress and ignores later progress for the same trace."""

    async def run_test() -> None:
        websocket = ControlledWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.websocket is websocket and app.connected)
            await websocket.push(
                {"type": "chat.started", "session_id": "default", "trace_id": "trace-1"}
            )
            await websocket.push(
                {
                    "type": "chat.trace",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "kind": "planning",
                    "message": "正在核对当前任务契约",
                }
            )
            await wait_until(lambda: app._thinking_message is not None)

            await websocket.push(
                {
                    "type": "chat.delta",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "content": "最终回复",
                }
            )
            await wait_until(
                lambda: app._agent_message is not None
                and app._thinking_message is None
            )
            await websocket.push(
                {
                    "type": "chat.trace",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "kind": "planning",
                    "message": "后续进度",
                }
            )
            await websocket.push(
                {
                    "type": "chat.reasoning",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "content": "后续思考",
                }
            )
            await pilot.pause()

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "正在核对当前任务契约" not in status
            assert "后续进度" not in status
            assert "progress> 正在核对当前任务契约" not in transcript_items
            assert "progress> 后续进度" not in transcript_items
            assert "progress> 后续思考" not in transcript_items
            assert "orange> 最终回复" in transcript_items

    asyncio.run(run_test())


def test_textual_gateway_waiting_trace_updates_status_without_transcript_message() -> None:
    """Waiting trace events update status only and keep the placeholder row intact."""

    async def run_test() -> None:
        websocket = ScriptedWebSocket(
            [
                {"type": "chat.started", "session_id": "default", "trace_id": "trace-1"},
                {
                    "type": "chat.trace",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "kind": "waiting_for_model",
                    "message": "正在等待模型响应...",
                },
            ]
        )
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            await wait_until(lambda: websocket.recv_results == [])

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "正在等待模型响应..." in status
            assert transcript_items.count("progress> 正在努力思考中...") == 1
            assert "progress> 正在等待模型响应..." not in transcript_items

    asyncio.run(run_test())


def test_textual_gateway_ignores_trace_after_done_for_same_trace_id() -> None:
    """Late traces after completion do not re-open a hidden progress row."""

    async def run_test() -> None:
        websocket = ScriptedWebSocket(
            [
                {"type": "chat.started", "session_id": "default", "trace_id": "trace-1"},
                {
                    "type": "chat.delta",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "content": "answer",
                },
                {"type": "chat.done", "session_id": "default", "trace_id": "trace-1"},
                {
                    "type": "chat.trace",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "kind": "planning",
                    "message": "late progress",
                },
            ]
        )
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: not app._chat_pending and websocket.recv_results == [])
            await pilot.pause()

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "late progress" not in status
            assert "progress> late progress" not in transcript_items
            assert "orange> late progress" not in transcript_items
            assert "orange> answer" in transcript_items

    asyncio.run(run_test())


def test_textual_gateway_ignores_late_trace_without_trace_id_after_done() -> None:
    """Late traces without a trace id also stay hidden after completion."""

    async def run_test() -> None:
        websocket = ScriptedWebSocket(
            [
                {"type": "chat.started", "session_id": "default", "trace_id": "trace-1"},
                {
                    "type": "chat.delta",
                    "session_id": "default",
                    "trace_id": "trace-1",
                    "content": "answer",
                },
                {"type": "chat.done", "session_id": "default", "trace_id": "trace-1"},
                {
                    "type": "chat.trace",
                    "session_id": "default",
                    "kind": "planning",
                    "message": "late progress",
                },
            ]
        )
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: not app._chat_pending and websocket.recv_results == [])
            await pilot.pause()

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "late progress" not in status
            assert "progress> late progress" not in transcript_items
            assert "orange> late progress" not in transcript_items
            assert "orange> answer" in transcript_items

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("message_type", "text", "expected_text"),
    [
        ("chat.done", "orange> ", None),
        ("chat.error", "error> boom", "error> boom"),
        ("chat.canceled", "orange> canceled", "orange> canceled"),
        ("chat.ask", "orange? question", "orange? question"),
    ],
)
def test_textual_terminal_events_clear_waiting_placeholder(
    message_type: str, text: str, expected_text: str | None
) -> None:
    """Terminal events remove the active progress row and unresolved placeholders."""

    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            app._render_gateway_text("chat.started", "orange> 正在等待模型响应...")

            app._render_gateway_text("chat.trace", "progress> waiting")
            assert "waiting" in str(app.query_one("#status", Static).content)

            app._render_gateway_text(message_type, text)
            await pilot.pause()

            status = str(app.query_one("#status", Static).content)
            transcript_items = [str(widget.content) for widget in app.query(Static)]

            assert "waiting" not in status
            assert "progress> waiting" not in transcript_items
            assert "progress> 正在努力思考中..." not in transcript_items
            assert app._thinking_message is None
            assert not app._thinking_message_is_placeholder
            if expected_text is not None:
                assert expected_text in transcript_items

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("message_type", "text"),
    [
        ("chat.delta", "orange> answer"),
        ("chat.done", "orange> answer"),
        ("chat.error", "error> boom"),
        ("chat.ask", "orange? question"),
    ],
)
def test_textual_trace_status_clears_on_visible_chat_events(
    message_type: str, text: str
) -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.started", "orange> ")
            app._render_gateway_text("chat.trace", "progress> waiting")
            assert "waiting" in str(app.query_one("#status", Static).content)

            app._render_gateway_text(message_type, text)

            status = str(app.query_one("#status", Static).content)
            assert "waiting" not in status

    asyncio.run(run_test())


def test_textual_error_turn_adds_divider() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            app._render_gateway_text("chat.error", "error> boom")

            transcript_text = "\n".join(str(widget.content) for widget in app.query(Static))
            dividers = [
                str(widget.content)
                for widget in app.query(Static)
                if widget.has_class("turn-divider")
            ]

            assert "error> boom" in transcript_text
            assert len(dividers) == 1
            assert re.fullmatch(r"----- \d{2}:\d{2} complete -+", dividers[0])

    asyncio.run(run_test())


def test_textual_local_status_command_does_not_send_to_gateway() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            app.query_one("#input", ChatInput).load_text("/status")
            await pilot.press("enter")

            assert websocket.sent == []
            assert any(
                "gateway: http://127.0.0.1:8080" in str(widget.content)
                for widget in app.query(Static)
            )
            assert app.query_one("#input", ChatInput).styles.height.value == (
                ChatInput.MIN_VISUAL_HEIGHT
            )

    asyncio.run(run_test())


def test_textual_keys_command_shows_recent_key_events() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await pilot.press("a")
            app.query_one("#input", ChatInput).load_text("/keys")
            await pilot.press("enter")

            assert websocket.sent == []
            assert any(
                "key='a' character='a'" in str(widget.content)
                for widget in app.query(Static)
            )

    asyncio.run(run_test())


def test_textual_new_session_command_is_sent_to_gateway() -> None:
    async def run_test() -> None:
        websocket = HoldingWebSocket()
        connector = FakeConnector(websocket)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            app.query_one("#input", ChatInput).load_text("/new-session")
            await pilot.press("enter")

            assert [json.loads(message)["content"] for message in websocket.sent] == [
                "/new-session"
            ]

    asyncio.run(run_test())


def test_terminal_repl_sends_new_session_to_gateway() -> None:
    websocket = FakeWebSocket(
        [
            {"type": "session.created", "session_id": "new-session-1"},
        ]
    )
    inputs = iter(["/new-session", "/exit"])
    output = StringIO()

    def fake_input(prompt: str) -> str:  # noqa: ARG001
        return next(inputs)

    asyncio.run(
        run_terminal_repl(
            gateway_url="http://127.0.0.1:8080",
            websocket_url="ws://127.0.0.1:8080/v1/ws",
            websocket=websocket,
            user_id="user-1",
            input_func=fake_input,
            output=output,
        )
    )

    assert [json.loads(message)["content"] for message in websocket.sent] == ["/new-session"]
    assert output.getvalue() == (
        "connected ws://127.0.0.1:8080/v1/ws\n"
        "session> created new-session-1\n"
    )


def test_terminal_repl_continues_after_chat_error() -> None:
    websocket = FakeWebSocket(
        [
            {
                "type": "chat.error",
                "session_id": "default",
                "message": "服务暂时遇到问题，请稍后重试。",
            },
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "ok"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    inputs = iter(["first", "second", "/exit"])
    prompts: list[str] = []
    output = StringIO()

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(inputs)

    asyncio.run(
        run_terminal_repl(
            gateway_url="http://127.0.0.1:8080",
            websocket_url="ws://127.0.0.1:8080/v1/ws",
            websocket=websocket,
            user_id="user-1",
            input_func=fake_input,
            output=output,
        )
    )

    assert prompts == ["user> ", "user> ", "user> "]
    assert [json.loads(message)["content"] for message in websocket.sent] == ["first", "second"]
    assert {json.loads(message)["user_id"] for message in websocket.sent} == {"user-1"}
    assert output.getvalue() == (
        "connected ws://127.0.0.1:8080/v1/ws\n"
        "error> 服务暂时遇到问题，请稍后重试。\n"
        "orange> ok\n"
    )


def test_terminal_repl_replies_to_pending_interrupt_once() -> None:
    websocket = FakeWebSocket(
        [
            {
                "type": "chat.ask",
                "session_id": "default",
                "interrupt_id": "interrupt-1",
                "kind": "choice",
                "message": "Pick one",
                "options": ["A", "B"],
            },
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "ok"},
            {"type": "chat.done", "session_id": "default"},
            {"type": "chat.started", "session_id": "default"},
            {"type": "chat.delta", "session_id": "default", "content": "next"},
            {"type": "chat.done", "session_id": "default"},
        ]
    )
    inputs = iter(["first", "A", "next", "/exit"])
    output = StringIO()

    def fake_input(prompt: str) -> str:  # noqa: ARG001
        return next(inputs)

    asyncio.run(
        run_terminal_repl(
            gateway_url="http://127.0.0.1:8080",
            websocket_url="ws://127.0.0.1:8080/v1/ws",
            websocket=websocket,
            user_id="user-1",
            input_func=fake_input,
            output=output,
        )
    )

    sent_payloads = [json.loads(message) for message in websocket.sent]
    assert [payload["content"] for payload in sent_payloads] == ["first", "A", "next"]
    assert "reply_to_interrupt_id" not in sent_payloads[0]
    assert sent_payloads[1]["reply_to_interrupt_id"] == "interrupt-1"
    assert "reply_to_interrupt_id" not in sent_payloads[2]


def test_textual_choice_ask_renders_interactive_prompt_and_sends_selection() -> None:
    """A kind=choice ask shows an interactive chooser; Enter sends the highlighted option."""

    async def run_test() -> None:
        ws = ControlledWebSocket()
        connector = FakeConnector(ws)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.websocket is ws and app.connected)
            await ws.push(
                {
                    "type": "chat.ask",
                    "session_id": "default",
                    "message": "Pick one",
                    "kind": "choice",
                    "options": ["Alpha", "Bravo", "Charlie"],
                    "interrupt_id": "interrupt-1",
                }
            )
            await wait_until(lambda: app._active_choice_prompt is not None)

            # The interactive chooser widget is mounted in the transcript.
            assert isinstance(app.query_one(ChoicePrompt), ChoicePrompt)
            # Free-form input is disabled while the chooser is active.
            assert app.query_one("#input", ChatInput).disabled is True

            # Move highlight down to the second option, then confirm.
            await pilot.press("down")
            await pilot.press("enter")
            await wait_until(lambda: len(ws.sent) >= 1)

            sent = json.loads(ws.sent[0])
            assert sent["content"] == "Bravo"
            assert sent["reply_to_interrupt_id"] == "interrupt-1"
            # Chooser is dismissed and input re-enabled afterwards.
            assert app._active_choice_prompt is None
            assert app.query_one("#input", ChatInput).disabled is False

    asyncio.run(run_test())


def test_textual_choice_ask_number_key_selects_option() -> None:
    """Pressing a digit key directly selects and confirms that option."""

    async def run_test() -> None:
        ws = ControlledWebSocket()
        connector = FakeConnector(ws)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.websocket is ws and app.connected)
            await ws.push(
                {
                    "type": "chat.ask",
                    "session_id": "default",
                    "message": "Pick one",
                    "kind": "choice",
                    "options": ["Alpha", "Bravo", "Charlie"],
                    "interrupt_id": "interrupt-9",
                }
            )
            await wait_until(lambda: app._active_choice_prompt is not None)

            await pilot.press("3")
            await wait_until(lambda: len(ws.sent) >= 1)

            sent = json.loads(ws.sent[0])
            assert sent["content"] == "Charlie"
            assert sent["reply_to_interrupt_id"] == "interrupt-9"

    asyncio.run(run_test())


def test_textual_choice_ask_freeform_option_reopens_text_input() -> None:
    """Selecting the free-form option should wait for custom text instead of sending."""

    async def run_test() -> None:
        ws = ControlledWebSocket()
        connector = FakeConnector(ws)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test() as pilot:
            await wait_until(lambda: app.websocket is ws and app.connected)
            await ws.push(
                {
                    "type": "chat.ask",
                    "session_id": "default",
                    "message": "Pick one",
                    "kind": "choice",
                    "options": ["Alpha", FREEFORM_ASK_OPTION],
                    "interrupt_id": "interrupt-free",
                }
            )
            await wait_until(lambda: app._active_choice_prompt is not None)

            await pilot.press("2")
            await wait_until(lambda: app._active_choice_prompt is None)

            assert ws.sent == []
            assert app.pending_interrupt_id == "interrupt-free"
            assert app.query_one("#input", ChatInput).disabled is False

    asyncio.run(run_test())


def test_textual_freeform_ask_still_uses_text_input() -> None:
    """A non-choice ask does not mount the chooser and keeps the text input active."""

    async def run_test() -> None:
        ws = ControlledWebSocket()
        connector = FakeConnector(ws)
        app = OrangeTuiApp(connector_factory=connector)

        async with app.run_test():
            await wait_until(lambda: app.websocket is ws and app.connected)
            await ws.push(
                {
                    "type": "chat.ask",
                    "session_id": "default",
                    "message": "Please clarify",
                    "interrupt_id": "interrupt-2",
                }
            )
            await wait_until(lambda: app.pending_interrupt_id == "interrupt-2")

            assert app._active_choice_prompt is None
            assert app.query_one("#input", ChatInput).disabled is False

    asyncio.run(run_test())
