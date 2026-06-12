import asyncio
from logging import INFO

import pytest
from fastapi.testclient import TestClient
from orange_gateway import GatewayConfig, create_app
from orange_gateway.agent_client import AgentStreamError


def _without_trace(payload: dict[str, object]) -> dict[str, object]:
    """Return a payload copy without volatile trace metadata."""

    result = dict(payload)
    result.pop("trace_id", None)
    return result


def _assert_oc_trace_id(payload: dict[str, object]) -> None:
    """Assert a gateway payload contains a generated Orange Claw trace ID."""

    trace_id = payload.get("trace_id")
    assert isinstance(trace_id, str)
    assert trace_id.startswith("oc-")


def _receive_without_trace(websocket) -> dict[str, object]:  # noqa: ANN001
    """Receive a WebSocket JSON payload without volatile trace metadata."""

    return _without_trace(websocket.receive_json())


def _truncate_audit_text(value: str) -> str:
    if len(value) <= 300:
        return value
    return value[:150] + "\n\t ... \n\t" + value[-150:]


class RecordingSessionStore:
    def __init__(self) -> None:
        self.active_sessions: dict[str, str] = {}
        self.invalid_sessions: list[str] = []
        self.terminal_infos: list[dict[str, object]] = []
        self.new_session_id = "new-session-1"
        self.input_records: list[dict[str, object]] = []
        self.raise_on_create_input_record = False

    def ensure_active_session(
        self,
        *,
        user_id: str,
        requested_session_id: str,
        terminal_info: dict[str, object],
    ) -> str:
        self.terminal_infos.append(terminal_info)
        session_id = self.active_sessions.get(user_id)
        requested_session_id = requested_session_id.strip()
        should_reuse_active = not requested_session_id or requested_session_id == "default"
        if session_id is not None and (should_reuse_active or requested_session_id == session_id):
            return session_id
        if session_id is not None:
            self.invalid_sessions.append(session_id)
        session_id = requested_session_id if not should_reuse_active else "generated-1"
        self.active_sessions[user_id] = session_id
        return session_id

    def create_new_session(
        self,
        *,
        user_id: str,
        terminal_info: dict[str, object],
    ) -> str:
        self.terminal_infos.append(terminal_info)
        previous_session_id = self.active_sessions.get(user_id)
        if previous_session_id is not None:
            self.invalid_sessions.append(previous_session_id)
        self.active_sessions[user_id] = self.new_session_id
        return self.new_session_id

    def create_input_record(
        self,
        *,
        user_id: str,
        session_id: str,
        terminal_info: dict[str, object],
        input_text: str,
    ) -> str:
        if self.raise_on_create_input_record:
            raise RuntimeError("audit unavailable")
        input_id = f"input-{len(self.input_records) + 1}"
        self.input_records.append(
            {
                "input_id": input_id,
                "user_id": user_id,
                "session_id": session_id,
                "terminal_info": terminal_info,
                "input": _truncate_audit_text(input_text),
                "status": "queued",
                "result": "",
                "response_time_ms": None,
            }
        )
        return input_id

    def complete_input_record(
        self,
        *,
        input_id: str,
        result: str,
        response_time_ms: int,
    ) -> None:
        record = self._input_record(input_id)
        record.update(
            {
                "status": "succeeded",
                "result": _truncate_audit_text(result),
                "response_time_ms": response_time_ms,
            }
        )

    def fail_input_record(
        self,
        *,
        input_id: str,
        result: str,
        error_message: str,
        response_time_ms: int,
    ) -> None:
        record = self._input_record(input_id)
        record.update(
            {
                "status": "failed",
                "result": _truncate_audit_text(result),
                "error_message": _truncate_audit_text(error_message),
                "response_time_ms": response_time_ms,
            }
        )

    def cancel_input_record(
        self,
        *,
        input_id: str,
        result: str,
        response_time_ms: int,
    ) -> None:
        record = self._input_record(input_id)
        record.update(
            {
                "status": "canceled",
                "result": _truncate_audit_text(result),
                "response_time_ms": response_time_ms,
            }
        )

    def _input_record(self, input_id: str) -> dict[str, object]:
        for record in self.input_records:
            if record["input_id"] == input_id:
                return record
        raise AssertionError(f"Missing input record {input_id}.")


def test_health_endpoint() -> None:
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "orange-gateway"}


def test_capabilities_endpoint() -> None:
    client = TestClient(create_app())

    response = client.get("/v1/capabilities")

    assert response.status_code == 200
    assert response.json() == {
        "capabilities": [
            "health",
            "capabilities",
            "websocket",
            "agent-sse",
            "agent-cancel",
            "scheduled-tasks",
        ]
    }


def test_cancel_endpoint_proxies_to_agent() -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    async def fake_agent_canceler(agent_url, payload):  # noqa: ANN001
        calls.append((agent_url, payload))
        return {
            "status": "canceled",
            "session_id": "abc",
            "canceled_count": 2,
            "trace_id": "trace-1",
        }

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            agent_canceler=fake_agent_canceler,
        )
    )

    response = client.post(
        "/v1/chat/cancel",
        json={"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "canceled",
        "session_id": "abc",
        "canceled_count": 2,
        "trace_id": "trace-1",
    }
    assert calls == [
        (
            "http://agent.test/",
            {"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
        )
    ]


def test_websocket_chat_message_streams_agent_events() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):
        assert agent_url == "http://agent.test/"
        assert payload == {
            "session_id": "abc",
            "user_id": "user-1",
            "trace_id": "trace-1",
            "message": "hello",
            "source": "tui",
        }
        yield "delta", {"session_id": "abc", "trace_id": "trace-1", "content": "Echo: hello"}
        yield "done", {"session_id": "abc", "trace_id": "trace-1"}

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            agent_streamer=fake_agent_streamer,
            session_store=session_store,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-1",
            "session_id": "abc",
        }
        assert websocket.receive_json() == {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "abc",
            "content": "Echo: hello",
        }
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-1",
            "session_id": "abc",
        }

    assert session_store.active_sessions == {"user-1": "abc"}
    assert session_store.input_records == [
        {
            "input_id": "input-1",
            "user_id": "user-1",
            "session_id": "abc",
            "terminal_info": {"source": "tui"},
            "input": "hello",
            "status": "succeeded",
            "result": "Echo: hello",
            "response_time_ms": session_store.input_records[0]["response_time_ms"],
        }
    ]
    assert isinstance(session_store.input_records[0]["response_time_ms"], int)


def test_websocket_maps_agent_canceled_event_and_cancels_audit() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {"session_id": "abc", "trace_id": "trace-1", "content": "partial"}
        yield "canceled", {"session_id": "abc", "trace_id": "trace-1"}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-1",
            "session_id": "abc",
        }
        assert websocket.receive_json() == {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "abc",
            "content": "partial",
        }
        assert websocket.receive_json() == {
            "type": "chat.canceled",
            "trace_id": "trace-1",
            "session_id": "abc",
        }

    assert session_store.input_records[0]["status"] == "canceled"
    assert session_store.input_records[0]["result"] == "partial"
    assert "error_message" not in session_store.input_records[0]


def test_websocket_chat_message_forwards_interrupt_reply_id() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        assert payload == {
            "session_id": "abc",
            "user_id": "user-1",
            "trace_id": "trace-1",
            "message": "A",
            "source": "tui",
            "reply_to_interrupt_id": "interrupt-1",
        }
        yield "done", {"session_id": "abc"}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "A",
                "source": "tui",
                "reply_to_interrupt_id": " interrupt-1 ",
            }
        )

        assert _receive_without_trace(websocket) == {"type": "chat.started", "session_id": "abc"}
        assert _receive_without_trace(websocket) == {"type": "chat.done", "session_id": "abc"}


def test_websocket_forwards_agent_ask_event() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {"session_id": "abc", "content": "before"}
        yield "ask", {
            "session_id": "abc",
            "interrupt_id": "interrupt-1",
            "kind": "choice",
            "message": "Pick one",
            "options": ["A", "B"],
        }
        yield "delta", {"session_id": "abc", "content": " after"}
        yield "done", {"session_id": "abc"}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert _receive_without_trace(websocket) == {"type": "chat.started", "session_id": "abc"}
        assert _receive_without_trace(websocket) == {
            "type": "chat.delta",
            "session_id": "abc",
            "content": "before",
        }
        assert _receive_without_trace(websocket) == {
            "type": "chat.ask",
            "session_id": "abc",
            "interrupt_id": "interrupt-1",
            "kind": "choice",
            "message": "Pick one",
            "options": ["A", "B"],
        }
        assert _receive_without_trace(websocket) == {
            "type": "chat.delta",
            "session_id": "abc",
            "content": " after",
        }
        assert _receive_without_trace(websocket) == {"type": "chat.done", "session_id": "abc"}

    assert session_store.input_records[0]["status"] == "succeeded"
    assert session_store.input_records[0]["result"] == "before after"


def test_websocket_forwards_agent_trace_without_auditing_result() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {"session_id": "abc", "content": "before"}
        yield "trace", {
            "session_id": "abc",
            "kind": "planning",
            "message": "1. Inspect files",
        }
        yield "delta", {"session_id": "abc", "content": " after"}
        yield "done", {"session_id": "abc"}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert _receive_without_trace(websocket) == {"type": "chat.started", "session_id": "abc"}
        assert _receive_without_trace(websocket) == {
            "type": "chat.delta",
            "session_id": "abc",
            "content": "before",
        }
        assert _receive_without_trace(websocket) == {
            "type": "chat.trace",
            "session_id": "abc",
            "kind": "planning",
            "message": "1. Inspect files",
        }
        assert _receive_without_trace(websocket) == {
            "type": "chat.delta",
            "session_id": "abc",
            "content": " after",
        }
        assert _receive_without_trace(websocket) == {"type": "chat.done", "session_id": "abc"}

    assert session_store.input_records[0]["status"] == "succeeded"
    assert session_store.input_records[0]["result"] == "before after"


def test_websocket_ignores_trace_after_terminal_agent_event() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {
            "session_id": payload["session_id"],
            "trace_id": payload["trace_id"],
            "content": "answer",
        }
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}
        yield "trace", {
            "session_id": payload["session_id"],
            "trace_id": payload["trace_id"],
            "kind": "planning",
            "message": "late progress",
        }

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "first",
                "source": "tui",
            }
        )

        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-1",
            "session_id": "abc",
        }
        assert websocket.receive_json() == {
            "type": "chat.delta",
            "trace_id": "trace-1",
            "session_id": "abc",
            "content": "answer",
        }
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-1",
            "session_id": "abc",
        }

        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-2",
                "content": "second",
                "source": "tui",
            }
        )
        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-2",
            "session_id": "abc",
        }
        assert websocket.receive_json() == {
            "type": "chat.delta",
            "trace_id": "trace-2",
            "session_id": "abc",
            "content": "answer",
        }
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-2",
            "session_id": "abc",
        }

    assert session_store.input_records[0]["status"] == "succeeded"
    assert session_store.input_records[0]["result"] == "answer"
    assert session_store.input_records[1]["status"] == "succeeded"
    assert session_store.input_records[1]["result"] == "answer"


def test_websocket_sends_wait_trace_while_agent_stream_is_quiet() -> None:
    session_store = RecordingSessionStore()

    async def quiet_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        await asyncio.sleep(0.015)
        yield "done", {"session_id": "abc", "trace_id": "trace-1"}

    client = TestClient(
        create_app(
            GatewayConfig(
                agent_url="http://agent.test",
                agent_wait_heartbeat_seconds=0.01,
            ),
            agent_streamer=quiet_agent_streamer,
            session_store=session_store,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-1",
            "session_id": "abc",
        }
        assert websocket.receive_json() == {
            "type": "chat.trace",
            "trace_id": "trace-1",
            "session_id": "abc",
            "kind": "waiting_for_model",
            "message": "正在等待模型响应...",
        }
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-1",
            "session_id": "abc",
        }


def test_websocket_first_default_message_creates_generated_session() -> None:
    session_store = RecordingSessionStore()
    seen_payloads = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        seen_payloads.append(payload)
        yield "done", {"session_id": payload["session_id"]}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "default",
                "user_id": "user-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert _receive_without_trace(websocket) == {
            "type": "chat.started",
            "session_id": "generated-1",
        }
        assert _receive_without_trace(websocket) == {
            "type": "chat.done",
            "session_id": "generated-1",
        }

    assert seen_payloads[0]["session_id"] == "generated-1"
    assert session_store.input_records[0]["session_id"] == "generated-1"


def test_websocket_reuses_current_active_session_for_later_default_messages() -> None:
    session_store = RecordingSessionStore()
    forwarded_session_ids = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        forwarded_session_ids.append(payload["session_id"])
        yield "done", {"session_id": payload["session_id"]}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "first",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "default",
                "user_id": "user-1",
                "content": "second",
                "source": "tui",
            }
        )
        assert _receive_without_trace(websocket) == {"type": "chat.started", "session_id": "abc"}
        assert _receive_without_trace(websocket) == {"type": "chat.done", "session_id": "abc"}

    assert forwarded_session_ids == ["abc", "abc"]


def test_websocket_switches_to_explicit_fresh_session_id() -> None:
    session_store = RecordingSessionStore()
    forwarded_session_ids = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        forwarded_session_ids.append(payload["session_id"])
        yield "done", {"session_id": payload["session_id"]}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "first",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "fresh-session",
                "user_id": "user-1",
                "content": "second",
                "source": "tui",
            }
        )
        assert _receive_without_trace(websocket) == {
            "type": "chat.started",
            "session_id": "fresh-session",
        }
        assert _receive_without_trace(websocket) == {
            "type": "chat.done",
            "session_id": "fresh-session",
        }

    assert forwarded_session_ids == ["abc", "fresh-session"]
    assert session_store.invalid_sessions == ["abc"]


def test_websocket_new_session_command_creates_session_without_agent_call() -> None:
    session_store = RecordingSessionStore()
    session_store.active_sessions["user-1"] = "abc"
    agent_called = False

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        nonlocal agent_called
        agent_called = True
        yield "done", {}  # pragma: no cover

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "/new-session",
                "source": "tui",
            }
        )

        assert _receive_without_trace(websocket) == {
            "type": "session.created",
            "session_id": "new-session-1",
            "user_id": "user-1",
        }

    assert not agent_called
    assert session_store.invalid_sessions == ["abc"]
    assert session_store.input_records[0]["status"] == "succeeded"
    assert session_store.input_records[0]["session_id"] == "new-session-1"
    assert session_store.input_records[0]["input"] == "/new-session"


def test_websocket_stores_terminal_info() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "done", {"session_id": payload["session_id"]}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "hello",
                "source": "tui",
                "terminal": {"client": "orange-tui", "platform": "test"},
            }
        )
        websocket.receive_json()
        websocket.receive_json()

    assert session_store.terminal_infos == [
        {
            "source": "tui",
            "terminal": {"client": "orange-tui", "platform": "test"},
        }
    ]


def test_websocket_chat_logs_input_and_output(caplog) -> None:  # noqa: ANN001
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {"session_id": "abc", "content": "Echo: hello"}
        yield "done", {"session_id": "abc"}

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            agent_streamer=fake_agent_streamer,
            session_store=session_store,
        )
    )

    with caplog.at_level(INFO, logger="orange_gateway"):
        with client.websocket_connect("/v1/ws") as websocket:
            websocket.send_json(
                {
                    "type": "chat.message",
                    "session_id": "abc",
                    "user_id": "user-1",
                    "content": "hello",
                    "source": "tui",
                }
            )
            websocket.receive_json()
            websocket.receive_json()
            websocket.receive_json()

    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "gateway.input.chat_message trace_id=")
    assert _logged(messages, "session_id=abc user_id=user-1 source=tui chars=5")
    assert _logged(messages, "gateway.agent.stream_start trace_id=")
    assert _logged(messages, "gateway.agent.first_event trace_id=")
    assert _logged(messages, "gateway.agent.first_delta trace_id=")
    assert _logged(messages, "gateway.output.done trace_id=")
    assert _logged(messages, "elapsed_ms=")


def test_websocket_returns_error_when_agent_stream_fails() -> None:
    session_store = RecordingSessionStore()

    async def failing_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        raise AgentStreamError("agent unavailable")
        yield "done", {}  # pragma: no cover

    client = TestClient(
        create_app(agent_streamer=failing_agent_streamer, session_store=session_store)
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert _receive_without_trace(websocket) == {"type": "chat.started", "session_id": "abc"}
        assert _receive_without_trace(websocket) == {
            "type": "chat.error",
            "session_id": "abc",
            "message": "agent unavailable",
        }

    assert session_store.input_records[0]["status"] == "failed"
    assert session_store.input_records[0]["error_message"] == "agent unavailable"


def test_websocket_replaces_empty_agent_error_message() -> None:
    session_store = RecordingSessionStore()

    async def empty_error_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "error", {"session_id": "abc", "message": ""}

    client = TestClient(
        create_app(agent_streamer=empty_error_agent_streamer, session_store=session_store)
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert _receive_without_trace(websocket) == {"type": "chat.started", "session_id": "abc"}
        assert _receive_without_trace(websocket) == {
            "type": "chat.error",
            "session_id": "abc",
            "message": "Agent error.",
        }

    assert session_store.input_records[0]["status"] == "failed"
    assert session_store.input_records[0]["error_message"] == "Agent error."


def test_websocket_preserves_agent_error_trace_id() -> None:
    session_store = RecordingSessionStore()

    async def trace_error_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "error", {
            "session_id": "abc",
            "trace_id": "agent-trace-1",
            "message": "agent unavailable",
        }

    client = TestClient(
        create_app(agent_streamer=trace_error_agent_streamer, session_store=session_store)
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "client-trace-1",
                "content": "hello",
                "source": "tui",
            }
        )

        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "client-trace-1",
            "session_id": "abc",
        }
        assert websocket.receive_json() == {
            "type": "chat.error",
            "trace_id": "agent-trace-1",
            "session_id": "abc",
            "message": "agent unavailable",
        }


def test_websocket_input_audit_create_failure_does_not_block_chat(caplog) -> None:  # noqa: ANN001
    session_store = RecordingSessionStore()
    session_store.raise_on_create_input_record = True

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {"session_id": "abc", "content": "ok"}
        yield "done", {"session_id": "abc"}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with caplog.at_level(INFO, logger="orange_gateway"):
        with client.websocket_connect("/v1/ws") as websocket:
            websocket.send_json(
                {
                    "type": "chat.message",
                    "session_id": "abc",
                    "user_id": "user-1",
                    "content": "hello",
                    "source": "tui",
                }
            )

            assert _receive_without_trace(websocket) == {
                "type": "chat.started",
                "session_id": "abc",
            }
            assert _receive_without_trace(websocket) == {
                "type": "chat.delta",
                "session_id": "abc",
                "content": "ok",
            }
            assert _receive_without_trace(websocket) == {"type": "chat.done", "session_id": "abc"}

    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "gateway.audit.create_failed session_id=abc")
    assert session_store.input_records == []


def test_websocket_audit_truncates_long_input_result_and_error() -> None:
    session_store = RecordingSessionStore()
    long_input = "i" * 151 + "j" * 151
    long_result = "r" * 151 + "s" * 151
    long_error = "e" * 151 + "f" * 151

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "delta", {"session_id": "abc", "content": long_result}
        yield "error", {"session_id": "abc", "message": long_error}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": long_input,
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        websocket.receive_json()

    record = session_store.input_records[0]
    assert record["input"] == "i" * 150 + "\n\t ... \n\t" + "j" * 150
    assert record["result"] == "r" * 150 + "\n\t ... \n\t" + "s" * 150
    assert record["error_message"] == "e" * 150 + "\n\t ... \n\t" + "f" * 150


@pytest.mark.parametrize(
    "user_id",
    [
        None,
        "",
        "   ",
        123,
    ],
)
def test_websocket_returns_error_and_skips_side_effects_when_user_id_invalid(
    user_id: object,
) -> None:
    session_store = RecordingSessionStore()
    agent_called = False

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        nonlocal agent_called
        agent_called = True
        yield "done", {}  # pragma: no cover

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        payload = {
            "type": "chat.message",
            "session_id": "abc",
            "content": "hello",
            "source": "tui",
        }
        if user_id is not None:
            payload["user_id"] = user_id

        websocket.send_json(payload)

        assert _receive_without_trace(websocket) == {
            "type": "chat.error",
            "session_id": "default",
            "message": "User ID must not be empty.",
        }

    assert not agent_called
    assert session_store.active_sessions == {}
    assert session_store.invalid_sessions == []
    assert session_store.terminal_infos == []


@pytest.mark.parametrize("user_id", [None, "", "   ", 123])
def test_websocket_new_session_rejects_invalid_user_id_without_creating_session(
    user_id: object,
) -> None:
    session_store = RecordingSessionStore()
    session_store.active_sessions["user-1"] = "abc"
    agent_called = False

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        nonlocal agent_called
        agent_called = True
        yield "done", {}  # pragma: no cover

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        payload = {
            "type": "chat.message",
            "session_id": "abc",
            "content": "/new-session",
            "source": "tui",
        }
        if user_id is not None:
            payload["user_id"] = user_id

        websocket.send_json(payload)

        assert _receive_without_trace(websocket) == {
            "type": "chat.error",
            "session_id": "default",
            "message": "User ID must not be empty.",
        }

    assert not agent_called
    assert session_store.active_sessions == {"user-1": "abc"}
    assert session_store.invalid_sessions == []
    assert session_store.terminal_infos == []


def _logged(messages: list[str], expected: str) -> bool:
    return any(expected in message for message in messages)
