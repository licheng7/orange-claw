import asyncio
import threading
import time
from logging import INFO

import pytest
from fastapi.testclient import TestClient
from orange_common.attachments import MAX_ATTACHMENT_BYTES, store_base64_attachment
from orange_gateway import GatewayConfig
from orange_gateway import create_app as _create_app
from orange_gateway.agent_client import AgentMemoryError, AgentStreamError
from orange_gateway.api.websocket.handler import _public_trace_payload as websocket_trace_payload
from orange_gateway.app import _log_scheduler_notification_task_done
from orange_gateway.channel import CanonicalInboundMessage
from orange_gateway.conversation.redis_queue import ConversationQueueFullError
from orange_gateway.conversation.worker import _public_trace_payload as worker_trace_payload
from orange_gateway.onboarding import ONBOARDING_STEPS, ask_payload, is_skippable_reply
from orange_gateway.scheduler_notifications import (
    RedisSchedulerNotificationListener,
    dispatch_scheduler_notification,
)
from orange_gateway.websocket_manager import ConnectionManager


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


async def _noop_identity_initializer(agent_url, payload):  # noqa: ANN001
    """Initialize no remote memory for Gateway tests that do not inspect this call."""

    return None


async def _identity_onboarding_normalizer(agent_url, payload):  # noqa: ANN001
    """Return onboarding data unchanged for tests that only need a successful cleanup."""

    return dict(payload["onboarding_data"])


def test_onboarding_questions_show_skip_hint_only_when_step_is_skippable() -> None:
    """Verify required steps omit skip hints while optional steps expose skip guidance."""

    for step in ONBOARDING_STEPS:
        payload = ask_payload(
            onboarding_id="onboarding:user-1",
            session_id="session-1",
            user_id="user-1",
            step=step,
        )
        if step.skippable:
            assert "skip" in str(payload["message"]).lower()
        else:
            assert "skip" not in str(payload["message"]).lower()


def test_onboarding_greeting_step_does_not_accept_skip() -> None:
    """Verify the required connectivity confirmation step cannot defer onboarding."""

    assert not is_skippable_reply("greeting", "/skip")
    assert is_skippable_reply("assistant_name", "/skip")


def _receive_without_trace(websocket) -> dict[str, object]:  # noqa: ANN001
    """Receive a WebSocket JSON payload without volatile trace metadata."""

    return _without_trace(websocket.receive_json())


def _truncate_audit_text(value: str) -> str:
    if len(value) <= 300:
        return value
    return value[:150] + "\n\t ... \n\t" + value[-150:]


class _NoopIngressProducer:
    """Default ingress producer fake used by gateway tests without explicit injection."""

    async def start(self) -> None:
        """Satisfy the app lifecycle contract."""

        return None

    async def send(self, topic=None, *, key, value):  # noqa: ANN001
        """Accept queued ingress without touching external Redis."""

        return None

    async def clear_session(self, conversation_key: str) -> dict[str, object]:
        """Accept invalidated-session cleanup without touching external Redis."""

        return {"conversation_key": conversation_key}

    async def stop(self) -> None:
        """Satisfy the app shutdown contract."""

        return None


_NOOP_INGRESS_PRODUCER = _NoopIngressProducer()


class RecordingCleanupIngressProducer(_NoopIngressProducer):
    """Ingress producer fake that records invalidated-session cleanup calls."""

    def __init__(self) -> None:
        """Initialize cleanup call storage and a sync wait handle for TestClient."""

        self.cleared_sessions: list[str] = []
        self.cleanup_event = threading.Event()

    async def clear_session(self, conversation_key: str) -> dict[str, object]:
        """Record one conversation key cleared by the new-session cleanup task."""

        self.cleared_sessions.append(conversation_key)
        self.cleanup_event.set()
        return {"conversation_key": conversation_key}


def create_app(*args, **kwargs):  # noqa: ANN001
    """Build a gateway app with a safe default ingress producer for tests."""

    kwargs.setdefault("channel_ingress_producer", _NOOP_INGRESS_PRODUCER)
    return _create_app(*args, **kwargs)


class RecordingSessionStore:
    def __init__(self) -> None:
        self.active_sessions: dict[str, str] = {}
        self.invalid_sessions: list[str] = []
        self.terminal_infos: list[dict[str, object]] = []
        self.new_session_id = "new-session-1"
        self.input_records: list[dict[str, object]] = []
        self.raise_on_create_input_record = False
        self.users: dict[str, dict[str, object]] = {}
        self.enable_onboarding_for_new_users = False
        self.session_documents: dict[str, dict[str, object]] = {}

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
    ) -> dict[str, object]:
        """Create a fake active session and report the previous active one."""

        self.terminal_infos.append(terminal_info)
        previous_session_id = self.active_sessions.get(user_id)
        if previous_session_id is not None:
            self.invalid_sessions.append(previous_session_id)
        self.active_sessions[user_id] = self.new_session_id
        return {
            "session_id": self.new_session_id,
            "invalidated_session_ids": (
                [previous_session_id] if previous_session_id is not None else []
            ),
        }

    def ensure_user_for_hello(
        self,
        *,
        user_id: str,
        requested_session_id: str,
        terminal_info: dict[str, object],
    ) -> dict[str, object]:
        """Create a fake user and return hello metadata used by onboarding tests."""

        session_id = self.ensure_active_session(
            user_id=user_id,
            requested_session_id=requested_session_id,
            terminal_info=terminal_info,
        )
        if user_id not in self.users:
            self.users[user_id] = {
                "user_id": user_id,
                "onboarding_status": (
                    "in_progress" if self.enable_onboarding_for_new_users else "completed"
                ),
                "onboarding_step": "greeting",
                "onboarding_data": {},
            }
        elif self.users[user_id]["onboarding_status"] == "deferred":
            self.users[user_id].update(
                {
                    "onboarding_status": "in_progress",
                    "onboarding_step": "greeting",
                    "onboarding_data": {},
                }
            )
        user = self.users[user_id]
        return {
            "user_id": user_id,
            "session_id": session_id,
            "should_onboard": user["onboarding_status"] == "in_progress",
            "onboarding_id": f"onboarding:{user_id}",
            "onboarding_step": user["onboarding_step"],
            "onboarding_data": user["onboarding_data"],
            "onboarding_status": user["onboarding_status"],
        }

    def get_user(self, user_id: str) -> dict[str, object] | None:
        """Return a fake user document by user ID."""

        return self.users.get(user_id)

    def get_session(self, *, session_id: str) -> dict[str, object] | None:
        """Return a fake session document by ID."""

        return self.session_documents.get(session_id)

    def list_active_sessions(self) -> list[dict[str, object]]:
        """Return fake active sessions for lifecycle scans."""

        return list(self.session_documents.values())

    def list_active_sessions_for_user(self, *, user_id: str) -> list[dict[str, object]]:
        """Return fake active sessions for one user."""

        return [
            session
            for session in self.session_documents.values()
            if session.get("user_id") == user_id and session.get("status") == "active"
        ]

    def list_users_by_name(self, user_name: str) -> list[dict[str, object]]:
        """Return fake users whose onboarding name matches exactly."""

        normalized = "".join(user_name.split())
        matched: list[dict[str, object]] = []
        for user in self.users.values():
            onboarding_data = user.get("onboarding_data")
            if not isinstance(onboarding_data, dict):
                continue
            name = onboarding_data.get("user_name")
            if isinstance(name, str) and "".join(name.split()) == normalized:
                matched.append(user)
        return matched

    def update_onboarding_progress(
        self,
        *,
        user_id: str,
        onboarding_step: str,
        onboarding_data: dict[str, object],
    ) -> None:
        """Persist fake onboarding progress for assertions."""

        self.users[user_id].update(
            {
                "onboarding_status": "in_progress",
                "onboarding_step": onboarding_step,
                "onboarding_data": onboarding_data,
            }
        )

    def defer_onboarding(
        self,
        *,
        user_id: str,
        onboarding_step: str,
        onboarding_data: dict[str, object],
    ) -> None:
        """Mark fake onboarding deferred."""

        self.users[user_id].update(
            {
                "onboarding_status": "deferred",
                "onboarding_step": onboarding_step,
                "onboarding_data": onboarding_data,
            }
        )

    def mark_onboarding_pending_normalization(
        self,
        *,
        user_id: str,
        onboarding_data: dict[str, object],
    ) -> None:
        """Mark fake onboarding pending normalization while preserving raw answers."""

        self.users[user_id].update(
            {
                "onboarding_status": "pending_normalization",
                "onboarding_step": "pending_normalization",
                "onboarding_data": onboarding_data,
            }
        )

    def complete_onboarding(self, *, user_id: str, onboarding_data: dict[str, object]) -> None:
        """Mark fake onboarding complete."""

        self.users[user_id].update(
            {
                "onboarding_status": "completed",
                "onboarding_step": "completed",
                "onboarding_data": onboarding_data,
            }
        )

    def create_input_record(
        self,
        *,
        user_id: str,
        session_id: str,
        terminal_info: dict[str, object],
        input_text: str,
        reply_to_interrupt_id: str | None = None,
    ) -> str:
        """Record a queued audit input and link interrupt replies to waiting parents."""

        if self.raise_on_create_input_record:
            raise RuntimeError("audit unavailable")
        input_id = f"input-{len(self.input_records) + 1}"
        record: dict[str, object] = {
            "input_id": input_id,
            "user_id": user_id,
            "session_id": session_id,
            "terminal_info": terminal_info,
            "input": _truncate_audit_text(input_text),
            "status": "queued",
            "result": "",
            "response_time_ms": None,
        }
        if reply_to_interrupt_id is not None:
            record["reply_to_interrupt_id"] = reply_to_interrupt_id
            parent = self._interrupt_parent(
                user_id=user_id,
                session_id=session_id,
                interrupt_id=reply_to_interrupt_id,
            )
            if parent is not None:
                record["parent_input_id"] = parent["input_id"]
        self.input_records.append(record)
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

    def mark_input_waiting_for_user(
        self,
        *,
        input_id: str,
        result: str,
        interrupt_id: str,
        interrupt_kind: str,
        interrupt_message: str,
        interrupt_options: list[object],
        response_time_ms: int,
    ) -> None:
        """Record that an audited input stopped on an agent interrupt."""

        record = self._input_record(input_id)
        record.update(
            {
                "status": "waiting_for_user",
                "result": _truncate_audit_text(result),
                "interrupt_id": interrupt_id,
                "interrupt_kind": interrupt_kind,
                "interrupt_message": _truncate_audit_text(interrupt_message),
                "interrupt_options": interrupt_options,
                "response_time_ms": response_time_ms,
            }
        )

    def _input_record(self, input_id: str) -> dict[str, object]:
        """Return a mutable fake input record by input ID."""

        for record in self.input_records:
            if record["input_id"] == input_id:
                return record
        raise AssertionError(f"Missing input record {input_id}.")

    def _interrupt_parent(
        self,
        *,
        user_id: str,
        session_id: str,
        interrupt_id: str,
    ) -> dict[str, object] | None:
        """Return the fake waiting record that owns an interrupt ID."""

        for record in self.input_records:
            if (
                record.get("user_id") == user_id
                and record.get("session_id") == session_id
                and record.get("status") == "waiting_for_user"
                and record.get("interrupt_id") == interrupt_id
            ):
                return record
        return None


class LocalMailboxStore:
    """Minimal mailbox store fake for internal resolver route tests."""

    def __init__(self) -> None:
        """Initialize active owner state."""

        self.owners: set[tuple[str, str]] = set()

    async def activate(self, *, user_id: str, session_id: str) -> None:
        """Mark one mailbox owner active."""

        self.owners.add((user_id, session_id))

    async def refresh(self, *, user_id: str, session_id: str) -> bool:
        """Return whether one mailbox owner is still active."""

        return (user_id, session_id) in self.owners

    async def release(self, *, user_id: str, session_id: str) -> int:
        """Remove one mailbox owner and report zero discarded messages."""

        self.owners.discard((user_id, session_id))
        return 0

    async def send(self, mail) -> str:  # noqa: ANN001
        """Accept mailbox sends without persisting them."""

        return "delivered"


class FakePushWebSocket:
    """Minimal WebSocket-like object that records JSON payloads sent by tests."""

    def __init__(self) -> None:
        """Initialize an empty sent payload list."""

        self.sent: list[dict[str, object]] = []

    async def send_json(self, payload: dict[str, object]) -> None:
        """Record a JSON payload sent through the connection manager."""

        self.sent.append(payload)


class FailingPushWebSocket(FakePushWebSocket):
    """WebSocket-like object that fails sends to exercise stale cleanup."""

    async def send_json(self, payload: dict[str, object]) -> None:
        """Raise a deterministic send failure."""

        raise RuntimeError("socket closed")


def test_websocket_send_logged_blocks_pseudo_tool_text() -> None:
    """Verify direct WebSocket sends cannot leak pseudo tool-call payload text."""

    async def scenario() -> list[dict[str, object]]:
        from orange_gateway.api.websocket.handler import _send_logged

        websocket = FakePushWebSocket()
        await _send_logged(
            websocket,  # type: ignore[arg-type]
            {
                "type": "chat.delta",
                "trace_id": "trace-1",
                "session_id": "session-1",
                "content": '<tool_call>{"tool": "lookup", "arguments": {}}</tool_call>',
            },
        )
        return websocket.sent

    sent = asyncio.run(scenario())

    assert len(sent) == 1
    assert sent[0]["type"] == "chat.error"
    assert sent[0]["trace_id"] == "trace-1"
    assert "tool_call" not in str(sent[0])


class RecordingSchedulerNotificationListener:
    """Scheduler notification listener test double used by app startup tests."""

    def __init__(self) -> None:
        """Initialize listener lifecycle counters and an event for startup sync."""

        self.started = threading.Event()
        self.closed = 0

    async def listen(self, handler) -> None:  # noqa: ANN001
        """Record that the background listener task has started, then wait forever."""

        self.started.set()
        await asyncio.Event().wait()

    async def close(self) -> None:
        """Record Gateway shutdown cleanup calls."""

        self.closed += 1


class RecordingKafkaProducer:
    """Kafka producer test double that records keyed JSON messages."""

    def __init__(self) -> None:
        """Initialize an empty publish call list."""

        self.messages: list[dict[str, object]] = []
        self.stopped = False

    async def send(
        self,
        topic: str | None = None,
        *,
        key: str,
        value: dict[str, object],
    ) -> None:
        """Record one Kafka publish call."""

        self.messages.append({"topic": topic, "key": key, "value": value})

    async def stop(self) -> None:
        """Record producer cleanup."""

        self.stopped = True


class FailingKafkaProducer(RecordingKafkaProducer):
    """Kafka producer test double that raises a configured send exception."""

    def __init__(self, exception: Exception) -> None:
        """Store the exception raised for every publish attempt."""

        super().__init__()
        self.exception = exception

    async def send(
        self,
        topic: str | None = None,
        *,
        key: str,
        value: dict[str, object],
    ) -> None:
        """Raise the configured exception instead of recording a publish."""

        raise self.exception


class IdleChannelEgressWorker:
    """No-op egress worker used so Kafka-enabled app startup does not connect externally."""

    def __init__(self) -> None:
        """Initialize cleanup tracking."""

        self.closed = False

    async def run_forever(self) -> None:
        """Wait forever until the test app cancels the task."""

        await asyncio.Event().wait()

    async def close(self) -> None:
        """Record egress worker cleanup."""

        self.closed = True


class FakeSchedulerPubSub:
    """Redis Pub/Sub test double that yields scripted messages."""

    def __init__(self, messages: list[dict[str, object]]) -> None:
        """Store messages and record subscription and close calls."""

        self.messages = messages
        self.subscribed_channels: list[str] = []
        self.closed = 0

    async def subscribe(self, channel: str) -> None:
        """Record the subscribed Redis channel."""

        self.subscribed_channels.append(channel)

    async def listen(self):  # noqa: ANN202
        """Yield scripted Pub/Sub messages to the listener loop."""

        for message in self.messages:
            yield message

    async def aclose(self) -> None:
        """Record Pub/Sub cleanup."""

        self.closed += 1


class FakeSchedulerRedisClient:
    """Redis client test double that returns a scripted Pub/Sub object."""

    def __init__(self, pubsub: FakeSchedulerPubSub) -> None:
        """Store the Pub/Sub object returned by Redis pubsub()."""

        self.pubsub_instance = pubsub
        self.closed = 0

    def pubsub(self) -> FakeSchedulerPubSub:
        """Return the configured fake Pub/Sub instance."""

        return self.pubsub_instance

    async def aclose(self) -> None:
        """Record Redis client cleanup."""

        self.closed += 1


class StartupProducer:
    """Ingress producer test double for Gateway startup readiness tests."""

    def __init__(self, *, fail: bool = False) -> None:
        """Configure optional startup failure and initialize lifecycle counters."""

        self.fail = fail
        self.started = 0
        self.stopped = 0

    async def start(self) -> None:
        """Record startup or raise the configured failure."""

        self.started += 1
        if self.fail:
            raise RuntimeError("ingress unavailable")

    async def send(self, topic, *, key, value):  # noqa: ANN001
        """Satisfy the producer interface for tests that do not publish."""

        return None

    async def stop(self) -> None:
        """Record producer cleanup."""

        self.stopped += 1


class IdleConversationWorker:
    """Conversation worker test double that records lifecycle and idleness."""

    def __init__(self) -> None:
        """Initialize lifecycle counters for the injected worker."""

        self.started = 0
        self.stopped = 0

    async def run_forever(self) -> None:
        """Record startup and wait until the test shutdown path cancels the task."""

        self.started += 1
        await asyncio.Event().wait()

    async def close(self) -> None:
        """Record worker cleanup."""

        self.stopped += 1


class CrashingConversationWorker(IdleConversationWorker):
    """Conversation worker test double that exits with a deterministic failure."""

    async def run_forever(self) -> None:
        """Record startup and raise so supervisor restart behavior can be asserted."""

        self.started += 1
        raise RuntimeError("worker crashed")


class FailedIngressConversationWorker(IdleConversationWorker):
    """Conversation worker fake whose live health reports a failed ingress loop."""

    def health_snapshot(self) -> dict[str, object]:
        """Expose failed ingress loop state for readiness assertions."""

        return {
            "worker_id": "worker-failed",
            "loops": {"ingress": "failed", "recovery": "running"},
            "ingress_consumer": {"status": "idle"},
        }


class RecoveringConversationWorker(IdleConversationWorker):
    """Conversation worker fake whose live health reports recovery retrying."""

    def health_snapshot(self) -> dict[str, object]:
        """Expose recovery retry state for readiness assertions."""

        return {
            "worker_id": "worker-recovering",
            "loops": {"ingress": "running", "recovery": "recovering"},
            "last_recovery_error": "OperationCancelled: operation cancelled",
            "recovery_failure_count": 1,
            "ingress_consumer": {"status": "idle"},
        }


def _gateway_config_with_disabled_loops() -> GatewayConfig:
    """Return Gateway config with optional loops disabled for readiness tests."""

    config = GatewayConfig(agent_url="http://agent.test")
    config.heartbeat.enabled = False
    config.scheduler.notification.enabled = False
    return config


def test_health_endpoint() -> None:
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "orange-gateway"}


def test_gateway_ready_reports_ingress_producer_started() -> None:
    """Verify Gateway starts the Redis ingress producer before readiness is ok."""

    producer = StartupProducer()
    worker = IdleConversationWorker()
    config = _gateway_config_with_disabled_loops()
    app = create_app(
        config,
        channel_ingress_producer=producer,
        conversation_worker_factory=lambda: worker,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )

    with TestClient(app) as client:
        payload = client.get("/ready").json()

    assert producer.started == 1
    assert worker.started == 1
    assert worker.stopped == 1
    assert payload["components"]["channel_ingress_producer"]["status"] == "ok"
    assert payload["components"]["conversation_worker"]["status"] == "ok"


def test_gateway_ready_reports_failed_conversation_worker_loop() -> None:
    """Verify live worker health can override the startup readiness marker."""

    worker = FailedIngressConversationWorker()
    config = _gateway_config_with_disabled_loops()
    app = create_app(
        config,
        conversation_worker_factory=lambda: worker,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )

    with TestClient(app) as client:
        response = client.get("/ready")
        payload = response.json()

    assert response.status_code == 503
    component = payload["components"]["conversation_worker"]
    assert payload["status"] == "unready"
    assert component["status"] == "unready"
    assert component["message"] == "ingress loop failed"
    assert component["details"]["loops"]["ingress"] == "failed"


def test_gateway_ready_degrades_when_conversation_recovery_is_retrying() -> None:
    """Verify recovery retry state is visible without marking ingress dead."""

    worker = RecoveringConversationWorker()
    config = _gateway_config_with_disabled_loops()
    app = create_app(
        config,
        conversation_worker_factory=lambda: worker,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )

    with TestClient(app) as client:
        response = client.get("/ready")
        payload = response.json()

    assert response.status_code == 200
    component = payload["components"]["conversation_worker"]
    assert payload["status"] == "degraded"
    assert component["status"] == "degraded"
    assert component["message"] == "recovery loop retrying"
    assert component["details"]["last_recovery_error"] == "OperationCancelled: operation cancelled"


def test_gateway_default_conversation_worker_factory_uses_lazy_store_helpers() -> None:
    """Verify the default worker factory can resolve app stores during startup."""

    app = create_app(
        _gateway_config_with_disabled_loops(),
        conversation_store=object(),
        session_store=object(),
    )

    worker = app.state.conversation_worker_factory()

    assert worker.health_snapshot()["command_bus"] == "redis_session_actor_execution"


def test_gateway_supervises_failed_conversation_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a crashed conversation worker is replaced by the process supervisor."""

    created_workers: list[IdleConversationWorker] = []

    def worker_factory() -> IdleConversationWorker:
        """Return one crashing worker followed by stable idle workers."""

        worker: IdleConversationWorker
        if not created_workers:
            worker = CrashingConversationWorker()
        else:
            worker = IdleConversationWorker()
        created_workers.append(worker)
        return worker

    monkeypatch.setattr(
        "orange_gateway.api.factory.DAEMON_RESTART_INITIAL_DELAY_SECONDS",
        0.01,
    )
    monkeypatch.setattr(
        "orange_gateway.api.factory.DAEMON_RESTART_MAX_DELAY_SECONDS",
        0.01,
    )
    app = create_app(
        _gateway_config_with_disabled_loops(),
        conversation_worker_factory=worker_factory,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )

    with TestClient(app) as client:
        deadline = time.monotonic() + 1.0
        while (
            len(created_workers) < 2 or created_workers[1].started < 1
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        response = client.get("/ready")

    assert len(created_workers) >= 2
    assert created_workers[0].stopped == 1
    assert created_workers[1].started == 1
    assert response.status_code == 200
    assert response.json()["components"]["conversation_worker"]["status"] == "ok"


def test_gateway_ingress_startup_failure_marks_unready() -> None:
    """Verify required ingress producer startup failure blocks Gateway startup."""

    producer = StartupProducer(fail=True)
    app = create_app(
        _gateway_config_with_disabled_loops(),
        channel_ingress_producer=producer,
        conversation_worker_factory=IdleConversationWorker,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )

    with pytest.raises(RuntimeError, match="ingress unavailable"):
        with TestClient(app):
            pass

    snapshot = app.state.runtime_health.snapshot()
    assert snapshot["status"] == "unready"
    assert snapshot["components"]["channel_ingress_producer"]["status"] == "unready"


def test_gateway_daemon_background_loops_do_not_starve_finite_jobs() -> None:
    """Verify Gateway daemon loops leave process-background capacity for finite jobs."""

    async def run() -> None:
        app = create_app(GatewayConfig(agent_url="http://agent.test"))
        manager = app.state.process_background_tasks
        daemon_started = [asyncio.Event() for _ in range(4)]
        daemon_gate = asyncio.Event()
        finite_started = asyncio.Event()

        async def daemon_loop(index: int) -> None:
            """Simulate one enabled Gateway daemon loop waiting forever."""

            daemon_started[index].set()
            await daemon_gate.wait()

        async def finite_job() -> None:
            """Record that request-created Gateway work can still begin."""

            finite_started.set()

        daemon_tasks = [
            manager.spawn(
                lambda index=index: daemon_loop(index),
                name=f"gateway-daemon-{index}",
                daemon=True,
            )
            for index in range(4)
        ]
        for started in daemon_started:
            await started.wait()

        finite_task = manager.spawn(finite_job, name="gateway-finite-job")
        await asyncio.wait_for(finite_started.wait(), timeout=1)
        await finite_task
        daemon_gate.set()
        await asyncio.gather(*daemon_tasks)
        await manager.close()

    asyncio.run(run())


def test_capabilities_endpoint() -> None:
    client = TestClient(create_app())

    response = client.get("/v1/capabilities")

    assert response.status_code == 200
    assert response.json() == {
        "capabilities": [
            "health",
            "readiness",
            "capabilities",
            "websocket",
            "agent-sse",
            "agent-cancel",
            "chat-attachments",
            "scheduled-tasks",
            "heartbeat",
            "heartbeat-runs",
            "session-mailbox",
            "langchain-web-channel",
            "eval-datasets",
            "eval-runs",
        ]
    }


def test_session_mailbox_resolve_target_routes_identity_inputs() -> None:
    """Verify internal mailbox target resolution handles session, user, and name inputs."""

    session_store = RecordingSessionStore()
    session_store.users["user-1"] = {
        "user_id": "user-1",
        "onboarding_data": {"user_name": "张 三"},
    }
    session_store.users["user-2"] = {
        "user_id": "user-2",
        "onboarding_data": {"user_name": "张三"},
    }
    session_store.session_documents = {
        "session-1": {"user_id": "user-1", "session_id": "session-1", "status": "active"},
        "session-2": {"user_id": "user-1", "session_id": "session-2", "status": "active"},
        "session-3": {"user_id": "user-2", "session_id": "session-3", "status": "invalid"},
    }
    client = TestClient(
        create_app(
            GatewayConfig(
                agent_url="http://agent.test",
                session_mailbox={"enabled": True},
                heartbeat={"enabled": False},
                scheduler={"notification": {"enabled": False}},
            ),
            session_store=session_store,
            session_mailbox_store=LocalMailboxStore(),
            channel_egress_worker_factory=IdleChannelEgressWorker,
        )
    )

    by_session = client.post(
        "/v1/internal/session-mailbox/resolve-target",
        json={"session_id": "session-1"},
    )
    by_user = client.post(
        "/v1/internal/session-mailbox/resolve-target",
        json={"user_id": "user-1"},
    )
    by_name = client.post(
        "/v1/internal/session-mailbox/resolve-target",
        json={"user_name": " 张 三 "},
    )
    conflict = client.post(
        "/v1/internal/session-mailbox/resolve-target",
        json={"session_id": "session-1", "user_id": "user-2"},
    )

    assert by_session.status_code == 200
    assert by_session.json() == {
        "candidates": [
            {
                "user_id": "user-1",
                "session_id": "session-1",
                "user_name": "张三",
                "source": "session_id",
            }
        ],
        "detail": "resolved",
    }
    assert by_user.status_code == 200
    assert [item["session_id"] for item in by_user.json()["candidates"]] == [
        "session-1",
        "session-2",
    ]
    assert by_name.status_code == 200
    assert [item["session_id"] for item in by_name.json()["candidates"]] == [
        "session-1",
        "session-2",
    ]
    assert conflict.status_code == 200
    assert conflict.json() == {
        "candidates": [],
        "detail": "session_id and user_id point to different users.",
    }


def test_session_mailbox_resolve_target_returns_404_when_disabled() -> None:
    """Verify the internal target resolver stays hidden when session mailbox is off."""

    client = TestClient(create_app(GatewayConfig(agent_url="http://agent.test")))

    response = client.post(
        "/v1/internal/session-mailbox/resolve-target",
        json={"user_id": "user-1"},
    )

    assert response.status_code == 404


def test_langchain_web_messages_returns_404_when_disabled() -> None:
    """Verify the LangChain Web channel is opt-in through Gateway config."""

    client = TestClient(
        create_app(
            GatewayConfig(
                agent_url="http://agent.test",
                langchain_web={"enabled": False},
            )
        )
    )

    response = client.post(
        "/v1/channels/langchain-web/messages",
        json={"user_id": "user-1", "session_id": "abc", "content": "hello"},
    )

    assert response.status_code == 404


def test_langchain_web_messages_queue_mode_enqueues_canonical_ingress() -> None:
    """Verify LangChain Web POST uses the shared Redis ingress queue without queue echo."""

    producer = RecordingKafkaProducer()
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            langchain_web={"enabled": True},
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/channels/langchain-web/messages",
        json={
            "message_id": "ui-message-1",
            "trace_id": "trace-1",
            "tenant_id": "tenant-1",
            "user_id": "user-1",
            "conversation_id": "conversation-1",
            "session_id": "session-1",
            "content": "hello",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "accepted"
    assert body["idempotency_key"] == "langchain-web:tenant-1:ui-message-1"
    assert [event["event"] for event in body["events"]] == ["delivery_ack"]
    assert len(producer.messages) == 1
    published = producer.messages[0]
    assert published["topic"] is None
    assert published["key"] == "langchain-web:tenant-1:conversation-1"
    value = published["value"]
    assert value["channel"] == "langchain-web"
    assert value["tenant_id"] == "tenant-1"
    assert value["conversation_id"] == "conversation-1"
    assert value["idempotency_key"] == "ui-message-1"
    assert value["body"] == "hello"


def test_langchain_web_messages_queue_mode_returns_accepted_response() -> None:
    """Verify queue mode accepts LangChain Web messages without streaming Agent events."""

    agent_payloads: list[dict[str, object]] = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001
        agent_payloads.append(payload)
        assert agent_url == "http://agent.test/"
        yield "delta", {
            "session_id": payload["session_id"],
            "trace_id": payload["trace_id"],
            "content": "Echo: hello",
        }
        yield "done", {
            "session_id": payload["session_id"],
            "trace_id": payload["trace_id"],
        }

    client = TestClient(
        create_app(
            GatewayConfig(
                agent_url="http://agent.test",
                langchain_web={"enabled": True},
            ),
            agent_streamer=fake_agent_streamer,
        )
    )

    response = client.post(
        "/v1/channels/langchain-web/messages",
        json={
            "message_id": "ui-message-1",
            "trace_id": "trace-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "content": "hello",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "accepted"
    assert [event["event"] for event in body["events"]] == ["delivery_ack"]
    assert agent_payloads == []


def test_internal_channel_messages_queue_full_returns_429() -> None:
    """Verify internal channel ingress exposes queue saturation as retryable pressure."""

    producer = FailingKafkaProducer(
        ConversationQueueFullError(
            conversation_key="tui:user-1:session-1",
            max_messages=1,
        )
    )
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/internal/channels/messages",
        json={
            "type": "chat.message",
            "source": "tui",
            "user_id": "user-1",
            "session_id": "session-1",
            "content": "hello",
        },
    )

    assert response.status_code == 429
    assert "Conversation session queue is full" in response.json()["detail"]


def test_langchain_web_cancel_reuses_chat_cancel_semantics() -> None:
    """Verify LangChain Web cancel accepts the request and enqueues cancellation."""

    producer = RecordingKafkaProducer()

    client = TestClient(
        create_app(
            GatewayConfig(
                agent_url="http://agent.test",
                langchain_web={"enabled": True},
                heartbeat={"enabled": False},
                scheduler={"notification": {"enabled": False}},
            ),
            channel_ingress_producer=producer,
            channel_egress_worker_factory=IdleChannelEgressWorker,
        )
    )

    response = client.post(
        "/v1/channels/langchain-web/cancel",
        json={
            "message_id": "cancel-1",
            "trace_id": "trace-1",
            "user_id": "user-1",
            "session_id": "session-1",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "accepted",
        "session_id": "session-1",
        "canceled_count": 0,
        "trace_id": "trace-1",
    }
    assert len(producer.messages) == 1
    assert producer.messages[0]["key"] == "langchain-web:user-1:session-1"


def test_langchain_web_cancel_queue_mode_uses_channel_conversation_key() -> None:
    """Verify LangChain Web cancel preserves tenant and conversation identity."""

    producer = RecordingKafkaProducer()
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            langchain_web={"enabled": True},
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/channels/langchain-web/cancel",
        json={
            "message_id": "cancel-1",
            "trace_id": "trace-1",
            "tenant_id": "tenant-1",
            "user_id": "user-1",
            "conversation_id": "conversation-1",
            "session_id": "session-1",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "accepted",
        "session_id": "session-1",
        "canceled_count": 0,
        "trace_id": "trace-1",
    }
    assert len(producer.messages) == 1
    published = producer.messages[0]
    assert published["key"] == "langchain-web:user-1:session-1"
    value = published["value"]
    assert value["conversation_key"] == "langchain-web:user-1:session-1"
    assert value["channel"] == "langchain-web"
    assert value["tenant_id"] == "user-1"
    assert value["conversation_id"] == "session-1"
    assert value["metadata"]["agent_payload"]["source"] == "langchain-web"


def test_cancel_endpoint_proxies_to_agent() -> None:
    """Verify chat cancel accepts the request and enqueues cancellation."""

    producer = RecordingKafkaProducer()

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            channel_ingress_producer=producer,
            channel_egress_worker_factory=IdleChannelEgressWorker,
        )
    )

    response = client.post(
        "/v1/chat/cancel",
        json={"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "accepted",
        "session_id": "abc",
        "canceled_count": 0,
        "trace_id": "trace-1",
    }
    assert len(producer.messages) == 1
    assert producer.messages[0]["key"] == "tui:user-1:abc"


def test_cancel_endpoint_queue_mode_uses_request_source_for_conversation_key() -> None:
    """Verify cancel ingress targets the same source-specific conversation key."""

    producer = RecordingKafkaProducer()
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/chat/cancel",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "source": "slack",
            "trace_id": "trace-1",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "accepted",
        "session_id": "abc",
        "canceled_count": 0,
        "trace_id": "trace-1",
    }
    assert len(producer.messages) == 1
    assert producer.messages[0]["key"] == "slack:user-1:abc"
    value = producer.messages[0]["value"]
    assert value["idempotency_key"] == "cancel:trace-1"
    assert value["conversation_key"] == "slack:user-1:abc"
    assert value["channel"] == "slack"
    assert value["metadata"]["idempotency_key"] == "cancel:trace-1"
    assert value["metadata"]["agent_payload"]["source"] == "slack"


def test_websocket_chat_cancel_enqueues_conversation_cancel() -> None:
    """Verify WebSocket chat.cancel enters the same conversation queue as chat turns."""

    producer = RecordingKafkaProducer()
    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            channel_ingress_producer=producer,
            channel_egress_worker_factory=IdleChannelEgressWorker,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.cancel",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "target_trace_id": "active-trace-1",
                "source": "web-ui",
            }
        )
        deadline = time.monotonic() + 1
        while not producer.messages and time.monotonic() < deadline:
            time.sleep(0.01)

    assert len(producer.messages) == 1
    published = producer.messages[0]
    assert published["key"] == "web-ui:user-1:abc"
    value = published["value"]
    assert value["conversation_key"] == "web-ui:user-1:abc"
    assert value["idempotency_key"] == "cancel:trace-1"
    assert value["message_kind"] == "cancel_requested"
    assert value["body"] == "cancel"
    assert value["metadata"]["idempotency_key"] == "cancel:trace-1"
    assert value["metadata"]["cancel_scope"] == "active_only"
    assert value["metadata"]["target_trace_id"] == "active-trace-1"
    assert value["metadata"]["agent_payload"] == {
        "session_id": "abc",
        "user_id": "user-1",
        "trace_id": "trace-1",
        "target_trace_id": "active-trace-1",
        "source": "web-ui",
    }


def test_cancel_endpoint_web_ui_source_uses_web_ui_conversation_key() -> None:
    """Verify Web UI cancel requests do not target the TUI conversation queue."""

    producer = RecordingKafkaProducer()
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/chat/cancel",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "source": "web-ui",
            "trace_id": "trace-1",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "accepted"
    assert len(producer.messages) == 1
    value = producer.messages[0]["value"]
    assert producer.messages[0]["key"] == "web-ui:user-1:abc"
    assert value["conversation_key"] == "web-ui:user-1:abc"
    assert value["channel"] == "web-ui"
    assert value["idempotency_key"] == "cancel:trace-1"
    assert value["metadata"]["idempotency_key"] == "cancel:trace-1"
    assert value["metadata"]["agent_payload"]["source"] == "web-ui"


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


def test_websocket_stream_failure_cancels_agent_run() -> None:
    """A failed agent stream triggers a best-effort cancel so the agent stops working."""

    session_store = RecordingSessionStore()
    cancel_calls: list[dict[str, object]] = []

    async def failing_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        """Emit one delta then fail the stream as a read timeout would."""

        yield "delta", {"session_id": "abc", "trace_id": "trace-1", "content": "partial"}
        raise AgentStreamError("Agent stream request failed: read timeout")

    async def fake_agent_canceler(agent_url, payload):  # noqa: ANN001
        """Record cancel calls forwarded to the Agent."""

        cancel_calls.append({"agent_url": agent_url, "payload": payload})
        return {"status": "canceled", "canceled_count": 1}

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            agent_streamer=failing_agent_streamer,
            agent_canceler=fake_agent_canceler,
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
        # Drain events until the error terminal arrives.
        seen_error = False
        for _ in range(6):
            event = websocket.receive_json()
            if event["type"] == "chat.error":
                seen_error = True
                break
        assert seen_error

    assert len(cancel_calls) == 1
    assert cancel_calls[0]["agent_url"] == "http://agent.test/"
    assert cancel_calls[0]["payload"] == {
        "session_id": "abc",
        "user_id": "user-1",
        "trace_id": "trace-1",
    }

    """Verify chat.message timezone is stored after session resolution."""

    session_store = RecordingSessionStore()
    session_store.active_sessions["user-1"] = "resolved-session"
    agent_payloads = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        """Record the Agent payload and return a terminal chat event."""

        agent_payloads.append(payload)
        yield "done", {
            "session_id": payload["session_id"],
            "trace_id": payload["trace_id"],
        }

    app = create_app(
        GatewayConfig(agent_url="http://agent.test"),
        agent_streamer=fake_agent_streamer,
        session_store=session_store,
    )
    client = TestClient(app)

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "default",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
                "timezone": "Asia/Shanghai",
            }
        )
        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-1",
            "session_id": "resolved-session",
        }
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-1",
            "session_id": "resolved-session",
        }
        assert (
            asyncio.run(
                app.state.connection_manager.get_session_timezone(
                    user_id="user-1",
                    session_id="resolved-session",
                    default_timezone="UTC",
                )
            )
            == "Asia/Shanghai"
        )

    assert agent_payloads[0]["timezone"] == "Asia/Shanghai"
    assert (
        asyncio.run(
            app.state.connection_manager.get_session_timezone(
                user_id="user-1",
                session_id="resolved-session",
                default_timezone="UTC",
            )
        )
        == "UTC"
    )


def test_websocket_client_hello_registers_without_calling_agent() -> None:
    """Register client.hello separately, then keep the socket usable for chat."""

    agent_payloads = []
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        """Record chat payloads to prove client.hello did not enter the agent path."""

        agent_payloads.append(payload)
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}

    app = create_app(
        GatewayConfig(agent_url="http://agent.test"),
        agent_streamer=fake_agent_streamer,
        session_store=session_store,
    )
    client = TestClient(app)

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        assert asyncio.run(
            app.state.connection_manager.count(user_id="user-1", session_id="session-1")
        ) == 1

        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )
        assert websocket.receive_json() == {
            "type": "chat.started",
            "trace_id": "trace-1",
            "session_id": "session-1",
        }
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-1",
            "session_id": "session-1",
        }

    assert agent_payloads == [
        {
            "session_id": "session-1",
            "user_id": "user-1",
            "trace_id": "trace-1",
            "message": "hello",
            "source": "tui",
        }
    ]


def test_websocket_client_hello_starts_onboarding_for_new_user() -> None:
    """Verify client hello sends the blocking onboarding start and first question."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )

        started = websocket.receive_json()
        assert started["type"] == "onboarding.started"
        assert started["session_id"] == "session-1"
        assert started["user_id"] == "user-1"
        assert started["onboarding_id"] == "onboarding:user-1"
        ask = websocket.receive_json()
        assert ask == {
            "type": "onboarding.ask",
            "session_id": "session-1",
            "user_id": "user-1",
            "onboarding_id": "onboarding:user-1",
            "step": "greeting",
            "message": "先和我打个招呼，确认终端和网关连通。",
            "kind": "question",
        }


def test_websocket_client_hello_initializes_identity_for_created_user() -> None:
    """Verify a created Gateway user initializes identity memory before asking."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    init_calls: list[tuple[str, dict[str, object]]] = []
    original_ensure = session_store.ensure_user_for_hello

    def ensure_user_for_hello(**kwargs):  # noqa: ANN003, ANN202
        context = original_ensure(**kwargs)
        context["created"] = True
        return context

    session_store.ensure_user_for_hello = ensure_user_for_hello  # type: ignore[method-assign]

    async def fake_identity_initializer(agent_url, payload):  # noqa: ANN001
        init_calls.append((agent_url, payload))

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            session_store=session_store,
            identity_initializer=fake_identity_initializer,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )

        assert websocket.receive_json()["type"] == "onboarding.started"

    assert init_calls == [
        (
            "http://agent.test/",
            {
                "user_id": "user-1",
                "session_id": "session-1",
                "source": "gateway_user_created",
            },
        )
    ]


def test_websocket_client_hello_returns_onboarding_error_when_identity_init_fails() -> None:
    """Verify identity initialization failure blocks the first onboarding question."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    original_ensure = session_store.ensure_user_for_hello

    def ensure_user_for_hello(**kwargs):  # noqa: ANN003, ANN202
        context = original_ensure(**kwargs)
        context["created"] = True
        return context

    session_store.ensure_user_for_hello = ensure_user_for_hello  # type: ignore[method-assign]

    async def failing_identity_initializer(agent_url, payload):  # noqa: ANN001
        raise AgentMemoryError("init failed")

    client = TestClient(
        create_app(
            session_store=session_store,
            identity_initializer=failing_identity_initializer,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )

        event = websocket.receive_json()
        assert event["type"] == "onboarding.error"
        assert event["message"] == "init failed"


def test_websocket_blocks_chat_during_onboarding() -> None:
    """Verify normal chat is not forwarded until onboarding is complete or skipped."""

    session_store = RecordingSessionStore()
    session_store.users["user-1"] = {
        "user_id": "user-1",
        "onboarding_status": "in_progress",
        "onboarding_step": "assistant_name",
        "onboarding_data": {},
    }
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
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )

        ask = websocket.receive_json()
        assert ask["type"] == "onboarding.ask"
        assert ask["step"] == "assistant_name"
        assert ask["message"].startswith("[现在,让我们互相认识下:]\n")
        assert ask["message"].endswith("（输入skip可跳过）")

    assert not agent_called


def test_websocket_onboarding_replies_complete_and_write_memory() -> None:
    """Verify final confirmation writes collected onboarding answers to agent memory."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    memory_calls: list[tuple[str, dict[str, object]]] = []

    async def fake_memory_writer(agent_url, payload):  # noqa: ANN001
        memory_calls.append((agent_url, payload))

    async def fake_normalizer(agent_url, payload):  # noqa: ANN001
        data = dict(payload["onboarding_data"])
        data["assistant_name"] = "橘橘橘"
        return data

    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            session_store=session_store,
            onboarding_memory_writer=fake_memory_writer,
            onboarding_normalizer=fake_normalizer,
        )
    )
    replies = [
        ("greeting", "你好"),
        ("start_confirmation", "yes"),
        ("assistant_name", "你叫橘橘橘"),
        ("thinking_style", "默认"),
        ("speaking_style", "简洁"),
        ("assistant_identity", "默认"),
        ("user_name", "李雷"),
        ("user_occupation", "工程师"),
        ("gender_preference", "男"),
    ]

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        for step, content in replies:
            websocket.send_json(
                {
                    "type": "onboarding.reply",
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "onboarding_id": "onboarding:user-1",
                    "step": step,
                    "content": content,
                }
            )
            event = websocket.receive_json()
        assert event["type"] == "onboarding.ask"
        assert event["step"] == "final_confirmation"
        assert "assistant_name: 橘橘橘" in event["message"]
        assert "你叫橘橘橘" not in event["message"]
        assert "user_address: 主人" in event["message"]
        assert memory_calls == []
        assert session_store.users["user-1"]["onboarding_status"] == "in_progress"
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "final_confirmation",
                "content": "确认",
            }
        )
        event = websocket.receive_json()
        assert event == {
            "type": "onboarding.completed",
            "session_id": "session-1",
            "user_id": "user-1",
            "onboarding_id": "onboarding:user-1",
            "message": "初始化完成，接下来可以正常对话。",
        }

    assert session_store.users["user-1"]["onboarding_status"] == "completed"
    assert memory_calls[0][0] == "http://agent.test/"
    assert memory_calls[0][1]["onboarding_data"] == {
        "assistant_name": "橘橘橘",
        "thinking_style": "严谨、先分析再结论",
        "speaking_style": "简洁",
        "assistant_identity": "智能助手",
        "user_name": "李雷",
        "user_occupation": "工程师",
        "gender_preference": "男",
        "user_address": "主人",
    }


def test_websocket_onboarding_normalizer_retries_before_final_confirmation() -> None:
    """Verify one normalization failure is retried before showing final confirmation."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    attempts = 0

    async def flaky_normalizer(agent_url, payload):  # noqa: ANN001, ARG001
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise AgentMemoryError("normalizer unavailable")
        data = dict(payload["onboarding_data"])
        data["assistant_name"] = "橘橘橘"
        return data

    client = TestClient(
        create_app(
            session_store=session_store,
            onboarding_normalizer=flaky_normalizer,
        )
    )
    replies = [
        ("greeting", "你好"),
        ("start_confirmation", "yes"),
        ("assistant_name", "你叫橘橘橘"),
        ("thinking_style", "默认"),
        ("speaking_style", "简洁"),
        ("assistant_identity", "默认"),
        ("user_name", "李雷"),
        ("user_occupation", "工程师"),
        ("gender_preference", "男"),
    ]

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        for step, content in replies:
            websocket.send_json(
                {
                    "type": "onboarding.reply",
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "onboarding_id": "onboarding:user-1",
                    "step": step,
                    "content": content,
                }
            )
            event = websocket.receive_json()

    assert attempts == 2
    assert event["type"] == "onboarding.ask"
    assert event["step"] == "final_confirmation"
    assert "assistant_name: 橘橘橘" in event["message"]
    assert session_store.users["user-1"]["onboarding_status"] == "in_progress"
    assert session_store.users["user-1"]["onboarding_step"] == "final_confirmation"


def test_websocket_onboarding_normalizer_failure_marks_pending_and_allows_chat() -> None:
    """Verify repeated normalization failure skips onboarding without writing memory."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    memory_calls: list[dict[str, object]] = []
    agent_payloads: list[dict[str, object]] = []

    async def failing_normalizer(agent_url, payload):  # noqa: ANN001, ARG001
        raise AgentMemoryError("normalizer unavailable")

    async def fake_memory_writer(agent_url, payload):  # noqa: ANN001, ARG001
        memory_calls.append(payload)

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        agent_payloads.append(payload)
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}

    client = TestClient(
        create_app(
            agent_streamer=fake_agent_streamer,
            session_store=session_store,
            onboarding_memory_writer=fake_memory_writer,
            onboarding_normalizer=failing_normalizer,
        )
    )
    replies = [
        ("greeting", "你好"),
        ("start_confirmation", "yes"),
        ("assistant_name", "你叫橘橘橘"),
        ("thinking_style", "默认"),
        ("speaking_style", "简洁"),
        ("assistant_identity", "默认"),
        ("user_name", "李雷"),
        ("user_occupation", "工程师"),
        ("gender_preference", "男"),
    ]

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        for step, content in replies:
            websocket.send_json(
                {
                    "type": "onboarding.reply",
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "onboarding_id": "onboarding:user-1",
                    "step": step,
                    "content": content,
                }
            )
            event = websocket.receive_json()
        assert event["type"] == "onboarding.completed"
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )
        assert websocket.receive_json()["type"] == "chat.started"
        assert websocket.receive_json()["type"] == "chat.done"

    assert memory_calls == []
    assert len(agent_payloads) == 1
    assert session_store.users["user-1"]["onboarding_status"] == "pending_normalization"
    assert session_store.users["user-1"]["onboarding_step"] == "pending_normalization"
    assert session_store.users["user-1"]["onboarding_data"]["assistant_name"] == "你叫橘橘橘"


def test_websocket_onboarding_skip_defers_and_allows_chat() -> None:
    """Verify skip defers onboarding for the next hello while unblocking this socket."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    agent_payloads = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        agent_payloads.append(payload)
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}

    client = TestClient(create_app(agent_streamer=fake_agent_streamer, session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "greeting",
                "content": "/skip",
            }
        )
        ask = websocket.receive_json()
        assert ask["step"] == "start_confirmation"
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "start_confirmation",
                "content": "/skip",
            }
        )
        assert websocket.receive_json()["type"] == "onboarding.completed"
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )
        assert websocket.receive_json()["type"] == "chat.started"
        assert websocket.receive_json()["type"] == "chat.done"

    assert session_store.users["user-1"]["onboarding_status"] == "deferred"
    assert len(agent_payloads) == 1


def test_websocket_start_confirmation_yes_enters_first_formal_question() -> None:
    """Verify start confirmation gates formal onboarding questions."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "greeting",
                "content": "你好",
            }
        )
        assert websocket.receive_json()["step"] == "start_confirmation"
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "start_confirmation",
                "content": "yes",
            }
        )
        ask = websocket.receive_json()

    assert ask["type"] == "onboarding.ask"
    assert ask["step"] == "assistant_name"
    assert session_store.users["user-1"]["onboarding_step"] == "assistant_name"


def test_websocket_final_confirmation_abandon_defers_without_memory_write() -> None:
    """Verify abandoning final confirmation defers onboarding and discards answers."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    memory_calls: list[tuple[str, dict[str, object]]] = []
    agent_payloads = []

    async def fake_memory_writer(agent_url, payload):  # noqa: ANN001
        memory_calls.append((agent_url, payload))

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        agent_payloads.append(payload)
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}

    client = TestClient(
        create_app(
            agent_streamer=fake_agent_streamer,
            onboarding_memory_writer=fake_memory_writer,
            onboarding_normalizer=_identity_onboarding_normalizer,
            session_store=session_store,
        )
    )
    replies = [
        ("greeting", "你好"),
        ("start_confirmation", "yes"),
        ("assistant_name", "默认"),
        ("thinking_style", "默认"),
        ("speaking_style", "简洁"),
        ("assistant_identity", "默认"),
        ("user_name", "李雷"),
        ("user_occupation", "工程师"),
        ("gender_preference", "男"),
    ]

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        for step, content in replies:
            websocket.send_json(
                {
                    "type": "onboarding.reply",
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "onboarding_id": "onboarding:user-1",
                    "step": step,
                    "content": content,
                }
            )
            websocket.receive_json()
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "final_confirmation",
                "content": "放弃",
            }
        )
        assert websocket.receive_json()["type"] == "onboarding.completed"
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "session-1",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "hello",
                "source": "tui",
            }
        )
        assert websocket.receive_json()["type"] == "chat.started"
        assert websocket.receive_json()["type"] == "chat.done"

    assert memory_calls == []
    assert agent_payloads[0]["message"] == "hello"
    assert session_store.users["user-1"]["onboarding_status"] == "deferred"
    assert session_store.users["user-1"]["onboarding_data"] == {}


def test_websocket_confirmation_invalid_reply_keeps_current_step() -> None:
    """Verify invalid confirmation replies emit errors without advancing progress."""

    session_store = RecordingSessionStore()
    session_store.users["user-1"] = {
        "user_id": "user-1",
        "onboarding_status": "in_progress",
        "onboarding_step": "start_confirmation",
        "onboarding_data": {},
    }
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "start_confirmation",
                "content": "maybe",
            }
        )

        assert websocket.receive_json() == {
            "type": "onboarding.error",
            "session_id": "session-1",
            "user_id": "user-1",
            "onboarding_id": "onboarding:user-1",
            "message": "回复 yes 开始，或回复 skip 跳过本次初始化。",
        }

    assert session_store.users["user-1"]["onboarding_step"] == "start_confirmation"


def test_websocket_final_confirmation_invalid_reply_keeps_current_step() -> None:
    """Verify invalid final confirmation replies do not complete or defer onboarding."""

    session_store = RecordingSessionStore()
    session_store.users["user-1"] = {
        "user_id": "user-1",
        "onboarding_status": "in_progress",
        "onboarding_step": "final_confirmation",
        "onboarding_data": {"assistant_name": "小橘子"},
    }
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "final_confirmation",
                "content": "maybe",
            }
        )

        assert websocket.receive_json() == {
            "type": "onboarding.error",
            "session_id": "session-1",
            "user_id": "user-1",
            "onboarding_id": "onboarding:user-1",
            "message": "回复确认词完成初始化，或回复 放弃/abandon/cancel 放弃。",
        }

    assert session_store.users["user-1"]["onboarding_status"] == "in_progress"
    assert session_store.users["user-1"]["onboarding_step"] == "final_confirmation"


def test_deferred_onboarding_restarts_from_greeting_on_next_hello() -> None:
    """Verify deferred users are asked onboarding again on the following hello."""

    session_store = RecordingSessionStore()
    session_store.users["user-1"] = {
        "user_id": "user-1",
        "onboarding_status": "deferred",
        "onboarding_step": "final_confirmation",
        "onboarding_data": {"assistant_name": "小橘子"},
    }
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        ask = websocket.receive_json()

    assert ask["type"] == "onboarding.ask"
    assert ask["step"] == "greeting"
    assert session_store.users["user-1"]["onboarding_status"] == "in_progress"
    assert session_store.users["user-1"]["onboarding_data"] == {}


def test_pending_normalization_onboarding_does_not_restart_on_next_hello() -> None:
    """Verify pending-normalization users can reconnect without onboarding prompts."""

    session_store = RecordingSessionStore()
    session_store.users["user-1"] = {
        "user_id": "user-1",
        "onboarding_status": "pending_normalization",
        "onboarding_step": "pending_normalization",
        "onboarding_data": {"assistant_name": "你叫橘橘橘"},
    }
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )

    assert session_store.users["user-1"]["onboarding_status"] == "pending_normalization"


def test_websocket_onboarding_rejects_step_mismatch() -> None:
    """Verify stale onboarding replies do not advance the flow."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True
    client = TestClient(create_app(session_store=session_store))

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "assistant_name",
                "content": "小橘子",
            }
        )

        assert websocket.receive_json() == {
            "type": "onboarding.error",
            "session_id": "session-1",
            "user_id": "user-1",
            "onboarding_id": "onboarding:user-1",
            "message": "Onboarding step does not match current progress.",
        }


def test_websocket_onboarding_memory_failure_keeps_status_in_progress() -> None:
    """Verify final confirmation memory failures do not complete onboarding."""

    session_store = RecordingSessionStore()
    session_store.enable_onboarding_for_new_users = True

    async def failing_memory_writer(agent_url, payload):  # noqa: ANN001, ARG001
        raise AgentMemoryError("memory unavailable")

    client = TestClient(
        create_app(
            session_store=session_store,
            onboarding_memory_writer=failing_memory_writer,
            onboarding_normalizer=_identity_onboarding_normalizer,
        )
    )
    replies = [
        ("greeting", "你好"),
        ("start_confirmation", "yes"),
        ("assistant_name", "默认"),
        ("thinking_style", "默认"),
        ("speaking_style", "简洁"),
        ("assistant_identity", "默认"),
        ("user_name", "李雷"),
        ("user_occupation", "工程师"),
        ("gender_preference", "男"),
    ]

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "client.hello",
                "session_id": "session-1",
                "user_id": "user-1",
                "source": "tui",
            }
        )
        websocket.receive_json()
        websocket.receive_json()
        for step, content in replies:
            websocket.send_json(
                {
                    "type": "onboarding.reply",
                    "session_id": "session-1",
                    "user_id": "user-1",
                    "onboarding_id": "onboarding:user-1",
                    "step": step,
                    "content": content,
                }
            )
            event = websocket.receive_json()

        assert event["step"] == "final_confirmation"
        websocket.send_json(
            {
                "type": "onboarding.reply",
                "session_id": "session-1",
                "user_id": "user-1",
                "onboarding_id": "onboarding:user-1",
                "step": "final_confirmation",
                "content": "确认",
            }
        )
        event = websocket.receive_json()
        assert event == {
            "type": "onboarding.error",
            "session_id": "session-1",
            "user_id": "user-1",
            "onboarding_id": "onboarding:user-1",
            "message": "memory unavailable",
        }

    assert session_store.users["user-1"]["onboarding_status"] == "in_progress"
    assert session_store.users["user-1"]["onboarding_step"] == "final_confirmation"


def test_connection_manager_sends_to_all_matching_session_clients() -> None:
    manager = ConnectionManager()
    first = FakePushWebSocket()
    second = FakePushWebSocket()
    other = FakePushWebSocket()
    payload = {"type": "scheduled_task.completed", "content": "drink water"}

    async def run_test() -> int:
        """Register three sockets and dispatch to one user/session route."""

        await manager.register("user-1", "session-1", first)  # type: ignore[arg-type]
        await manager.register("user-1", "session-1", second)  # type: ignore[arg-type]
        await manager.register("user-1", "session-2", other)  # type: ignore[arg-type]
        return await manager.send_to_session(
            user_id="user-1",
            session_id="session-1",
            payload=payload,
        )

    assert asyncio.run(run_test()) == 2
    assert first.sent == [payload]
    assert second.sent == [payload]
    assert other.sent == []


def test_connection_manager_removes_failed_socket() -> None:
    manager = ConnectionManager()
    stale = FailingPushWebSocket()
    payload = {"type": "scheduled_task.completed", "content": "drink water"}

    async def run_test() -> tuple[int, int]:
        """Trigger a send failure and return sent and remaining connection counts."""

        await manager.register("user-1", "session-1", stale)  # type: ignore[arg-type]
        sent = await manager.send_to_session(
            user_id="user-1",
            session_id="session-1",
            payload=payload,
        )
        remaining = await manager.count(user_id="user-1", session_id="session-1")
        return sent, remaining

    assert asyncio.run(run_test()) == (0, 0)


def test_scheduler_notification_dispatch_routes_by_user_and_session() -> None:
    manager = ConnectionManager()
    matching = FakePushWebSocket()
    non_matching = FakePushWebSocket()
    payload = {
        "type": "scheduled_task.completed",
        "user_id": "user-1",
        "session_id": "session-1",
        "content": "drink water",
    }

    async def run_test() -> None:
        """Dispatch one decoded scheduler event to only its registered route."""

        await manager.register("user-1", "session-1", matching)  # type: ignore[arg-type]
        await manager.register("user-1", "session-2", non_matching)  # type: ignore[arg-type]
        await dispatch_scheduler_notification(payload, connection_manager=manager)

    asyncio.run(run_test())
    assert matching.sent == [payload]
    assert non_matching.sent == []


def test_scheduler_notification_dispatch_also_publishes_to_channel_broker() -> None:
    from orange_gateway.channel.events import ChannelEventBroker, ChannelEventSubscription

    manager = ConnectionManager()
    websocket = FakePushWebSocket()
    broker = ChannelEventBroker()
    payload = {
        "type": "scheduled_task.completed",
        "user_id": "user-1",
        "session_id": "session-1",
        "task_id": "task-1",
        "run_id": "run-1",
        "content": "drink water",
        "status": "succeeded",
    }

    async def run_test() -> dict[str, object]:
        """Dispatch one event and capture both WebSocket and SSE-broker delivery."""

        await manager.register("user-1", "session-1", websocket)  # type: ignore[arg-type]
        subscription = ChannelEventSubscription(
            channel="langchain-web",
            tenant_id="user-1",
            user_id="user-1",
            session_id="session-1",
        )
        stream = broker.subscribe(subscription)
        pending = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0)
        await dispatch_scheduler_notification(
            payload,
            connection_manager=manager,
            channel_event_broker=broker,
        )
        event = await pending
        await stream.aclose()
        return {"event": event}

    result = asyncio.run(run_test())
    event = result["event"]

    # WebSocket (TUI) receives the raw notification; SSE (Web UI) receives a rendered channel event
    # carrying the same identity so the broker subscription matches it.
    assert websocket.sent == [payload]
    assert event["event"] == "scheduled_task.completed"
    assert event["channel"] == "langchain-web"
    assert event["tenant_id"] == "user-1"
    assert event["session_id"] == "session-1"
    assert event["payload"]["content"] == "drink water"
    assert event["payload"]["task_id"] == "task-1"


def test_gateway_starts_scheduler_notification_listener_and_logs(caplog) -> None:  # noqa: ANN001
    listener = RecordingSchedulerNotificationListener()
    config = GatewayConfig(agent_url="http://agent.test")
    config.scheduler.notification.enabled = True
    config.scheduler.notification.redis.channel = "events"
    app = create_app(
        config,
        scheduler_notification_listener_factory=lambda: listener,
    )

    with caplog.at_level("INFO", logger="orange_gateway"):
        with TestClient(app) as _client:
            assert listener.started.wait(timeout=1)

    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "gateway.scheduler_notifications.started channel=events")


def test_scheduler_notification_listener_dispatches_completed_messages(caplog) -> None:  # noqa: ANN001
    manager = ConnectionManager()
    matching = FakePushWebSocket()
    pubsub = FakeSchedulerPubSub(
        [
            {"type": "subscribe"},
            {
                "type": "message",
                "data": (
                    '{"type":"scheduled_task.completed","user_id":"user-1",'
                    '"session_id":"session-1","content":"drink water"}'
                ),
            },
        ]
    )
    listener = RedisSchedulerNotificationListener(
        FakeSchedulerRedisClient(pubsub),
        channel="events",
    )

    async def run_test() -> None:
        """Drive the listener loop until the scripted message is consumed."""

        await manager.register("user-1", "session-1", matching)  # type: ignore[arg-type]
        await listener.listen(
            lambda payload: dispatch_scheduler_notification(payload, connection_manager=manager)
        )

    with caplog.at_level("INFO", logger="orange_gateway"):
        asyncio.run(run_test())

    assert matching.sent[0]["content"] == "drink water"
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "gateway.scheduler_notifications.subscribed channel=events")
    assert _logged(messages, "gateway.scheduler_notifications.received channel=events")
    assert _logged(messages, "gateway.scheduler_notifications.dispatched user_id=user-1")


def test_scheduler_notification_task_done_callback_logs_failures(
    caplog,
) -> None:  # noqa: ANN001
    async def fail_listener() -> None:
        """Raise a deterministic listener task failure."""

        raise RuntimeError("listener crashed")

    async def run_test() -> None:
        """Create a failed task and let the done callback inspect it."""

        task = asyncio.create_task(fail_listener())
        task.add_done_callback(_log_scheduler_notification_task_done)
        await asyncio.sleep(0)

    with caplog.at_level("ERROR", logger="orange_gateway"):
        asyncio.run(run_test())

    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "gateway.scheduler_notifications.task_failed")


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
    session_store.input_records.append(
        {
            "input_id": "input-1",
            "user_id": "user-1",
            "session_id": "abc",
            "terminal_info": {"source": "tui"},
            "input": "Pick one",
            "status": "waiting_for_user",
            "result": "before",
            "interrupt_id": "interrupt-1",
            "interrupt_kind": "choice",
            "interrupt_message": "Pick one",
            "interrupt_options": ["A", "B"],
            "response_time_ms": 10,
        }
    )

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

    assert session_store.input_records[1]["reply_to_interrupt_id"] == "interrupt-1"
    assert session_store.input_records[1]["parent_input_id"] == "input-1"
    assert session_store.input_records[1]["status"] == "succeeded"


def test_websocket_chat_message_validates_and_enqueues_attachment(tmp_path) -> None:  # noqa: ANN001
    """Verify WebSocket attachments are stored in workspace before queueing."""

    session_store = RecordingSessionStore()
    producer = RecordingKafkaProducer()
    attachment = {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "content_base64": "aGVsbG8=",
    }
    client = TestClient(
        create_app(
            config=GatewayConfig(attachment_workspace_dir=tmp_path),
            session_store=session_store,
            channel_ingress_producer=producer,
            channel_egress_worker_factory=IdleChannelEgressWorker,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "content": "parse this",
                "source": "tui",
                "attachments": [attachment],
            }
        )
        deadline = time.monotonic() + 1.0
        while len(producer.messages) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

    assert len(producer.messages) == 1
    published = producer.messages[0]
    assert published["key"] == "tui:user-1:abc"
    value = published["value"]
    expected_attachment = {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
    }
    assert len(value["attachments"]) == 1
    attachment_meta = value["attachments"][0]
    assert attachment_meta["filename"] == expected_attachment["filename"]
    assert attachment_meta["mime_type"] == expected_attachment["mime_type"]
    assert attachment_meta["size_bytes"] == expected_attachment["size_bytes"]
    assert attachment_meta["temporary_relative_path"].startswith("user-1/upload/")
    assert attachment_meta["temporary_relative_path"].endswith("/note.txt")
    assert value["metadata"]["agent_payload"]["attachments"] == value["attachments"]
    stored_path = tmp_path / attachment_meta["temporary_relative_path"]
    assert stored_path.read_text(encoding="utf-8") == "hello"
    conversation_message = CanonicalInboundMessage.from_dict(value).to_conversation_message()
    assert conversation_message.metadata["attachments"] == value["attachments"]
    assert "content_base64" not in conversation_message.metadata["attachments"][0]
    assert conversation_message.metadata["agent_payload"]["attachments"] == value["attachments"]


def test_store_base64_attachment_uses_unique_upload_paths(tmp_path) -> None:
    """Verify same-name attachments do not overwrite each other on disk."""

    attachment = {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "content_base64": "aGVsbG8=",
    }
    first = store_base64_attachment(
        attachment=attachment,
        user_id="user-1",
        workspace_dir=tmp_path,
    )
    second = store_base64_attachment(
        attachment={**attachment, "content_base64": "d29ybGQ=", "size_bytes": 5},
        user_id="user-1",
        workspace_dir=tmp_path,
    )

    assert first.relative_path != second.relative_path
    assert first.absolute_path.read_text(encoding="utf-8") == "hello"
    assert second.absolute_path.read_text(encoding="utf-8") == "world"
    assert first.absolute_path.parent.parent.name == "upload"
    assert second.absolute_path.parent.parent.name == "upload"


@pytest.mark.parametrize(
    ("attachments", "message"),
    [
        ([{"filename": "a.txt"}], "Attachment MIME type must not be empty."),
        (
            [
                {
                    "filename": "a.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 1,
                    "content_base64": "YQ==",
                },
                {
                    "filename": "b.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 1,
                    "content_base64": "Yg==",
                },
            ],
            "Only one attachment is supported.",
        ),
        (
            [
                {
                    "filename": "a.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 1,
                    "content_base64": "not-base64",
                }
            ],
            "Attachment content must be valid base64.",
        ),
        (
            [
                {
                    "filename": "a.exe",
                    "mime_type": "application/octet-stream",
                    "size_bytes": 1,
                    "content_base64": "YQ==",
                }
            ],
            "Attachment MIME type is not supported.",
        ),
        (
            [
                {
                    "filename": "a.exe",
                    "mime_type": "text/plain",
                    "size_bytes": 1,
                    "content_base64": "YQ==",
                }
            ],
            "Attachment file extension is not supported.",
        ),
        (
            [
                {
                    "filename": "a.txt",
                    "mime_type": "image/png",
                    "size_bytes": 1,
                    "content_base64": "YQ==",
                }
            ],
            "Attachment MIME type does not match file extension.",
        ),
        (
            [
                {
                    "filename": "a.txt",
                    "mime_type": "text/plain",
                    "size_bytes": MAX_ATTACHMENT_BYTES + 1,
                    "content_base64": "YQ==",
                }
            ],
            "Attachment exceeds the 10 MiB limit.",
        ),
    ],
)
def test_websocket_rejects_invalid_attachments(
    attachments: list[dict[str, object]],
    message: str,
) -> None:
    """Reject malformed or oversized WebSocket attachment payloads."""

    session_store = RecordingSessionStore()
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
                "content": "parse this",
                "source": "tui",
                "attachments": attachments,
            }
        )

        assert _receive_without_trace(websocket) == {
            "type": "chat.error",
            "session_id": "default",
            "message": "服务暂时遇到问题，请稍后重试。",
        }

    assert not agent_called
    assert session_store.input_records == []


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

    assert session_store.input_records[0]["status"] == "waiting_for_user"
    assert session_store.input_records[0]["result"] == "before"
    assert session_store.input_records[0]["interrupt_id"] == "interrupt-1"
    assert session_store.input_records[0]["interrupt_kind"] == "choice"
    assert session_store.input_records[0]["interrupt_message"] == "Pick one"
    assert session_store.input_records[0]["interrupt_options"] == ["A", "B"]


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
            "group": "",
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


def test_gateway_trace_payload_preserves_plan_update_fields() -> None:
    payload = {
        "kind": "plan_update",
        "message": "执行计划更新：进行中：Inspect files",
        "group": "plan",
        "todos": [{"content": "Inspect files", "status": "in_progress"}],
        "total": 1,
        "raw": "ignored",
    }

    assert websocket_trace_payload(payload) == {
        "kind": "plan_update",
        "message": "执行计划更新：进行中：Inspect files",
        "group": "plan",
        "todos": [{"content": "Inspect files", "status": "in_progress"}],
        "total": 1,
    }
    assert worker_trace_payload(payload) == {
        "kind": "plan_update",
        "message": "执行计划更新：进行中：Inspect files",
        "group": "plan",
        "todos": [{"content": "Inspect files", "status": "in_progress"}],
        "total": 1,
    }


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


def test_websocket_stops_consuming_agent_stream_after_done() -> None:
    session_store = RecordingSessionStore()

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        yield "done", {"session_id": payload["session_id"], "trace_id": payload["trace_id"]}
        await asyncio.sleep(1)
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
            "type": "chat.done",
            "trace_id": "trace-1",
            "session_id": "abc",
        }
        started_at = time.perf_counter()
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
        assert time.perf_counter() - started_at < 0.5
        assert websocket.receive_json() == {
            "type": "chat.done",
            "trace_id": "trace-2",
            "session_id": "abc",
        }

    assert session_store.input_records[0]["status"] == "succeeded"
    assert session_store.input_records[1]["status"] == "succeeded"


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
            "group": "",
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


def test_websocket_queue_enabled_enqueues_message_without_agent_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify queue mode turns WebSocket chat into canonical ingress without queued UI echo."""

    session_store = RecordingSessionStore()
    producer = RecordingKafkaProducer()
    agent_called = False
    sent_payloads: list[dict[str, object]] = []

    async def fake_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        nonlocal agent_called
        agent_called = True
        yield "done", {}  # pragma: no cover

    async def record_send_logged(websocket, payload):  # noqa: ANN001
        """Record gateway WebSocket output without relying on blocking receives."""

        sent_payloads.append(dict(payload))
        await websocket.send_json(payload)

    monkeypatch.setattr(
        "orange_gateway.api.websocket.handler._send_logged",
        record_send_logged,
    )

    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        agent_streamer=fake_agent_streamer,
        session_store=session_store,
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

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
        deadline = time.monotonic() + 1.0
        while len(producer.messages) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

    assert not agent_called
    assert all(payload.get("type") != "chat.queued" for payload in sent_payloads)
    assert len(producer.messages) == 1
    published = producer.messages[0]
    assert published["topic"] is None
    assert published["key"] == "tui:user-1:abc"
    value = published["value"]
    assert value["idempotency_key"] == "trace-1"
    assert value["conversation_key"] == "tui:user-1:abc"
    assert value["channel"] == "tui"
    assert value["tenant_id"] == "user-1"
    assert value["conversation_id"] == "abc"
    assert value["session_id"] == "abc"
    assert value["body"] == "hello"
    assert session_store.input_records[0]["status"] == "queued"


def test_websocket_queue_enabled_uses_client_idempotency_key() -> None:
    """Verify WebSocket ingress can dedupe by client id independently from trace IDs."""

    session_store = RecordingSessionStore()
    producer = RecordingKafkaProducer()
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        session_store=session_store,
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "idempotency_key": "client-message-1",
                "content": "hello",
                "source": "tui",
            }
        )
        deadline = time.monotonic() + 1.0
        while len(producer.messages) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

    value = producer.messages[0]["value"]
    assert value["idempotency_key"] == "client-message-1"
    assert value["metadata"]["trace_id"] == "trace-1"
    assert value["metadata"]["idempotency_key"] == "client-message-1"
    assert "idempotency_key" not in value["metadata"]["agent_payload"]
    assert "client_message_id" not in value["metadata"]["agent_payload"]


def test_websocket_queue_enqueue_failure_marks_audit_failed() -> None:
    """Verify transient ingress failures return chat.error without leaving queued audit."""

    session_store = RecordingSessionStore()
    producer = FailingKafkaProducer(TimeoutError("redis timed out"))
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        session_store=session_store,
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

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
            "type": "chat.error",
            "trace_id": "trace-1",
            "session_id": "abc",
            "message": "服务暂时遇到问题，请稍后重试。",
        }

    assert session_store.input_records[0]["status"] == "failed"
    assert "TimeoutError" in str(session_store.input_records[0]["error_message"])


def test_websocket_queue_enabled_preserves_web_ui_source() -> None:
    """Verify Web UI WebSocket chat is enqueued under a web-ui conversation key."""

    session_store = RecordingSessionStore()
    producer = RecordingKafkaProducer()
    app = create_app(
        GatewayConfig(
            agent_url="http://agent.test",
            heartbeat={"enabled": False},
            scheduler={"notification": {"enabled": False}},
        ),
        session_store=session_store,
        channel_ingress_producer=producer,
        channel_egress_worker_factory=IdleChannelEgressWorker,
    )
    client = TestClient(app)

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-web-1",
                "content": "hello",
                "source": "web-ui",
                "terminal": {"client": "orange-channel-web-ui", "platform": "web"},
            }
        )
        deadline = time.monotonic() + 1.0
        while len(producer.messages) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

    assert len(producer.messages) == 1
    published = producer.messages[0]
    value = published["value"]
    assert published["key"] == "web-ui:user-1:abc"
    assert value["conversation_key"] == "web-ui:user-1:abc"
    assert value["channel"] == "web-ui"
    assert value["metadata"]["source"] == "web-ui"
    assert value["metadata"]["agent_payload"]["source"] == "web-ui"
    assert session_store.terminal_infos == [
        {
            "source": "web-ui",
            "terminal": {"client": "orange-channel-web-ui", "platform": "web"},
        }
    ]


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


def test_websocket_new_session_command_clears_invalidated_session_queue() -> None:
    """Verify explicit new-session commands schedule Redis cleanup for the old session."""

    session_store = RecordingSessionStore()
    session_store.active_sessions["user-1"] = "abc"
    producer = RecordingCleanupIngressProducer()

    client = TestClient(
        create_app(
            session_store=session_store,
            channel_ingress_producer=producer,
        )
    )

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
        assert producer.cleanup_event.wait(timeout=1.0)

    assert producer.cleared_sessions == ["tui:user-1:abc"]


def test_websocket_new_session_command_clears_web_ui_session_queue() -> None:
    """Verify Web UI new-session cleanup uses the web-ui source, not the TUI source."""

    session_store = RecordingSessionStore()
    session_store.active_sessions["user-1"] = "abc"
    producer = RecordingCleanupIngressProducer()

    client = TestClient(
        create_app(
            session_store=session_store,
            channel_ingress_producer=producer,
        )
    )

    with client.websocket_connect("/v1/ws") as websocket:
        websocket.send_json(
            {
                "type": "chat.message",
                "session_id": "abc",
                "user_id": "user-1",
                "content": "/new-session",
                "source": "web-ui",
            }
        )

        assert _receive_without_trace(websocket) == {
            "type": "session.created",
            "session_id": "new-session-1",
            "user_id": "user-1",
        }
        assert producer.cleanup_event.wait(timeout=1.0)

    assert producer.cleared_sessions == ["web-ui:user-1:abc"]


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
                "terminal": {"client": "orange-channel-tui", "platform": "test"},
            }
        )
        websocket.receive_json()
        websocket.receive_json()

    assert session_store.terminal_infos == [
        {
            "source": "tui",
            "terminal": {"client": "orange-channel-tui", "platform": "test"},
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
            "message": "服务暂时遇到问题，请稍后重试。",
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
            "message": "服务暂时遇到问题，请稍后重试。",
        }

    assert session_store.input_records[0]["status"] == "failed"
    assert session_store.input_records[0]["error_message"] == "服务暂时遇到问题，请稍后重试。"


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
            "message": "服务暂时遇到问题，请稍后重试。",
        }


def test_websocket_uses_custom_public_error_message() -> None:
    session_store = RecordingSessionStore()

    async def failing_agent_streamer(agent_url, payload):  # noqa: ANN001, ARG001
        raise AgentStreamError("agent unavailable")
        yield "done", {}  # pragma: no cover

    client = TestClient(
        create_app(
            GatewayConfig(
                agent_url="http://agent.test",
                public_error_message="Custom public error.",
            ),
            agent_streamer=failing_agent_streamer,
            session_store=session_store,
        )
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
            "message": "Custom public error.",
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
            "message": "服务暂时遇到问题，请稍后重试。",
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
            "message": "服务暂时遇到问题，请稍后重试。",
        }

    assert not agent_called
    assert session_store.active_sessions == {"user-1": "abc"}
    assert session_store.invalid_sessions == []
    assert session_store.terminal_infos == []


def _logged(messages: list[str], expected: str) -> bool:
    return any(expected in message for message in messages)
