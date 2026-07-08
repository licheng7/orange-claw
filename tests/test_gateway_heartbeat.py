import asyncio
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from orange_common.runtime import get_background_task_manager
from orange_gateway import GatewayConfig, create_app
from orange_gateway.heartbeat import GatewayHeartbeatRunner, MongoHeartbeatRunStore
from orange_gateway.maintenance.utils import duration_ms
from orange_gateway.websocket_manager import ConnectionManager


class FakeInsertResult:
    """Mongo insert result fake used by heartbeat store tests."""

    def __init__(self, inserted_id: str) -> None:
        """Store the fake inserted identifier."""

        self.inserted_id = inserted_id


class FakeCursor:
    """Small sortable cursor fake for Mongo find results."""

    def __init__(self, documents: list[dict[str, Any]]) -> None:
        """Store matching documents for later sorting and iteration."""

        self._documents = documents

    def sort(self, field_name: str, direction: int) -> "FakeCursor":
        """Sort documents in place using a PyMongo-like API."""

        self._documents.sort(
            key=lambda document: document.get(field_name),
            reverse=direction < 0,
        )
        return self

    def __iter__(self):  # noqa: ANN204
        """Return an iterator over copied Mongo documents."""

        return iter(deepcopy(self._documents))


class FakeCollection:
    """Mongo collection fake with the methods used by heartbeat persistence."""

    def __init__(self) -> None:
        """Initialize document and index storage."""

        self.documents: list[dict[str, Any]] = []
        self.indexes: list[dict[str, Any]] = []

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        """Record an index creation request."""

        self.indexes.append({"keys": keys, **kwargs})
        return str(kwargs.get("name", len(self.indexes)))

    def insert_one(self, document: dict[str, Any]) -> FakeInsertResult:
        """Insert a copied document into fake storage."""

        self.documents.append(deepcopy(document))
        return FakeInsertResult(str(len(self.documents)))

    def find_one(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        """Return the first matching copied document."""

        for document in self.documents:
            if _matches(document, filter_query):
                return deepcopy(document)
        return None

    def find(self, filter_query: dict[str, Any]) -> FakeCursor:
        """Return matching copied documents wrapped in a fake cursor."""

        return FakeCursor(
            [document for document in self.documents if _matches(document, filter_query)]
        )

    def update_one(
        self,
        filter_query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> None:
        """Apply a simple $set update to the first matching document."""

        for document in self.documents:
            if _matches(document, filter_query):
                document.update(update.get("$set", {}))
                return
        if upsert:
            document = dict(filter_query)
            document.update(update.get("$set", {}))
            self.documents.append(document)


class FakeWebSocket:
    """WebSocket fake that records JSON payloads sent by ConnectionManager."""

    def __init__(self) -> None:
        """Initialize an empty sent payload list."""

        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        """Record one outbound WebSocket payload."""

        self.sent.append(payload)


class RecordingIngressProducer:
    """Redis ingress producer fake that records queued heartbeat payloads."""

    def __init__(self, *, fail: bool = False) -> None:
        """Initialize recorded queue sends and optional failure mode."""

        self.fail = fail
        self.messages: list[dict[str, Any]] = []

    async def send(self, topic: str | None = None, *, key: str, value: dict[str, Any]) -> None:
        """Record one canonical inbound send or raise a deterministic failure."""

        if self.fail:
            raise RuntimeError("queue unavailable")
        self.messages.append({"topic": topic, "key": key, "value": deepcopy(value)})


def _matches(document: dict[str, Any], filter_query: dict[str, Any]) -> bool:
    """Return whether a fake Mongo document matches exact equality predicates."""

    return all(document.get(key) == expected for key, expected in filter_query.items())


def _store() -> MongoHeartbeatRunStore:
    """Create a heartbeat store backed by a fake Mongo collection."""

    return MongoHeartbeatRunStore(FakeCollection())


def _create_run(
    store: MongoHeartbeatRunStore,
    *,
    run_id: str = "heartbeat-1",
    started_at: datetime | None = None,
) -> dict[str, Any]:
    """Insert one running heartbeat run for store tests."""

    prepare_request = {
        "user_id": "user-1",
        "session_id": "session-1",
        "trace_id": run_id,
        "timezone": "UTC",
        "triggered_at": "2026-06-18T00:00:00+00:00",
    }
    return store.create_run(
        run_id=run_id,
        user_id="user-1",
        session_id="session-1",
        trace_id=run_id,
        timezone="UTC",
        triggered_at="2026-06-18T00:00:00+00:00",
        prepare_request=prepare_request,
        now=started_at or datetime(2026, 6, 18, tzinfo=UTC),
    )


def test_gateway_heartbeat_scans_online_websocket_sessions_only() -> None:
    """Verify runner uses ConnectionManager online sessions and never a session store."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        producer = RecordingIngressProducer()
        prepare_calls: list[dict[str, Any]] = []

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Record prepare payloads and request a heartbeat run."""

            assert agent_url == "http://agent.test"
            prepare_calls.append(payload)
            return {"should_run": True, "agent_input": "run heartbeat"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=producer,
            interval_seconds=1800,
        )

        await runner.run_once()

        assert [(call["user_id"], call["session_id"]) for call in prepare_calls] == [
            ("user-1", "session-1")
        ]
        assert websocket.sent == []
        assert len(producer.messages) == 1
        queued = producer.messages[0]["value"]
        assert producer.messages[0]["key"] == "tui:user-1:session-1"
        assert queued["body"] == "run heartbeat"
        assert queued["metadata"]["execution_source"] == "heartbeat"
        assert queued["metadata"]["agent_payload"]["source"] == "heartbeat"

    asyncio.run(run())


def test_gateway_heartbeat_uses_recorded_session_timezone() -> None:
    """Verify heartbeat prepare and Agent stream use the online session timezone."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        await connection_manager.set_session_timezone(
            user_id="user-1",
            session_id="session-1",
            timezone="Asia/Shanghai",
        )
        prepare_calls: list[dict[str, Any]] = []
        producer = RecordingIngressProducer()

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Record the prepare payload and request one heartbeat turn."""

            prepare_calls.append(payload)
            return {"should_run": True, "agent_input": "run heartbeat"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=producer,
            interval_seconds=1800,
        )

        await runner.run_once()

        assert prepare_calls[0]["timezone"] == "Asia/Shanghai"
        queued = producer.messages[0]["value"]
        assert queued["metadata"]["agent_payload"]["timezone"] == "Asia/Shanghai"
        assert websocket.sent == []

    asyncio.run(run())


def test_gateway_heartbeat_falls_back_to_runner_default_timezone() -> None:
    """Verify sessions without a recorded timezone use the runner default."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        prepare_calls: list[dict[str, Any]] = []
        producer = RecordingIngressProducer()

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Record the fallback timezone used for heartbeat prepare."""

            prepare_calls.append(payload)
            return {"should_run": True, "agent_input": "run heartbeat"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=producer,
            interval_seconds=1800,
            default_timezone="America/New_York",
        )

        await runner.run_once()

        assert prepare_calls[0]["timezone"] == "America/New_York"
        queued = producer.messages[0]["value"]
        assert queued["metadata"]["agent_payload"]["timezone"] == "America/New_York"

    asyncio.run(run())


def test_gateway_heartbeat_unregister_clears_session_timezone() -> None:
    """Verify offline sessions lose timezone state and stop participating."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        await connection_manager.set_session_timezone(
            user_id="user-1",
            session_id="session-1",
            timezone="Asia/Shanghai",
        )
        await connection_manager.unregister_websocket(websocket)
        prepare_calls: list[dict[str, Any]] = []

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Record unexpected prepare calls after the session goes offline."""

            prepare_calls.append(payload)
            return {"should_run": True, "agent_input": "run heartbeat"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=RecordingIngressProducer(),
            interval_seconds=1800,
        )

        await runner.run_once()

        assert await connection_manager.active_sessions() == []
        assert (
            await connection_manager.get_session_timezone(
                user_id="user-1",
                session_id="session-1",
                default_timezone="UTC",
            )
            == "UTC"
        )
        assert prepare_calls == []

    asyncio.run(run())


def test_gateway_heartbeat_skips_session_already_running() -> None:
    """Verify overlapping scans do not start two heartbeat runs for one session."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        started = asyncio.Event()
        release = asyncio.Event()
        prepare_calls = 0

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Block the first prepare call so the second scan observes running state."""

            nonlocal prepare_calls
            prepare_calls += 1
            started.set()
            await release.wait()
            return {"should_run": False, "skipped_reason": "test"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=RecordingIngressProducer(),
            interval_seconds=1800,
        )

        first = asyncio.create_task(runner.run_once())
        await started.wait()
        await runner.run_once()
        release.set()
        await first

        assert prepare_calls == 1
        assert websocket.sent == []

    asyncio.run(run())


def test_gateway_heartbeat_loop_skips_next_tick_when_session_still_running() -> None:
    """Verify the periodic loop continues scanning while a session run is in flight."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        started = asyncio.Event()
        prepare_calls = 0

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Hold the first run long enough for several loop ticks."""

            nonlocal prepare_calls
            prepare_calls += 1
            started.set()
            await asyncio.sleep(0.05)
            return {"should_run": False, "skipped_reason": "test"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=RecordingIngressProducer(),
            interval_seconds=0.005,
        )

        task = asyncio.create_task(runner.run_forever())
        await started.wait()
        await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await runner.close()

        assert prepare_calls == 1

    asyncio.run(run())


def test_gateway_heartbeat_does_not_enqueue_when_prepare_false_or_empty_input() -> None:
    """Verify false prepare and empty Agent input both skip Redis queue writes."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        producer_false = RecordingIngressProducer()
        producer_empty = RecordingIngressProducer()

        async def prepare_false(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Return should_run false for the first runner."""

            return {"should_run": False, "skipped_reason": "no_entries"}

        async def prepare_empty(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Return should_run true without usable Agent input."""

            return {"should_run": True, "agent_input": "   "}

        runner_false = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare_false,
            channel_ingress_producer=producer_false,
            interval_seconds=1800,
        )
        runner_empty = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare_empty,
            channel_ingress_producer=producer_empty,
            interval_seconds=1800,
        )

        await runner_false.run_once()
        await runner_empty.run_once()

        assert websocket.sent == []
        assert producer_false.messages == []
        assert producer_empty.messages == []

    asyncio.run(run())


def test_gateway_heartbeat_close_cancels_shared_background_tasks() -> None:
    """Verify the runner closes the shared session task manager on shutdown."""

    async def run() -> None:
        manager = get_background_task_manager(
            "orange-gateway.heartbeat-sessions",
            max_concurrency=2,
            logger_name="orange_gateway",
        )
        connection_manager = ConnectionManager()
        await connection_manager.register("user-1", "session-1", FakeWebSocket())
        blocker = asyncio.Event()

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Hold the session run open until shutdown kicks in."""

            await blocker.wait()
            return {"should_run": False, "skipped_reason": "closed"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=RecordingIngressProducer(),
            interval_seconds=1800,
            background_task_manager=manager,
        )
        task = asyncio.create_task(runner.run_once())
        await asyncio.sleep(0)
        await runner.close()
        blocker.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert manager.closed
        assert manager.active_count == 0

    asyncio.run(run())


def test_heartbeat_run_store_creates_expected_indexes() -> None:
    """Verify heartbeat persistence creates run, session, and trace indexes."""

    collection = FakeCollection()
    MongoHeartbeatRunStore(collection)

    assert collection.indexes == [
        {"keys": [("run_id", 1)], "unique": True, "name": "run_id_unique"},
        {
            "keys": [("user_id", 1), ("session_id", 1), ("started_at", -1)],
            "name": "user_session_started_at",
        },
        {"keys": [("trace_id", 1)], "name": "trace_id"},
    ]


def test_heartbeat_run_store_creates_running_record_before_completion() -> None:
    """Verify create_run stores the initial running lifecycle record."""

    store = _store()
    run = _create_run(store)

    assert run["run_id"] == "heartbeat-1"
    assert run["trace_id"] == "heartbeat-1"
    assert run["status"] == "running"
    assert run["prepare_request"]["user_id"] == "user-1"
    assert run["prepare_response"] is None
    assert run["finished_at"] is None
    assert store.has_running_session(user_id="user-1", session_id="session-1") is True
    assert store.has_running_session(user_id="user-1", session_id="missing") is False


def test_heartbeat_run_store_updates_terminal_statuses() -> None:
    """Verify skipped, succeeded, and failed completions update heartbeat records."""

    store = _store()
    base_time = datetime(2026, 6, 18, tzinfo=UTC)
    _create_run(store, run_id="skip", started_at=base_time)
    _create_run(store, run_id="success", started_at=base_time)
    _create_run(store, run_id="failed", started_at=base_time)

    store.complete_skipped(
        run_id="skip",
        skipped_reason="no_entries",
        prepare_response={"should_run": False, "selected_entries": []},
        now=base_time + timedelta(seconds=1),
    )
    store.complete_success(
        run_id="success",
        prepare_response={"should_run": True, "selected_entries": [{"id": "entry-1"}]},
        agent_input="input",
        agent_output="output",
        selected_entries=[{"id": "entry-1"}],
        now=base_time + timedelta(seconds=2),
    )
    store.complete_failure(
        run_id="failed",
        error_message="agent exploded",
        prepare_response={"should_run": True},
        agent_input="input",
        agent_output="partial",
        now=base_time + timedelta(seconds=3),
    )

    runs = {run["run_id"]: run for run in store.list_runs(
        user_id="user-1",
        session_id="session-1",
        limit=10,
    )}
    assert runs["skip"]["status"] == "skipped"
    assert runs["skip"]["skipped_reason"] == "no_entries"
    assert runs["success"]["status"] == "succeeded"
    assert runs["success"]["agent_input"] == "input"
    assert runs["success"]["agent_output_preview"] == "output"
    assert runs["success"]["selected_entries"] == [{"id": "entry-1"}]
    assert runs["failed"]["status"] == "failed"
    assert runs["failed"]["error_message"] == "agent exploded"
    assert runs["failed"]["duration_ms"] == 3000


def test_heartbeat_duration_handles_naive_started_and_aware_finished() -> None:
    """Verify mixed naive and aware datetimes are normalized before subtraction."""

    started_at = datetime(2026, 6, 18, 0, 0, 0)
    finished_at = datetime(2026, 6, 18, 0, 0, 3, tzinfo=UTC)

    assert duration_ms(started_at, finished_at) == 3000


def test_heartbeat_run_store_completes_naive_started_at() -> None:
    """Verify heartbeat completion handles naive Mongo started_at values safely."""

    store = _store()
    started_at = datetime(2026, 6, 18, 0, 0, 0)
    _create_run(store, run_id="naive-started", started_at=started_at)

    store.complete_success(
        run_id="naive-started",
        prepare_response={"should_run": True},
        agent_input="input",
        agent_output="output",
        now=datetime(2026, 6, 18, 0, 0, 3, tzinfo=UTC),
    )

    record = store.list_runs(user_id="user-1", session_id="session-1")[0]
    assert record["duration_ms"] == 3000
    assert record["finished_at"] == datetime(2026, 6, 18, 0, 0, 3, tzinfo=UTC)


def test_heartbeat_run_store_lists_user_session_newest_first() -> None:
    """Verify list_runs filters by user/session and respects newest-first order."""

    store = _store()
    base_time = datetime(2026, 6, 18, tzinfo=UTC)
    _create_run(store, run_id="old", started_at=base_time)
    _create_run(store, run_id="new", started_at=base_time + timedelta(minutes=1))
    store.create_run(
        run_id="other-session",
        user_id="user-1",
        session_id="session-2",
        trace_id="other-session",
        timezone="UTC",
        triggered_at="2026-06-18T00:00:00+00:00",
        prepare_request={},
        now=base_time + timedelta(minutes=2),
    )

    runs = store.list_runs(user_id="user-1", session_id="session-1", limit=1)

    assert [run["run_id"] for run in runs] == ["new"]


def test_gateway_heartbeat_prepare_skip_writes_skipped_run() -> None:
    """Verify prepare false rounds persist skipped heartbeat run details."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        store = _store()

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Return a skipped prepare response with a selected entry payload."""

            return {
                "should_run": False,
                "skipped_reason": "no_entries",
                "selected_entries": [{"id": "entry-1"}],
            }

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=RecordingIngressProducer(),
            interval_seconds=1800,
            heartbeat_run_store=store,
        )

        await runner.run_once()

        records = store.list_runs(user_id="user-1", session_id="session-1")
        assert websocket.sent == []
        assert records[0]["run_id"] == records[0]["trace_id"]
        assert records[0]["status"] == "skipped"
        assert records[0]["skipped_reason"] == "no_entries"
        assert records[0]["prepare_response"]["selected_entries"] == [{"id": "entry-1"}]

    asyncio.run(run())


def test_gateway_heartbeat_success_queues_running_record() -> None:
    """Verify runnable heartbeat rounds are queued and left running for the worker."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        store = _store()
        producer = RecordingIngressProducer()
        prepare_calls = 0

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Return a runnable heartbeat prepare response."""

            nonlocal prepare_calls
            prepare_calls += 1
            return {
                "should_run": True,
                "agent_input": "run heartbeat",
                "selected_entries": [{"id": "entry-1"}],
            }

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=producer,
            interval_seconds=1800,
            heartbeat_run_store=store,
        )

        await runner.run_once()
        await runner.run_once()

        record = store.list_runs(user_id="user-1", session_id="session-1")[0]
        assert websocket.sent == []
        assert len(producer.messages) == 1
        assert prepare_calls == 1
        assert record["status"] == "running"
        assert record["agent_input"] == ""
        assert record["agent_output"] == ""
        assert record["timezone"] == "UTC"
        queued = producer.messages[0]["value"]
        assert queued["metadata"]["heartbeat_run_id"] == record["run_id"]
        assert queued["metadata"]["heartbeat_agent_input"] == "run heartbeat"
        assert queued["metadata"]["heartbeat_selected_entries"] == [{"id": "entry-1"}]

    asyncio.run(run())


def test_gateway_heartbeat_queue_failure_writes_failed_run() -> None:
    """Verify Redis queue failures persist concise failed heartbeat records."""

    async def run() -> None:
        connection_manager = ConnectionManager()
        websocket = FakeWebSocket()
        await connection_manager.register("user-1", "session-1", websocket)
        store = _store()
        producer = RecordingIngressProducer(fail=True)

        async def prepare(agent_url: str, payload: dict[str, Any]) -> dict[str, Any]:
            """Return a runnable heartbeat prepare response."""

            return {"should_run": True, "agent_input": "run heartbeat"}

        runner = GatewayHeartbeatRunner(
            agent_url="http://agent.test",
            connection_manager=connection_manager,
            heartbeat_preparer=prepare,
            channel_ingress_producer=producer,
            interval_seconds=1800,
            heartbeat_run_store=store,
        )

        await runner.run_once()

        record = store.list_runs(user_id="user-1", session_id="session-1")[0]
        assert websocket.sent == []
        assert record["status"] == "failed"
        assert record["agent_input"] == "run heartbeat"
        assert record["agent_output"] == ""
        assert record["error_message"] == "queue unavailable"

    asyncio.run(run())


def test_api_lists_heartbeat_runs_for_user_session() -> None:
    """Verify heartbeat run API filters by user/session and applies the limit."""

    store = _store()
    base_time = datetime(2026, 6, 18, tzinfo=UTC)
    _create_run(store, run_id="old", started_at=base_time)
    _create_run(store, run_id="new", started_at=base_time + timedelta(minutes=1))
    store.create_run(
        run_id="other-user",
        user_id="user-2",
        session_id="session-1",
        trace_id="other-user",
        timezone="UTC",
        triggered_at="2026-06-18T00:00:00+00:00",
        prepare_request={},
        now=base_time + timedelta(minutes=2),
    )
    client = TestClient(
        create_app(
            GatewayConfig(agent_url="http://agent.test"),
            heartbeat_run_store=store,
        )
    )

    response = client.get(
        "/v1/heartbeat-runs",
        params={"user_id": "user-1", "session_id": "session-1", "limit": 1},
    )

    assert response.status_code == 200
    assert [run["run_id"] for run in response.json()["runs"]] == ["new"]
