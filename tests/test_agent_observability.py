import json

from fastapi.testclient import TestClient
from orange_agent.observability import AgentObservationStore
from orange_agent.service import create_app

from tests.agent_fakes import FakeRuntime, _agent


class MemoryCollection:
    """Tiny Mongo-like collection fake for observation store tests."""

    def __init__(self) -> None:
        """Initialize stored documents and captured index declarations."""

        self.documents: list[dict[str, object]] = []
        self.indexes: list[object] = []

    def create_index(self, keys, **kwargs):  # noqa: ANN001, ANN003
        """Record a requested index without enforcing it."""

        self.indexes.append((keys, kwargs))

    def insert_one(self, document):  # noqa: ANN001
        """Append one document to the in-memory collection."""

        self.documents.append(dict(document))

    def find_one(self, filter):  # noqa: ANN001
        """Return the first document matching equality filters."""

        for document in self.documents:
            if all(document.get(key) == value for key, value in filter.items()):
                return dict(document)
        return None

    def update_one(self, filter, update, upsert=False):  # noqa: ANN001, ANN003
        """Apply simple $set and $setOnInsert updates to the first matching document."""

        for document in self.documents:
            if all(document.get(key) == value for key, value in filter.items()):
                document.update(update.get("$set", {}))
                return None
        if upsert:
            document = dict(filter)
            document.update(update.get("$setOnInsert", {}))
            document.update(update.get("$set", {}))
            self.documents.append(document)
        return None


def _payloads(text: str, event_name: str) -> list[dict[str, object]]:
    """Parse response SSE payloads for one event name."""

    payloads: list[dict[str, object]] = []
    for block in text.strip().split("\n\n"):
        name = ""
        data: dict[str, object] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            if line.startswith("data:"):
                parsed = json.loads(line.removeprefix("data:").strip())
                assert isinstance(parsed, dict)
                data = parsed
        if name == event_name:
            payloads.append(data)
    return payloads


def test_agent_observability_records_one_successful_output_summary() -> None:
    """Verify successful chat streams aggregate deltas into one terminal artifact."""

    runs = MemoryCollection()
    events = MemoryCollection()
    artifacts = MemoryCollection()
    store = AgentObservationStore(runs, events, artifacts)
    agent = _agent(FakeRuntime(), observability={"enabled": True, "max_events_per_run": 10})
    client = TestClient(create_app(agent=agent, observation_store=store))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
            "trace_id": "trace-observe-1",
        },
    )

    assert response.status_code == 200
    assert _payloads(response.text, "done")
    assert len(runs.documents) == 1
    run = runs.documents[0]
    assert run["trace_id"] == "trace-observe-1"
    assert run["status"] == "succeeded"
    assert run["model"] == "fake-model"
    assert run["provider"] == "gpt1"
    assert any(event["kind"] == "request" for event in events.documents)
    assert [artifact["kind"] for artifact in artifacts.documents] == ["output_summary"]
    assert artifacts.documents[0]["payload"]["content_preview"] == "Hello"
    assert artifacts.documents[0]["payload"]["content_chars"] == 5


def test_agent_observability_redacts_secret_like_artifacts() -> None:
    """Verify persisted observation payloads redact secret-looking output text."""

    runs = MemoryCollection()
    events = MemoryCollection()
    artifacts = MemoryCollection()
    store = AgentObservationStore(runs, events, artifacts)

    class SecretRuntime:
        """Runtime fake that emits a secret-shaped assistant chunk."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Yield one model chunk containing a redaction target."""

            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": type("Chunk", (), {"content": "api_key=sk-abcdef1234567890"})()},
            }

    client = TestClient(create_app(agent=_agent(SecretRuntime(), observability={"enabled": True}), observation_store=store))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "trace_id": "trace-secret",
        },
    )

    assert response.status_code == 200
    rendered = json.dumps(artifacts.documents, default=str)
    assert "sk-abcdef" not in rendered
    assert "[redacted]" in rendered


def test_agent_observability_write_failure_does_not_block_stream() -> None:
    """Verify observation write failures only degrade diagnostics, not chat SSE."""

    class FailingCollection(MemoryCollection):
        """Collection fake that raises on writes after index setup."""

        def insert_one(self, document):  # noqa: ANN001
            """Raise to simulate an unavailable observation backend."""

            _ = document
            raise RuntimeError("mongo unavailable")

        def update_one(self, filter, update, upsert=False):  # noqa: ANN001, ANN003
            """Raise to simulate an unavailable observation backend."""

            _ = (filter, update, upsert)
            raise RuntimeError("mongo unavailable")

    store = AgentObservationStore(
        FailingCollection(),
        FailingCollection(),
        FailingCollection(),
    )
    client = TestClient(create_app(agent=_agent(FakeRuntime(), observability={"enabled": True}), observation_store=store))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "trace_id": "trace-observe-fail",
        },
    )

    assert response.status_code == 200
    assert _payloads(response.text, "done")


def test_agent_observability_marks_interrupted_run() -> None:
    """Verify ask/interruption streams finish the observation run as interrupted."""

    runs = MemoryCollection()
    store = AgentObservationStore(runs, MemoryCollection(), MemoryCollection())

    class AskRuntime:
        """Runtime fake that emits an interrupt payload."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Yield one interrupt-like custom event."""

            _ = (input, config, context, version)
            yield {"event": "on_custom_event", "data": {"__interrupt__": [{"value": "need info"}]}}

    client = TestClient(create_app(agent=_agent(AskRuntime(), observability={"enabled": True}), observation_store=store))
    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello"},
    )

    assert response.status_code == 200
    assert runs.documents[0]["status"] == "interrupted"


def test_memory_collection_update_one_upsert() -> None:
    """Guard the small collection fake behavior used by observation tests."""

    collection = MemoryCollection()
    collection.update_one({"id": "1"}, {"$setOnInsert": {"value": 1}}, upsert=True)
    collection.update_one({"id": "1"}, {"$set": {"value": 2}}, upsert=True)

    assert collection.documents == [{"id": "1", "value": 2}]
