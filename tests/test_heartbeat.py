import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from orange_agent.agent import AgentHandle
from orange_agent.config import AgentConfig
from orange_agent.heartbeat import HeartbeatManagerTool
from orange_agent.heartbeat.service import HeartbeatPrepare, HeartbeatPrepareService
from orange_agent.memory_store import MongoMemoryStore, user_memory_namespace
from orange_agent.service import create_app
from orange_agent.tools.future_intent_registry import clear_intents_for_tests, register_intent


class FakeCursor:
    """Minimal Mongo cursor fake for heartbeat memory store tests."""

    def __init__(self, documents: list[dict[str, Any]]) -> None:
        """Store documents returned by a query."""

        self._documents = documents

    def sort(self, fields: list[tuple[str, int]]) -> "FakeCursor":
        """Sort documents by the requested fields."""

        for field, direction in reversed(fields):
            self._documents.sort(key=lambda document: document[field], reverse=direction < 0)
        return self

    def skip(self, offset: int) -> "FakeCursor":
        """Drop leading documents for LangGraph search compatibility."""

        self._documents = self._documents[offset:]
        return self

    def limit(self, limit: int) -> "FakeCursor":
        """Limit returned documents for LangGraph search compatibility."""

        self._documents = self._documents[:limit]
        return self

    def __iter__(self):  # noqa: ANN204
        """Return an iterator over stored documents."""

        return iter(self._documents)


class FakeCollection:
    """Minimal Mongo collection fake for heartbeat memory tests."""

    def __init__(self) -> None:
        """Initialize stored documents and ignored index metadata."""

        self.documents: list[dict[str, Any]] = []

    def create_index(self, *args: Any, **kwargs: Any) -> None:
        """Accept index creation without persisting metadata."""

    def find_one(
        self,
        query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        """Return the first matching document copy."""

        for document in self.documents:
            if _matches(document, query):
                if projection:
                    return {key: document[key] for key in projection if key in document}
                return deepcopy(document)
        return None

    def update_one(self, query: dict[str, Any], update: dict[str, Any], upsert: bool) -> None:
        """Apply a $set update to a matching document or insert when requested."""

        for index, document in enumerate(self.documents):
            if _matches(document, query):
                self.documents[index] = deepcopy({**document, **update["$set"]})
                return
        if upsert:
            inserted = deepcopy(update["$set"])
            for key, value in query.items():
                if not isinstance(value, dict):
                    inserted.setdefault(key, value)
            self.documents.append(inserted)

    def delete_one(self, query: dict[str, Any]) -> None:
        """Delete matching documents for LangGraph delete compatibility."""

        self.documents = [document for document in self.documents if not _matches(document, query)]

    def insert_one(self, document: dict[str, Any]) -> SimpleNamespace:
        """Insert a document and return a fake object id."""

        inserted = deepcopy(document)
        inserted["_id"] = f"id-{len(self.documents) + 1}"
        self.documents.append(inserted)
        return SimpleNamespace(inserted_id=inserted["_id"])

    def find(self, query: dict[str, Any]) -> FakeCursor:
        """Return a cursor with matching document copies."""

        return FakeCursor(
            [deepcopy(document) for document in self.documents if _matches(document, query)]
        )

    def distinct(self, field: str) -> list[Any]:
        """Return unique values for LangGraph namespace listing."""

        values: list[Any] = []
        for document in self.documents:
            value = document[field]
            if value not in values:
                values.append(value)
        return values


class JsonModel:
    """Fake chat model that returns scripted JSON payloads."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        """Store JSON responses returned in invocation order."""

        self.responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        """Record the prompt and return the next JSON response as content."""

        self.prompts.append(prompt)
        response = self.responses.pop(0)
        return SimpleNamespace(content=json.dumps(response, ensure_ascii=False))


def test_heartbeat_manager_add_creates_document_and_sets_pending() -> None:
    """Verify add creates heartbeat.json with source identity and pending flag."""

    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(), memory_store=store)

    result = json.loads(
        tool.run(
            action="add",
            behavior="每天看看是否有新的家庭英语故事可以写",
            source_user_input="以后每天主动帮我看看有什么故事可写",
            keyword=None,
            limit=20,
            runtime={
                "configurable": {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "trace_id": "trace-1",
                }
            },
        )
    )

    item = store.get(user_memory_namespace("orange-agent", "user-1"), "/memories/heartbeat.json")
    assert result["status"] == "ok"
    assert item is not None
    assert item.value["pending_organize"] is True
    assert item.value["entries"][0]["behavior"] == "每天看看是否有新的家庭英语故事可以写"
    assert item.value["entries"][0]["source"]["user_input"] == "以后每天主动帮我看看有什么故事可写"
    assert item.value["entries"][0]["source"]["session_id"] == "session-1"
    assert item.value["entries"][0]["source"]["trace_id"] == "trace-1"


def test_heartbeat_manager_rejects_blank_runtime_user_id() -> None:
    """Verify heartbeat manager refuses to route requests without a user ID."""

    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(), memory_store=store)

    result = json.loads(
        tool.run(
            action="list",
            behavior=None,
            source_user_input=None,
            keyword=None,
            limit=20,
            runtime={
                "configurable": {
                    "user_id": "   ",
                    "session_id": "session-1",
                    "trace_id": "trace-1",
                }
            },
        )
    )

    assert result["status"] == "error"
    assert result["error"] == "user_id is required."


def test_heartbeat_manager_allows_definite_reminder_when_model_routes_to_heartbeat() -> None:
    """Verify add trusts model routing instead of reclassifying reminder wording."""

    clear_intents_for_tests()
    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(), memory_store=store)

    result = json.loads(
        tool.run(
            action="add",
            behavior="半小时后提醒我有个视频会议",
            source_user_input="半小时后提醒我有个视频会议",
            keyword=None,
            limit=20,
            runtime={
                "configurable": {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "trace_id": "trace-reminder",
                }
            },
        )
    )

    item = store.get(user_memory_namespace("orange-agent", "user-1"), "/memories/heartbeat.json")
    assert result["status"] == "ok"
    assert item is not None
    assert item.value["entries"][0]["source"]["user_input"] == "半小时后提醒我有个视频会议"


def test_heartbeat_manager_allows_future_comment_when_model_routes_to_heartbeat() -> None:
    """Verify add no longer rejects non-authorized wording in the tool layer."""

    clear_intents_for_tests()
    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(), memory_store=store)

    result = json.loads(
        tool.run(
            action="add",
            behavior="用户以后应该多运动",
            source_user_input="我以后应该多运动",
            keyword=None,
            limit=20,
            runtime={
                "configurable": {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "trace_id": "trace-comment",
                }
            },
        )
    )

    item = store.get(user_memory_namespace("orange-agent", "user-1"), "/memories/heartbeat.json")
    assert result["status"] == "ok"
    assert item is not None
    assert item.value["entries"][0]["behavior"] == "用户以后应该多运动"


def test_heartbeat_manager_rejects_after_scheduled_task_same_trace() -> None:
    """Verify same trace cannot write HEARTBEAT after a scheduled task was created."""

    clear_intents_for_tests()
    register_intent("trace-1", "scheduled_task")
    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(), memory_store=store)

    result = json.loads(
        tool.run(
            action="add",
            behavior="主动关注项目风险，有异常提醒我",
            source_user_input="以后主动关注这个项目风险，有异常提醒我",
            keyword=None,
            limit=20,
            runtime={
                "configurable": {
                    "user_id": "user-1",
                    "session_id": "session-1",
                    "trace_id": "trace-1",
                }
            },
        )
    )

    item = store.get(user_memory_namespace("orange-agent", "user-1"), "/memories/heartbeat.json")
    assert result["status"] == "error"
    assert result["error"] == (
        "same_turn_scheduled_task_exists: ask the user to confirm before adding HEARTBEAT"
    )
    assert item is None


def test_heartbeat_manager_list_is_read_only_and_filters_current_user() -> None:
    """Verify list returns only the runtime user's records and rejects unsupported actions."""

    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(), memory_store=store)
    _add(tool, user_id="user-1", behavior="主动检查英语故事")
    _add(tool, user_id="user-2", behavior="主动检查工作邮件")

    listed = json.loads(
        tool.run(
            action="list",
            behavior=None,
            source_user_input=None,
            keyword="英语",
            limit=10,
            runtime={"configurable": {"user_id": "user-1", "session_id": "s1"}},
        )
    )
    rejected = json.loads(
        tool.run(
            action="delete",
            behavior=None,
            source_user_input=None,
            keyword=None,
            limit=10,
            runtime={"configurable": {"user_id": "user-1", "session_id": "s1"}},
        )
    )

    assert [entry["behavior"] for entry in listed["entries"]] == ["主动检查英语故事"]
    assert rejected["status"] == "error"
    assert rejected["error"] == "unsupported_action"


def test_heartbeat_prepare_organizes_and_selects_entries() -> None:
    """Verify prepare calls the fake model to organize, prune, select, and clear pending."""

    store = MongoMemoryStore(FakeCollection())
    tool = HeartbeatManagerTool(config=_config(max_records=1), memory_store=store)
    _add(tool, user_id="user-1", behavior="旧行为")
    _add(tool, user_id="user-1", behavior="新行为")
    document = store.get(
        user_memory_namespace("orange-agent", "user-1"),
        "/memories/heartbeat.json",
    ).value
    old_id = document["entries"][0]["heartbeat_id"]
    new_id = document["entries"][1]["heartbeat_id"]
    model = JsonModel(
        [
            {"entries": [document["entries"][0], document["entries"][1]]},
            {"selected_heartbeat_ids": [new_id]},
        ]
    )
    service = HeartbeatPrepareService(
        config=_config(max_records=1),
        memory_store=store,
        chat_model=model,
    )

    result = asyncio.run(
        service.prepare(
            HeartbeatPrepare(
                user_id="user-1",
                session_id="session-1",
                trace_id="trace-prepare",
                timezone="Asia/Shanghai",
                triggered_at="2026-06-16T00:00:00+00:00",
            )
        )
    )

    stored = store.get(user_memory_namespace("orange-agent", "user-1"), "/memories/heartbeat.json")
    assert result.should_run is True
    assert result.organized is True
    assert [entry["heartbeat_id"] for entry in result.selected_entries] == [new_id]
    assert old_id not in result.agent_input
    assert new_id in result.agent_input
    assert stored.value["pending_organize"] is False
    assert [entry["heartbeat_id"] for entry in stored.value["entries"]] == [new_id]


def test_heartbeat_prepare_returns_false_without_entries() -> None:
    """Verify prepare does not run when heartbeat.json is absent or empty."""

    service = HeartbeatPrepareService(
        config=_config(),
        memory_store=MongoMemoryStore(FakeCollection()),
        chat_model=JsonModel([]),
    )

    result = asyncio.run(
        service.prepare(
            HeartbeatPrepare(
                user_id="user-1",
                session_id="session-1",
                trace_id="trace-prepare",
                timezone="UTC",
                triggered_at="2026-06-16T00:00:00+00:00",
            )
        )
    )

    assert result.should_run is False
    assert result.skipped_reason == "no_entries"


def test_heartbeat_prepare_endpoint_returns_service_payload() -> None:
    """Verify the public Agent prepare endpoint calls the injected prepare service."""

    store = MongoMemoryStore(FakeCollection())
    service = FixedPrepareService()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=_config(),
                runtime=object(),
                memory_store=store,
            ),
            heartbeat_prepare_service=service,
        )
    )

    response = client.post(
        "/v1/heartbeat/prepare",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "trace_id": "trace-1",
            "timezone": "Asia/Shanghai",
            "triggered_at": "2026-06-16T00:00:00+00:00",
        },
    )

    assert response.status_code == 200
    assert response.json()["should_run"] is True
    assert response.json()["agent_input"] == "prepared input"
    assert service.calls[0].user_id == "user-1"
    assert service.calls[0].session_id == "session-1"


def _config(max_records: int = 50) -> AgentConfig:
    """Return an AgentConfig with memory and heartbeat enabled for tests."""

    return AgentConfig(
        api_key="secret",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True},
        heartbeat={"enabled": True, "max_records": max_records},
    )


class FixedPrepareService:
    """Prepare service fake that records endpoint requests."""

    def __init__(self) -> None:
        """Initialize recorded request storage."""

        self.calls: list[HeartbeatPrepare] = []

    async def prepare(self, request: HeartbeatPrepare) -> dict[str, Any]:
        """Record the request and return a fixed run decision."""

        self.calls.append(request)
        return {
            "should_run": True,
            "agent_input": "prepared input",
            "selected_entries": [{"heartbeat_id": "hb-1"}],
            "organized": False,
            "skipped_reason": None,
        }


def _add(tool: HeartbeatManagerTool, *, user_id: str, behavior: str) -> None:
    """Add one heartbeat entry through the public tool wrapper."""

    tool.run(
        action="add",
        behavior=behavior,
        source_user_input=f"以后主动{behavior}",
        keyword=None,
        limit=20,
        runtime={"configurable": {"user_id": user_id, "session_id": "session-1"}},
    )


def _matches(document: dict[str, Any], query: dict[str, Any]) -> bool:
    """Return whether a flat fake Mongo document matches a query."""

    for key, expected in query.items():
        if isinstance(expected, dict):
            continue
        if document.get(key) != expected:
            return False
    return True
