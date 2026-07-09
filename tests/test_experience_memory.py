import asyncio
import json
import sys
import types
from logging import WARNING
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.experience.legacy import (
    _EXTRACT_PROMPT_MAX_CHARS,
    _empty_lesson,
    _extract_prompt,
    _lesson_from_extraction_decision,
)
from orange_agent.experience.models import (
    ExperienceLessonTurn,
    LessonExtractionOutput,
    StructuredExperienceLesson,
)
from orange_agent.experience.service import ExperienceLessonMemory
from orange_agent.experience.store import MilvusExperienceLessonStore
from orange_agent.memory_compression import StructuredOutputInvocationError


class FakeChatModel:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.prompts: list[str] = []
        self.schemas: list[Any] = []

    def with_structured_output(self, schema):  # noqa: ANN001, ANN201
        self.schemas.append(schema)
        return self

    def invoke(self, prompt: str):  # noqa: ANN201
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class ValidatingFakeChatModel:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.prompts: list[str] = []
        self.schemas: list[Any] = []
        self.schema: Any | None = None

    def with_structured_output(self, schema):  # noqa: ANN001, ANN201
        self.schema = schema
        self.schemas.append(schema)
        return self

    def invoke(self, prompt: str):  # noqa: ANN201
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if self.schema is None:
            return response
        return self.schema.model_validate(response)


class FakeModelDumpObject:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def model_dump(self) -> dict[str, Any]:
        return self._data


class FakeDictObject:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def dict(self) -> dict[str, Any]:
        return self._data


class MalformedChatModel:
    def with_structured_output(self, schema):  # noqa: ANN001, ANN201
        raise ValueError("structured output failed")


class EmptyContentChatModel:
    def with_structured_output(self, schema):  # noqa: ANN001, ANN201
        raise ValueError("empty structured output")


class EmptyPlainChatModel:
    def invoke(self, prompt: str) -> str:  # noqa: ARG002
        return "   "


class FailingPlainChatModel:
    def invoke(self, prompt: str) -> str:  # noqa: ARG002
        raise ValueError("plain output failed")


class FakeEmbeddings:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorStore:
    def __init__(self, candidates: list[dict[str, Any]] | None = None) -> None:
        self.candidates = candidates or []
        self.searches: list[dict[str, Any]] = []
        self.inserts: list[dict[str, Any]] = []
        self.upserts: list[dict[str, Any]] = []

    def search(self, **kwargs) -> list[dict[str, Any]]:  # noqa: ANN003
        self.searches.append(kwargs)
        return self.candidates

    def insert(self, data: dict[str, Any]) -> None:
        self.inserts.append(data)

    def upsert(self, data: dict[str, Any]) -> None:
        self.upserts.append(data)


class FakeMilvusClient:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.inserted: list[dict[str, Any]] = []
        self.deleted: list[dict[str, Any]] = []
        self.prepared_indexes: list[dict[str, Any]] = []
        self.search_kwargs: dict[str, Any] = {}
        self.query_kwargs: dict[str, Any] = {}

    def has_collection(self, collection_name: str) -> bool:
        return False

    def create_collection(self, **kwargs) -> None:  # noqa: ANN003
        self.created.append(kwargs)

    def prepare_index_params(self, **kwargs):  # noqa: ANN003, ANN201
        self.prepared_indexes.append(kwargs)
        return {"prepared": kwargs}

    def insert(self, collection_name: str, data: list[dict[str, Any]]) -> None:
        self.inserted.append({"collection_name": collection_name, "data": data})

    def delete(self, collection_name: str, ids: list[str]) -> None:
        self.deleted.append({"collection_name": collection_name, "ids": ids})

    def search(self, **kwargs):  # noqa: ANN003, ANN201
        self.search_kwargs = kwargs
        return [
            [
                {
                    "entity": {
                        "id": "lesson-1",
                        "scenario": "tool retry",
                        "trigger_reasons": '["tool","execution_adjustment"]',
                    },
                    "score": 0.91,
                }
            ]
        ]

    def query(self, **kwargs):  # noqa: ANN003, ANN201
        self.query_kwargs = kwargs
        return [
            {
                "id": "lesson-old",
                "user_id": "user-1",
                "session_id": "session-1",
                "scenario": "old scenario",
                "guidance": "old guidance",
                "lesson": "old lesson",
                "trigger_reasons": '["tool"]',
                "extracted_at": "2026-06-01T00:00:00+00:00",
                "updated_at": "2026-06-01T00:00:00+00:00",
                "source_turn_id": "turn-old",
            },
            {
                "id": "lesson-new",
                "user_id": "user-1",
                "session_id": "session-1",
                "scenario": "new scenario",
                "guidance": "new guidance",
                "lesson": "new lesson",
                "trigger_reasons": '["self_recovery"]',
                "extracted_at": "2026-06-02T00:00:00+00:00",
                "updated_at": "2026-06-03T00:00:00+00:00",
                "source_turn_id": "turn-new",
            },
            {
                "id": "lesson-middle",
                "user_id": "user-1",
                "session_id": "session-1",
                "scenario": "middle scenario",
                "guidance": "middle guidance",
                "lesson": "middle lesson",
                "trigger_reasons": '["conversation"]',
                "extracted_at": "2026-06-02T00:00:00+00:00",
                "updated_at": "",
                "source_turn_id": "turn-middle",
            },
        ]


def _config(**overrides: Any) -> AgentConfig:
    base: dict[str, Any] = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "memory": {"experience": {"enabled": True}},
        "embedding": {"dimension": 3},
    }
    base.update(overrides)
    return AgentConfig(**base)


def _turn() -> ExperienceLessonTurn:
    return ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="fix the failing tests",
        agent_output="I adjusted the command and tests now pass.",
        tool_calls=[
            {
                "name": "pytest",
                "input": "tests/test_example.py",
                "output": "failed then passed",
            }
        ],
        runtime_events=[{"event": "on_tool_start", "name": "pytest", "run_id": "run-1"}],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-1",
    )


def _large_turn() -> ExperienceLessonTurn:
    large_payload = "large-runtime-payload-" + ("x" * 200_000)
    return ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="fix the failing tests " + ("u" * 80_000),
        agent_output="I adjusted the command and tests now pass. " + ("a" * 80_000),
        tool_calls=[
            {
                "name": "pytest",
                "input": "tests/test_example.py",
                "output": "failed then passed",
            }
        ],
        runtime_events=[
            {
                "event": "on_tool_start",
                "name": "pytest",
                "run_id": f"run-{index}",
                "has_input": True,
                "has_output": True,
                "input_chars": len(large_payload),
                "output_chars": len(large_payload),
                "input_preview": large_payload,
                "output_preview": large_payload,
            }
            for index in range(400)
        ],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-1",
    )


def _lesson_response(**overrides: Any) -> dict[str, Any]:
    lesson = {
        "scenario": "Pytest initially failed because the target was too narrow.",
        "guidance": "Inspect the failure, adjust the command, then rerun focused tests.",
        "lesson": "A failed tool call can still produce a reusable workflow lesson.",
        "trigger_reasons": ["tool", "execution_adjustment"],
        "solved": True,
    }
    lesson.update(overrides)
    return {
        "should_store": True,
        "trigger_type": "self_recovery",
        "target_turn_ids": ["turn-1"],
        "reason": "A failed tool run was followed by a successful adjusted command.",
        "lesson": lesson,
    }


def test_lesson_extraction_output_normalizes_empty_lesson_string() -> None:
    parsed = LessonExtractionOutput.model_validate(
        {
            "should_store": False,
            "trigger_type": "none",
            "target_turn_ids": [],
            "reason": "ordinary successful turn",
            "lesson": "",
        }
    )

    assert isinstance(parsed.lesson, StructuredExperienceLesson)
    assert parsed.lesson.model_dump() == StructuredExperienceLesson().model_dump()


def test_lesson_extraction_output_normalizes_null_lesson() -> None:
    parsed = LessonExtractionOutput.model_validate(
        {
            "should_store": False,
            "trigger_type": "none",
            "target_turn_ids": [],
            "reason": "ordinary successful turn",
            "lesson": None,
        }
    )

    assert isinstance(parsed.lesson, StructuredExperienceLesson)
    assert parsed.lesson.model_dump() == StructuredExperienceLesson().model_dump()


def test_lesson_extraction_output_preserves_structured_lesson() -> None:
    parsed = LessonExtractionOutput.model_validate(_lesson_response())

    assert isinstance(parsed.lesson, StructuredExperienceLesson)
    assert parsed.lesson.scenario.startswith("Pytest initially failed")
    assert parsed.lesson.lesson.startswith("A failed tool call")


def test_lesson_extraction_decision_empty_lesson_returns_empty_result() -> None:
    parsed = LessonExtractionOutput.model_validate(
        {
            "should_store": False,
            "trigger_type": "none",
            "target_turn_ids": [],
            "reason": "ordinary successful turn",
            "lesson": "",
        }
    )

    lesson = _lesson_from_extraction_decision(_turn(), parsed.model_dump())

    assert lesson == _empty_lesson()


def test_experience_memory_skips_when_gate_declines_storage() -> None:
    embeddings = FakeEmbeddings()
    chat = FakeChatModel(
        [
            {
                "should_store": False,
                "trigger_type": "none",
                "target_turn_ids": [],
                "reason": "ordinary successful turn",
                "lesson": {},
            }
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.searches == []
    assert vector_store.inserts == []


def test_experience_memory_inserts_structured_lesson_without_trigger_reasons() -> None:
    embeddings = FakeEmbeddings()
    chat = FakeChatModel([_lesson_response(trigger_reasons=[])])
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert len(vector_store.inserts) == 1
    assert "self_recovery" in vector_store.inserts[0]["trigger_reasons"]
    assert "tool" in vector_store.inserts[0]["trigger_reasons"]


def test_experience_memory_skips_duplicate_source_turn_id() -> None:
    """Verify an already stored source turn does not create another lesson."""

    embeddings = FakeEmbeddings()
    chat = FakeChatModel([_lesson_response(trigger_reasons=[])])
    vector_store = FakeVectorStore(
        candidates=[
            {
                "id": "lesson-1",
                "source_turn_id": "turn-1",
                "scenario": "existing",
                "lesson": "existing",
            }
        ]
    )
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert vector_store.inserts == []


def test_experience_memory_uses_search_dedupe_when_store_has_no_list_recent() -> None:
    """Custom vector stores without list_recent still use the existing search dedupe."""

    embeddings = FakeEmbeddings()
    chat = FakeChatModel([_lesson_response(trigger_reasons=[])])
    vector_store = FakeVectorStore(
        candidates=[
            {
                "id": "lesson-1",
                "source_turn_id": "turn-1",
                "scenario": "existing",
                "lesson": "existing",
            }
        ]
    )
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert len(vector_store.searches) == 1
    assert vector_store.inserts == []


def test_experience_memory_skips_invalid_gate_lesson_text() -> None:
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([_lesson_response(lesson="")]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.searches == []
    assert vector_store.inserts == []


def test_experience_memory_skips_top_level_empty_lesson_string(caplog) -> None:  # noqa: ANN001
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=ValidatingFakeChatModel(
            [
                {
                    "should_store": True,
                    "trigger_type": "self_recovery",
                    "target_turn_ids": ["turn-1"],
                    "reason": "model emitted no reusable lesson",
                    "lesson": "",
                }
            ]
        ),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.searches == []
    assert vector_store.inserts == []
    messages = [record.getMessage() for record in caplog.records]
    assert any("agent.memory.experience.extract_skipped" in message for message in messages)
    assert any("scenario_chars=0" in message for message in messages)
    assert any("lesson_chars=0" in message for message in messages)
    assert any("missing_fields=['scenario', 'lesson']" in message for message in messages)
    assert not any("agent.memory.experience.extract_failed" in message for message in messages)


def test_experience_memory_skips_missing_required_scenario_with_diagnostics(
    caplog,
) -> None:  # noqa: ANN001
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([_lesson_response(scenario="")]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.searches == []
    assert vector_store.inserts == []
    messages = [record.getMessage() for record in caplog.records]
    skip_logs = [
        message
        for message in messages
        if "agent.memory.experience.extract_skipped" in message
    ]
    assert len(skip_logs) == 1
    assert "should_store=True" in skip_logs[0]
    assert "lesson_is_object=True" in skip_logs[0]
    assert "scenario_chars=0" in skip_logs[0]
    assert "lesson_chars=" in skip_logs[0]
    assert "lesson_chars=0" not in skip_logs[0]
    assert "missing_fields=['scenario']" in skip_logs[0]
    assert not any("agent.memory.experience.extract_failed" in message for message in messages)


def test_experience_memory_skips_plain_text_lesson() -> None:
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel(["失败的工具输出应作为下一步调整命令的依据。"]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.inserts == []


def test_experience_memory_skips_plain_text_lesson_from_sse_chunks() -> None:
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    raw_sse = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"失败的工具输出"}}]}',
            'data: {"choices":[{"delta":{"content":"应指导下一步。"}}]}',
            "data: [DONE]",
        ]
    )
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([raw_sse]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.inserts == []


def test_experience_memory_inserts_empty_agent_output_lesson() -> None:
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="why did this finish with no answer?",
        agent_output="",
        tool_calls=[],
        runtime_events=[],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-empty",
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel(
            [
                _lesson_response(
                    scenario="Agent output was empty after a runtime recovery.",
                    guidance="Treat empty final output after recovery as a failure signal.",
                    lesson=(
                        "Do not store empty-output turns unless a necessary trigger is explicit."
                    ),
                    trigger_reasons=["execution_adjustment"],
                )
            ]
        ),
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(turn))

    assert len(vector_store.inserts) == 1
    inserted = vector_store.inserts[0]
    assert "Agent output was empty" in inserted["scenario"]
    assert "self_recovery" in inserted["trigger_reasons"]


def test_experience_memory_inserts_when_no_similar_candidate() -> None:
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([_lesson_response()]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert len(vector_store.searches) == 1
    assert vector_store.searches[0]["user_id"] == "user-1"
    assert vector_store.searches[0]["session_id"] == "session-1"
    assert vector_store.searches[0]["top_k"] == 5
    assert len(vector_store.inserts) == 1
    inserted = vector_store.inserts[0]
    assert inserted["user_id"] == "user-1"
    assert inserted["session_id"] == "session-1"
    assert "self_recovery" in inserted["trigger_reasons"]
    assert "tool" in inserted["trigger_reasons"]
    assert "execution_adjustment" in inserted["trigger_reasons"]
    assert inserted["source_turn_id"] == "turn-1"
    assert embeddings.texts[0].startswith("Pytest initially failed")
    assert embeddings.texts[1].startswith("Scenario:")


def test_experience_memory_normalizes_model_dump_structured_output() -> None:
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([FakeModelDumpObject(_lesson_response())]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert len(vector_store.inserts) == 1
    assert vector_store.inserts[0]["lesson"].startswith("A failed tool call")


def test_experience_memory_normalizes_dict_structured_output() -> None:
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([FakeDictObject(_lesson_response())]),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert len(vector_store.inserts) == 1
    assert vector_store.inserts[0]["scenario"].startswith("Pytest initially failed")


def test_experience_memory_user_correction_prompt_includes_history_and_current_turn() -> None:
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="你之前的回复是不对的，应该用 pytest -q。",
        agent_output="已改为使用 pytest -q，并说明了原因。",
        tool_calls=[],
        runtime_events=[],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-2",
        recent_history=[
            {
                "turn_id": "turn-1",
                "user_message": "怎么跑测试？",
                "agent_message": "用 unittest discover。",
                "tool_calls": [],
                "source": "tui",
                "created_at": "2026-06-02T00:00:00+00:00",
            }
        ],
    )
    chat = FakeChatModel(
        [
            _lesson_response(
                scenario="User corrected the previous test command recommendation.",
                guidance="When corrected, compare the prior answer with the user's explicit fix.",
                lesson="Use the user's explicit correction to avoid repeating the wrong command.",
            )
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(turn))

    assert len(vector_store.inserts) == 1
    prompt = chat.prompts[0]
    assert "recent_history" in prompt
    assert "先按下面顺序判断" in prompt
    assert "recent_history 只能用来确认纠错链、多轮修改链或失败恢复链" in prompt
    assert "严禁从无关的长期记忆" in prompt
    assert "user_correction：用户明确纠正、质疑、不满、指出错误或遗漏" in prompt
    assert "user_satisfaction_after_iterations" in prompt
    assert "self_recovery" in prompt
    assert "unittest discover" in prompt
    assert "你之前的回复是不对的" in prompt
    assert "已改为使用 pytest -q" in prompt


def test_experience_memory_stores_user_challenge_as_correction_lesson() -> None:
    chat = FakeChatModel(
        [
            {
                "should_store": True,
                "trigger_type": "user_correction",
                "target_turn_ids": ["turn-resume"],
                "reason": "用户质疑上一轮答非所问，当前轮已重新按原请求总结。",
                "lesson": {
                    "scenario": "原始请求是重新总结张中昆这个人的简历。",
                    "guidance": (
                        "用户质疑“你回复我的是啥”时，先回看同一问题链条中的"
                        "原始请求和上一轮回复，再直接修正答非所问。"
                    ),
                    "lesson": (
                        "原始用户请求：重新总结张中昆这个人的简历。被质疑的 Agent "
                        "回复摘要：上一轮总结成了错误主题。用户质疑点：答非所问，"
                        "没有满足重新总结张中昆简历的要求。未来回复策略：先核对"
                        "recent_history 中的原请求和被质疑回复，避免混淆主题。"
                    ),
                    "trigger_reasons": ["答非所问", "用户质疑", "避免混淆主题"],
                    "solved": True,
                },
            }
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="我让你重新总结张中昆这个人的简历，你回复我的是啥？",
        agent_output="抱歉，上一轮答非所问。下面重新总结张中昆的简历...",
        tool_calls=[],
        runtime_events=[],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-challenge",
        recent_history=[
            {
                "turn_id": "turn-resume",
                "user_message": "重新总结张中昆这个人的简历",
                "agent_message": "这是关于另一个错误主题的总结。",
            }
        ],
    )

    asyncio.run(memory.store_from_turn(turn))

    assert len(vector_store.inserts) == 1
    inserted = vector_store.inserts[0]
    assert "张中昆" in inserted["scenario"]
    assert "你回复我的是啥" in inserted["guidance"]
    assert "原始用户请求" in inserted["lesson"]
    assert "被质疑的 Agent 回复摘要" in inserted["lesson"]
    assert "用户质疑点" in inserted["lesson"]
    assert "未来回复策略" in inserted["lesson"]
    assert "答非所问" in inserted["lesson"]
    assert "user_correction" in inserted["trigger_reasons"]
    assert "答非所问" in inserted["trigger_reasons"]
    assert "用户质疑" in inserted["trigger_reasons"]
    assert "避免混淆主题" in inserted["trigger_reasons"]
    assert "target_turn_ids=turn-resume" in inserted["trigger_reasons"]
    assert any("用户质疑上一轮答非所问" in item for item in inserted["trigger_reasons"])
    assert "原始用户请求" in inserted["lesson"]
    assert "被质疑的 Agent 回复摘要" in inserted["lesson"]
    assert "用户质疑点" in inserted["lesson"]
    assert "未来回复策略" in inserted["lesson"]


def test_experience_memory_skips_plain_history_recall_without_dissatisfaction() -> None:
    chat = FakeChatModel(
        [
            {
                "should_store": False,
                "trigger_type": "none",
                "target_turn_ids": [],
                "reason": "用户只是要求回顾上一轮内容，没有质疑或不满。",
                "lesson": {},
            }
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="上一轮你说了什么？",
        agent_output="上一轮我说明了 pytest 的运行方式。",
        tool_calls=[],
        runtime_events=[],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-recall",
        recent_history=[
            {
                "turn_id": "turn-tests",
                "user_message": "怎么跑测试？",
                "agent_message": "可以运行 python -m pytest。",
            }
        ],
    )

    asyncio.run(memory.store_from_turn(turn))

    assert vector_store.inserts == []
    assert vector_store.searches == []
    prompt = chat.prompts[0]
    assert "普通问答、单轮成功、普通追问、新需求" in prompt
    assert "谢谢" in prompt
    assert "好的" in prompt
    assert "继续" in prompt
    assert "上一轮你说了什么？" in prompt


def test_extract_prompt_rejects_plain_thanks_and_new_requests() -> None:
    prompt = _extract_prompt(
        ExperienceLessonTurn(
            user_id="user-1",
            session_id="session-1",
            user_message="谢谢，顺便帮我写个新功能。",
            agent_output="好的，已确认。",
            tool_calls=[],
            runtime_events=[],
            extracted_at="2026-06-03T00:00:00+00:00",
            source_turn_id="turn-thanks",
        )
    )

    assert "单纯感谢" in prompt
    assert "新需求" in prompt
    assert "谢谢" in prompt
    assert "好的" in prompt
    assert "user_correction" in prompt
    assert "普通问答、单轮成功、普通追问、新需求" in prompt


def test_extract_prompt_limits_history_to_direct_correction_chain() -> None:
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="刚才还是不对，应该保留用户指定的过滤条件。",
        agent_output="已改为只保留当前查询链路里的过滤条件。",
        tool_calls=[],
        runtime_events=[],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-3",
        recent_history=[
            {
                "turn_id": "turn-1",
                "user_message": "这个查询条件要怎么处理？",
                "agent_message": "版本一里丢掉了用户指定的过滤条件。",
            },
            {
                "turn_id": "turn-2",
                "user_message": "过滤条件不能丢。",
                "agent_message": "版本二仍然没有保留过滤条件。",
            },
        ],
    )

    prompt = _extract_prompt(turn)

    assert "recent_history" in prompt
    assert "用户明确纠正、质疑、不满、指出错误或遗漏" in prompt
    assert "当前轮次是否已经成功处理了该问题" in prompt
    assert "对于 user_correction，lesson 尽量沉淀" in prompt
    assert "原始用户请求" in prompt
    assert "被质疑的 Agent 回复摘要" in prompt
    assert "用户质疑点" in prompt
    assert "未来回复策略" in prompt
    assert "版本一里丢掉了用户指定的过滤条件" in prompt
    assert "recent_history 只能用来确认纠错链、多轮修改链或失败恢复链" in prompt
    assert "失败恢复链" in prompt
    assert "同一问题链条" in prompt
    assert "严禁从无关的长期记忆" in prompt
    assert "如果无法证明与当前轮次强相关，一律设置 should_store=false" in prompt


def test_extract_prompt_requires_successful_recovery_for_runtime_errors() -> None:
    prompt = _extract_prompt(
        ExperienceLessonTurn(
            user_id="user-1",
            session_id="session-1",
            user_message="修复失败",
            agent_output="仍然失败。",
            tool_calls=[],
            runtime_events=[
                {"event": "on_chain_error", "name": "planner"},
                {"event": "on_tool_error", "name": "search"},
            ],
            extracted_at="2026-06-03T00:00:00+00:00",
            source_turn_id="turn-error",
        )
    )

    assert "failure、error、exception、empty result、retry" in prompt
    assert "恢复成功" in prompt
    assert "调整工具、参数、流程、检索策略或回答策略" in prompt
    assert "未恢复成功的失败" in prompt


def test_experience_memory_does_not_store_failed_runtime_error_without_recovery() -> None:
    chat = FakeChatModel(
        [
            {
                "should_store": False,
                "trigger_type": "none",
                "target_turn_ids": [],
                "reason": "runtime_events only show failure and the turn never recovered.",
                "lesson": {},
            }
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="修复失败",
        agent_output="还是失败。",
        tool_calls=[],
        runtime_events=[{"event": "on_tool_error", "name": "search", "run_id": "run-1"}],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-error",
    )

    asyncio.run(memory.store_from_turn(turn))

    assert vector_store.inserts == []
    assert "self_recovery" in chat.prompts[0]


def test_experience_memory_allows_self_recovery_after_error() -> None:
    chat = FakeChatModel(
        [
            {
                "should_store": True,
                "trigger_type": "self_recovery",
                "target_turn_ids": ["turn-err"],
                "reason": "The turn recovered after retrying with a narrower query.",
                "lesson": {
                    "scenario": "A search step failed and then recovered.",
                    "guidance": "Retry with a narrower query after an empty result or failure.",
                    "lesson": (
                        "When a runtime error is followed by a successful retry, "
                        "store the retry tactic."
                    ),
                    "trigger_reasons": ["self_recovery", "retry", "empty result"],
                    "solved": True,
                },
            }
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="修复失败",
        agent_output="已通过缩小检索范围恢复成功。",
        tool_calls=[],
        runtime_events=[
            {"event": "on_tool_error", "name": "search", "run_id": "run-1"},
            {"event": "on_tool_end", "name": "search", "run_id": "run-2"},
        ],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-err",
    )

    asyncio.run(memory.store_from_turn(turn))

    assert len(vector_store.inserts) == 1
    assert "self_recovery" in vector_store.inserts[0]["trigger_reasons"]
    assert "retry" in vector_store.inserts[0]["trigger_reasons"]
    assert vector_store.inserts[0]["lesson"].startswith("When a runtime error")


def test_experience_memory_stores_user_satisfaction_after_iterations() -> None:
    chat = FakeChatModel(
        [
            {
                **_lesson_response(
                    scenario="Multiple revisions finally satisfied the user.",
                    guidance=(
                        "Track what changed across attempts before preserving the final pattern."
                    ),
                    lesson=(
                        "When the user says the latest version is right after repeated edits, "
                        "store the final successful adjustment."
                    ),
                ),
                "trigger_type": "user_satisfaction_after_iterations",
                "target_turn_ids": ["turn-a", "turn-b"],
                "reason": "The user said this version is correct after several revisions.",
            }
        ]
    )
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )
    turn = ExperienceLessonTurn(
        user_id="user-1",
        session_id="session-1",
        user_message="这次对了。",
        agent_output="最终版本已完成。",
        tool_calls=[],
        runtime_events=[],
        extracted_at="2026-06-03T00:00:00+00:00",
        source_turn_id="turn-c",
        recent_history=[
            {"turn_id": "turn-a", "user_message": "改一下", "agent_message": "版本一"},
            {"turn_id": "turn-b", "user_message": "还是不对", "agent_message": "版本二"},
        ],
    )

    asyncio.run(memory.store_from_turn(turn))

    assert len(vector_store.inserts) == 1
    assert "user_satisfaction_after_iterations" in vector_store.inserts[0]["trigger_reasons"]


def test_experience_memory_uses_openai_compatible_structured_adapter(
    monkeypatch,
) -> None:  # noqa: ANN001
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            completion_calls.append(kwargs)
            return {"choices": [{"message": {"content": json.dumps(_lesson_response())}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(reasoning_effort="medium"),
        embeddings=embeddings,
        vector_store=vector_store,
        lazy_dependencies=True,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert len(vector_store.inserts) == 1
    assert vector_store.inserts[0]["lesson"].startswith("A failed tool call")
    assert completion_calls[0]["reasoning_effort"] == "medium"
    assert completion_calls[0]["response_format"]["type"] == "json_schema"


def test_experience_memory_updates_similar_candidate_with_merged_lesson() -> None:
    candidate = {
        "id": "existing-1",
        "score": 0.91,
        "scenario": "Pytest command needed adjustment.",
        "guidance": "Rerun with the right target.",
        "lesson": "Use failure output to choose the next test command.",
        "trigger_reasons": ["tool"],
        "extracted_at": "2026-06-01T00:00:00+00:00",
    }
    chat = FakeChatModel(
        [
            _lesson_response(),
            {
                "decision": {
                    "action": "update",
                    "id": "existing-1",
                    "merged_lesson": {
                        "scenario": "Pytest failures required command adjustment.",
                        "guidance": "Use failure output to adjust and rerun focused tests.",
                        "lesson": "Treat failed test tool output as guidance for the next run.",
                        "trigger_reasons": ["tool", "execution_adjustment"],
                    },
                }
            },
        ]
    )
    vector_store = FakeVectorStore([candidate])
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert vector_store.inserts == []
    assert len(vector_store.upserts) == 1
    updated = vector_store.upserts[0]
    assert updated["id"] == "existing-1"
    assert updated["extracted_at"] == "2026-06-01T00:00:00+00:00"
    assert updated["guidance"] == "Use failure output to adjust and rerun focused tests."


def test_experience_memory_dedupe_failure_defaults_to_insert(caplog) -> None:  # noqa: ANN001
    candidate = {
        "id": "existing-1",
        "score": 0.91,
        "scenario": "Pytest command needed adjustment.",
        "guidance": "Rerun with the right target.",
        "lesson": "Use failure output to choose the next test command.",
        "trigger_reasons": ["tool"],
        "extracted_at": "2026-06-01T00:00:00+00:00",
    }
    vector_store = FakeVectorStore([candidate])
    dedupe_error = StructuredOutputInvocationError(
        "Structured output response content must be non-empty text.",
        diagnostics={"schema": "LessonDedupeOutput", "content_chars": 0},
        raw_content="",
    )
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([_lesson_response(), dedupe_error]),
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(memory.store_from_turn(_turn()))

    assert vector_store.upserts == []
    assert len(vector_store.inserts) == 1
    dedupe_logs = [
        record
        for record in caplog.records
        if "agent.memory.experience.dedupe_failed action=insert" in record.getMessage()
    ]
    assert len(dedupe_logs) == 1
    assert dedupe_logs[0].exc_info is None


def test_extract_prompt_explicitly_requests_json_output() -> None:
    prompt = _extract_prompt(_turn())

    assert "JSON" in prompt or "json" in prompt
    assert '"should_store":false' in prompt
    assert '"trigger_type":"none"' in prompt
    assert '"target_turn_ids":[]' in prompt
    assert '"lesson":{"scenario":"","guidance":"","lesson":""' in prompt


def test_extract_prompt_caps_large_runtime_event_payloads() -> None:
    prompt = _extract_prompt(_large_turn())

    assert len(prompt) <= _EXTRACT_PROMPT_MAX_CHARS
    assert "large-runtime-payload-" not in prompt
    assert "x" * 1000 not in prompt
    assert '"runtime_event_count": 400' in prompt
    assert '"tool_names": ["pytest"]' in prompt
    assert '"input_chars": 200022' in prompt


def test_experience_memory_retrieve_uses_query_embedding_and_filters() -> None:
    vector_store = FakeVectorStore([{"id": "lesson-1", "score": 0.8}])
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FakeChatModel([]),
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    results = asyncio.run(
        memory.retrieve(
            user_id="user-1",
            session_id="session-1",
            query="how should I retry failed tools?",
            lookback_days=3,
            top_k=2,
        )
    )

    assert results == [{"id": "lesson-1", "score": 0.8}]
    assert vector_store.searches[0]["user_id"] == "user-1"
    assert vector_store.searches[0]["session_id"] == "session-1"
    assert vector_store.searches[0]["top_k"] == 2


def test_experience_memory_retrieve_for_error_keeps_relevant_llm_choices() -> None:
    candidates = [
        {
            "id": "lesson-1",
            "score": 0.91,
            "scenario": "provider rejected a request",
            "guidance": "retry with smaller batch",
            "lesson": "reduce request size after provider rejection",
            "trigger_reasons": ["tool"],
        },
        {
            "id": "lesson-2",
            "score": 0.83,
            "scenario": "unrelated lint failure",
            "guidance": "run ruff",
            "lesson": "format imports",
            "trigger_reasons": ["tool"],
        },
    ]
    chat = FakeChatModel([{"decision": {"retain_ids": ["lesson-1"]}}])
    vector_store = FakeVectorStore(candidates)
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    results = asyncio.run(
        memory.retrieve_for_error(
            user_id="user-1",
            session_id="session-1",
            user_message="fix provider error",
            error_message="RuntimeError: provider rejected request",
            runtime_events=[{"event": "on_tool_start", "name": "lookup", "run_id": "run-1"}],
        )
    )

    assert [result["id"] for result in results] == ["lesson-1"]
    assert vector_store.searches[0]["top_k"] == 5
    assert "provider rejected request" in chat.prompts[0]


def test_experience_memory_retrieve_for_error_limits_retry_lesson_count() -> None:
    candidates = [
        {
            "id": f"lesson-{index}",
            "score": 0.9 - (index / 100),
            "scenario": f"scenario {index}",
            "guidance": f"guidance {index}",
            "lesson": f"lesson {index}",
            "trigger_reasons": ["tool"],
        }
        for index in range(1, 6)
    ]
    chat = FakeChatModel(
        [{"decision": {"retain_ids": [candidate["id"] for candidate in candidates]}}]
    )
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(candidates),
    )

    results = asyncio.run(
        memory.retrieve_for_error(
            user_id="user-1",
            session_id="session-1",
            user_message="fix provider error",
            error_message="RuntimeError: provider rejected request",
            runtime_events=[],
        )
    )

    assert [result["id"] for result in results] == ["lesson-1", "lesson-2", "lesson-3"]
    assert len(chat.prompts) == 1


def test_experience_memory_retrieve_for_error_compresses_oversize_lessons() -> None:
    candidates = [
        {
            "id": "lesson-1",
            "score": 0.91,
            "scenario": "provider rejected a very large request",
            "guidance": "x" * 800,
            "lesson": "x" * 800,
            "trigger_reasons": ["large payload"],
        },
        {
            "id": "lesson-2",
            "score": 0.85,
            "scenario": "unrelated",
            "guidance": "unrelated",
            "lesson": "unrelated",
            "trigger_reasons": ["other"],
        },
    ]
    chat = FakeChatModel(
        [
            {"decision": {"retain_ids": ["lesson-1", "lesson-2"]}},
            {
                "decision": {
                    "lessons": [
                        {
                            "id": "lesson-1",
                            "scenario": "provider rejected large request",
                            "guidance": "retry with a smaller payload",
                            "lesson": "reduce payload size before retrying",
                            "trigger_reasons": ["large payload"],
                        }
                    ]
                }
            },
        ]
    )
    memory = ExperienceLessonMemory(
        config=_config(
            memory={
                "experience": {
                    "enabled": True,
                    "retry_max_lessons": 2,
                    "retry_max_lesson_tokens": 80,
                }
            }
        ),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(candidates),
    )

    results = asyncio.run(
        memory.retrieve_for_error(
            user_id="user-1",
            session_id="session-1",
            user_message="fix provider error",
            error_message="RuntimeError: provider rejected request",
            runtime_events=[],
        )
    )

    assert [result["id"] for result in results] == ["lesson-1"]
    assert results[0]["guidance"] == "retry with a smaller payload"
    assert "x" * 100 not in json.dumps(results, ensure_ascii=False)
    assert len(chat.prompts) == 2
    assert "max_tokens_per_rendered_lesson" in chat.prompts[1]


def test_experience_memory_retrieve_for_error_drops_oversize_when_compression_fails() -> None:
    candidates = [
        {
            "id": "lesson-1",
            "score": 0.91,
            "scenario": "provider rejected a very large request",
            "guidance": "x" * 800,
            "lesson": "x" * 800,
            "trigger_reasons": ["large payload"],
        },
        {
            "id": "lesson-2",
            "score": 0.85,
            "scenario": "small retry",
            "guidance": "retry with fewer records",
            "lesson": "reduce request size",
            "trigger_reasons": ["small payload"],
        },
    ]
    chat = FakeChatModel(
        [
            {"decision": {"retain_ids": ["lesson-1", "lesson-2"]}},
            ValueError("compression failed"),
        ]
    )
    memory = ExperienceLessonMemory(
        config=_config(
            memory={
                "experience": {
                    "enabled": True,
                    "retry_max_lessons": 2,
                    "retry_max_lesson_tokens": 40,
                }
            }
        ),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=FakeVectorStore(candidates),
    )

    results = asyncio.run(
        memory.retrieve_for_error(
            user_id="user-1",
            session_id="session-1",
            user_message="fix provider error",
            error_message="RuntimeError: provider rejected request",
            runtime_events=[],
        )
    )

    assert [result["id"] for result in results] == ["lesson-2"]
    assert len(chat.prompts) == 2


def test_experience_memory_retrieve_for_error_drops_all_invalid_lessons() -> None:
    chat = FakeChatModel([{"decision": {"retain_ids": []}}])
    vector_store = FakeVectorStore([{"id": "lesson-1", "score": 0.91}])
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=chat,
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    results = asyncio.run(
        memory.retrieve_for_error(
            user_id="user-1",
            session_id="session-1",
            user_message="fix provider error",
            error_message="RuntimeError: provider rejected request",
            runtime_events=[],
        )
    )

    assert results == []


def test_experience_memory_retrieve_for_error_filter_failure_returns_empty_without_error_log(
    caplog,
) -> None:  # noqa: ANN001
    vector_store = FakeVectorStore([{"id": "lesson-1", "score": 0.91}])
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=MalformedChatModel(),
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        results = asyncio.run(
            memory.retrieve_for_error(
                user_id="user-1",
                session_id="session-1",
                user_message="fix provider error",
                error_message="RuntimeError: provider rejected request",
                runtime_events=[],
            )
        )

    assert results == []
    messages = [record.getMessage() for record in caplog.records]
    assert any("agent.memory.experience.error_filter_failed" in message for message in messages)
    assert not any("agent.memory.experience.retrieve_failed" in message for message in messages)
    filter_logs = [
        record
        for record in caplog.records
        if "agent.memory.experience.error_filter_failed" in record.getMessage()
    ]
    assert len(filter_logs) == 1
    assert filter_logs[0].exc_info is None


def test_experience_memory_store_logs_warning_and_noops_on_extraction_failure(
    caplog,
) -> None:  # noqa: ANN001
    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=FailingPlainChatModel(),
        embeddings=embeddings,
        vector_store=vector_store,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(memory.store_from_turn(_turn()))

    assert embeddings.texts == []
    assert vector_store.searches == []
    assert vector_store.inserts == []
    messages = [record.getMessage() for record in caplog.records]
    extract_logs = [
        message for message in messages if "agent.memory.experience.extract_failed" in message
    ]
    assert len(extract_logs) == 1
    log = extract_logs[0]
    assert "user_id=user-1" in log
    assert "session_id=session-1" in log
    assert "source_turn_id=turn-1" in log
    assert "prompt_chars=" in log
    assert "user_message_chars=21" in log
    assert "agent_output_chars=42" in log
    assert "tool_call_count=1" in log
    assert "tool_names=['pytest']" in log
    assert "runtime_event_count=1" in log
    assert "runtime_event_names=['on_tool_start:pytest']" in log
    assert "prompt_truncated=False" in log
    assert "error_type=RuntimeError" in log
    assert "tests/test_example.py" not in log
    assert "failed then passed" not in log


def test_experience_memory_empty_plain_output_noops() -> None:
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=EmptyPlainChatModel(),
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert vector_store.inserts == []


def test_experience_memory_store_logs_truncated_prompt_diagnostics(caplog) -> None:  # noqa: ANN001
    vector_store = FakeVectorStore()
    memory = ExperienceLessonMemory(
        config=_config(),
        chat_model=EmptyContentChatModel(),
        embeddings=FakeEmbeddings(),
        vector_store=vector_store,
    )

    with caplog.at_level(WARNING, logger="orange_agent"):
        asyncio.run(memory.store_from_turn(_large_turn()))

    assert vector_store.searches == []
    assert vector_store.inserts == []
    logs = [
        record.getMessage()
        for record in caplog.records
        if "agent.memory.experience.extract_failed" in record.getMessage()
    ]
    assert len(logs) == 1
    log = logs[0]
    assert "prompt_chars=" in log
    assert "prompt_truncated=True" in log
    assert "tool_names=['pytest']" in log
    assert "runtime_event_count=400" in log
    assert "runtime_event_names=['on_tool_start:pytest" in log
    assert "large-runtime-payload-" not in log
    assert "x" * 1000 not in log


def test_experience_memory_builds_chat_model_with_experience_timeout(monkeypatch) -> None:  # noqa: ANN001
    """Verify lazy experience extraction uses its own timeout budget."""

    observed_timeouts: list[float | None] = []

    def fake_build_chat_model(
        config: AgentConfig,
        *,
        timeout_seconds: float | None = None,
    ) -> FakeChatModel:
        """Capture the timeout used for lazy experience chat-model construction."""

        del config
        observed_timeouts.append(timeout_seconds)
        return FakeChatModel(
            [
                {
                    "should_store": False,
                    "trigger_type": "none",
                    "target_turn_ids": [],
                    "reason": "no-op",
                    "lesson": {},
                }
            ]
        )

    monkeypatch.setattr("orange_agent.experience.legacy._build_chat_model", fake_build_chat_model)
    memory = ExperienceLessonMemory(
        config=_config(
            memory={
                "short_term": {"llm_timeout_seconds": 8},
                "experience": {"enabled": True, "llm_timeout_seconds": 17.5},
                "long_term_update": {"llm_timeout_seconds": 45},
            }
        ),
        lazy_dependencies=True,
    )

    asyncio.run(memory.store_from_turn(_turn()))

    assert observed_timeouts == [17.5]


def test_milvus_experience_store_search_filter_includes_user_session_and_window() -> None:
    client = FakeMilvusClient()
    store = MilvusExperienceLessonStore(
        client,
        collection_name="agent_experience_lessons",
        dimension=3,
        metric_type="COSINE",
    )

    results = store.search(
        vector=[0.1, 0.2, 0.3],
        user_id="user-1",
        session_id="session-1",
        since="2026-06-01T00:00:00+00:00",
        top_k=5,
    )

    assert results[0]["id"] == "lesson-1"
    assert results[0]["trigger_reasons"] == ["tool", "execution_adjustment"]
    filter_expr = client.search_kwargs["filter"]
    assert 'user_id == "user-1"' in filter_expr
    assert 'session_id == "session-1"' in filter_expr
    assert 'extracted_at >= "2026-06-01T00:00:00+00:00"' in filter_expr
    assert client.search_kwargs["limit"] == 5


def test_milvus_experience_store_lists_recent_lessons_for_user_session() -> None:
    client = FakeMilvusClient()
    store = MilvusExperienceLessonStore(
        client,
        collection_name="agent_experience_lessons",
        dimension=3,
        metric_type="COSINE",
    )

    results = store.list_recent(
        user_id="user-1",
        session_id="session-1",
        limit=2,
        since="2026-01-01T00:00:00+00:00",
    )

    assert [lesson["id"] for lesson in results] == ["lesson-new", "lesson-middle"]
    assert results[0]["trigger_reasons"] == ["self_recovery"]
    filter_expr = client.query_kwargs["filter"]
    assert 'user_id == "user-1"' in filter_expr
    assert 'session_id == "session-1"' in filter_expr
    assert 'extracted_at >= "2026-01-01T00:00:00+00:00"' in filter_expr
    assert client.query_kwargs["limit"] == 2
    assert client.query_kwargs["output_fields"] == [
        "id",
        "user_id",
        "session_id",
        "scenario",
        "guidance",
        "lesson",
        "trigger_reasons",
        "extracted_at",
        "updated_at",
        "source_turn_id",
    ]


def test_milvus_experience_store_creates_string_primary_key_schema() -> None:
    from pymilvus import DataType

    client = FakeMilvusClient()

    MilvusExperienceLessonStore(
        client,
        collection_name="agent_experience_lessons",
        dimension=3,
        metric_type="COSINE",
    )

    created = client.created[0]
    schema = created["schema"]
    fields = {field.name: field for field in schema.fields}
    assert "dimension" not in created
    assert fields["id"].dtype == DataType.VARCHAR
    assert fields["id"].is_primary is True
    assert fields["id"].params["max_length"] >= 36
    assert fields["vector"].dtype == DataType.FLOAT_VECTOR
    assert fields["vector"].params["dim"] == 3
    assert fields["trigger_reasons"].dtype == DataType.VARCHAR
    assert client.prepared_indexes == [
        {"field_name": "vector", "index_type": "AUTOINDEX", "metric_type": "COSINE"}
    ]
    assert created["index_params"] == {
        "prepared": {"field_name": "vector", "index_type": "AUTOINDEX", "metric_type": "COSINE"}
    }


def test_milvus_experience_store_serializes_lesson_rows_for_insert() -> None:
    client = FakeMilvusClient()
    store = MilvusExperienceLessonStore(
        client,
        collection_name="agent_experience_lessons",
        dimension=3,
        metric_type="COSINE",
    )

    store.insert(
        {
            "id": "5fcebf57-42e2-4d43-8ba4-9e8f4eb77673",
            "vector": [0.1, 0.2, 0.3],
            "user_id": "user-1",
            "session_id": "session-1",
            "scenario": "tool retry",
            "guidance": "retry with context",
            "lesson": "failed tools can guide the next command",
            "trigger_reasons": ["tool", "execution_adjustment"],
            "extracted_at": "2026-06-01T00:00:00+00:00",
            "updated_at": "2026-06-02T00:00:00+00:00",
            "source_turn_id": "turn-1",
        }
    )

    row = client.inserted[0]["data"][0]
    assert row["id"] == "5fcebf57-42e2-4d43-8ba4-9e8f4eb77673"
    assert isinstance(row["id"], str)
    assert row["trigger_reasons"] == '["tool", "execution_adjustment"]'
    assert json.loads(row["trigger_reasons"]) == ["tool", "execution_adjustment"]


def test_milvus_experience_store_upsert_falls_back_to_delete_insert() -> None:
    client = FakeMilvusClient()
    store = MilvusExperienceLessonStore(
        client,
        collection_name="agent_experience_lessons",
        dimension=3,
        metric_type="COSINE",
    )

    store.upsert({"id": "lesson-1", "vector": [0.1, 0.2, 0.3]})

    assert client.deleted == [{"collection_name": "agent_experience_lessons", "ids": ["lesson-1"]}]
    assert client.inserted == [
        {
            "collection_name": "agent_experience_lessons",
            "data": [{"id": "lesson-1", "vector": [0.1, 0.2, 0.3]}],
        }
    ]


def test_milvus_experience_store_uses_configured_database(monkeypatch) -> None:  # noqa: ANN001
    created_clients: list[dict[str, Any]] = []

    class FakeMilvusClient:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_clients.append(kwargs)

        def has_collection(self, collection_name: str) -> bool:  # noqa: ARG002
            return True

    monkeypatch.setitem(
        sys.modules,
        "pymilvus",
        types.SimpleNamespace(MilvusClient=FakeMilvusClient),
    )

    store = MilvusExperienceLessonStore.from_config(
        _config(
            milvus={
                "enabled": True,
                "uri": "http://10.88.7.104:19530",
                "database": "orange_claw",
                "collection": "agent_memory_vectors",
            }
        ),
        dimension=3,
    )

    assert store is not None
    assert created_clients == [{"uri": "http://10.88.7.104:19530", "db_name": "orange_claw"}]
