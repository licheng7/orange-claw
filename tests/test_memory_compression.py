import asyncio
import json
import sys
import time
import types
from types import SimpleNamespace
from typing import Any

import pytest
from orange_agent.config import AgentConfig
from orange_agent.memory_compression import (
    CompressionSummaryOutput,
    DashScopeEmbeddings,
    JSONInvocationError,
    MemoryCompressor,
    MilvusMemoryVectorStore,
    OpenAICompatibleJSONChatModel,
    StructuredOutputInvocationError,
    _build_chat_model,
    _build_embeddings,
    _invoke_json,
    _response_content,
    _response_diagnostics,
    _turns_text,
)
from pydantic import BaseModel


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChatModel:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.prompts: list[str] = []
        self.schemas: list[Any] = []

    def invoke(self, prompt: str) -> FakeMessage:
        self.prompts.append(prompt)
        return FakeMessage(json.dumps(self.responses.pop(0)))

    def with_structured_output(self, schema: Any) -> Any:
        self.schemas.append(schema)
        return FakeStructuredChatModel(self)


class FakeStructuredChatModel:
    def __init__(self, parent: Any) -> None:
        self.parent = parent

    def invoke(self, prompt: str) -> Any:
        self.parent.prompts.append(prompt)
        response = self.parent.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeRawResponseChatModel:
    def __init__(self, response: Any) -> None:
        self.response = response

    def invoke(self, prompt: str) -> Any:  # noqa: ARG002
        return self.response


class FakeSequentialRawResponseChatModel:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.prompts: list[str] = []
        self.plain_prompts: list[str] = []
        self.schemas: list[Any] = []

    def invoke(self, prompt: str) -> Any:
        self.prompts.append(prompt)
        return self.responses.pop(0)

    def invoke_plain(self, prompt: str) -> Any:
        self.plain_prompts.append(prompt)
        return self.responses.pop(0)

    def with_structured_output(self, schema: Any) -> Any:
        self.schemas.append(schema)
        return FakeStructuredChatModel(self)


class StructuredInnerOutput(BaseModel):
    """Nested model used to verify strict structured output schema generation."""

    label: str


class StructuredMemoryOutput(BaseModel):
    """Model used to verify OpenAI-compatible structured output parsing."""

    ok: bool
    summary: str
    inner: StructuredInnerOutput


class FakeCompressedMemoryStore:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.status_updates: list[tuple[str, str]] = []
        self.vector_status_updates: list[tuple[str, str, str | None]] = []

    def insert_compressed_memory(self, **kwargs) -> str:  # noqa: ANN003
        document_id = f"doc-{len(self.documents) + 1}"
        self.documents.append({"_id": document_id, **kwargs})
        return document_id

    def update_compressed_memory_vector_status(
        self,
        document_id: str,
        vector_status: str,
        vector_id: str | None = None,
    ) -> None:
        """Record vector lifecycle updates issued by the compressor."""

        self.status_updates.append((document_id, vector_status))
        self.vector_status_updates.append((document_id, vector_status, vector_id))
        for document in self.documents:
            if document["_id"] == document_id:
                document["vector_status"] = vector_status
                if vector_id is not None:
                    document["vector_id"] = vector_id


class FakeEmbeddings:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        assert texts
        return [self.vector]


class FakeVectorStore:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.items: list[dict[str, Any]] = []

    def insert(self, data: dict[str, Any]) -> None:
        if self.fail:
            raise RuntimeError("milvus down")
        self.items.append(data)


class FakePredictionWriter:
    def __init__(self) -> None:
        self.facts: list[dict[str, Any]] = []

    async def generate_and_store(self, fact: dict[str, Any]) -> None:
        self.facts.append(fact)


def _turn(index: int, *, user: str = "user-1", session: str = "session-1") -> dict[str, str]:
    return {
        "turn_id": f"turn-{index}",
        "session_id": session,
        "user_id": user,
        "user_message": f"question {index}",
        "agent_message": f"answer {index}",
        "source": "test",
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def _config(**overrides: Any) -> AgentConfig:
    base: dict[str, Any] = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "memory": {
            "short_term": {
                "enabled": True,
                "topic_compression_rate": 0.5,
                "content_compression_rate": 0.25,
            }
        },
        "embedding": {"dimension": 3},
    }
    base.update(overrides)
    return AgentConfig(**base)


def test_invoke_json_parses_raw_string_response() -> None:
    parsed = _invoke_json(FakeRawResponseChatModel('{"ok": true}'), "Return JSON.")

    assert parsed == {"ok": True}


def test_response_content_extracts_text_from_raw_sse_chunks() -> None:
    raw_sse = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"hello "}}]}',
            'data: {"choices":[{"delta":{"content":"world"}}]}',
            'data: {"choices":[]}',
            "data: [DONE]",
        ]
    )

    assert _response_content(raw_sse) == "hello world"
    assert _response_diagnostics(raw_sse)["content_chars"] == len("hello world")


def test_invoke_json_parses_raw_sse_chunk_response() -> None:
    raw_sse = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"{\\"ok\\""}}]}',
            'data: {"choices":[{"delta":{"content":": true}"}}]}',
            "data: [DONE]",
        ]
    )

    parsed = _invoke_json(FakeRawResponseChatModel(raw_sse), "Return JSON.")

    assert parsed == {"ok": True}


def test_invoke_json_parses_openai_compatible_dict_response() -> None:
    parsed = _invoke_json(
        FakeRawResponseChatModel(
            {"choices": [{"message": {"content": '{"topics": [{"topic": "testing"}]}'}}]}
        ),
        "Return JSON.",
    )

    assert parsed == {"topics": [{"topic": "testing"}]}


def test_invoke_json_parses_sdk_like_model_dump_response() -> None:
    class FakeSDKResponse:
        def model_dump(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": '{"summary": "done"}'}}]}

    parsed = _invoke_json(FakeRawResponseChatModel(FakeSDKResponse()), "Return JSON.")

    assert parsed == {"summary": "done"}


def test_invoke_json_empty_openai_content_raises_with_diagnostics() -> None:
    response = {
        "id": "completion-1",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": ""},
            }
        ],
    }

    with pytest.raises(JSONInvocationError) as exc_info:
        _invoke_json(FakeRawResponseChatModel(response), "Return JSON.")

    assert exc_info.value.diagnostics == {
        "response_type": "dict",
        "has_model_dump": False,
        "top_level_keys": ["id", "choices"],
        "choices_count": 1,
        "finish_reason": "stop",
        "message_keys": ["role", "content"],
        "content_chars": 0,
        "repair_attempted": False,
        "repair_failed": False,
    }


def test_invoke_json_repairs_non_json_response_with_second_call() -> None:
    chat_model = FakeSequentialRawResponseChatModel(
        ["Here is the JSON: {'ok': true}", '{"ok": true}']
    )

    parsed = _invoke_json(chat_model, "Return JSON with ok.")

    assert parsed == {"ok": True}
    assert len(chat_model.prompts) == 2
    assert "原始指令：\nReturn JSON with ok." in chat_model.prompts[1]
    assert "无效响应：\nHere is the JSON" in chat_model.prompts[1]
    assert "只返回一个与原始请求形状一致的有效 JSON 对象" in chat_model.prompts[1]


def test_invoke_json_invalid_original_and_repair_raise_with_diagnostics() -> None:
    chat_model = FakeSequentialRawResponseChatModel(["not json", "still not json"])

    with pytest.raises(JSONInvocationError) as exc_info:
        _invoke_json(chat_model, "Return JSON.")

    diagnostics = exc_info.value.diagnostics
    assert diagnostics["repair_attempted"] is True
    assert diagnostics["repair_failed"] is True
    assert diagnostics["content_chars"] == len("not json")
    assert diagnostics["repair_response"]["response_type"] == "str"
    assert diagnostics["repair_response"]["content_chars"] == len("still not json")
    assert "error" in diagnostics["repair_response"]


def test_response_diagnostics_summarizes_raw_string_response() -> None:
    diagnostics = _response_diagnostics('{"ok": true}')

    assert diagnostics["response_type"] == "str"
    assert diagnostics["has_model_dump"] is False
    assert diagnostics["top_level_keys"] == []
    assert diagnostics["choices_count"] is None
    assert diagnostics["content_chars"] == len('{"ok": true}')


def test_response_diagnostics_summarizes_langchain_message_object() -> None:
    diagnostics = _response_diagnostics(FakeMessage('{"ok": true}'))

    assert diagnostics["response_type"] == "FakeMessage"
    assert diagnostics["has_model_dump"] is False
    assert diagnostics["top_level_keys"] == []
    assert diagnostics["choices_count"] is None
    assert diagnostics["content_chars"] == len('{"ok": true}')


def test_response_diagnostics_summarizes_openai_dict_response() -> None:
    diagnostics = _response_diagnostics(
        {
            "id": "completion-1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": ""},
                }
            ],
        }
    )

    assert diagnostics["response_type"] == "dict"
    assert diagnostics["has_model_dump"] is False
    assert diagnostics["top_level_keys"] == ["id", "choices"]
    assert diagnostics["choices_count"] == 1
    assert diagnostics["finish_reason"] == "stop"
    assert diagnostics["message_keys"] == ["role", "content"]
    assert diagnostics["content_chars"] == 0


def test_response_diagnostics_summarizes_model_dump_response() -> None:
    class FakeSDKResponse:
        def model_dump(self) -> dict[str, Any]:
            return {
                "id": "completion-1",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": '{"summary": "done"}'},
                    }
                ],
            }

    diagnostics = _response_diagnostics(FakeSDKResponse())

    assert diagnostics["response_type"] == "FakeSDKResponse"
    assert diagnostics["has_model_dump"] is True
    assert diagnostics["top_level_keys"] == ["id", "choices"]
    assert diagnostics["choices_count"] == 1
    assert diagnostics["finish_reason"] == "length"
    assert diagnostics["message_keys"] == ["role", "content"]
    assert diagnostics["content_chars"] == len('{"summary": "done"}')


def test_build_chat_model_uses_openai_compatible_json_adapter(monkeypatch) -> None:  # noqa: ANN001
    created_clients: list[dict[str, Any]] = []
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            completion_calls.append(kwargs)
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            created_clients.append(kwargs)
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    chat_model = _build_chat_model(_config(reasoning_effort="medium"))
    parsed = _invoke_json(chat_model, "Return JSON.")

    assert parsed == {"ok": True}
    assert created_clients == [
        {"api_key": "secret-key", "base_url": "https://example.test/v1", "timeout": 8.0}
    ]
    assert completion_calls == [
        {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "Return JSON."}],
            "reasoning_effort": "medium",
            "response_format": {"type": "json_object"},
        }
    ]


def test_openai_compatible_json_chat_model_retries_without_json_mode_when_unsupported(
    monkeypatch,
) -> None:  # noqa: ANN001
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            completion_calls.append(kwargs)
            if len(completion_calls) == 1:
                raise ValueError("Unsupported parameter: response_format")
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    chat_model = OpenAICompatibleJSONChatModel(
        model="fake-model",
        api_key="secret-key",
        base_url="https://example.test/v1",
        reasoning_effort=None,
    )

    assert chat_model.invoke("Return JSON.") == {
        "choices": [{"message": {"content": '{"ok": true}'}}]
    }
    assert completion_calls == [
        {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "Return JSON."}],
            "response_format": {"type": "json_object"},
        },
        {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "Return JSON."}],
        },
    ]

    chat_model.invoke("Return JSON again.")

    assert completion_calls[-1] == {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "Return JSON again."}],
    }


def test_openai_compatible_json_chat_model_does_not_retry_unrelated_errors(
    monkeypatch,
) -> None:  # noqa: ANN001
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            completion_calls.append(kwargs)
            raise RuntimeError("network unavailable")

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    chat_model = OpenAICompatibleJSONChatModel(
        model="fake-model",
        api_key="secret-key",
        base_url="https://example.test/v1",
        reasoning_effort=None,
    )

    with pytest.raises(RuntimeError, match="network unavailable"):
        chat_model.invoke("Return JSON.")

    assert len(completion_calls) == 1


def test_openai_compatible_json_chat_model_invoke_plain_omits_response_format(
    monkeypatch,
) -> None:  # noqa: ANN001
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            completion_calls.append(kwargs)
            return {"choices": [{"message": {"content": "plain repaired summary"}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    chat_model = OpenAICompatibleJSONChatModel(
        model="fake-model",
        api_key="secret-key",
        base_url="https://example.test/v1",
        reasoning_effort="low",
    )

    assert chat_model.invoke_plain("Repair summary.") == {
        "choices": [{"message": {"content": "plain repaired summary"}}]
    }
    assert completion_calls == [
        {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "Repair summary."}],
            "reasoning_effort": "low",
        }
    ]


def test_build_chat_model_uses_short_term_llm_timeout(monkeypatch) -> None:  # noqa: ANN001
    """Verify compression chat client inherits the short-term LLM timeout."""

    client_kwargs: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            client_kwargs.append(kwargs)
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    _build_chat_model(
        _config(
            memory={
                "short_term": {
                    "enabled": True,
                    "llm_timeout_seconds": 2.5,
                }
            }
        )
    )

    assert client_kwargs[0]["timeout"] == 2.5


def test_build_chat_model_accepts_timeout_override(monkeypatch) -> None:  # noqa: ANN001
    """Verify non-compression memory callers can override the SDK timeout."""

    client_kwargs: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            client_kwargs.append(kwargs)
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    _build_chat_model(
        _config(
            memory={
                "short_term": {
                    "enabled": True,
                    "llm_timeout_seconds": 2.5,
                }
            }
        ),
        timeout_seconds=45,
    )

    assert client_kwargs[0]["timeout"] == 45


def test_openai_compatible_chat_model_structured_output_uses_json_schema(
    monkeypatch,
) -> None:  # noqa: ANN001
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            completion_calls.append(kwargs)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "ok": True,
                                    "summary": "validated",
                                    "inner": {"label": "nested"},
                                }
                            )
                        }
                    }
                ]
            }

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    chat_model = _build_chat_model(_config(reasoning_effort="high"))
    result = chat_model.with_structured_output(StructuredMemoryOutput).invoke("Return output.")

    assert isinstance(result, StructuredMemoryOutput)
    assert result.inner.label == "nested"
    assert completion_calls[0]["reasoning_effort"] == "high"
    assert completion_calls[0]["messages"] == [{"role": "user", "content": "Return output."}]
    response_format = completion_calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    json_schema = response_format["json_schema"]
    assert json_schema["name"] == "StructuredMemoryOutput"
    assert json_schema["strict"] is True
    schema = json_schema["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["ok", "summary", "inner"]
    assert schema["$defs"]["StructuredInnerOutput"]["additionalProperties"] is False
    assert schema["$defs"]["StructuredInnerOutput"]["required"] == ["label"]


def test_openai_compatible_structured_output_raises_for_malformed_content(
    monkeypatch,
) -> None:  # noqa: ANN001
    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"choices": [{"message": {"content": "not json"}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    chat_model = OpenAICompatibleJSONChatModel(
        model="fake-model",
        api_key="secret-key",
        base_url="https://example.test/v1",
        reasoning_effort=None,
    )

    with pytest.raises(StructuredOutputInvocationError, match="Expecting value") as exc_info:
        chat_model.with_structured_output(StructuredMemoryOutput).invoke("Return output.")

    assert exc_info.value.raw_content == "not json"


def test_openai_compatible_structured_output_raises_for_schema_validation_failure(
    monkeypatch,
) -> None:  # noqa: ANN001
    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    chat_model = OpenAICompatibleJSONChatModel(
        model="fake-model",
        api_key="secret-key",
        base_url="https://example.test/v1",
        reasoning_effort=None,
    )

    with pytest.raises(StructuredOutputInvocationError, match="schema validation"):
        chat_model.with_structured_output(StructuredMemoryOutput).invoke("Return output.")


def test_openai_compatible_structured_output_does_not_retry_unsupported_response_format(
    monkeypatch,
) -> None:  # noqa: ANN001
    completion_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            completion_calls.append(kwargs)
            raise ValueError("Unsupported parameter: response_format")

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    chat_model = OpenAICompatibleJSONChatModel(
        model="fake-model",
        api_key="secret-key",
        base_url="https://example.test/v1",
        reasoning_effort=None,
    )

    with pytest.raises(ValueError, match="Unsupported parameter"):
        chat_model.with_structured_output(StructuredMemoryOutput).invoke("Return output.")

    assert len(completion_calls) == 1
    assert completion_calls[0]["response_format"]["type"] == "json_schema"


def test_build_embeddings_uses_dashscope_adapter_for_dashscope_base_url() -> None:
    config = _config(
        embedding={
            "api_key": "embedding-key",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "text-embedding-v4",
            "dimension": 1536,
        }
    )

    embeddings = _build_embeddings(config)

    assert isinstance(embeddings, DashScopeEmbeddings)


def test_build_embeddings_uses_openai_for_non_dashscope_base_url(monkeypatch) -> None:  # noqa: ANN001
    created: dict[str, Any] = {}

    class FakeOpenAIEmbeddings:
        def __init__(self, **kwargs: Any) -> None:
            created.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        SimpleNamespace(OpenAIEmbeddings=FakeOpenAIEmbeddings),
    )
    config = _config(
        embedding={
            "api_key": "embedding-key",
            "base_url": "https://example-embeddings.test/v1",
            "model": "text-embedding-v4",
            "dimension": 1536,
        }
    )

    _build_embeddings(config)

    assert created == {
        "model": "text-embedding-v4",
        "dimensions": 1536,
        "api_key": config.embedding.api_key,
        "base_url": "https://example-embeddings.test/v1",
        "request_timeout": 10.0,
    }


def test_dashscope_embeddings_embed_documents_success(monkeypatch) -> None:  # noqa: ANN001
    calls: list[dict[str, Any]] = []

    def fake_call(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(
            status_code=200,
            output={
                "embeddings": [
                    {"text_index": 1, "embedding": [0.3, 0.4, 0.5]},
                    {"text_index": 0, "embedding": [0.0, 0.1, 0.2]},
                ]
            },
        )

    monkeypatch.setitem(
        sys.modules,
        "dashscope",
        SimpleNamespace(TextEmbedding=SimpleNamespace(call=fake_call)),
    )
    config = _config(
        embedding={
            "api_key": "embedding-key",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "text-embedding-v4",
            "dimension": 3,
        }
    )

    vectors = _build_embeddings(config).embed_documents(["hello", "world"])

    assert calls == [
        {
            "model": "text-embedding-v4",
            "input": ["hello", "world"],
            "dimension": 3,
            "api_key": "embedding-key",
            "timeout": 10.0,
        }
    ]
    assert vectors == [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]]


def test_dashscope_embeddings_raise_for_non_200(monkeypatch) -> None:  # noqa: ANN001
    def fake_call(**kwargs: Any) -> Any:  # noqa: ARG001
        return SimpleNamespace(status_code=400, code="InvalidInput", message="bad request")

    monkeypatch.setitem(
        sys.modules,
        "dashscope",
        SimpleNamespace(TextEmbedding=SimpleNamespace(call=fake_call)),
    )
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dimension=1536,
        api_key="key",
        timeout_seconds=3.5,
    )

    with pytest.raises(RuntimeError, match="code=InvalidInput message=bad request"):
        embeddings.embed_documents(["hello"])


def test_dashscope_embeddings_raise_for_count_mismatch(monkeypatch) -> None:  # noqa: ANN001
    def fake_call(**kwargs: Any) -> Any:  # noqa: ARG001
        return SimpleNamespace(
            status_code=200,
            output={"embeddings": [{"text_index": 0, "embedding": [0.1, 0.2, 0.3]}]},
        )

    monkeypatch.setitem(
        sys.modules,
        "dashscope",
        SimpleNamespace(TextEmbedding=SimpleNamespace(call=fake_call)),
    )
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dimension=3,
        api_key="key",
        timeout_seconds=3.5,
    )

    with pytest.raises(RuntimeError, match="count mismatch"):
        embeddings.embed_documents(["hello", "world"])


def test_dashscope_embeddings_raise_for_dimension_mismatch(monkeypatch) -> None:  # noqa: ANN001
    def fake_call(**kwargs: Any) -> Any:  # noqa: ARG001
        return SimpleNamespace(
            status_code=200,
            output={"embeddings": [{"text_index": 0, "embedding": [0.1, 0.2]}]},
        )

    monkeypatch.setitem(
        sys.modules,
        "dashscope",
        SimpleNamespace(TextEmbedding=SimpleNamespace(call=fake_call)),
    )
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dimension=3,
        api_key="key",
        timeout_seconds=3.5,
    )

    with pytest.raises(RuntimeError, match="dimension mismatch"):
        embeddings.embed_documents(["hello"])


def test_memory_compressor_truncates_topics_and_stores_vector() -> None:
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "alpha",
                        "title": "Alpha",
                        "keywords": ["a"],
                        "turn_ids": ["turn-1"],
                    },
                    {
                        "topic": "beta",
                        "title": "Beta",
                        "keywords": ["b"],
                        "turn_ids": ["turn-2"],
                    },
                ]
            }
        ]
    )
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    asyncio.run(compressor.compress_and_store([_turn(1), _turn(2)]))

    assert len(store.documents) == 1
    assert store.documents[0]["topic"] == "alpha"
    assert store.documents[0]["raw_turn_ids"] == ["turn-1"]
    assert store.documents[0]["vector_status"] == "stored"
    assert len(vector_store.items) == 1
    assert isinstance(vector_store.items[0]["id"], int)
    assert 1 <= vector_store.items[0]["id"] < 2**63


def test_memory_compressor_compresses_large_topic_with_target_budget() -> None:
    large_message = "x" * 2400
    turns = [_turn(1)]
    turns[0]["user_message"] = large_message
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "large",
                        "title": "Large",
                        "keywords": ["large"],
                        "turn_ids": ["turn-1"],
                    }
                ]
            },
            {"summary": "compressed summary"},
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakeVectorStore(),
    )

    asyncio.run(compressor.compress_and_store(turns))

    assert store.documents[0]["summary"] == "compressed summary"
    assert "大约 152 个 token" in chat.prompts[1]
    assert chat.schemas == [CompressionSummaryOutput]


def test_memory_compressor_times_out_slow_summary_and_uses_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify slow structured compression does not win over the configured timeout."""

    class SlowStructuredChatModel:
        """Structured adapter that responds only after the timeout window."""

        def __init__(self, parent: FakeSequentialRawResponseChatModel) -> None:
            self.parent = parent

        def invoke(self, prompt: str) -> dict[str, str]:
            """Record the prompt and sleep long enough to trigger timeout fallback."""

            self.parent.prompts.append(prompt)
            time.sleep(0.1)
            return {"summary": "late summary"}

    class SlowSummaryChatModel(FakeSequentialRawResponseChatModel):
        """Fake model whose topic call is fast but summary call is too slow."""

        def with_structured_output(self, schema: Any) -> SlowStructuredChatModel:
            self.schemas.append(schema)
            return SlowStructuredChatModel(self)

    turns = [_turn(1), _turn(2)]
    turns[0]["user_message"] = "first user detail " + ("x" * 2400)
    chat = SlowSummaryChatModel(
        [
            json.dumps(
                {
                    "topics": [
                        {
                            "topic": "slow-topic",
                            "title": "Slow Topic",
                            "keywords": ["slow"],
                            "turn_ids": ["turn-1", "turn-2"],
                        }
                    ]
                }
            )
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(
            memory={
                "short_term": {
                    "enabled": True,
                    "min_compression_tokens": 1,
                    "llm_timeout_seconds": 0.03,
                }
            }
        ),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakeVectorStore(),
    )

    with caplog.at_level("WARNING", logger="orange_agent"):
        asyncio.run(compressor.compress_and_store(turns))

    assert store.documents[0]["summary"] != "late summary"
    assert store.documents[0]["summary"].startswith("Conversation memory: Slow Topic")
    assert "agent.memory.compression.summary_fallback" in caplog.text
    assert "error_type=TimeoutError" in caplog.text


def test_memory_compressor_repairs_structured_summary_failure_with_plain_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    large_message = "x" * 2400
    turns = [_turn(1), _turn(2)]
    turns[0]["user_message"] = f"first user detail {large_message}"
    turns[0]["agent_message"] = "first agent answer"
    turns[0]["tool_calls"] = [
        {
            "name": "lookup",
            "input": '{"query":"fallback"}',
            "output": "fallback tool output",
        }
    ]
    turns[1]["user_message"] = "second user detail"
    turns[1]["agent_message"] = "second agent answer"
    previous_output = "Summary: user chose fallback memory and lookup returned useful output."
    chat = FakeSequentialRawResponseChatModel(
        [
            json.dumps(
                {
                    "topics": [
                        {
                            "topic": "fallback-topic",
                            "title": "Fallback Topic",
                            "keywords": ["fallback", "memory"],
                            "turn_ids": ["turn-1", "turn-2"],
                        }
                    ]
                }
            ),
            StructuredOutputInvocationError(
                "Expecting value",
                diagnostics={"response_type": "str"},
                raw_content=previous_output,
            ),
            "repaired plain memory summary",
        ]
    )
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    with caplog.at_level("WARNING", logger="orange_agent"):
        asyncio.run(compressor.compress_and_store(turns))

    assert len(store.documents) == 1
    document = store.documents[0]
    assert document["topic"] == "fallback-topic"
    assert document["title"] == "Fallback Topic"
    assert document["raw_turn_ids"] == ["turn-1", "turn-2"]
    assert document["vector_status"] == "stored"
    assert document["summary"] == "repaired plain memory summary"
    assert vector_store.items[0]["summary"] == document["summary"]
    assert store.status_updates == [("doc-1", "stored")]
    assert len(chat.prompts) == 2
    assert chat.schemas == [CompressionSummaryOutput]
    assert len(chat.plain_prompts) == 1
    repair_prompt = chat.plain_prompts[0]
    assert previous_output in repair_prompt
    assert "Topic: fallback-topic" in repair_prompt
    assert "Title: Fallback Topic" in repair_prompt
    assert "first user detail" not in repair_prompt
    assert "fallback tool output" not in repair_prompt
    assert "Return only a valid JSON object" not in repair_prompt
    assert "agent.memory.compression.summary_repair" in caplog.text
    assert "agent.memory.compression.summary_fallback" not in caplog.text
    assert "user_id=user-1" in caplog.text
    assert "session_id=session-1" in caplog.text
    assert "topic=fallback-topic" in caplog.text
    assert "turn_count=2" in caplog.text
    assert "error_type=StructuredOutputInvocationError" in caplog.text


def test_memory_compressor_stores_readable_fallback_when_summary_repair_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    turns = [_turn(1), _turn(2)]
    turns[0]["user_message"] = "first user detail " + ("x" * 2400)
    turns[0]["agent_message"] = "first agent answer"
    turns[0]["tool_calls"] = [
        {
            "name": "lookup",
            "input": '{"query":"fallback"}',
            "output": "fallback tool output",
        }
    ]
    turns[1]["user_message"] = "second user detail"
    turns[1]["agent_message"] = "second agent answer"
    chat = FakeSequentialRawResponseChatModel(
        [
            json.dumps(
                {
                    "topics": [
                        {
                            "topic": "fallback-topic",
                            "title": "Fallback Topic",
                            "keywords": ["fallback", "memory"],
                            "turn_ids": ["turn-1", "turn-2"],
                        }
                    ]
                }
            ),
            StructuredOutputInvocationError(
                "Expecting value",
                diagnostics={"response_type": "str"},
                raw_content="previous malformed output",
            ),
            "   ",
        ]
    )
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    with caplog.at_level("WARNING", logger="orange_agent"):
        asyncio.run(compressor.compress_and_store(turns))

    assert len(store.documents) == 1
    document = store.documents[0]
    assert document["vector_status"] == "stored"
    assert document["summary"].startswith("Conversation memory: Fallback Topic")
    assert "Topic: fallback-topic" in document["summary"]
    assert "Keywords: fallback, memory" in document["summary"]
    assert "Raw turn ids: turn-1, turn-2" in document["summary"]
    assert "Turn turn-1" in document["summary"]
    assert "User: first user detail" in document["summary"]
    assert "Agent: first agent answer" in document["summary"]
    assert "Name: lookup" in document["summary"]
    assert "fallback tool output" in document["summary"]
    assert "Turn turn-2" in document["summary"]
    assert "User: second user detail" in document["summary"]
    assert vector_store.items[0]["summary"] == document["summary"]
    assert store.status_updates == [("doc-1", "stored")]
    assert len(chat.prompts) == 2
    assert len(chat.plain_prompts) == 1
    assert "agent.memory.compression.summary_fallback" in caplog.text
    assert "agent.memory.compression.failed" not in caplog.text


def test_memory_compressor_falls_back_to_conversation_topic_on_topic_json_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    chat = FakeSequentialRawResponseChatModel(["not json", "still not json"])
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    with caplog.at_level("WARNING", logger="orange_agent"):
        asyncio.run(compressor.compress_and_store([_turn(1), _turn(2)]))

    assert len(store.documents) == 1
    document = store.documents[0]
    assert document["topic"] == "conversation"
    assert document["title"] == "Conversation"
    assert document["raw_turn_ids"] == ["turn-1", "turn-2"]
    assert document["summary"].startswith("Turn turn-1")
    assert document["vector_status"] == "stored"
    assert len(vector_store.items) == 1
    assert vector_store.items[0]["topic"] == "conversation"
    assert vector_store.items[0]["summary"] == document["summary"]
    assert "agent.memory.compression.topic_fallback" in caplog.text


def test_memory_compressor_falls_back_to_conversation_topic_on_sse_topic_json_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    chat = FakeSequentialRawResponseChatModel(
        [
            'data: {"choices":[{"delta":{"content":"not json"}}]}\n\ndata: [DONE]',
            'data: {"choices":[{"delta":{"content":"still not json"}}]}\n\ndata: [DONE]',
        ]
    )
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    with caplog.at_level("WARNING", logger="orange_agent"):
        asyncio.run(compressor.compress_and_store([_turn(1), _turn(2)]))

    assert len(store.documents) == 1
    assert store.documents[0]["topic"] == "conversation"
    assert store.documents[0]["vector_status"] == "stored"
    assert len(vector_store.items) == 1
    assert "agent.memory.compression.topic_fallback" in caplog.text


def test_memory_compressor_falls_back_to_conversation_topic_on_topic_shape_failure() -> None:
    chat = FakeChatModel([{"topic": "missing topics list"}])
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
    )

    asyncio.run(compressor.compress_and_store([_turn(1)]))

    assert store.documents[0]["topic"] == "conversation"
    assert store.documents[0]["vector_status"] == "stored"
    assert len(vector_store.items) == 1


def test_memory_compressor_respects_configured_min_compression_tokens() -> None:
    turns = [_turn(1)]
    turns[0]["user_message"] = "x" * 2400
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "large",
                        "title": "Large",
                        "keywords": ["large"],
                        "turn_ids": ["turn-1"],
                    }
                ]
            },
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(
            memory={
                "short_term": {
                    "enabled": True,
                    "topic_compression_rate": 0.5,
                    "content_compression_rate": 0.25,
                    "min_compression_tokens": 1000,
                }
            }
        ),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakeVectorStore(),
    )

    asyncio.run(compressor.compress_and_store(turns))

    assert len(chat.prompts) == 1
    assert store.documents[0]["summary"].startswith("Turn turn-1")


def test_memory_compressor_respects_configured_max_compressed_tokens() -> None:
    large_message = "x" * 2400
    turns = [_turn(1)]
    turns[0]["user_message"] = large_message
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "large",
                        "title": "Large",
                        "keywords": ["large"],
                        "turn_ids": ["turn-1"],
                    }
                ]
            },
            {"summary": "compressed summary"},
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(
            memory={
                "short_term": {
                    "enabled": True,
                    "topic_compression_rate": 0.5,
                    "content_compression_rate": 0.25,
                    "max_compressed_tokens": 42,
                }
            }
        ),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakeVectorStore(),
    )

    asyncio.run(compressor.compress_and_store(turns))

    assert "大约 42 个 token" in chat.prompts[1]


def test_memory_compressor_includes_tool_calls_in_topic_prompt_and_source_text() -> None:
    turns = [_turn(1)]
    turns[0]["tool_calls"] = [
        {
            "name": "lookup",
            "input": '{"query":"orange"}',
            "output": "tool output",
        }
    ]
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "tools",
                        "title": "Tools",
                        "keywords": ["tools"],
                        "turn_ids": ["turn-1"],
                    }
                ]
            },
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(memory={"short_term": {"enabled": True, "min_compression_tokens": 1000}}),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakeVectorStore(),
    )

    asyncio.run(compressor.compress_and_store(turns))

    assert '"tool_calls"' in chat.prompts[0]
    assert store.documents[0]["summary"] == (
        "Turn turn-1\n"
        "User: question 1\n"
        "Agent: answer 1\n"
        "Tool calls:\n"
        "1. Name: lookup\n"
        '   Input: {"query":"orange"}\n'
        "   Output:\n"
        "tool output"
    )


def test_turns_text_keeps_existing_format_without_tool_calls() -> None:
    assert _turns_text([_turn(1)]) == "Turn turn-1\nUser: question 1\nAgent: answer 1"


def test_memory_compressor_marks_vector_failed_when_dimension_mismatches() -> None:
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "alpha",
                        "title": "Alpha",
                        "keywords": [],
                        "turn_ids": ["turn-1"],
                    }
                ]
            }
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2]),
        vector_store=FakeVectorStore(),
    )

    asyncio.run(compressor.compress_and_store([_turn(1)]))

    assert store.documents[0]["vector_status"] == "failed"


def test_memory_compressor_marks_vector_failed_when_milvus_insert_fails() -> None:
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "alpha",
                        "title": "Alpha",
                        "keywords": [],
                        "turn_ids": ["turn-1"],
                    }
                ]
            }
        ]
    )
    store = FakeCompressedMemoryStore()
    compressor = MemoryCompressor(
        config=_config(),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=FakeVectorStore(fail=True),
    )

    asyncio.run(compressor.compress_and_store([_turn(1)]))

    assert store.documents[0]["vector_status"] == "failed"


def test_memory_compressor_schedules_prediction_after_fact_vector_write(monkeypatch) -> None:  # noqa: ANN001
    chat = FakeChatModel(
        [
            {
                "topics": [
                    {
                        "topic": "alpha",
                        "title": "Alpha",
                        "keywords": ["a"],
                        "turn_ids": ["turn-1"],
                    }
                ]
            }
        ]
    )
    store = FakeCompressedMemoryStore()
    vector_store = FakeVectorStore()
    prediction_writer = FakePredictionWriter()
    scheduled = []

    class FakeBackgroundManager:
        """Capture scheduled prediction coroutines from the compressor."""

        def spawn(self, factory, *, name: str):  # noqa: ANN001, ANN202
            """Record the coroutine returned by the background task factory."""

            _ = name
            scheduled.append(factory())
            return SimpleNamespace()

    monkeypatch.setattr(
        "orange_agent.memory_compression.get_background_task_manager",
        lambda *args, **kwargs: FakeBackgroundManager(),  # noqa: ARG005
    )
    compressor = MemoryCompressor(
        config=_config(
            memory={
                "short_term": {"enabled": True},
                "prediction": {"write_enabled": True},
            }
        ),
        memory_store=store,
        chat_model=chat,
        embeddings=FakeEmbeddings([0.1, 0.2, 0.3]),
        vector_store=vector_store,
        prediction_writer=prediction_writer,
    )

    async def run() -> None:
        await compressor.compress_and_store([_turn(1)])
        assert store.documents[0]["vector_status"] == "stored"
        assert len(scheduled) == 1
        await scheduled[0]

    asyncio.run(run())

    assert len(prediction_writer.facts) == 1
    fact = prediction_writer.facts[0]
    assert fact["document_id"] == "doc-1"
    assert isinstance(vector_store.items[0]["id"], int)
    assert fact["vector_id"] == str(vector_store.items[0]["id"])
    assert fact["summary"].startswith("Turn turn-1")


def test_milvus_memory_vector_store_uses_configured_database(monkeypatch) -> None:  # noqa: ANN001
    created_clients: list[dict[str, Any]] = []

    class FakeMilvusClient:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_clients.append(kwargs)
            self.insert_kwargs = {}

        def has_collection(self, collection_name: str) -> bool:  # noqa: ARG002
            return True

        def insert(self, **kwargs):  # noqa: ANN003, ANN201
            self.insert_kwargs = kwargs

    monkeypatch.setitem(
        sys.modules,
        "pymilvus",
        types.SimpleNamespace(MilvusClient=FakeMilvusClient),
    )

    store = MilvusMemoryVectorStore.from_config(
        _config(
            milvus={
                "enabled": True,
                "uri": "http://10.88.7.104:19530",
                "database": "orange_claw",
                "collection": "agent_memory_vectors",
            }
        ).milvus,
        dimension=3,
    )

    assert store is not None
    store.insert({"id": 1, "vector": [0.1, 0.2, 0.3]})
    assert created_clients == [
        {
            "uri": "http://10.88.7.104:19530",
            "db_name": "orange_claw",
            "timeout": 5.0,
        }
    ]
    assert store._client.insert_kwargs["timeout"] == 5.0
