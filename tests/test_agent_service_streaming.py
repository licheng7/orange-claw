# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403

import time

from langgraph.checkpoint.base import BaseCheckpointSaver

from orange_agent.config import CurrentTaskContractGateNodeConfig, MemoryRouteGateNodeConfig
from orange_agent.graph.clarification import (
    CLARIFICATION_INTERRUPT_ID_PREFIX,
    DEFAULT_CLARIFICATION_OPTIONS,
    FREEFORM_CLARIFICATION_OPTION,
)
from orange_agent.graph.nodes.memory_route_gate import MemoryRouteGateNode

import orange_agent.service.app as agent_service_app


def test_next_runtime_event_cleans_up_cancel_wait_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify normal runtime events do not leave a pending cancel waiter task."""

    async def scenario() -> asyncio.Task[bool]:
        """Run one next-event read while capturing the cancel wait task."""

        cancel_wait_tasks: list[asyncio.Task[bool]] = []
        original_create_task = asyncio.create_task

        def create_task_spy(coro, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            """Capture tasks created for ActiveRunHandle cancel event waits."""

            task = original_create_task(coro, *args, **kwargs)
            code = getattr(coro, "cr_code", None)
            if getattr(code, "co_name", "") == "wait":
                cancel_wait_tasks.append(task)
            return task

        async def event_stream():  # noqa: ANN202
            """Yield one runtime event so _next_runtime_event returns normally."""

            yield {"event": "on_chain_start", "data": {}}

        monkeypatch.setattr(asyncio, "create_task", create_task_spy)
        run_handle = ActiveRunHandle(
            session_id="abc",
            user_id="user-1",
            trace_id="trace-1",
            event=asyncio.Event(),
        )

        event = await agent_service_app._next_runtime_event(  # noqa: SLF001
            event_stream(),
            ChatStreamRequest(
                session_id="abc",
                user_id="user-1",
                trace_id="trace-1",
                message="hello",
                source="tui",
            ),
            _agent(RecordingRuntime()),
            time.perf_counter(),
            agent_service_app.RuntimeStreamDiagnostics(
                trace_id="trace-1",
                session_id="abc",
                user_id="user-1",
            ),
            run_handle,
            first_delta_seen=False,
        )

        assert event == {"event": "on_chain_start", "data": {}}
        assert len(cancel_wait_tasks) == 1
        return cancel_wait_tasks[0]

    cancel_wait_task = asyncio.run(scenario())

    assert cancel_wait_task.done()
    assert cancel_wait_task.cancelled()


def test_agent_stream_blocks_prompt_when_user_prompt_hook_denies() -> None:
    """Verify UserPromptSubmitHook can stop a request before runtime execution."""

    runtime = RecordingRuntime()
    agent = _agent(runtime, hooks={"max_user_prompt_chars": 3})
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "trace_id": "trace-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert _sse_events_with_trace(response.text) == [
        (
            "error",
            {
                "session_id": "abc",
                "trace_id": "trace-1",
                "message": "本次输入过长，已超过 3 字符限制，请拆分后重试。",
            },
        )
    ]
    assert runtime.inputs == []


def test_agent_stream_returns_error_when_first_token_times_out(caplog) -> None:  # noqa: ANN001
    agent = _agent(
        SlowFirstTokenRuntime(),
        runtime={
            "first_token_timeout_seconds": 0.01,
            "response_timeout_seconds": 1,
        },
    )
    client = TestClient(create_app(agent=agent))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    events = _sse_events_with_trace(response.text)
    assert events == [
        (
            "error",
            {
                "session_id": "abc",
                "trace_id": "trace-1",
                "message": "TimeoutError: Agent first_activity timed out after 0.01s.",
            },
        )
    ]
    messages = [record.getMessage() for record in caplog.records]
    assert not _logged(messages, "DeepAgents 等待运行事件：trace=trace-1 session=abc")
    assert not _logged(messages, "agent.runtime.stream.create.start trace_id=trace-1")
    assert not _logged(messages, "agent.runtime.stream.next.start trace_id=trace-1")
    assert _logged(messages, "agent.runtime.stream.next.timeout trace_id=trace-1")
    assert _logged(messages, "wait_index=1")
    assert _logged(messages, "last_event=none")
    assert _logged(messages, "Agent 执行超时：trace=trace-1 session=abc")



def test_agent_stream_timeout_reports_last_event_and_wait_index(caplog) -> None:  # noqa: ANN001
    agent = _agent(
        HangingAfterChainStartRuntime(),
        runtime={
            "first_token_timeout_seconds": 0.01,
            "response_timeout_seconds": 1,
        },
    )
    client = TestClient(create_app(agent=agent))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert not _logged(messages, "agent.runtime.stream.next.start trace_id=trace-1")
    assert not _logged(messages, "agent.runtime.stream.next.end trace_id=trace-1")
    assert _logged(messages, "event=on_chain_start")
    assert _logged(messages, "agent.runtime.stream.next.timeout trace_id=trace-1")
    assert _logged(messages, "wait_index=2")
    assert _logged(messages, "stage=first_activity")
    assert _logged(messages, "last_event=event=on_chain_start")
    assert _logged(messages, "seen_chat_model_start=False")
    assert not any(
        "wait_index=2" in message
        for message in messages
        if "agent.runtime.stream.next.end" in message
    )


@pytest.mark.parametrize(
    ("runtime", "activity_log"),
    [
        (HangingAfterModelStartRuntime(), "seen_chat_model_start=True"),
        (HangingAfterToolStartRuntime(), "seen_tool_start=True"),
    ],
)

def test_agent_stream_timeout_after_runtime_activity_reports_response_stage(
    caplog,  # noqa: ANN001
    runtime,  # noqa: ANN001
    activity_log: str,
) -> None:
    agent = _agent(
        runtime,
        runtime={
            "first_token_timeout_seconds": 0.01,
            "response_timeout_seconds": 0.02,
        },
    )
    client = TestClient(create_app(agent=agent))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.runtime.stream.next.timeout trace_id=trace-1")
    assert _logged(messages, "wait_index=2")
    assert _logged(messages, "stage=response")
    assert _logged(messages, "runtime_activity_seen=True")
    assert _logged(messages, activity_log)
    assert not _logged(messages, "stage=first_token")



def test_agent_stream_timeout_after_custom_event_reports_response_stage(caplog) -> None:  # noqa: ANN001
    agent = _agent(
        HangingAfterCustomEventRuntime(),
        runtime={
            "first_token_timeout_seconds": 0.01,
            "response_timeout_seconds": 0.02,
        },
    )
    client = TestClient(create_app(agent=agent))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.runtime.stream.next.timeout trace_id=trace-1")
    assert _logged(messages, "wait_index=2")
    assert _logged(messages, "stage=response")
    assert _logged(messages, "runtime_activity_seen=True")
    assert _logged(messages, "last_event=event=on_custom_event")



def test_agent_chat_stream_returns_delta_and_done_events() -> None:
    client = TestClient(create_app(agent=_agent(FakeRuntime())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert {"session_id": "abc", "content": "Hel"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc", "content": "lo"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")


def test_agent_chat_stream_alias_command_enters_runtime_without_template_ack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Alias commands should enter runtime instead of returning a local template ack."""

    class AliasCommandRuntime:
        """Runtime fake that records alias-command metadata and emits model text."""

        def __init__(self) -> None:
            """Initialize runtime call capture."""

            self.calls = []

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Record runtime inputs and return a non-template model response."""

            self.calls.append(
                {"input": input, "config": config, "context": context, "version": version}
            )
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": FakeChunk("可以，我会按这个名字来理解你的称呼设置。")},
            }

    recorded_turns = []
    runtime = AliasCommandRuntime()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            sandbox={"workspace_dir": tmp_path},
        ),
        runtime=runtime,
    )

    def capture_successful_turn(request_arg, agent_arg, agent_output, tool_calls, runtime_events):  # noqa: ANN001
        """Record scheduled persistence inputs without using the background pool."""

        recorded_turns.append(
            {
                "request": request_arg,
                "agent": agent_arg,
                "agent_output": agent_output,
                "tool_calls": list(tool_calls),
                "runtime_events": list(runtime_events),
            }
        )

    monkeypatch.setattr(
        agent_service_app,
        "_schedule_successful_turn_recording",
        capture_successful_turn,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-memory",
        message="以后你就叫可爱的橘橘橘",
        source="tui",
    )
    run_handle = ActiveRunHandle(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-memory",
        event=asyncio.Event(),
    )

    async def collect() -> str:
        """Consume the runtime stream and return the rendered SSE response."""

        chunks = []
        async for item in agent_service_app._runtime_stream(  # noqa: SLF001
            request,
            agent,
            run_handle,
        ):
            chunks.append(item)
        return "".join(chunks)

    response_text = asyncio.run(collect())

    assert _event_payloads(response_text, "delta") == [
        {"session_id": "abc", "content": "可以，我会按这个名字来理解你的称呼设置。"}
    ]
    assert {"session_id": "abc"} in _event_payloads(response_text, "done")
    assert len(runtime.calls) == 1
    assert runtime.calls[0]["input"] == {
        "messages": [{"role": "user", "content": "以后你就叫可爱的橘橘橘"}]
    }
    assert "memory_ack_only" not in runtime.calls[0]["config"]["configurable"]
    assert "memory_ack_only" not in runtime.calls[0]["context"]
    assert recorded_turns == [
        {
            "request": request,
            "agent": agent,
            "agent_output": "可以，我会按这个名字来理解你的称呼设置。",
            "tool_calls": [],
            "runtime_events": [],
        }
    ]
    assert not (tmp_path / "user-1" / "agent_config.md").exists()
    assert not (tmp_path / "user-1" / "memory.md").exists()


def test_agent_chat_stream_identity_question_enters_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Name questions should not be mistaken for memory-only alias commands."""

    class IdentityQuestionRuntime:
        """Runtime fake that records whether the model path was entered."""

        def __init__(self) -> None:
            """Initialize runtime input capture."""

            self.inputs = []

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Record input and emit a deterministic identity answer."""

            self.inputs.append(
                {"input": input, "config": config, "context": context, "version": version}
            )
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": FakeChunk("我叫 Orange Agent。")},
            }

    monkeypatch.setattr(
        agent_service_app,
        "_schedule_successful_turn_recording",
        lambda *args, **kwargs: None,
    )
    runtime = IdentityQuestionRuntime()
    client = TestClient(create_app(agent=_agent(runtime)))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "你叫什么名字啊？",
            "source": "web-ui",
        },
    )

    assert response.status_code == 200
    assert _event_payloads(response.text, "delta") == [
        {"session_id": "abc", "content": "我叫 Orange Agent。"}
    ]
    assert runtime.inputs[0]["input"] == {
        "messages": [{"role": "user", "content": "你叫什么名字啊？"}]
    }
    assert "什么名字" not in "".join(
        str(payload["content"]) for payload in _event_payloads(response.text, "delta")
    )


def test_agent_chat_logs_preview_only_for_prompt_and_answer(
    caplog,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify chat logs include bounded previews instead of full user or answer text."""

    prompt_tail = "PROMPT_FULL_TAIL_SHOULD_NOT_APPEAR"
    answer_tail = "ANSWER_FULL_TAIL_SHOULD_NOT_APPEAR"
    prompt = f"{'p' * 160}{prompt_tail}"
    answer = f"{'a' * 160}{answer_tail}"

    class LongTextRuntime:
        """Runtime fake that accepts arbitrary input and emits one long answer."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Emit a single long assistant chunk for logging assertions."""

            _ = (input, config, context, version)
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk(answer)}}

    agent = _agent(LongTextRuntime())
    monkeypatch.setattr(
        agent_service_app,
        "_schedule_successful_turn_recording",
        lambda *args, **kwargs: None,
    )

    async def collect_stream() -> list[str]:
        """Consume the runtime stream directly so log assertions stay focused."""

        request = ChatStreamRequest(
            session_id="abc",
            user_id="user-1",
            trace_id="trace-1",
            message=prompt,
            source="tui",
        )
        run_handle = ActiveRunHandle(
            session_id="abc",
            user_id="user-1",
            trace_id="trace-1",
            event=asyncio.Event(),
        )
        return [
            item
            async for item in agent_service_app._runtime_stream(  # noqa: SLF001
                request,
                agent,
                run_handle,
            )
        ]

    with caplog.at_level(INFO, logger="orange_agent"):
        stream_items = asyncio.run(collect_stream())

    assert any("event: done" in item for item in stream_items)
    rendered_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent.chat.request trace=trace-1" in rendered_logs
    assert "agent.chat.response trace=trace-1" in rendered_logs
    assert "chars=194" in rendered_logs
    assert "answer_chars=194" in rendered_logs
    assert "preview_chars=120" in rendered_logs
    assert prompt_tail not in rendered_logs
    assert answer_tail not in rendered_logs


def test_agent_lazy_build_is_serialized_for_concurrent_first_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify concurrent first lazy Agent lookups share one construction."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
    )
    app = create_app(config=config, graph_config=GraphConfig())
    build_count = 0

    class AnyMessageRuntime:
        """Runtime fake that can serve concurrent lazy-build stream requests."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Emit one deterministic response without inspecting request content."""

            _ = (input, config, context, version)
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("ok")}}

    def fake_build_agent(config_arg, *, graph_config=None):  # noqa: ANN001, ANN202
        """Count lazy builds and return a lightweight Agent handle."""

        nonlocal build_count
        assert config_arg is config
        assert graph_config is not None
        build_count += 1
        time.sleep(0.05)
        return AgentHandle(config=config_arg, runtime=AnyMessageRuntime())

    async def run() -> list[AgentHandle]:
        """Start two first lazy lookups concurrently against an unbuilt app."""

        return await asyncio.gather(
            agent_service_app._get_or_build_agent_async(app),  # noqa: SLF001
            agent_service_app._get_or_build_agent_async(app),  # noqa: SLF001
        )

    monkeypatch.setattr(agent_service_app, "build_agent", fake_build_agent)

    agents = asyncio.run(run())

    assert build_count == 1
    assert app.state.agent is not None
    assert agents == [app.state.agent, app.state.agent]



def test_chat_stream_request_accepts_single_valid_attachment() -> None:
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="parse this",
        source="tui",
        attachments=[
            {
                "filename": "note.txt",
                "mime_type": "text/plain",
                "size_bytes": 5,
                "content_base64": "aGVsbG8=",
            }
        ],
    )

    assert request.attachments[0].filename == "note.txt"



def test_chat_stream_request_rejects_invalid_attachment() -> None:
    with pytest.raises(ValueError, match="Attachment content must be valid base64"):
        ChatStreamRequest(
            session_id="abc",
            user_id="user-1",
            message="parse this",
            source="tui",
            attachments=[
                {
                    "filename": "note.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "content_base64": "not-base64",
                }
            ],
        )



def test_agent_chat_stream_stores_and_injects_attachment_metadata(
    tmp_path: Path,
) -> None:
    runtime = RecordingRuntime()
    parser = FakeAttachmentParser("invoice total: 42")
    agent = _agent(
        runtime,
        sandbox={"workspace_dir": tmp_path},
    )
    client = TestClient(create_app(agent=agent, attachment_parser=parser))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "parse this",
            "source": "tui",
            "attachments": [
                {
                    "filename": "../invoice.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "content_base64": "aGVsbG8=",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert _event_payloads(response.text, "delta") == [{"session_id": "abc", "content": "ok"}]
    assert parser.calls == []
    stored_path = tmp_path / "user-1" / "upload"
    stored_files = list(stored_path.glob("*/invoice.txt"))
    assert len(stored_files) == 1
    stored_path = stored_files[0]
    assert stored_path.read_text(encoding="utf-8") == "hello"
    runtime_input = runtime.inputs[0]["input"]
    assert runtime_input["messages"] == [{"role": "user", "content": "parse this"}]
    assert runtime_input["attachment_context"] == {
        "filename": "../invoice.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "temporary_relative_path": str(stored_path.relative_to(tmp_path)).replace("\\", "/"),
    }



def test_agent_chat_stream_does_not_parse_attachment_before_graph(
    tmp_path: Path,
) -> None:
    runtime = RecordingRuntime()
    parser = FakeAttachmentParser("")
    client = TestClient(
        create_app(
            agent=_agent(runtime, sandbox={"workspace_dir": tmp_path}),
            attachment_parser=parser,
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "parse this",
            "source": "tui",
            "attachments": [
                {
                    "filename": "note.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "content_base64": "aGVsbG8=",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert parser.calls == []
    assert _event_payloads(response.text, "delta") == [{"session_id": "abc", "content": "ok"}]
    runtime_input = runtime.inputs[0]["input"]
    assert runtime_input["attachment_context"]["filename"] == "note.txt"
    assert runtime_input["attachment_context"]["mime_type"] == "text/plain"
    assert runtime_input["attachment_context"]["size_bytes"] == 5
    assert runtime_input["attachment_context"]["temporary_relative_path"].startswith(
        "user-1/upload/"
    )
    assert runtime_input["attachment_context"]["temporary_relative_path"].endswith(
        "/note.txt"
    )
    stored_path = tmp_path / runtime_input["attachment_context"]["temporary_relative_path"]
    assert stored_path.exists()


def test_agent_chat_stream_accepts_workspace_attachment_reference(
    tmp_path: Path,
) -> None:
    """Verify Agent accepts Gateway-stored attachments without requiring base64 content."""

    stored_path = tmp_path / "user-1" / "upload" / "note.txt"
    stored_path.parent.mkdir(parents=True)
    stored_path.write_text("hello", encoding="utf-8")
    runtime = RecordingRuntime()
    client = TestClient(
        create_app(
            agent=_agent(runtime, sandbox={"workspace_dir": tmp_path}),
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "parse this",
            "source": "tui",
            "attachments": [
                {
                    "filename": "note.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "temporary_relative_path": "user-1/upload/note.txt",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert _event_payloads(response.text, "delta") == [{"session_id": "abc", "content": "ok"}]
    runtime_input = runtime.inputs[0]["input"]
    assert runtime_input["attachment_context"] == {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "temporary_relative_path": "user-1/upload/note.txt",
    }



def test_agent_chat_stream_returns_error_when_model_output_is_empty() -> None:
    queue = FakeShortTermQueue(snapshot=[{"turn_id": "turn-1"}])
    compressor = FakeMemoryCompressor()
    long_term_updater = FakeLongTermMemoryUpdater()
    recent_profile_updater = FakeRecentProfileMemoryUpdater()
    experience = FakeExperienceLessonMemory()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
                    observability={"enabled": False},
                ),
                runtime=EmptyModelRuntime(),
                short_term_queue=queue,
                memory_compressor=compressor,
                long_term_memory_updater=long_term_updater,
                recent_profile_memory_updater=recent_profile_updater,
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert _event_payloads(response.text, "error") == [
        {"session_id": "abc", "message": "RuntimeError: Agent returned no response content."}
    ]
    assert _event_payloads(response.text, "delta") == []
    assert _event_payloads(response.text, "done") == []
    assert queue.turns == []
    assert compressor.snapshots == []
    assert long_term_updater.turns == []
    assert recent_profile_updater.turns == []
    assert experience.turns == []



def test_agent_chat_stream_ignores_empty_chunk_before_model_text() -> None:
    queue = FakeShortTermQueue()
    with TestClient(
        create_app(agent=_agent_with_short_term(EmptyThenTextRuntime(), queue))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        assert _event_payloads(response.text, "delta") == [
            {"session_id": "abc", "content": "ok"}
        ]
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(queue.turns) == 1)
    assert len(queue.turns) == 1
    assert queue.turns[0].agent_message == "ok"


@pytest.mark.parametrize(
    "runtime_cls",
    [FinalMessageOnlyRuntime, FinalChainMessageOnlyRuntime],
)
def test_agent_chat_stream_uses_final_message_when_model_stream_has_no_text(
    monkeypatch: pytest.MonkeyPatch,
    runtime_cls,  # noqa: ANN001
) -> None:
    """Verify completion-only runtimes still produce a user-visible response."""

    queue = FakeShortTermQueue()
    scheduled_turns = []

    def capture_successful_turn(request_arg, agent_arg, agent_output, tool_calls, runtime_events):  # noqa: ANN001
        """Record successful-turn scheduling without relying on background timing."""

        scheduled_turns.append(
            {
                "request": request_arg,
                "agent": agent_arg,
                "agent_output": agent_output,
                "tool_calls": list(tool_calls),
                "runtime_events": list(runtime_events),
            }
        )

    monkeypatch.setattr(
        agent_service_app,
        "_schedule_successful_turn_recording",
        capture_successful_turn,
    )
    agent = _agent_with_short_term(runtime_cls(), queue)
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
    )
    run_handle = ActiveRunHandle(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        event=asyncio.Event(),
    )

    async def collect() -> str:
        """Consume the runtime stream and return the raw SSE response."""

        chunks = []
        stream = agent_service_app._runtime_stream(request, agent, run_handle)  # noqa: SLF001
        async for item in stream:
            chunks.append(item)
        return "".join(chunks)

    response_text = asyncio.run(collect())

    assert _event_payloads(response_text, "error") == []
    assert _event_payloads(response_text, "delta") == [{"session_id": "abc", "content": "ok"}]
    assert {"session_id": "abc"} in _event_payloads(response_text, "done")
    assert scheduled_turns == [
        {
            "request": request,
            "agent": agent,
            "agent_output": "ok",
            "tool_calls": [],
            "runtime_events": [],
        }
    ]
    assert queue.turns == []


def test_extract_final_event_response_text_ignores_human_only_chain_output() -> None:
    """Verify final graph output cannot turn a user message into assistant text."""

    event = {
        "event": "on_chain_end",
        "data": {"output": {"messages": [HumanMessage(content="hello")]}},
    }

    assert agent_service_app._extract_final_event_response_text(event) == ""  # noqa: SLF001


def test_extract_final_event_response_text_keeps_assistant_chain_output() -> None:
    """Verify final graph output still preserves assistant fallback text."""

    event = {
        "event": "on_chain_end",
        "data": {
            "output": {
                "messages": [HumanMessage(content="hello"), AIMessage(content="ok")]
            }
        },
    }

    assert agent_service_app._extract_final_event_response_text(event) == "ok"  # noqa: SLF001


def test_agent_chat_stream_records_successful_turn_after_done() -> None:
    queue = FakeShortTermQueue()
    with TestClient(create_app(agent=_agent_with_short_term(FakeRuntime(), queue))) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        _wait_for_background(lambda: len(queue.turns) == 1)
    assert len(queue.turns) == 1
    turn = queue.turns[0]
    assert turn.session_id == "abc"
    assert turn.user_id == "user-1"
    assert turn.user_message == "hello"
    assert turn.agent_message == "Hello"
    assert turn.source == "tui"
    assert turn.tool_calls == []


def test_agent_chat_stream_returns_canceled_event_when_run_is_canceled() -> None:
    queue = FakeShortTermQueue()
    with TestClient(create_app(agent=_agent_with_short_term(CanceledRuntime(), queue))) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert ("canceled", {"session_id": "abc"}) in events
    assert ("done", {"session_id": "abc"}) not in events
    assert queue.turns == []



def test_record_successful_turn_skips_memory_systems_for_system_sources() -> None:
    """Verify scheduler and heartbeat turns do not enter user memory systems."""

    for source in ("scheduler", "heartbeat"):
        queue = FakeShortTermQueue()
        store = FakeShortTermMongoStore()
        long_term_updater = FakeLongTermMemoryUpdater()
        recent_profile_updater = FakeRecentProfileMemoryUpdater()
        experience = FakeExperienceLessonMemory()
        agent = AgentHandle(
            config=AgentConfig(
                provider_name="gpt1",
                api_key="secret-key",
                base_url="https://example.test/v1",
                model="fake-model",
            ),
            runtime=FakeRuntime(),
            short_term_queue=queue,
            memory_store=store,
            long_term_memory_updater=long_term_updater,
            recent_profile_memory_updater=recent_profile_updater,
            experience_lesson_memory=experience,
        )
        request = ChatStreamRequest(
            session_id="abc",
            user_id="user-1",
            message="system generated turn",
            source=source,
            trace_id=f"trace-{source}",
        )

        async def run(
            request: ChatStreamRequest = request,
            agent: AgentHandle = agent,
        ) -> None:
            """Record a system turn and allow any accidental background work to run."""

            await _record_successful_turn(request, agent, "done", [], [])
            await asyncio.sleep(0)

        asyncio.run(run())

        assert queue.turns == []
        assert store.turns == []
        assert long_term_updater.turns == []
        assert recent_profile_updater.turns == []
        assert experience.turns == []



def test_record_successful_turn_suppresses_explicit_memories_for_scheduled_task() -> None:
    """Verify scheduled-task tool success suppresses explicit long-term memories."""

    clear_intents_for_tests()
    register_intent("trace-scheduled", "scheduled_task")
    updater = FakeLongTermMemoryUpdater()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ),
        runtime=FakeRuntime(),
        long_term_memory_updater=updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="Remind me tomorrow.",
        source="tui",
        trace_id="trace-scheduled",
    )

    async def run() -> None:
        """Record a future-intent turn and allow long-term memory to run."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1
    assert updater.turns[0].suppress_explicit_memories is True



def test_record_successful_turn_keeps_explicit_memories_enabled_without_future_intent() -> None:
    """Verify ordinary user turns keep explicit long-term memories available."""

    clear_intents_for_tests()
    updater = FakeLongTermMemoryUpdater()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ),
        runtime=FakeRuntime(),
        long_term_memory_updater=updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="Please remember the project codename is Orange.",
        source="tui",
        trace_id="trace-normal",
    )

    async def run() -> None:
        """Record an ordinary turn and allow long-term memory to run."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1
    assert updater.turns[0].suppress_explicit_memories is False


def test_record_successful_turn_falls_back_locally_when_durable_jobs_disabled() -> None:
    """Verify disabled durable jobs schedule one local long-term update for preference turns."""

    queue = FakeShortTermQueue()
    long_term_updater = FakeLongTermMemoryUpdater()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
        ),
        runtime=FakeRuntime(),
        short_term_queue=queue,
        long_term_memory_updater=long_term_updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="Please remember the project codename is Orange.",
        source="tui",
        trace_id="trace-local",
    )

    async def run() -> None:
        """Record a turn and allow local background memory tasks to run."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(queue.turns) == 1
    assert len(long_term_updater.turns) == 1


def test_record_successful_turn_strips_pseudo_tool_text_before_durable_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Durable post-turn jobs should never receive pseudo tool-call text."""

    captured: dict[str, object] = {}
    queue = ContextQueue(
        recent=[
            {
                "turn_id": "old-1",
                "user_message": "old",
                "agent_message": (
                    "{\"tool\": \"memory_search\", \"arguments\": {\"query\": \"old\"}}"
                    "旧回答"
                ),
            }
        ]
    )
    agent = _agent_with_short_term(FakeRuntime(), queue)
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-durable-sanitize",
    )

    async def fake_build_memory_write_plan(**kwargs):  # noqa: ANN003, ANN202
        """Capture memory-plan inputs and return an empty plan."""

        captured["plan_agent_output"] = kwargs["agent_output"]
        captured["plan_recent_history"] = kwargs["recent_history"]
        return agent_service_app.MemoryWritePlan()

    async def fake_persist_post_turn_jobs(*args):  # noqa: ANN002, ANN202
        """Capture durable-job inputs and claim durable ownership."""

        captured["persist_agent_output"] = args[2]
        captured["persist_recent_history"] = args[6]
        return True

    monkeypatch.setattr(
        agent_service_app,
        "_build_memory_write_plan",
        fake_build_memory_write_plan,
    )
    monkeypatch.setattr(
        agent_service_app,
        "_persist_post_turn_jobs",
        fake_persist_post_turn_jobs,
    )

    asyncio.run(
        _record_successful_turn(
            request,
            agent,
            "准备处理 {\"tool\": \"memory_search\", \"arguments\": {}} 已处理",
            [],
            [],
        )
    )

    for key in ("plan_agent_output", "persist_agent_output"):
        assert "memory_search" not in str(captured[key])
        assert "{\"tool\"" not in str(captured[key])
        assert "已处理" in str(captured[key])
    for key in ("plan_recent_history", "persist_recent_history"):
        assert "memory_search" not in str(captured[key])
        assert "旧回答" in str(captured[key])
    assert queue.turns == []


def test_record_successful_turn_strips_pseudo_tool_text_before_short_term_queue() -> None:
    """Local short-term memory writes should store only sanitized assistant text."""

    queue = FakeShortTermQueue()
    agent = _agent_with_short_term(
        FakeRuntime(),
        queue,
        memory={
            "post_turn_jobs": {"enabled": False},
            "short_term": {"tool_output_line_limit": 4},
        },
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-short-term-sanitize",
    )

    asyncio.run(
        _record_successful_turn(
            request,
            agent,
            "我来查。\n{\"tool\": \"memory_search\", \"arguments\": {}}\n结论。",
            [],
            [],
        )
    )

    assert len(queue.turns) == 1
    assert "memory_search" not in queue.turns[0].agent_message
    assert "{\"tool\"" not in queue.turns[0].agent_message
    assert "结论" in queue.turns[0].agent_message


def test_record_successful_turn_does_not_duplicate_long_term_for_preference_plan() -> None:
    """Verify preference routing does not schedule a second long-term update in fallback."""

    updater = FakeLongTermMemoryUpdater()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
        ),
        runtime=FakeRuntime(),
        long_term_memory_updater=updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="Please remember the project codename is Orange.",
        source="tui",
        trace_id="trace-no-duplicate-long-term",
    )

    async def run() -> None:
        """Record a preference turn and allow background memory tasks to run."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1
    assert updater.turns[0].user_message == "Please remember the project codename is Orange."



def test_record_successful_turn_compacts_turn_before_queue_append() -> None:
    queue = FakeShortTermQueue()
    agent = _agent_with_short_term(
        FakeRuntime(),
        queue,
        memory={
            "short_term": {
                "single_turn_token_limit": 1000,
                "tool_output_line_limit": 20,
                "tool_output_char_limit": 40,
            }
        },
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-1",
    )
    tool_calls = [
        {
            "name": "legacy_tool",
            "input": "{}",
            "output": "legacy-output-" + ("x" * 500),
        }
    ]

    asyncio.run(_record_successful_turn(request, agent, "done", tool_calls, []))

    assert len(queue.turns) == 1
    stored_output = queue.turns[0].tool_calls[0]["output"]
    assert len(stored_output) <= 40
    assert "[... truncated by chars ...]" in stored_output



def test_record_successful_turn_schedules_mongo_write_for_compacted_turn() -> None:
    queue = FakeShortTermQueue()
    store = FakeShortTermMongoStore()
    agent = _agent_with_short_term(
        FakeRuntime(),
        queue,
        memory_store=store,
        memory={
            "short_term": {
                "single_turn_token_limit": 1000,
                "tool_output_line_limit": 20,
                "tool_output_char_limit": 40,
            }
        },
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-1",
    )
    tool_calls = [
        {
            "name": "legacy_tool",
            "input": "{}",
            "output": "legacy-output-" + ("x" * 500),
        }
    ]

    async def run() -> None:
        """Record a turn and give the background Mongo write one loop tick."""

        await _record_successful_turn(request, agent, "done", tool_calls, [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(queue.turns) == 1
    assert len(store.turns) == 1
    assert store.turns[0] == queue.turns[0]
    assert len(store.turns[0].tool_calls[0]["output"]) <= 40



def test_record_successful_turn_ignores_mongo_write_failure() -> None:
    queue = FakeShortTermQueue()
    store = FakeShortTermMongoStore(fail=True)
    agent = _agent_with_short_term(FakeRuntime(), queue, memory_store=store)
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-1",
    )

    async def run() -> None:
        """Record a turn and let the failing background Mongo task finish."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(queue.turns) == 1
    assert store.turns == []



def test_record_successful_turn_schedules_mongo_before_redis_append_failure() -> None:
    queue = FailingAppendShortTermQueue()
    store = FakeShortTermMongoStore()
    agent = _agent_with_short_term(FakeRuntime(), queue, memory_store=store)
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-1",
    )

    async def run() -> None:
        """Record a turn and let Mongo persistence run after Redis append fails."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(queue.turns) == 1
    assert len(store.turns) == 1
    assert store.turns[0] == queue.turns[0]


def test_record_successful_turn_writes_mongo_even_when_redis_append_fails() -> None:
    queue = FailingAppendShortTermQueue()
    store = FakeShortTermMongoStore()
    agent = _agent_with_short_term(FakeRuntime(), queue, memory_store=store)
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-1",
    )

    async def run() -> None:
        """Record a turn and let Mongo persist before the Redis append fails."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(store.turns) == 1
    assert len(queue.turns) == 1



def test_agent_chat_stream_emits_tool_trace_and_records_tool_calls() -> None:
    queue = FakeShortTermQueue()
    with TestClient(create_app(agent=_agent_with_short_term(ToolRuntime(), queue))) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        events = _sse_events(response.text)
        assert (
            "trace",
            {
                "session_id": "abc",
                "kind": "tool_start",
                "message": "正在调用工具: lookup",
                "group": "tool:tool-run-1",
            },
        ) in events
        assert (
            "trace",
            {
                "session_id": "abc",
                "kind": "tool_end",
                "message": "工具完成: lookup",
                "group": "tool:tool-run-1",
            },
        ) in events
        assert {"session_id": "abc", "content": "Hel"} in _event_payloads(
            response.text, "delta"
        )
        assert {"session_id": "abc", "content": "lo"} in _event_payloads(
            response.text, "delta"
        )
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        assert '{"query": "orange"}' not in response.text
        assert "line 1" not in response.text
        _wait_for_background(lambda: len(queue.turns) == 1)
    assert len(queue.turns) == 1
    assert queue.turns[0].tool_calls == [
        {
            "name": "lookup",
            "output": "line 1\nline 2\n[... ...]\nline 4\nline 5",
        }
    ]


def test_agent_chat_stream_strips_pseudo_tool_markup_text() -> None:
    """Model-emitted XML-like tool markup is internal noise and must not leak."""

    queue = FakeShortTermQueue()
    with TestClient(
        create_app(agent=_agent_with_short_term(PseudoToolMarkupRuntime(), queue))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        payloads = _event_payloads(response.text, "delta")
        combined = "".join(str(payload["content"]) for payload in payloads)
        assert "tool_calls" not in combined
        assert "long_term_memory_manager" not in combined
        assert "无法执行的工具调用格式" in combined
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(queue.turns) == 1)

    assert "tool_calls" not in queue.turns[0].agent_message
    assert "long_term_memory_manager" not in queue.turns[0].agent_message


def test_agent_chat_stream_strips_single_pseudo_tool_call_markup_text() -> None:
    """Single ``tool_call`` pseudo markup must be stripped across stream chunks."""

    queue = FakeShortTermQueue()
    with TestClient(
        create_app(agent=_agent_with_short_term(SinglePseudoToolCallMarkupRuntime(), queue))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        payloads = _event_payloads(response.text, "delta")
        combined = "".join(str(payload["content"]) for payload in payloads)
        assert "tool_call" not in combined
        assert "</function>" not in combined
        assert " ls " not in combined
        assert "无法执行的工具调用格式" in combined
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(queue.turns) == 1)

    assert "tool_call" not in queue.turns[0].agent_message
    assert "</function>" not in queue.turns[0].agent_message
    assert " ls " not in queue.turns[0].agent_message


def test_agent_chat_stream_strips_bare_json_pseudo_tool_call_text() -> None:
    """Bare JSON pseudo tool calls must be stripped before streaming and memory writes."""

    queue = FakeShortTermQueue()
    with TestClient(
        create_app(agent=_agent_with_short_term(BareJsonPseudoToolCallRuntime(), queue))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        payloads = _event_payloads(response.text, "delta")
        combined = "".join(str(payload["content"]) for payload in payloads)
        assert "{\"tool\"" not in combined
        assert "memory_search" not in combined
        assert "没有查到可确认的初始化结果" in combined
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(queue.turns) == 1)

    assert "{\"tool\"" not in queue.turns[0].agent_message
    assert "memory_search" not in queue.turns[0].agent_message
    assert "没有查到可确认的初始化结果" in queue.turns[0].agent_message


def test_agent_chat_stream_corrects_timed_reminder_without_tool_call() -> None:
    """A timed reminder answer without scheduled-task tool evidence must be corrected."""

    class FalseScheduledReminderRuntime:
        """Runtime fake that claims a reminder was set without tool events."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Emit a false successful reminder answer as ordinary model text."""

            _ = (input, config, context, version)
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": FakeChunk("已为你设置好一分钟后喝水提醒。")},
            }

    queue = FakeShortTermQueue()
    with TestClient(
        create_app(agent=_agent_with_short_term(FalseScheduledReminderRuntime(), queue))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "一分钟后提醒我喝水",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        payloads = _event_payloads(response.text, "delta")
        assert payloads[-1]["content"] == (
            "本轮没有成功调用定时任务工具，因此我不能确认提醒已经创建。"
            "请重新发送提醒请求，我会在工具返回成功后再确认。"
        )
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(queue.turns) == 1)

    assert queue.turns[0].agent_message == payloads[-1]["content"]
    assert queue.turns[0].tool_calls == []


def test_agent_chat_stream_buffers_and_strips_provider_function_json() -> None:
    """Function-call JSON with non-leading keys must not leak across stream chunks."""

    class ProviderFunctionJsonRuntime:
        """Runtime fake that streams provider-style function-call JSON as text."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Emit a split JSON function-call object followed by public text."""

            _ = (input, config, context, version)
            yield {
                "event": "on_chat_model_stream",
                "data": {"chunk": FakeChunk("{\"id\": \"call-1\", ")},
            }
            yield {
                "event": "on_chat_model_stream",
                "data": {
                    "chunk": FakeChunk(
                        "\"type\": \"function\", "
                        "\"function\": {\"name\": \"memory_search\", \"arguments\": \"{}\"}}完成"
                    )
                },
            }

    queue = FakeShortTermQueue()
    with TestClient(
        create_app(agent=_agent_with_short_term(ProviderFunctionJsonRuntime(), queue))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        combined = "".join(
            str(payload["content"]) for payload in _event_payloads(response.text, "delta")
        )
        assert combined == "完成"
        assert "memory_search" not in response.text
        assert "function" not in response.text
        _wait_for_background(lambda: len(queue.turns) == 1)

    assert queue.turns[0].agent_message == "完成"


def test_agent_chat_stream_suppresses_pseudo_tool_reasoning() -> None:
    """Reasoning events are public and must not carry pseudo tool-call text."""

    class ReasoningChunk:
        """Chunk fake with provider reasoning metadata and optional content."""

        def __init__(self, content: str, reasoning: str) -> None:
            """Store visible content and native reasoning metadata."""

            self.content = content
            self.additional_kwargs = {"reasoning_content": reasoning}

    class PseudoToolReasoningRuntime:
        """Runtime fake that emits pseudo tool syntax only in reasoning content."""

        async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
            """Emit hidden reasoning followed by a safe assistant answer."""

            _ = (input, config, context, version)
            yield {
                "event": "on_chat_model_stream",
                "data": {
                    "chunk": ReasoningChunk(
                        "",
                        "<tool_call>{\"tool\": \"memory_search\", \"arguments\": {}}</tool_call>",
                    )
                },
            }
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("ok")}}

    response = TestClient(create_app(agent=_agent(PseudoToolReasoningRuntime()))).post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert "event: reasoning" not in response.text
    assert "memory_search" not in response.text
    assert _event_payloads(response.text, "delta") == [{"session_id": "abc", "content": "ok"}]


def test_emit_agent_delta_guards_direct_pseudo_tool_text() -> None:
    """The final delta emitter should sanitize content even if stream parsing misses it."""

    async def collect() -> tuple[list[str], agent_service_app.RuntimeAttemptCapture]:
        """Call the internal delta emitter and return rendered events plus capture state."""

        capture = agent_service_app.RuntimeAttemptCapture(
            agent_output=[],
            tool_calls=[],
            runtime_events=[],
            tool_call_by_run_id={},
        )
        request = ChatStreamRequest(
            session_id="abc",
            user_id="user-1",
            trace_id="trace-1",
            message="hello",
            source="tui",
        )
        items = [
            item
            async for item in agent_service_app._emit_agent_delta(  # noqa: SLF001
                request,
                _agent(FakeRuntime()),
                capture,
                "<tool_call>{\"tool\": \"memory_search\", \"arguments\": {}}</tool_call>",
                time.perf_counter(),
                first_delta_seen=False,
            )
        ]
        return items, capture

    items, capture = asyncio.run(collect())
    text = "".join(items)
    delta_content = str(_event_payloads(text, "delta")[0]["content"])

    assert "memory_search" not in delta_content
    assert "无法执行的工具调用格式" in delta_content
    assert capture.agent_output == [agent_service_app._PSEUDO_TOOL_FALLBACK_MESSAGE]  # noqa: SLF001


@pytest.mark.parametrize(
    "chunks",
    [
        ["<TOOL", "_CALL>{}</TOOL_CALL>", "完成"],
        ["<tool_use>{}</tool_use>", "完成"],
        ["先获取时间。 <tool", "_code><eval>{}</eval></tool_code>", "完成"],
        ["<function name=\"ls\">{}</function>", "完成"],
        ["先查\n{\"to", "ol\": \"memory_search\", \"arguments\": {\"query\": \"x\"}}\n完成"],
        [
            "{\"id\": \"call-1\", ",
            "\"function\": {\"name\": \"memory_search\", \"arguments\": \"{}\"}}完成",
        ],
        ["普通 JSON: ", "{\"status\": \"ok\"}", " 完成"],
        ["普通 JSON: ", "{\"function\": \"sin\"}", " 完成"],
    ],
)
def test_streamed_tool_markup_filter_handles_pseudo_tool_variants(
    chunks: list[str],
) -> None:
    """The pseudo-tool filter should handle provider variants without dropping safe text."""

    state = agent_service_app.ToolMarkupFilterState()
    output = "".join(
        agent_service_app._filter_streamed_tool_markup(chunk, state)  # noqa: SLF001
        for chunk in chunks
    )
    output += agent_service_app._flush_streamed_tool_markup(state)  # noqa: SLF001

    assert output.endswith("完成")
    assert "memory_search" not in output
    assert "tool_code" not in output
    assert "<eval" not in output
    joined_chunks = "".join(chunks)
    if "status" in joined_chunks:
        assert "{\"status\": \"ok\"}" in output
    elif "\"function\": \"sin\"" in joined_chunks:
        assert "{\"function\": \"sin\"}" in output
    else:
        assert "{\"tool\"" not in output


def test_agent_chat_stream_emits_heartbeat_trace_for_active_step_during_idle() -> None:
    """Idle waits emit a heartbeat trace decorating the active step with elapsed time.

    A tool starts, then the runtime stalls. With a sub-stall heartbeat interval a
    keep-alive trace fires under the tool's group so the client refreshes that line
    in place (showing 已等待 seconds) instead of appearing frozen.
    """

    agent = _agent(
        HangingAfterToolStartRuntime(),
        runtime={
            "first_token_timeout_seconds": 1.0,
            "response_timeout_seconds": 2.0,
            "deepagents_wait_debug_interval_seconds": 0.01,
        },
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    heartbeats = [
        payload
        for payload in _event_payloads(response.text, "trace")
        if payload.get("kind") == "heartbeat"
    ]
    assert heartbeats, "expected at least one heartbeat trace during the idle stall"
    # Heartbeat reuses the active tool step's group and appends elapsed seconds.
    assert all(payload.get("group") == "tool:tool-run-1" for payload in heartbeats)
    assert any("已等待" in str(payload.get("message", "")) for payload in heartbeats)
    # The stalled answer still streams once the runtime resumes.
    assert {"session_id": "abc", "content": "late"} in _event_payloads(response.text, "delta")


def test_agent_chat_stream_emits_safe_memory_search_trace_without_delta_leak() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(create_app(agent=_agent_with_short_term(MemorySearchRuntime(), queue)))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "tool_start",
            "message": "正在检索历史记忆...",
            "group": "tool:memory-run-1",
        },
    ) in events
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "tool_end",
            "message": "历史记忆检索完成，找到 2 条相关记忆",
            "group": "tool:memory-run-1",
        },
    ) in events
    assert {"session_id": "abc", "content": "done"} in _event_payloads(
        response.text,
        "delta",
    )
    delta_text = "".join(
        str(payload["content"]) for payload in _event_payloads(response.text, "delta")
    )
    assert "rewrite" not in delta_text
    assert "selected_ids" not in delta_text
    assert "source_scores" not in delta_text
    assert "正在检索历史记忆" not in delta_text
    assert "历史记忆检索完成" not in delta_text



def test_agent_chat_stream_emits_safe_memory_manager_trace_without_delta_leak() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(
        create_app(agent=_agent_with_short_term(LongTermMemoryManagerRuntime(), queue))
    )

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "tool_start",
            "message": "正在查看长期记忆...",
            "group": "tool:memory-manager-run-1",
        },
    ) in events
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "tool_end",
            "message": "长期记忆查看完成，返回 3 条记忆",
            "group": "tool:memory-manager-run-1",
        },
    ) in events
    delta_text = "".join(
        str(payload["content"]) for payload in _event_payloads(response.text, "delta")
    )
    assert "long_term_profile" not in delta_text
    assert "正在查看长期记忆" not in delta_text
    assert "长期记忆查看完成" not in delta_text



def test_agent_chat_stream_emits_report_progress_planning_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = FakeShortTermQueue()
    runtime = ProgressReportRuntime(
        {"message": "1. Inspect files\n2. Patch tests", "kind": "planning"}
    )
    scheduled_turns = []

    def capture_successful_turn(request_arg, agent_arg, agent_output, tool_calls, runtime_events):  # noqa: ANN001
        """Record the scheduled successful turn without using background timing."""

        scheduled_turns.append(
            {
                "request": request_arg,
                "agent": agent_arg,
                "agent_output": agent_output,
                "tool_calls": list(tool_calls),
                "runtime_events": list(runtime_events),
            }
        )

    monkeypatch.setattr(
        agent_service_app,
        "_schedule_successful_turn_recording",
        capture_successful_turn,
    )
    agent = _agent_with_short_term(runtime, queue)
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "planning",
            "message": "1. Inspect files 2. Patch tests",
        },
    ) in events
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "tool_start",
            "message": "正在调用工具: report_progress",
        },
    ) not in events
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "tool_end",
            "message": "工具完成: report_progress",
        },
    ) not in events
    assert "正在调用工具: report_progress" not in response.text
    assert "工具完成: report_progress" not in response.text
    assert {"session_id": "abc", "content": "done"} in _event_payloads(response.text, "delta")
    assert len(scheduled_turns) == 1
    scheduled = scheduled_turns[0]
    assert scheduled["request"].session_id == "abc"
    assert scheduled["request"].user_id == "user-1"
    assert scheduled["request"].message == "hello"
    assert scheduled["request"].source == "tui"
    assert scheduled["agent"] is agent
    assert scheduled["agent_output"] == "done"
    assert scheduled["tool_calls"] == []
    assert scheduled["runtime_events"] == []
    assert queue.turns == []



def test_agent_chat_stream_parses_report_progress_json_string_input() -> None:
    runtime = ProgressReportRuntime(
        json.dumps({"message": "Searching relevant files", "kind": "progress"})
    )
    client = TestClient(create_app(agent=_agent(runtime)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert (
        "trace",
        {"session_id": "abc", "kind": "progress", "message": "Searching relevant files"},
    ) in _sse_events(response.text)



def test_agent_chat_stream_sanitizes_report_progress_message() -> None:
    runtime = ProgressReportRuntime(
        {
            "message": "Calling provider with api_key=sk-secret1234567890",
            "kind": "planning",
        }
    )
    client = TestClient(create_app(agent=_agent(runtime)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "sk-secret1234567890" not in response.text
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "planning",
            "message": "Calling provider with api_key=[redacted]",
        },
    ) in _sse_events(response.text)


def test_agent_chat_stream_emits_write_todos_plan_update_trace() -> None:
    """Verify DeepAgents write_todos snapshots surface as public plan updates."""

    runtime = TodoPlanRuntime(
        {
            "todos": [
                {"content": "Inspect files", "status": "in_progress"},
                {"content": "Patch tests", "status": "pending"},
                {"content": "Confirm output", "status": "completed"},
            ]
        }
    )
    client = TestClient(create_app(agent=_agent(runtime)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "plan_update",
            "message": (
                "执行计划更新：进行中：Inspect files；待处理：Patch tests；已完成：Confirm output"
            ),
            "group": "plan",
            "todos": [
                {"content": "Inspect files", "status": "in_progress"},
                {"content": "Patch tests", "status": "pending"},
                {"content": "Confirm output", "status": "completed"},
            ],
            "total": 3,
        },
    ) in _sse_events(response.text)
    assert "正在调用工具: write_todos" not in response.text
    assert "工具完成: write_todos" not in response.text
    assert {"session_id": "abc", "content": "done"} in _event_payloads(
        response.text, "delta"
    )


def test_agent_chat_stream_sanitizes_write_todos_plan_update_trace() -> None:
    """Verify write_todos plan snapshots are redacted before public streaming."""

    runtime = TodoPlanRuntime(
        json.dumps(
            {
                "todos": [
                    {
                        "content": "Call provider with api_key=sk-secret1234567890",
                        "status": "blocked",
                    }
                ]
            }
        )
    )
    client = TestClient(create_app(agent=_agent(runtime)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "sk-secret1234567890" not in response.text
    assert (
        "trace",
        {
            "session_id": "abc",
            "kind": "plan_update",
            "message": "执行计划更新：待处理：Call provider with api_key=[redacted]",
            "group": "plan",
            "todos": [
                {
                    "content": "Call provider with api_key=[redacted]",
                    "status": "pending",
                }
            ],
            "total": 1,
        },
    ) in _sse_events(response.text)



def test_agent_chat_stream_omits_trace_when_expose_thinking_disabled() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(
        create_app(
            agent=_agent_with_short_term(ToolRuntime(), queue, expose_thinking=False)
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "event: trace" not in response.text
    assert {"session_id": "abc", "content": "Hel"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")



def test_agent_chat_stream_omits_report_progress_when_expose_thinking_disabled() -> None:
    queue = FakeShortTermQueue()
    runtime = ProgressReportRuntime({"message": "Plan", "kind": "planning"})
    with TestClient(
        create_app(agent=_agent_with_short_term(runtime, queue, expose_thinking=False))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        assert "event: trace" not in response.text
        assert {"session_id": "abc", "content": "done"} in _event_payloads(
            response.text, "delta"
        )
        _wait_for_background(lambda: len(queue.turns) == 1)
    assert len(queue.turns) == 1
    assert queue.turns[0].tool_calls == []


def test_agent_chat_stream_omits_write_todos_plan_when_expose_thinking_disabled() -> None:
    """Verify write_todos plan updates follow the expose_thinking switch."""

    runtime = TodoPlanRuntime({"todos": [{"content": "Inspect files", "status": "pending"}]})
    client = TestClient(create_app(agent=_agent(runtime, expose_thinking=False)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "event: trace" not in response.text
    assert {"session_id": "abc", "content": "done"} in _event_payloads(
        response.text, "delta"
    )



def test_agent_chat_stream_omits_graph_node_trace_when_expose_thinking_disabled() -> None:
    deepagents_runtime = RecordingRuntime()
    queue = ContextQueue()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
        short_term_queue=queue,
        short_term_config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ).memory.short_term,
    )
    client = TestClient(
        create_app(
            agent=_agent_with_context(
                graph_runtime,
                queue,
                memory_enabled=False,
                expose_thinking=False,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "event: trace" not in response.text
    assert {"session_id": "abc", "content": "ok"} in _event_payloads(response.text, "delta")
    assert deepagents_runtime.inputs[0]["input"]["messages"][-1] == {
        "role": "user",
        "content": "hello",
    }



def test_agent_chat_stream_returns_ask_event_for_runtime_interrupt() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(create_app(agent=_agent_with_short_term(InterruptRuntime(), queue)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert (
        "trace",
        {"session_id": "abc", "kind": "waiting_for_user", "message": "等待用户补充信息"},
    ) in _sse_events(response.text)
    assert (
        {
            "session_id": "abc",
            "interrupt_id": "interrupt-1",
            "kind": "choice",
            "message": "Pick one",
            "options": ["A", "B"],
        }
        in _event_payloads(response.text, "ask")
    )
    assert "event: done" not in response.text
    assert queue.turns == []



def test_agent_chat_stream_formats_dangerous_execute_interrupt_as_choice() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(
        create_app(agent=_agent_with_short_term(DangerousExecuteInterruptRuntime(), queue))
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    ask_events = _event_payloads(response.text, "ask")
    assert ask_events == [
        {
            "session_id": "abc",
            "interrupt_id": "interrupt-execute-1",
            "kind": "choice",
            "message": "危险 shell 命令需要确认。\n命令: rm file\n原因: 删除",
            "options": ["approve", "reject"],
        }
    ]
    assert queue.turns == []



def test_agent_chat_stream_resumes_interrupt_with_command() -> None:
    runtime = ResumeRuntime()
    client = TestClient(create_app(agent=_agent(runtime, checkpointer=object())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "A",
            "source": "tui",
            "reply_to_interrupt_id": "interrupt-1",
        },
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "content": "resumed"} in _event_payloads(response.text, "delta")
    assert isinstance(runtime.inputs[0]["input"], Command)
    assert runtime.inputs[0]["input"].resume == {"interrupt-1": "A"}
    assert runtime.inputs[0]["config"]["configurable"]["thread_id"] == "abc"
    assert runtime.inputs[0]["config"]["configurable"]["session_id"] == "abc"
    assert runtime.inputs[0]["config"]["configurable"]["user_id"] == "user-1"
    assert runtime.inputs[0]["config"]["configurable"]["workspace_mode"] == "none"
    assert runtime.inputs[0]["config"]["metadata"]["workspace_mode"] == "none"
    assert runtime.inputs[0]["config"]["recursion_limit"] == 100
    assert runtime.inputs[0]["context"]["user_id"] == "user-1"
    assert runtime.inputs[0]["context"]["session_id"] == "abc"
    assert runtime.inputs[0]["context"]["workspace_mode"] == "none"



def test_agent_chat_stream_resume_approve_is_not_new_user_message() -> None:
    """Approval replies resume the pending interrupt instead of creating a user turn."""

    runtime = ResumeRuntime()
    client = TestClient(create_app(agent=_agent(runtime, checkpointer=object())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "approve",
            "source": "tui",
            "reply_to_interrupt_id": "interrupt-delete",
        },
    )

    assert response.status_code == 200
    runtime_input = runtime.inputs[0]["input"]
    assert isinstance(runtime_input, Command)
    assert runtime_input.resume == {"interrupt-delete": "approve"}
    assert not isinstance(runtime_input, dict)


@pytest.mark.parametrize(
    ("interrupt_id", "reply_text"),
    [
        (f"{CLARIFICATION_INTERRUPT_ID_PREFIX}abc", "说明任务"),
        ("0123456789abcdef0123456789abcdef", "说明要完成的任务"),
    ],
)
def test_agent_chat_stream_graph_clarification_reply_becomes_user_message(
    interrupt_id: str,
    reply_text: str,
) -> None:
    """Outer-graph clarification replies should be visible to DeepAgents."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("fast_path")
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": reply_text,
            "source": "tui",
            "reply_to_interrupt_id": interrupt_id,
        },
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "content": "ok"} in _event_payloads(response.text, "delta")
    runtime_input = deepagents_runtime.inputs[0]["input"]
    assert not isinstance(runtime_input, Command)
    assert runtime_input["messages"][-1] == {"role": "user", "content": reply_text}


def test_agent_chat_stream_interrupt_reply_with_attachment_returns_prompt(
    tmp_path: Path,
) -> None:
    """Interrupt replies with attachments should return a clear SSE error prompt."""

    runtime = RecordingRuntime()
    client = TestClient(
        create_app(agent=_agent(runtime, sandbox={"workspace_dir": tmp_path}))
    )

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "approve",
            "source": "tui",
            "reply_to_interrupt_id": f"{CLARIFICATION_INTERRUPT_ID_PREFIX}abc",
            "attachments": [
                {
                    "filename": "note.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 5,
                    "content_base64": "aGVsbG8=",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert _event_payloads(response.text, "error") == [
        {
            "session_id": "abc",
            "message": agent_service_app.INTERRUPT_ATTACHMENT_REPLY_MESSAGE,
        }
    ]
    assert _event_payloads(response.text, "done") == []
    assert runtime.inputs == []



def test_agent_chat_stream_rejects_interrupt_resume_without_checkpointer() -> None:
    runtime = ResumeRuntime()
    client = TestClient(create_app(agent=_agent(runtime)))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "A",
            "source": "tui",
            "reply_to_interrupt_id": "interrupt-1",
        },
    )

    assert response.status_code == 200
    errors = _event_payloads(response.text, "error")
    assert errors
    assert "Interrupt resume requires agent.checkpoint.enabled" in str(errors[0]["message"])
    assert runtime.inputs == []



def test_agent_chat_stream_keeps_raw_short_term_history_out_of_system_context() -> None:
    deepagents_runtime = RecordingRuntime()
    queue = ContextQueue(
        pending=[
            {
                "turn_id": "turn-2",
                "created_at": "2026-01-01T00:00:02+00:00",
                "source": "tui",
                "user_message": "pending user",
                "agent_message": "pending agent",
                "tool_calls": [],
            }
        ],
        recent=[
            {
                "turn_id": "turn-3",
                "created_at": "2026-01-01T00:00:03+00:00",
                "source": "tui",
                "user_message": "recent user",
                "agent_message": "recent agent",
                "tool_calls": [
                    {
                        "name": "lookup",
                        "input": '{"query":"orange"}',
                        "output": "result",
                    }
                ],
            }
        ],
    )
    store = ContextMemoryStore()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
        memory_store=store,
        short_term_queue=queue,
        short_term_config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ).memory.short_term,
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, queue, store)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert messages[-1] == {"role": "user", "content": "hello"}
    system_contexts = [
        json.loads(message["content"])
        for message in messages
        if isinstance(message, dict) and message.get("role") == "system"
        and str(message.get("content", "")).strip().startswith("{")
    ]
    assert all("short_term_memory" not in context for context in system_contexts)
    assert all("short_term_memory_summary" not in context for context in system_contexts)
    assert store.calls == []



def test_agent_chat_stream_can_inject_short_term_summary_without_tool_output() -> None:
    """Verify the compatibility switch injects only short turn summaries."""

    deepagents_runtime = RecordingRuntime()
    queue = ContextQueue(
        recent=[
            {
                "turn_id": "turn-3",
                "created_at": "2026-01-01T00:00:03+00:00",
                "source": "tui",
                "user_message": "recent user",
                "agent_message": "recent agent",
                "tool_calls": [
                    {
                        "name": "lookup",
                        "input": '{"query":"orange"}',
                        "output": "tool output must not leak",
                    }
                ],
            }
        ],
    )
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                message_context_compose=SimpleNamespace(
                    include_short_term_history=True,
                    short_term_summary_limit=3,
                    context_char_limit=12000,
                ),
            )
        ),
        short_term_queue=queue,
        short_term_config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ).memory.short_term,
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("rewrite_only")
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, queue)))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "fix pytest tests",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    system_text = messages[0]["content"]
    assert "近期对话摘要" in system_text
    assert "recent user" in system_text
    assert "recent agent" in system_text
    assert "tool output must not leak" not in system_text
    assert messages[-1] == {"role": "user", "content": "fix pytest tests"}



def test_agent_chat_stream_praise_input_does_not_log_previous_topic_context(caplog) -> None:  # noqa: ANN001
    """Verify praise keeps the current user message clean from prior-turn topics."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                message_context_compose=SimpleNamespace(
                    include_short_term_history=True,
                    short_term_summary_limit=3,
                    context_char_limit=12000,
                ),
                deepagents=SimpleNamespace(context_log_enabled=True),
            )
        ),
    )
    graph_runtime.short_term_memory_load_node = FixedShortTermMemoryLoadNode(
        {
            "recent_turns": [
                {
                    "turn_id": "turn-career",
                    "user_message": "帮我分析职业规划和岗位选择",
                    "agent_message": "这里是职业规划建议",
                }
            ]
        }
    )
    graph_runtime.user_resident_memory_node = FixedUserResidentMemoryNode(
        documents={
            "resident_user_preferences": [{"text": "User prefers concise answers."}],
            "resident_long_term_rules": [{"text": "Always use pytest."}],
        }
    )
    graph_runtime.long_term_memory_load_node = FixedLongTermMemoryLoadNode(
        {
            "user_preferences": [{"text": "User prefers concise answers."}],
            "recent_interested_topics": [{"text": "职业规划"}],
        }
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "你讲的很棒啊",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert messages[0]["role"] == "system"
    assert "User prefers concise answers." in messages[0]["content"]
    assert "Always use pytest." in messages[0]["content"]
    assert "职业规划" not in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": "你讲的很棒啊"}
    log_messages = [record.getMessage() for record in caplog.records]
    assert not _logged(log_messages, "职业规划")



def test_agent_chat_stream_correction_keeps_short_history_but_drops_unrelated_long_term() -> None:
    """Correction keeps short-term history but drops long-term route noise."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                message_context_compose=SimpleNamespace(
                    include_short_term_history=True,
                    short_term_summary_limit=3,
                    context_char_limit=12000,
                ),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("rewrite_only")
    graph_runtime.short_term_memory_load_node = FixedShortTermMemoryLoadNode(
        {
            "recent_turns": [
                {
                    "turn_id": "turn-sort",
                    "user_message": "请解释冒泡排序的实现细节",
                    "agent_message": "冒泡排序会重复比较相邻元素",
                }
            ]
        }
    )
    graph_runtime.user_resident_memory_node = FixedUserResidentMemoryNode(
        documents={
            "resident_user_preferences": [{"text": "User prefers concise answers."}],
            "resident_long_term_rules": [{"text": "Always use pytest."}],
        }
    )
    graph_runtime.long_term_memory_load_node = FixedLongTermMemoryLoadNode(
        {"recent_interested_topics": [{"text": "长期无关话题ZZZ"}]}
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "不是 Moka，是北森",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert messages[-1] == {"role": "user", "content": "不是 Moka，是北森"}
    system_text = messages[0]["content"]
    assert messages[0]["role"] == "system"
    # Correction keeps short-term history (it refers back to prior turns).
    assert "近期对话摘要" in system_text
    assert "冒泡排序的实现细节" in system_text
    # rewrite_only drops non-stable long-term memory but keeps resident stable rules.
    assert "长期无关话题ZZZ" not in system_text
    assert "Always use pytest." in system_text



def test_agent_chat_stream_surfaces_graph_node_start_traces() -> None:
    """Outer-graph node-start steps are surfaced as user-facing traces.

    Regression: these were previously suppressed, leaving slow pre-deepagents
    stages (e.g. memory_route_gate) silent. They now stream under the shared
    ``graph_node`` group so the client collapses them onto one updating line.
    """

    deepagents_runtime = RecordingRuntime()
    queue = ContextQueue()
    store = ContextMemoryStore()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
        memory_store=store,
        short_term_queue=queue,
        short_term_config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ).memory.short_term,
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, queue, store)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    trace_payloads = _event_payloads(response.text, "trace")
    trace_kinds = {payload.get("kind") for payload in trace_payloads}
    assert "graph_node_start" in trace_kinds
    # All node-start traces share the collapsing group key.
    node_groups = {
        payload.get("group")
        for payload in trace_payloads
        if payload.get("kind") == "graph_node_start"
    }
    assert node_groups == {"graph_node"}
    assert {"session_id": "abc", "content": "ok"} in _event_payloads(response.text, "delta")
    assert deepagents_runtime.inputs[0]["input"]["messages"][-1] == {
        "role": "user",
        "content": "hello",
    }



def test_agent_chat_stream_logs_graph_node_lifecycle_by_default(
    caplog,  # noqa: ANN001
) -> None:
    """Successful outer graph node lifecycle logs remain visible by default."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "总结之前的经验",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    expected_nodes = [
        "compliance_review",
        "user_resident_memory",
        "memory_route_gate",
        "attachment_parse",
        "short_term_memory_load",
        "long_term_memory_load",
        "query_understanding",
        "intent_memory_recall",
        "current_task_contract",
        "message_context_compose",
        "deepagents",
    ]
    start_logs = [message for message in messages if "agent.graph.node.start" in message]
    end_logs = [message for message in messages if "agent.graph.node.end" in message]
    assert len(start_logs) == len(expected_nodes)
    assert len(end_logs) == len(expected_nodes)
    for node in expected_nodes:
        assert _logged(
            start_logs,
            f"trace_id=trace-1 session_id=abc user_id=user-1 node={node}",
        )
        assert _logged(end_logs, f"node={node}")
        assert _logged(end_logs, "status=success")
        assert _logged(end_logs, "elapsed_ms=")



def test_agent_chat_stream_logs_graph_node_lifecycle_when_debug_enabled(
    caplog,  # noqa: ANN001
) -> None:
    """Outer graph stream execution logs successful nodes when debug is enabled."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
    )
    client = TestClient(
        create_app(
            agent=_agent_with_context(
                graph_runtime,
                ContextQueue(),
                runtime={"deepagents_event_debug": True},
            )
        )
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "总结之前的经验",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    expected_nodes = [
        "compliance_review",
        "user_resident_memory",
        "memory_route_gate",
        "attachment_parse",
        "short_term_memory_load",
        "long_term_memory_load",
        "query_understanding",
        "intent_memory_recall",
        "current_task_contract",
        "message_context_compose",
        "deepagents",
    ]
    start_logs = [message for message in messages if "agent.graph.node.start" in message]
    end_logs = [message for message in messages if "agent.graph.node.end" in message]
    assert len(start_logs) == len(expected_nodes)
    assert len(end_logs) == len(expected_nodes)
    for node in expected_nodes:
        assert _logged(
            start_logs,
            f"trace_id=trace-1 session_id=abc user_id=user-1 node={node}",
        )
        assert _logged(end_logs, f"node={node}")
        assert _logged(end_logs, "status=success")
        assert _logged(end_logs, "elapsed_ms=")



@pytest.mark.asyncio
async def test_graph_runtime_logs_deepagents_context_before_stream(
    caplog,  # noqa: ANN001
) -> None:
    """DeepAgents context logging captures the exact input after graph composition."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                deepagents=SimpleNamespace(context_log_enabled=True),
            )
        ),
    )
    graph_runtime.short_term_memory_load_node = FixedShortTermMemoryLoadNode(
        {"recent_turns": [{"user_message": "previous context"}]}
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        async for _event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "总结之前的 full context"}]},
            config={
                "configurable": {
                    "trace_id": "trace-1",
                    "session_id": "abc",
                    "user_id": "user-1",
                }
            },
            context={"trace_id": "trace-1", "session_id": "abc", "user_id": "user-1"},
        ):
            pass

    log_messages = [record.getMessage() for record in caplog.records]
    assert _logged(log_messages, "agent.graph.deepagents.context")
    assert _logged(log_messages, "trace_id=trace-1 user_id=user-1 session_id=abc")
    assert _logged(log_messages, "message_count=3")
    assert _logged(log_messages, "总结之前的 full context")
    deepagents_context_log = next(
        message for message in log_messages if "agent.graph.deepagents.context" in message
    )
    assert "previous context" in deepagents_context_log
    assert "context_json=" in deepagents_context_log
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[-1] == {
        "role": "user",
        "content": "总结之前的 full context",
    }




@pytest.mark.asyncio
async def test_graph_runtime_omits_deepagents_context_log_when_disabled(
    caplog,  # noqa: ANN001
) -> None:
    """Disabled DeepAgents context logging leaves the full-context log absent."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                deepagents=SimpleNamespace(context_log_enabled=False),
            )
        ),
    )
    graph_runtime.short_term_memory_load_node = FixedShortTermMemoryLoadNode(
        {"recent_turns": [{"user_message": "previous context"}]}
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        async for _event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "总结之前的 full context"}]},
            config={
                "configurable": {
                    "trace_id": "trace-1",
                    "session_id": "abc",
                    "user_id": "user-1",
                }
            },
            context={"trace_id": "trace-1", "session_id": "abc", "user_id": "user-1"},
        ):
            pass

    log_messages = [record.getMessage() for record in caplog.records]
    assert not _logged(log_messages, "agent.graph.deepagents.context")
    assert deepagents_runtime.inputs[0]["input"]["messages"][0]["role"] == "system"



def test_agent_chat_stream_logs_only_blocked_graph_nodes(caplog) -> None:  # noqa: ANN001
    """Compliance blocking logs only review and blocked-response graph nodes."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(nodes=SimpleNamespace(compliance_review=SimpleNamespace())),
    )
    graph_runtime.compliance_node = BlockingReviewNode(
        SimpleNamespace(enabled=True, context_window=100),
        blocked_response="blocked",
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "harmful",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    end_logs = [
        record.getMessage()
        for record in caplog.records
        if "agent.graph.node.end" in record.getMessage()
    ]
    assert len(end_logs) == 2
    assert _logged(end_logs, "node=compliance_review")
    assert _logged(end_logs, "node=blocked_response")
    assert not _logged(end_logs, "node=deepagents")
    assert all("status=success" in message for message in end_logs)



@pytest.mark.asyncio
async def test_graph_runtime_logs_node_error_before_reraising(caplog) -> None:  # noqa: ANN001
    """Graph runtime writes an error end log before surfacing node exceptions."""

    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=RecordingRuntime(),
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
        ),
    )
    graph_runtime.short_term_memory_load_node = FailingGraphNode()

    with caplog.at_level(INFO, logger="orange_agent"), pytest.raises(
        RuntimeError,
        match="graph node failed",
    ):
        async for _event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "总结之前的经验"}]},
            config={
                "configurable": {
                    "trace_id": "trace-1",
                    "session_id": "abc",
                    "user_id": "user-1",
                }
            },
            context={"trace_id": "trace-1", "session_id": "abc", "user_id": "user-1"},
        ):
            pass

    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.graph.node.end trace_id=trace-1")
    assert _logged(messages, "node=short_term_memory_load")
    assert _logged(messages, "status=error")



@pytest.mark.asyncio
async def test_graph_runtime_retries_node_exception_before_success() -> None:
    """Manual stream path retries a graph node exception and keeps executing."""

    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=RecordingRuntime(),
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                short_term_memory_load=ShortTermMemoryLoadNodeConfig(
                    timeout_seconds=1,
                    retry_attempts=1,
                )
            )
        ),
    )
    retry_node = FailOnceGraphNode()
    graph_runtime.short_term_memory_load_node = retry_node

    events = [
        event
        async for event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "总结之前的经验"}]},
        )
    ]

    assert len(retry_node.calls) == 2
    assert any(event.get("event") == "on_chat_model_stream" for event in events)



@pytest.mark.asyncio
async def test_graph_runtime_retries_node_timeout_before_success() -> None:
    """Manual stream path retries a timed-out graph node and keeps executing."""

    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=RecordingRuntime(),
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                short_term_memory_load=ShortTermMemoryLoadNodeConfig(
                    timeout_seconds=0.01,
                    retry_attempts=1,
                )
            )
        ),
    )
    retry_node = TimeoutOnceGraphNode()
    graph_runtime.short_term_memory_load_node = retry_node

    events = [
        event
        async for event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "总结之前的经验"}]},
        )
    ]

    assert len(retry_node.calls) == 2
    assert any(event.get("event") == "on_chat_model_stream" for event in events)



@pytest.mark.asyncio
async def test_graph_runtime_raises_after_node_retry_exhaustion() -> None:
    """Graph node guard reraises TimeoutError after configured retries are spent."""

    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=RecordingRuntime(),
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                short_term_memory_load=ShortTermMemoryLoadNodeConfig(
                    timeout_seconds=0.01,
                    retry_attempts=1,
                )
            )
        ),
    )
    timeout_node = AlwaysTimeoutGraphNode()
    graph_runtime.short_term_memory_load_node = timeout_node

    with pytest.raises(TimeoutError):
        async for _event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "总结之前的经验"}]},
        ):
            pass

    assert len(timeout_node.calls) == 2



@pytest.mark.asyncio
async def test_wrap_graph_node_applies_timeout_and_retry() -> None:
    """Compiled StateGraph wrappers use the same timeout and retry guard."""

    retry_node = FailOnceGraphNode()
    wrapped = _wrap_graph_node(
        "short_term_memory_load",
        retry_node,
        ShortTermMemoryLoadNodeConfig(timeout_seconds=1, retry_attempts=1),
    )

    result = await wrapped({"messages": [{"role": "user", "content": "hello"}]})

    assert result == {"short_term_memory": {"recent_turns": []}}
    assert len(retry_node.calls) == 2



@pytest.mark.asyncio
async def test_deepagents_stream_retries_before_any_event() -> None:
    """DeepAgents stream retries once when an attempt fails before yielding."""

    deepagents_runtime = FailThenStreamRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                current_task_contract_gate=CurrentTaskContractGateNodeConfig(enabled=False)
            )
        ),
    )

    events = [
        event
        async for event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "hello"}]},
        )
    ]

    assert deepagents_runtime.calls == 2
    assert any(event.get("event") == "on_chat_model_stream" for event in events)



@pytest.mark.asyncio
async def test_deepagents_stream_does_not_retry_after_event() -> None:
    """DeepAgents stream does not replay after visible events were yielded."""

    deepagents_runtime = YieldThenFailRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=GraphConfig(
            nodes=GraphNodesConfig(
                current_task_contract_gate=CurrentTaskContractGateNodeConfig(enabled=False)
            )
        ),
    )
    events = []

    with pytest.raises(RuntimeError, match="post-stream failure"):
        async for event in graph_runtime.astream_events(
            {"messages": [{"role": "user", "content": "hello"}]},
        ):
            events.append(event)

    assert deepagents_runtime.calls == 1
    assert any(event.get("event") == "on_chat_model_stream" for event in events)



def test_estimate_runtime_context_tokens_counts_user_message() -> None:
    estimate = _estimate_runtime_context_tokens(
        {"messages": [{"role": "user", "content": "hello"}]}
    )

    assert estimate.token_estimate > 0
    assert estimate.message_count == 1
    assert estimate.char_count == len("user: hello")
    assert estimate.token_source == "messages"



def test_estimate_runtime_context_tokens_counts_memory_system_message() -> None:
    estimate = _estimate_runtime_context_tokens(
        {
            "messages": [
                {"role": "system", "content": "remember pytest preference"},
                {"role": "user", "content": "hello"},
            ]
        }
    )

    assert estimate.token_estimate > 0
    assert estimate.message_count == 2
    assert estimate.char_count == len("system: remember pytest preference\nuser: hello")
    assert estimate.token_source == "messages"



def test_estimate_runtime_context_tokens_returns_unknown_for_command_and_unknown_input() -> None:
    command_estimate = _estimate_runtime_context_tokens(Command(resume={"interrupt-1": "yes"}))
    unknown_estimate = _estimate_runtime_context_tokens({"input": "hello"})

    assert command_estimate.token_estimate == 0
    assert command_estimate.message_count == 0
    assert command_estimate.char_count == 0
    assert command_estimate.token_source == "unknown"
    assert unknown_estimate.token_estimate == 0
    assert unknown_estimate.message_count == 0
    assert unknown_estimate.char_count == 0
    assert unknown_estimate.token_source == "unknown"



def test_agent_chat_stream_does_not_load_long_term_memory_in_service_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RecordingRuntime()
    queue = ContextQueue(
        cached=[
            {
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "topic": "compressed",
                "title": "Compressed",
                "keywords": [],
                "summary": "Compressed context.",
                "raw_turn_ids": ["turn-1"],
            }
        ]
    )
    store = ContextMemoryStore()
    scheduled = []

    def _no_schedule(*args, **kwargs):  # noqa: ANN001, ANN003
        """Record that post-turn persistence was intentionally suppressed."""

        scheduled.append((args, kwargs))

    monkeypatch.setattr(agent_service_app, "_schedule_successful_turn_recording", _no_schedule)
    client = TestClient(
        create_app(agent=_agent_with_context(runtime, queue, store, memory_enabled=True))
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert runtime.inputs[0]["input"] == {"messages": [{"role": "user", "content": "hello"}]}
    assert scheduled
    assert queue.cache_reads == []



def test_agent_chat_stream_does_not_load_recent_profile_memory_in_service_context() -> None:
    runtime = RecordingRuntime()
    queue = ContextQueue(
        cached=[
            {
                "compressed_at": "2026-01-01T00:00:01+00:00",
                "topic": "compressed",
                "title": "Compressed",
                "keywords": [],
                "summary": "Compressed context.",
                "raw_turn_ids": ["turn-1"],
            }
        ]
    )
    store = ContextMemoryStore(
        profile_items=[
            {
                "category": "interests",
                "label": "Python testing",
                "details": "Comparing pytest strategies.",
                "first_seen_at": "2026-01-01T00:00:01+00:00",
                "last_seen_at": "2026-01-01T00:00:02+00:00",
                "source_turn_id": "turn-1",
            }
        ]
    )
    client = TestClient(
        create_app(agent=_agent_with_context(runtime, queue, store, memory_enabled=True))
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert runtime.inputs[0]["input"] == {"messages": [{"role": "user", "content": "hello"}]}
    assert store.profile_calls == [("user-1", "abc", 30)]
    assert store.calls == []
    assert queue.cache_reads == []



def test_agent_chat_stream_omits_memory_context_when_empty() -> None:
    runtime = RecordingRuntime()
    queue = ContextQueue(cached=[])
    client = TestClient(create_app(agent=_agent_with_context(runtime, queue)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert runtime.inputs[0]["input"] == {"messages": [{"role": "user", "content": "hello"}]}



def test_agent_chat_stream_blocks_disallowed_input_before_deepagents() -> None:
    blocked_response = "custom stream block"
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(nodes=SimpleNamespace(compliance_review=SimpleNamespace())),
    )
    graph_runtime.compliance_node = BlockingReviewNode(
        SimpleNamespace(enabled=True, context_window=100),
        blocked_response=blocked_response,
    )
    short_term_node = FixedShortTermMemoryLoadNode({"recent_turns": [{"turn_id": "turn-1"}]})
    graph_runtime.short_term_memory_load_node = short_term_node
    query_rewrite_node = FixedQueryRewriteNode("rewritten harmful")
    graph_runtime.query_rewrite_node = query_rewrite_node
    intent_node = FixedIntentSplitNode(
        [{"sub_intent": "harmful", "keywords": ["harmful"], "intent_type": "read"}]
    )
    graph_runtime.intent_split_node = intent_node
    recall_node = FixedIntentMemoryRecallNode([])
    graph_runtime.intent_memory_recall_node = recall_node
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "harmful", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "content": blocked_response} in _event_payloads(
        response.text,
        "delta",
    )
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    # Graph node-start steps (compliance / blocked_response) are surfaced as
    # user-facing traces so the blocked path is not silent.
    assert _trace_messages(response.text) == ["正在进行输入合规性校验", "正在生成合规拦截回复"]
    assert deepagents_runtime.inputs == []
    assert short_term_node.calls == []
    assert query_rewrite_node.calls == []
    assert intent_node.calls == []
    assert recall_node.calls == []



def test_agent_chat_stream_loads_graph_long_term_memory_before_deepagents(caplog) -> None:  # noqa: ANN001
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                short_term_memory_load=SimpleNamespace(enabled=False),
                long_term_memory_load=SimpleNamespace(enabled=False),
                message_context_compose=SimpleNamespace(
                    include_short_term_history=True,
                    short_term_summary_limit=3,
                    context_char_limit=12000,
                ),
            )
        ),
    )
    short_term_node = FixedShortTermMemoryLoadNode(
        {
            "pending_turns": [],
            "recent_turns": [
                {
                    "turn_id": "turn-1",
                    "user_message": "previous user",
                    "agent_message": "previous agent",
                }
            ],
        }
    )
    memory_node = FixedLongTermMemoryLoadNode(
        {"recent_interested_topics": []}
    )
    analysis_node = FixedQueryAnalysisNode(
        "rewritten pytest tests",
        [{"sub_intent": "pytest tests", "keywords": ["pytest", "tests"], "intent_type": "read"}],
    )
    recall_node = FixedIntentMemoryRecallNode(
        [
            {
                "sub_intent": "pytest tests",
                "intent_type": "read",
                "results": [
                    {"kind": "fact", "text": "Use pytest."},
                    {"kind": "prediction", "prediction": "User may ask about tests."},
                ],
            }
        ]
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("full_recall")
    graph_runtime.user_resident_memory_node = FixedUserResidentMemoryNode(
        documents={"resident_long_term_rules": [{"text": "Always use pytest."}]}
    )
    graph_runtime.short_term_memory_load_node = short_term_node
    graph_runtime.long_term_memory_load_node = memory_node
    query_rewrite_node = FixedQueryRewriteNode("should not run")
    intent_node = FixedIntentSplitNode([])
    graph_runtime.query_rewrite_node = query_rewrite_node
    graph_runtime.intent_split_node = intent_node
    graph_runtime.query_analysis_node = analysis_node
    graph_runtime.intent_memory_recall_node = recall_node
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "fix pytest tests",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert messages[0]["role"] == "system"
    context_text = messages[0]["content"]
    assert "## 改写后的用户问题\nrewritten pytest tests" in context_text
    assert "## 当前请求的意图拆分\n- pytest tests" in context_text
    assert "## 近期对话摘要" in context_text
    assert "用户：previous user" in context_text
    assert "助手：previous agent" in context_text
    assert "Use pytest." in context_text
    assert "User may ask about tests." in context_text
    assert "Always use pytest." in context_text
    assert messages[-1] == {"role": "user", "content": "fix pytest tests"}
    assert short_term_node.calls[0]["user_id"] == "user-1"
    assert short_term_node.calls[0]["session_id"] == "abc"
    assert memory_node.calls[0]["user_id"] == "user-1"
    assert memory_node.calls[0]["session_id"] == "abc"
    assert memory_node.calls[0][SHORT_TERM_MEMORY_STATE_KEY] == short_term_node.memory
    assert query_rewrite_node.calls == []
    assert intent_node.calls == []
    assert analysis_node.calls[0][USER_LONG_TERM_MEMORY_STATE_KEY] == memory_node.memory
    assert analysis_node.calls[0]["messages"] == [
        {"role": "user", "content": "fix pytest tests"}
    ]
    assert recall_node.calls[0][INTENT_SPLIT_STATE_KEY] == analysis_node.intents
    assert recall_node.calls[0][QUERY_REWRITE_STATE_KEY] == "rewritten pytest tests"
    assert QUERY_REWRITE_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert INTENT_SPLIT_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert INTENT_MEMORY_RECALL_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert SHORT_TERM_MEMORY_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert USER_LONG_TERM_MEMORY_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    log_messages = [record.getMessage() for record in caplog.records]
    assert any(
        "node=query_understanding" in message
        and '"original_input": "fix pytest tests"' in message
        and '"rewrite_fallback_reason": ""' in message
        and '"rewritten_query": "rewritten pytest tests"' in message
        for message in log_messages
    )
    assert any(
        "node=query_understanding" in message
        and '"sub_intent_count": 1' in message
        and '"sub_intent": "pytest tests"' in message
        for message in log_messages
    )
    assert any(
        "node=short_term_memory_load" in message
        and '"injected_memory_count": 1' in message
        and '"recent_turns": 1' in message
        for message in log_messages
    )
    assert any(
        "node=long_term_memory_load" in message
        and '"injected_memory_count": 0' in message
        and '"recent_interested_topics": 0' in message
        and "long_term_rules" not in message
        for message in log_messages
    )
    assert any(
        "node=intent_memory_recall" in message
        and '"experience_lesson_count": 1' in message
        and '"prediction_count": 1' in message
        for message in log_messages
    )



def test_agent_chat_stream_fast_path_skips_rewrite_split_and_recall_work() -> None:
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                query_rewrite=QueryRewriteNodeConfig(
                    enabled=True,
                    model="rewrite-model",
                    url="https://rewrite.example.test/v1",
                    api_key="rewrite-key",
                ),
                intent_split=IntentSplitNodeConfig(
                    enabled=True,
                    model="split-model",
                    url="https://split.example.test/v1",
                    api_key="split-key",
                ),
                intent_memory_recall=IntentMemoryRecallNodeConfig(enabled=True),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("fast_path")
    query_model = FakeRouteCountingModel("should not rewrite")
    split_model = FakeRouteCountingModel("[]")
    graph_runtime.query_rewrite_node._model = query_model
    graph_runtime.intent_split_node._model = split_model
    graph_runtime.intent_memory_recall_node._memory_store = ExplodingMemoryStore()
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert query_model.calls == []
    assert split_model.calls == []
    assert deepagents_runtime.inputs


def test_agent_chat_stream_rewrite_only_upgrades_profile_dependency_to_recall() -> None:
    """A rewrite-only route upgrades when the rewrite reveals stable profile dependency."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                message_context_compose=SimpleNamespace(),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("rewrite_only")
    query_node = FixedQueryRewriteNode("用户询问助手应该如何称呼自己")
    memory_node = FixedLongTermMemoryLoadNode(
        {"user_identity": [{"assistant_name": "小橘子"}]}
    )
    recall_node = FixedIntentMemoryRecallNode([])
    graph_runtime.query_rewrite_node = query_node
    graph_runtime.long_term_memory_load_node = memory_node
    graph_runtime.intent_memory_recall_node = recall_node
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "所以你该叫我什么？",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert len(query_node.calls) == 1
    assert len(memory_node.calls) == 1
    assert len(recall_node.calls) == 1
    assert recall_node.calls[0][INTENT_SPLIT_STATE_KEY][0]["sub_intent"] == (
        "用户询问助手应该如何称呼自己"
    )
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert "小橘子" in messages[0]["content"]



def test_agent_chat_stream_rewrite_only_runs_rewrite_but_skips_split_and_recall() -> None:
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                query_rewrite=QueryRewriteNodeConfig(
                    enabled=True,
                    model="rewrite-model",
                    url="https://rewrite.example.test/v1",
                    api_key="rewrite-key",
                    context_window=200000,
                ),
                intent_split=IntentSplitNodeConfig(
                    enabled=True,
                    model="split-model",
                    url="https://split.example.test/v1",
                    api_key="split-key",
                ),
                intent_memory_recall=IntentMemoryRecallNodeConfig(enabled=True),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("rewrite_only")
    query_model = FakeRouteCountingModel("查询上一轮任务")
    split_model = FakeRouteCountingModel("[]")
    graph_runtime.query_rewrite_node._model = query_model
    graph_runtime.intent_split_node._model = split_model
    graph_runtime.intent_memory_recall_node._memory_store = ExplodingMemoryStore()
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "继续", "source": "tui"},
    )

    assert response.status_code == 200
    assert len(query_model.calls) == 1
    assert split_model.calls == []
    assert deepagents_runtime.inputs



def test_agent_chat_stream_route_gate_clarify_returns_ask_before_rewrite() -> None:
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                query_rewrite=QueryRewriteNodeConfig(
                    enabled=True,
                    model="rewrite-model",
                    url="https://rewrite.example.test/v1",
                    api_key="rewrite-key",
                ),
                intent_split=IntentSplitNodeConfig(
                    enabled=True,
                    model="split-model",
                    url="https://split.example.test/v1",
                    api_key="split-key",
                ),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode(
        "clarify",
        {
            "question": "你希望我具体帮你做什么？",
            "options": ["说明任务", "补充对象", "提供上下文"],
            "source": "memory_route_gate",
            "reason": "ambiguous",
        },
    )
    query_node = FixedQueryRewriteNode("should not rewrite")
    intent_node = FixedIntentSplitNode([])
    graph_runtime.query_rewrite_node = query_node
    graph_runtime.intent_split_node = intent_node
    agent = _agent_with_context(graph_runtime, ContextQueue())
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        message="随便",
        source="tui",
    )
    run_handle = ActiveRunHandle(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        event=asyncio.Event(),
    )

    async def collect() -> str:
        """Consume the runtime stream and return the raw SSE response."""

        chunks = []
        async for item in agent_service_app._runtime_stream(  # noqa: SLF001
            request,
            agent,
            run_handle,
        ):
            chunks.append(item)
        return "".join(chunks)

    response_text = asyncio.run(collect())

    ask_events = _event_payloads(response_text, "ask")
    assert len(ask_events) == 1
    assert str(ask_events[0]["interrupt_id"]).startswith(CLARIFICATION_INTERRUPT_ID_PREFIX)
    assert _event_payloads(response_text, "ask") == [
        {
            "session_id": "abc",
            "interrupt_id": ask_events[0]["interrupt_id"],
            "kind": "choice",
            "message": "你希望我具体帮你做什么？",
            "options": [
                *DEFAULT_CLARIFICATION_OPTIONS,
                FREEFORM_CLARIFICATION_OPTION,
            ],
        }
    ]
    assert "event: done" not in response_text
    assert query_node.calls == []
    assert intent_node.calls == []
    assert deepagents_runtime.inputs == []


def test_agent_chat_stream_attachment_clarify_waits_for_attachment_parse_before_ask() -> None:
    """Attachments should suppress route-gate clarification and enter parse first."""

    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                query_rewrite=QueryRewriteNodeConfig(
                    enabled=True,
                    model="rewrite-model",
                    url="https://rewrite.example.test/v1",
                    api_key="rewrite-key",
                ),
                intent_split=IntentSplitNodeConfig(
                    enabled=True,
                    model="split-model",
                    url="https://split.example.test/v1",
                    api_key="split-key",
                ),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode(
        "clarify",
        {
            "question": "你希望我具体帮你做什么？",
            "options": ["说明任务", "补充对象", "提供上下文"],
            "source": "memory_route_gate",
            "reason": "ambiguous",
        },
    )
    graph_runtime.attachment_parse_node = FixedAttachmentParseNode(
        [
            {
                "filename": "note.txt",
                "parse_mode": "text",
                "parsed_text": "attachment text",
            }
        ],
        complete=True,
    )
    query_node = FixedQueryRewriteNode("should not rewrite")
    intent_node = FixedIntentSplitNode([])
    graph_runtime.query_rewrite_node = query_node
    graph_runtime.intent_split_node = intent_node
    agent = _agent_with_context(graph_runtime, ContextQueue())
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        message="帮我看看这个附件",
        source="tui",
        attachments=[
            {
                "filename": "note.txt",
                "mime_type": "text/plain",
                "size_bytes": 5,
                "temporary_relative_path": "user-1/upload/note.txt",
            }
        ],
    )
    run_handle = ActiveRunHandle(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        event=asyncio.Event(),
    )

    async def collect() -> str:
        """Consume the runtime stream and return the raw SSE response."""

        chunks = []
        async for item in agent_service_app._runtime_stream(  # noqa: SLF001
            request,
            agent,
            run_handle,
        ):
            chunks.append(item)
        return "".join(chunks)

    response_text = asyncio.run(collect())

    assert _event_payloads(response_text, "ask") == []
    assert graph_runtime.attachment_parse_node.calls  # type: ignore[attr-defined]
    assert query_node.calls == []
    assert intent_node.calls == []
    assert deepagents_runtime.inputs


def test_agent_chat_stream_memory_route_gate_social_turn_does_not_emit_ask() -> None:
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                query_rewrite=QueryRewriteNodeConfig(
                    enabled=True,
                    model="rewrite-model",
                    url="https://rewrite.example.test/v1",
                    api_key="rewrite-key",
                ),
                intent_split=IntentSplitNodeConfig(
                    enabled=True,
                    model="split-model",
                    url="https://split.example.test/v1",
                    api_key="split-key",
                ),
                intent_memory_recall=IntentMemoryRecallNodeConfig(enabled=True),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = MemoryRouteGateNode(
        MemoryRouteGateNodeConfig(
            model="route-model",
            url="https://route.example.test/v1",
            api_key="route-key",
        ),
        model=FakeRouteCountingModel(
            '{"mode":"clarify","reason":"need_details","confidence":0.9,'
            '"question":"你希望我具体帮你做什么？","options":["说明任务","补充对象","提供上下文"]}'
        ),
    )
    query_model = FakeRouteCountingModel("should not rewrite")
    split_model = FakeRouteCountingModel("[]")
    graph_runtime.query_rewrite_node._model = query_model
    graph_runtime.intent_split_node._model = split_model
    graph_runtime.intent_memory_recall_node._memory_store = ExplodingMemoryStore()
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "你讲的很棒啊",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert _event_payloads(response.text, "ask") == []
    assert query_model.calls == []
    assert split_model.calls == []
    assert deepagents_runtime.inputs


def test_agent_chat_stream_query_rewrite_clarify_returns_ask_before_split() -> None:
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                intent_split=IntentSplitNodeConfig(
                    enabled=True,
                    model="split-model",
                    url="https://split.example.test/v1",
                    api_key="split-key",
                ),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("rewrite_only")
    query_node = FixedQueryRewriteNode(
        "帮我弄一下",
        {
            "question": "你想让我处理哪个对象？",
            "options": ["补充对象", "说明目标"],
            "source": "query_rewrite",
            "reason": "ambiguous",
        },
    )
    intent_node = FixedIntentSplitNode([])
    graph_runtime.query_rewrite_node = query_node
    graph_runtime.intent_split_node = intent_node
    agent = _agent_with_context(graph_runtime, ContextQueue())
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        message="帮我弄一下",
        source="tui",
    )
    run_handle = ActiveRunHandle(
        session_id="abc",
        user_id="user-1",
        trace_id="trace-1",
        event=asyncio.Event(),
    )

    async def collect() -> str:
        """Consume the runtime stream and return the raw SSE response."""

        chunks = []
        async for item in agent_service_app._runtime_stream(  # noqa: SLF001
            request,
            agent,
            run_handle,
        ):
            chunks.append(item)
        return "".join(chunks)

    response_text = asyncio.run(collect())

    ask_events = _event_payloads(response_text, "ask")
    assert len(ask_events) == 1
    assert _event_payloads(response_text, "ask") == [
        {
            "session_id": "abc",
            "interrupt_id": ask_events[0]["interrupt_id"],
            "kind": "choice",
            "message": "你想让我处理哪个对象？",
            "options": [
                *DEFAULT_CLARIFICATION_OPTIONS,
                FREEFORM_CLARIFICATION_OPTION,
            ],
        }
    ]
    assert "event: done" not in response_text
    assert len(query_node.calls) == 1
    assert intent_node.calls == []
    assert deepagents_runtime.inputs == []


def test_agent_chat_stream_full_recall_uses_query_analysis_before_recall() -> None:
    deepagents_runtime = RecordingRuntime()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                message_context_compose=SimpleNamespace(),
            )
        ),
    )
    graph_runtime.memory_route_gate_node = FixedMemoryRouteGateNode("full_recall")
    graph_runtime.user_resident_memory_node = FixedUserResidentMemoryNode(
        documents={
            "resident_user_preferences": [{"text": "User prefers concise answers."}],
            "resident_long_term_rules": [{"text": "Always use pytest."}],
        }
    )
    analysis_node = FixedQueryAnalysisNode(
        "rewritten pytest tests",
        [{"sub_intent": "pytest tests", "keywords": ["pytest"], "intent_type": "read"}],
    )
    query_node = FixedQueryRewriteNode("should not rewrite")
    intent_node = FixedIntentSplitNode(
        [],
    )
    recall_node = FixedIntentMemoryRecallNode([])
    graph_runtime.query_rewrite_node = query_node
    graph_runtime.intent_split_node = intent_node
    graph_runtime.query_analysis_node = analysis_node
    graph_runtime.intent_memory_recall_node = recall_node
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, ContextQueue())))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "总结之前的 pytest 经验",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert query_node.calls == []
    assert intent_node.calls == []
    assert len(analysis_node.calls) == 1
    assert len(recall_node.calls) == 1
    assert recall_node.calls[0][QUERY_REWRITE_STATE_KEY] == "rewritten pytest tests"
    assert recall_node.calls[0][INTENT_SPLIT_STATE_KEY] == analysis_node.intents
    assert "Always use pytest." in deepagents_runtime.inputs[0]["input"]["messages"][0]["content"]
    assert MEMORY_ROUTE_RESULT_STATE_KEY not in deepagents_runtime.inputs[0]["input"]



def test_agent_chat_stream_continues_when_memory_load_fails() -> None:
    deepagents_runtime = RecordingRuntime()
    queue = FailingContextQueue(cached=None)
    store = ContextMemoryStore(fail=True)
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(
                compliance_review=SimpleNamespace(enabled=False),
                current_task_contract_gate=SimpleNamespace(enabled=False),
            )
        ),
        memory_store=store,
        short_term_queue=queue,
        short_term_config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ).memory.short_term,
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, queue, store)))

    response = client.post(
        "/v1/chat/stream",
        json={
            "session_id": "abc",
            "user_id": "user-1",
            "message": "总结之前的 hello",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "content": "ok"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    context = messages[0]["content"]
    assert isinstance(context, str)
    assert "## 改写后的用户问题" in context
    assert "总结之前的 hello" in context
    assert "## 当前请求的意图拆分" in context
    assert messages[-1] == {"role": "user", "content": "总结之前的 hello"}



def test_agent_chat_stream_does_not_record_failed_turn() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(create_app(agent=_agent_with_short_term(FailingRuntime(), queue)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert queue.turns == []



def test_record_successful_turn_schedules_long_term_memory_after_success() -> None:
    """Verify successful local persistence schedules one long-term memory update."""

    queue = FakeShortTermQueue()
    updater = FakeLongTermMemoryUpdater()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
            observability={"enabled": False},
        ),
        runtime=FakeRuntime(),
        short_term_queue=queue,
        long_term_memory_updater=updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-long-term-success",
    )

    async def run() -> None:
        """Record a successful turn and allow background memory tasks to run."""

        await _record_successful_turn(request, agent, "Hello", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1
    assert updater.turns[0].user_id == "user-1"
    assert updater.turns[0].session_id == "abc"
    assert updater.turns[0].user_message == "hello"
    assert updater.turns[0].mentioned_at


def test_record_successful_turn_schedules_recent_profile_memory_after_success() -> None:
    """Verify profile-like turns schedule recent profile memory in local fallback."""

    updater = FakeRecentProfileMemoryUpdater()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
            observability={"enabled": False},
        ),
        runtime=FakeRuntime(),
        recent_profile_memory_updater=updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="I am working on the Orange project.",
        source="tui",
        trace_id="trace-recent-profile-success",
    )

    async def run() -> None:
        """Record a profile-like turn and allow background memory tasks to run."""

        await _record_successful_turn(request, agent, "Hello", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1
    turn = updater.turns[0]
    assert turn.user_id == "user-1"
    assert turn.session_id == "abc"
    assert turn.user_message == "I am working on the Orange project."
    assert turn.agent_output == "Hello"
    assert turn.source_turn_id.startswith("abc:")



def test_agent_chat_stream_continues_when_long_term_memory_update_fails() -> None:
    """Verify long-term update failures are contained inside background persistence."""

    updater = FakeLongTermMemoryUpdater(fail=True)
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
            observability={"enabled": False},
        ),
        runtime=FakeRuntime(),
        long_term_memory_updater=updater,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-long-term-fail",
    )

    async def run() -> None:
        """Record a successful turn and allow the failing update task to run."""

        await _record_successful_turn(request, agent, "Hello", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1



def test_agent_chat_stream_continues_when_recent_profile_memory_update_fails() -> None:
    """Verify recent-profile update failures do not break the chat stream."""

    updater = FakeRecentProfileMemoryUpdater(fail=True)
    with TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    memory={"enabled": True, "post_turn_jobs": {"enabled": False}},
                    observability={"enabled": False},
                ),
                runtime=RecordingRuntime(),
                recent_profile_memory_updater=updater,
            )
        )
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "I am working on the Orange project.",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(updater.turns) == 1)
    assert len(updater.turns) == 1



def test_agent_chat_stream_schedules_experience_memory_after_success() -> None:
    """Verify planned experience memory is scheduled for reusable recovery turns."""

    experience = FakeExperienceLessonMemory()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            observability={"enabled": False},
            memory={
                "experience": {"enabled": True},
                "post_turn_jobs": {"enabled": False},
                "short_term": {"tool_output_line_limit": 4},
            },
        ),
        runtime=ToolRuntime(),
        experience_lesson_memory=experience,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="修复失败后重试并验证成功",
        source="tui",
        trace_id="trace-experience",
    )
    tool_calls = [
        {
            "name": "lookup",
            "output": "line 1\nline 2\n[... ...]\nline 4\nline 5",
        }
    ]
    runtime_events = [{"event": "on_tool_end", "name": "lookup"}]

    async def run() -> None:
        """Record an experience-signaled turn and allow background extraction."""

        await _record_successful_turn(request, agent, "Hello", tool_calls, runtime_events)
        await asyncio.sleep(0)

    asyncio.run(run())
    _wait_for_background(lambda: len(experience.turns) == 1)
    assert len(experience.turns) == 1
    turn = experience.turns[0]
    assert turn.user_id == "user-1"
    assert turn.session_id == "abc"
    assert turn.user_message == "修复失败后重试并验证成功"
    assert turn.agent_output == "Hello"
    assert turn.tool_calls == tool_calls
    assert turn.runtime_events == runtime_events
    assert turn.source_turn_id.startswith("abc:")


def test_agent_chat_stream_passes_recent_history_before_current_turn_to_experience() -> None:
    """Verify experience extraction history excludes the current recorded turn."""

    experience = FakeExperienceLessonMemory()
    queue = ContextQueue(
        recent=[
            {"turn_id": f"history-{index}", "user_message": f"user {index}"}
            for index in range(7)
        ]
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            observability={"enabled": False},
            memory={
                "experience": {"enabled": True, "extraction_history_turns": 5},
                "post_turn_jobs": {"enabled": False},
            },
        ),
        runtime=FakeRuntime(),
        short_term_queue=queue,
        experience_lesson_memory=experience,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="修复失败后重试并验证成功",
        source="tui",
        trace_id="trace-experience-history",
    )

    async def run() -> None:
        """Record an experience-signaled turn and allow background writes."""

        await _record_successful_turn(
            request,
            agent,
            "Hello",
            [],
            [{"event": "on_tool_end", "name": "lookup"}],
        )
        await asyncio.sleep(0)

    asyncio.run(run())
    _wait_for_background(lambda: len(experience.turns) == 1 and len(queue.turns) == 1)
    assert len(experience.turns) == 1
    assert [turn["turn_id"] for turn in experience.turns[0].recent_history] == [
        "history-2",
        "history-3",
        "history-4",
        "history-5",
        "history-6",
    ]
    assert queue.turns[0].user_message == "修复失败后重试并验证成功"
    assert all(
        turn.get("user_message") != "修复失败后重试并验证成功"
        for turn in experience.turns[0].recent_history
    )


def test_agent_chat_stream_records_safe_runtime_event_summaries() -> None:
    """Verify large runtime event summaries stored for experience memory are sanitized."""

    experience = FakeExperienceLessonMemory()
    with TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    observability={"enabled": False},
                    memory={
                        "experience": {"enabled": True},
                        "post_turn_jobs": {"enabled": False},
                    },
                ),
                runtime=LargeRuntimeEventRuntime(),
                experience_lesson_memory=experience,
            )
        )
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        _wait_for_background(lambda: len(experience.turns) == 1)
    assert len(experience.turns) == 1
    events = experience.turns[0].runtime_events
    chain_event = events[0]
    assert chain_event == {
        "event": "on_chain_start",
        "name": "agent",
        "run_id": "chain-ru",
        "has_input": True,
        "has_output": False,
        "has_error": False,
        "input_chars": 2_000_014,
        "output_chars": 0,
        "error_chars": 0,
    }
    tool_start = events[1]
    assert tool_start["event"] == "on_tool_start"
    assert tool_start["run_id"] == "tool-run"
    assert tool_start["has_input"] is True
    assert tool_start["input_chars"] > 2_000_000
    assert "input_preview" in tool_start
    assert len(tool_start["input_preview"]) <= 160
    assert "secret-key" not in tool_start["input_preview"]
    assert "payload-" in tool_start["input_preview"]
    assert "y" * 1000 not in json.dumps(events, ensure_ascii=False)
    tool_end = events[2]
    assert tool_end["event"] == "on_tool_end"
    assert tool_end["has_output"] is True
    assert tool_end["output_chars"] == 2_000_012
    assert len(tool_end["output_preview"]) <= 160
    assert "z" * 1000 not in json.dumps(events, ensure_ascii=False)



def test_agent_chat_stream_records_redacted_tool_error_runtime_summary() -> None:
    """Verify stored experience runtime summaries redact oversized tool errors."""

    experience = FakeExperienceLessonMemory()
    with TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    memory={
                        "experience": {"enabled": True},
                        "post_turn_jobs": {"enabled": False},
                    },
                    observability={"enabled": False},
                ),
                runtime=ToolErrorRecoveryRuntime(),
                experience_lesson_memory=experience,
            )
        )
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        _wait_for_background(lambda: len(experience.turns) == 1)
    error_event = experience.turns[0].runtime_events[0]
    assert error_event["event"] == "on_tool_error"
    assert error_event["has_error"] is True
    assert error_event["error_chars"] > 0
    assert "error_preview" in error_event
    assert "secret-key" not in error_event["error_preview"]



def test_agent_chat_stream_does_not_schedule_experience_memory_after_failure() -> None:
    """Verify failed turns do not enqueue successful-turn experience extraction."""

    experience = FakeExperienceLessonMemory()
    with TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    observability={"enabled": False},
                ),
                runtime=FailingRuntime(),
                experience_lesson_memory=experience,
            )
        )
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    assert {
        "session_id": "abc",
        "message": "RuntimeError: provider rejected [redacted]",
    } in _event_payloads(response.text, "error")
    assert len(experience.retrievals) == 1
    assert experience.retrievals[0]["error_message"] == "RuntimeError: provider rejected [redacted]"
    assert experience.retrievals[0]["runtime_events"] == []
    assert experience.retrievals[0]["top_k"] == 5
    assert experience.turns == []



def test_agent_chat_stream_logs_experience_retry_retrieval_summary(caplog) -> None:  # noqa: ANN001
    """Verify experience retry retrieval logging is summarized and redacted."""

    lessons = [
        {
            "id": "lesson-1",
            "scenario": "Tool lookup failed during execution.",
            "guidance": "retry with smaller batch",
            "lesson": "Use a smaller tool input after provider rejection." + ("x" * 1000),
            "trigger_reasons": ["tool", "execution_adjustment"],
            "score": 0.92,
        },
        {
            "id": "lesson-2",
            "scenario": "Provider rejected a request.",
            "guidance": "check payload size",
            "lesson": "Payloads may need to be reduced.",
            "trigger_reasons": ["provider"],
            "score": 0.84,
        },
    ]
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    observability={"enabled": False},
                    memory={
                        "experience": {
                            "retry_max_lessons": 2,
                            "retry_max_lesson_tokens": 1234,
                        }
                    },
                ),
                runtime=RecoveringRuntime(),
                experience_lesson_memory=FakeExperienceLessonMemory(lessons=lessons),
            )
        )
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello secret-key",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "agent.memory.experience.retry_retrieve_start" in message
        and "error=RuntimeError: provider rejected [redacted]" in message
        and "user_message=hello [redacted]" in message
        and "runtime_event_count=1" in message
        and "top_k=5" in message
        and "retry_max_lessons=2" in message
        and "retry_max_lesson_tokens=1234" in message
        for message in messages
    )
    assert any(
        "agent.memory.experience.retry_retrieve_done" in message
        and "lesson_count=2" in message
        and "lesson_ids=lesson-1,lesson-2" in message
        for message in messages
    )
    assert not any("x" * 100 in message for message in messages)



def test_agent_chat_stream_retries_with_experience_lessons_after_runtime_error() -> None:
    """Verify a runtime error can retry once with retrieved experience lessons."""

    lessons = [
        {
            "id": "lesson-1",
            "scenario": "Tool lookup failed during execution.",
            "guidance": "retry with smaller batch",
            "lesson": "Use a smaller tool input after provider rejection.",
            "trigger_reasons": ["tool", "execution_adjustment"],
            "score": 0.92,
        }
    ]
    runtime = RecoveringRuntime()
    experience = FakeExperienceLessonMemory(lessons=lessons)
    with TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    observability={"enabled": False},
                ),
                runtime=runtime,
                experience_lesson_memory=experience,
            )
        )
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        notice_json = json.dumps("我正在从历史经验中寻找解决办法，找到后发起重试。")
        assert {"session_id": "abc", "content": "before"} in _event_payloads(
            response.text,
            "delta",
        )
        assert f'"content":{notice_json}' in response.text
        assert {"session_id": "abc", "content": "fixed"} in _event_payloads(
            response.text,
            "delta",
        )
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        assert len(runtime.inputs) == 2
        retry_context = runtime.inputs[1]["extra_context"]
        assert "本轮用户请求优先" in retry_context
        assert "经验教训仅用于当前错误恢复，不代表用户当前目标" in retry_context
        assert "恢复后仍需围绕本轮 user_message 输出答案" in retry_context
        assert "只能在答案末尾作为可选后续追问" in retry_context
        assert "Tool lookup failed during execution." in retry_context
        assert "Use a smaller tool input after provider rejection." in retry_context
        assert len(experience.retrievals) == 1
        assert experience.retrievals[0]["runtime_events"][0]["event"] == "on_tool_start"
        _wait_for_background(lambda: len(experience.turns) == 1)
    assert len(experience.turns) == 1
    assert "fixed" in experience.turns[0].agent_output



def test_agent_chat_stream_returns_error_when_experience_retry_fails() -> None:
    """Verify retry failure surfaces a redacted error after one experience retry."""

    runtime = RecoveringRuntime()
    experience = FakeExperienceLessonMemory(lessons=[{"id": "lesson-1"}])

    async def fail_retry(input, config=None, context=None, version="v2"):  # noqa: ANN001
        runtime.inputs.append(input)
        if False:
            yield {}
        if len(runtime.inputs) == 1:
            raise RuntimeError("first failure secret-key")
        raise RuntimeError("retry failure secret-key")

    runtime.astream_events = fail_retry
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    observability={"enabled": False},
                ),
                runtime=runtime,
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert json.dumps("我正在从历史经验中寻找解决办法，找到后发起重试。") in response.text
    assert "RuntimeError: retry failure [redacted]" in response.text
    assert len(runtime.inputs) == 2



def test_agent_chat_stream_continues_when_experience_memory_fails() -> None:
    """Verify experience-memory failures are isolated from a successful response."""

    experience = FakeExperienceLessonMemory(fail=True)
    with TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    memory={
                        "experience": {"enabled": True},
                        "post_turn_jobs": {"enabled": False},
                    },
                    observability={"enabled": False},
                ),
                runtime=RecordingRuntime(),
                experience_lesson_memory=experience,
            )
        )
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "修复失败后重试并验证成功",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        assert {"session_id": "abc", "content": "ok"} in _event_payloads(response.text, "delta")
        assert {"session_id": "abc"} in _event_payloads(response.text, "done")
        _wait_for_background(lambda: len(experience.turns) == 1)
    assert len(experience.turns) == 1



def test_agent_chat_stream_schedules_compression_after_snapshot() -> None:
    """Verify a short-term snapshot schedules compression in the stream fallback path."""

    snapshot = [{"turn_id": "turn-1", "user_id": "user-1", "session_id": "abc"}]
    queue = FakeShortTermQueue(snapshot=snapshot)
    compressor = FakeMemoryCompressor()
    with TestClient(
        create_app(agent=_agent_with_short_term(FakeRuntime(), queue, compressor))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        _wait_for_background(lambda: compressor.snapshots == [snapshot])
    assert compressor.snapshots == [snapshot]
    assert queue.cleared == [("user-1", "abc")]



def test_agent_chat_stream_does_not_refresh_compressed_memory_cache_after_compression() -> None:
    snapshot = [{"turn_id": "turn-1", "user_id": "user-1", "session_id": "abc"}]
    refreshed = [
        {
            "compressed_at": "2026-01-01T00:00:01+00:00",
            "topic": "refreshed",
            "title": "Refreshed",
            "keywords": [],
            "summary": "New compressed memory.",
            "raw_turn_ids": ["turn-1"],
        }
    ]
    runtime = FakeRuntime()
    queue = ContextQueue(cached=[], append_snapshot=snapshot)
    compressor = FakeMemoryCompressor()
    store = ContextMemoryStore(refreshed)
    with TestClient(
        create_app(agent=_agent_with_context(runtime, queue, store, compressor))
    ) as client:
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

        assert response.status_code == 200
        _wait_for_background(lambda: compressor.snapshots == [snapshot])
    assert compressor.snapshots == [snapshot]
    assert queue.cleared == [("user-1", "abc")]
    assert store.calls == []
    assert queue.cache_writes == []



def test_agent_chat_stream_logs_request_and_response(caplog) -> None:  # noqa: ANN001
    client = TestClient(create_app(agent=_agent(FakeRuntime())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "收到流式对话请求：trace=")
    assert _logged(messages, "session=abc user=user-1 来源=tui 字符数=5")
    assert not _logged(messages, "收到用户输入：trace=")
    assert not _logged(messages, "运行时输入准备完成：trace=")
    assert not _logged(messages, "DeepAgents 开始执行：trace=")
    assert _logged(messages, "DeepAgents 首个模型输出到达：trace=")
    assert _logged(messages, "首个响应片段已发送：trace=")
    assert _logged(messages, "Agent 执行完成：trace=")
    assert _logged(messages, "Agent 执行完成：trace= 上下文token预估=")
    assert _logged(messages, "Agent 执行完成：trace= 上下文消息数=1")
    assert _logged(messages, "Agent 执行完成：trace= 上下文字符数=11")
    assert not any("agent.runtime.event" in message for message in messages)



def test_agent_chat_stream_logs_tool_lifecycle(caplog) -> None:  # noqa: ANN001
    client = TestClient(create_app(agent=_agent(ToolRuntime())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "工具开始：trace=")
    assert _logged(messages, "工具=lookup 输入预览=\"{\"query\": \"orange\"}\"")
    assert _logged(messages, "工具完成：trace=")
    assert _logged(messages, "工具=lookup 输出预览=\"line 1 line 2 line 3 line 4 line 5\"")
    assert _logged(messages, "工具调用数=1")



def test_agent_chat_stream_logs_event_debug_when_enabled(caplog) -> None:  # noqa: ANN001
    client = TestClient(
        create_app(agent=_agent(DebugEventRuntime(), runtime={"deepagents_event_debug": True}))
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    debug_messages = [message for message in messages if "DeepAgents 事件：" in message]
    assert len(debug_messages) == 5
    assert _logged(messages, "Agent 请求进入：trace=")
    assert _logged(messages, "收到用户输入：trace=")
    assert _logged(messages, "运行时输入准备完成：trace=")
    assert _logged(messages, "DeepAgents 开始执行：trace=")
    assert _logged(messages, "agent.runtime.stream.create.start trace_id=")
    assert _logged(messages, "agent.runtime.stream.next.start trace_id=")
    assert _logged(messages, "agent.runtime.stream.next.end trace_id=")
    assert _logged(messages, "DeepAgents 首个运行事件到达：trace=")
    assert _logged(messages, "DeepAgents 模型开始生成：trace=")
    assert _logged(debug_messages, "事件=on_chain_start 分类=chain/graph")
    assert _logged(debug_messages, "事件=on_chat_model_start 分类=model")
    assert _logged(debug_messages, "事件=on_tool_start 分类=tool")
    assert _logged(debug_messages, "run=tool-ru")
    assert _logged(debug_messages, "parent=model-r")
    assert _logged(debug_messages, '输入预览="{"query": "[redacted]"}"')
    assert _logged(debug_messages, '输出预览="tool output [redacted]"')



def test_agent_chat_stream_logs_deepagents_internal_lifecycle_when_debug_enabled(
    caplog,  # noqa: ANN001
) -> None:
    """DeepAgents stream lifecycle events are paired by run ID when debug is enabled."""

    client = TestClient(
        create_app(agent=_agent(LifecycleEventRuntime(), runtime={"deepagents_event_debug": True}))
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    start_logs = [
        message for message in messages if "agent.deepagents.node.start" in message
    ]
    end_logs = [message for message in messages if "agent.deepagents.node.end" in message]
    assert len(start_logs) == 4
    assert len(end_logs) == 4
    assert _logged(start_logs, "category=chain/graph name=agent run_id=chain-run-123456")
    assert _logged(start_logs, "category=model name=model run_id=model-run-123456")
    assert _logged(start_logs, "category=tool name=lookup run_id=tool-run-123456")
    assert _logged(start_logs, "category=retriever name=memory run_id=retriever-run-123456")
    assert _logged(start_logs, "parent_run_id=model-run-123456")
    assert _logged(end_logs, "run_id=tool-run-123456 parent_run_id=model-run-123456")
    assert _logged(end_logs, "elapsed_ms=")
    assert all("trace_id=trace-1 session_id=abc user_id=user-1" in log for log in end_logs)
    assert all("status=success" in log for log in end_logs)



def test_agent_chat_stream_suppresses_deepagents_success_lifecycle_by_default(
    caplog,  # noqa: ANN001
) -> None:
    """Successful internal DeepAgents lifecycle logs stay quiet by default."""

    client = TestClient(create_app(agent=_agent(LifecycleEventRuntime())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert not _logged(messages, "agent.deepagents.node.start trace_id=trace-1")
    assert not _logged(messages, "agent.deepagents.node.end trace_id=trace-1")



def test_agent_chat_stream_logs_aborted_deepagents_internal_lifecycle(caplog) -> None:  # noqa: ANN001
    """Timeouts close any still-open DeepAgents lifecycle runs as aborted."""

    client = TestClient(
        create_app(
            agent=_agent(
                HangingAfterToolStartRuntime(),
                runtime={
                    "first_token_timeout_seconds": 0.01,
                    "response_timeout_seconds": 0.02,
                },
            )
        )
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.deepagents.node.end trace_id=trace-1")
    assert _logged(messages, "category=tool name=lookup run_id=tool-run-1")
    assert _logged(messages, "run_id=tool-run-1")
    assert _logged(messages, "status=aborted")



def test_agent_chat_stream_skips_event_debug_when_disabled(caplog) -> None:  # noqa: ANN001
    """Default logging hides DeepAgents internal stream and raw event diagnostics."""

    client = TestClient(create_app(agent=_agent(DebugEventRuntime())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert not any("DeepAgents 事件：" in message for message in messages)
    assert not _logged(messages, "DeepAgents 开始执行：trace=")
    assert not _logged(messages, "DeepAgents 等待运行事件：trace=")
    assert not _logged(messages, "DeepAgents 首个运行事件到达：trace=")
    assert not _logged(messages, "DeepAgents 模型开始生成：trace=")
    assert not _logged(messages, "agent.runtime.stream.create.start trace_id=")
    assert not _logged(messages, "agent.runtime.stream.create.end trace_id=")
    assert not _logged(messages, "agent.runtime.stream.next.start trace_id=")
    assert not _logged(messages, "agent.runtime.stream.next.end trace_id=")
    assert _logged(messages, "工具开始：trace=")
    assert _logged(messages, "工具完成：trace=")
    assert _logged(messages, "DeepAgents 首个模型输出到达：trace=")
    assert _logged(messages, "Agent 执行完成：trace=")



def test_agent_chat_stream_returns_safe_error_event() -> None:
    client = TestClient(create_app(agent=_agent(FailingRuntime())))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "content": "before"} in _event_payloads(response.text, "delta")
    assert {
        "session_id": "abc",
        "message": "RuntimeError: provider rejected [redacted]",
    } in _event_payloads(response.text, "error")
    assert "secret-key" not in response.text



def test_agent_chat_stream_error_event_and_log_share_trace_id(caplog) -> None:  # noqa: ANN001
    client = TestClient(create_app(agent=_agent(FailingRuntime())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={
                "session_id": "abc",
                "user_id": "user-1",
                "trace_id": "trace-1",
                "message": "hello",
                "source": "tui",
            },
        )

    assert response.status_code == 200
    error_payloads = [
        payload
        for event_name, payload in _sse_events_with_trace(response.text)
        if event_name == "error"
    ]
    assert error_payloads == [
        {
            "session_id": "abc",
            "message": "RuntimeError: provider rejected [redacted]",
            "trace_id": "trace-1",
        }
    ]
    error_records = [
        record.getMessage()
        for record in caplog.records
        if "Agent 执行失败" in record.getMessage()
    ]
    assert len(error_records) == 1
    assert "trace=trace-1" in error_records[0]
    assert "session=abc" in error_records[0]
    assert "错误类型=RuntimeError" in error_records[0]
    assert "可读错误=RuntimeError: provider rejected [redacted]" in error_records[0]



def test_agent_chat_stream_logs_provider_error_without_traceback(caplog) -> None:  # noqa: ANN001
    class ProviderError(RuntimeError):
        status_code = 429
        code = "rate_limit_exceeded"
        body = {
            "error": {
                "message": "provider rejected secret-key",
                "code": "rate_limit_exceeded",
            }
        }

        def __str__(self) -> str:
            return "verbose provider fallback secret-key"

    class ProviderFailingRuntime:
        async def astream_events(  # noqa: ANN001, ARG002
            self,
            input,
            config=None,
            context=None,
            version="v2",
        ):
            if False:
                yield {}
            raise ProviderError()

    client = TestClient(create_app(agent=_agent(ProviderFailingRuntime())))

    with caplog.at_level(INFO, logger="orange_agent"):
        response = client.post(
            "/v1/chat/stream",
            json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
        )

    assert response.status_code == 200
    assert {
        "session_id": "abc",
        "message": (
            "ProviderError (status=429, code=rate_limit_exceeded): "
            "provider rejected [redacted]"
        ),
    } in _event_payloads(response.text, "error")
    error_records = [
        record for record in caplog.records if "Agent 执行失败" in record.getMessage()
    ]
    assert len(error_records) == 1
    assert error_records[0].exc_info is None
    assert "status=429" in error_records[0].getMessage()
    assert "code=rate_limit_exceeded" in error_records[0].getMessage()
    assert "secret-key" not in response.text
    assert "secret-key" not in error_records[0].getMessage()



def test_agent_chat_stream_redacts_tavily_key_from_error_event() -> None:
    class TavilyFailingRuntime:
        async def astream_events(  # noqa: ANN001, ARG002
            self,
            input,
            config=None,
            context=None,
            version="v2",
        ):
            if False:
                yield {}
            raise RuntimeError("tool rejected tvly-dev-test-secret")

    client = TestClient(
        create_app(
            agent=_agent(
                TavilyFailingRuntime(),
                web={
                    "enabled": True,
                    "provider": "tavily",
                    "tavily_api_key": "tvly-dev-test-secret",
                },
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "RuntimeError: tool rejected [redacted]" in response.text
    assert "tvly-dev-test-secret" not in response.text



def test_agent_chat_stream_returns_non_empty_error_message() -> None:
    client = TestClient(create_app(agent=_agent(EmptyErrorRuntime())))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "message": "RuntimeError"} in _event_payloads(
        response.text,
        "error",
    )



def test_agent_chat_stream_rejects_empty_message() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "", "source": "tui"},
    )

    assert response.status_code == 422



def test_agent_chat_stream_rejects_missing_user_id() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 422



def test_agent_chat_stream_rejects_missing_session_id() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/v1/chat/stream",
        json={"user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 422



def test_agent_chat_stream_rejects_blank_session_id() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "   ", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 422


def _logged(messages: list[str], expected: str) -> bool:
    expected_parts = expected.split()
    for message in messages:
        cursor = 0
        for part in expected_parts:
            found_at = message.find(part, cursor)
            if found_at < 0:
                break
            cursor = found_at + len(part)
        else:
            return True
    return False


class _RecordingCheckpointer(BaseCheckpointSaver):
    """Checkpointer double that records inner-thread reset calls."""

    def __init__(self) -> None:
        """Initialize the captured reset-thread id list."""

        super().__init__()
        self.deleted_threads: list[str] = []

    async def adelete_thread(self, thread_id: str) -> None:
        """Record the thread id whose inner DeepAgents checkpoint was cleared."""

        self.deleted_threads.append(thread_id)


def test_agent_chat_stream_resets_inner_deepagents_thread_for_new_turn() -> None:
    """A new user turn clears the inner DeepAgents checkpoint keyed by session id.

    Without the reset the inner runtime would replay the previous turn's messages
    (kept under thread_id == session_id with an append reducer) and restate a
    stale answer instead of responding to the current message.
    """

    deepagents_runtime = RecordingRuntime()
    checkpointer = _RecordingCheckpointer()
    queue = ContextQueue()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
        ),
        short_term_queue=queue,
        short_term_config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
        ).memory.short_term,
        checkpointer=checkpointer,
    )
    client = TestClient(create_app(agent=_agent_with_context(graph_runtime, queue)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert checkpointer.deleted_threads == ["abc"]


@pytest.mark.asyncio
async def test_reset_deepagents_thread_skips_command_resume_path() -> None:
    """The Command (interrupt resume) path must not clear the inner checkpoint.

    Resume forwards a Command straight to the inner runtime under the same
    session thread id, so clearing it would drop the interrupted state and break
    resume. Only the dict (new turn) path resets.
    """

    deepagents_runtime = RecordingRuntime()
    checkpointer = _RecordingCheckpointer()
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
        ),
        checkpointer=checkpointer,
    )

    resume = Command(resume={"interrupt-1": "A"})
    config = {"configurable": {"thread_id": "abc", "session_id": "abc", "user_id": "user-1"}}
    async for _event in graph_runtime.astream_events(resume, config=config):
        pass

    assert checkpointer.deleted_threads == []
    assert isinstance(deepagents_runtime.inputs[0]["input"], Command)
