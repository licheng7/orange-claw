# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403

import time

from langgraph.checkpoint.base import BaseCheckpointSaver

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
    stored_path = tmp_path / "user-1" / "upload" / "invoice.txt"
    assert stored_path.read_text(encoding="utf-8") == "hello"
    runtime_input = runtime.inputs[0]["input"]
    assert runtime_input["messages"] == [{"role": "user", "content": "parse this"}]
    assert runtime_input["attachment_context"] == {
        "filename": "../invoice.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "temporary_relative_path": "user-1/upload/invoice.txt",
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
    client = TestClient(create_app(agent=_agent_with_short_term(EmptyThenTextRuntime(), queue)))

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
    assert _event_payloads(response.text, "delta") == [{"session_id": "abc", "content": "ok"}]
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    assert len(queue.turns) == 1
    assert queue.turns[0].agent_message == "ok"


@pytest.mark.parametrize(
    "runtime_cls",
    [FinalMessageOnlyRuntime, FinalChainMessageOnlyRuntime],
)
def test_agent_chat_stream_uses_final_message_when_model_stream_has_no_text(
    runtime_cls,  # noqa: ANN001
) -> None:
    """Verify completion-only runtimes still produce a user-visible response."""

    queue = FakeShortTermQueue()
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
    assert len(queue.turns) == 1
    assert queue.turns[0].agent_message == "ok"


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
    client = TestClient(create_app(agent=_agent_with_short_term(FakeRuntime(), queue)))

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


def test_record_successful_turn_uses_durable_jobs_without_local_memory_tasks(monkeypatch) -> None:
    """Verify enabled durable post-turn jobs suppress duplicate local memory side effects."""

    class FakePostTurnStore:
        """Post-turn job store fake that records created durable jobs."""

        created_turns = []

        @classmethod
        def from_config(cls, config):  # noqa: ANN001, ANN206
            """Return a store instance without opening MongoDB."""

            return cls()

        def create_turn_and_jobs(self, turn):  # noqa: ANN001, ANN201
            """Record one durable turn and return the expected fake job IDs."""

            self.created_turns.append(turn)
            return [f"{turn.turn_id}:short_term_memory"]

    monkeypatch.setattr(agent_service_app, "MongoPostTurnJobStore", FakePostTurnStore)
    queue = FakeShortTermQueue()
    long_term_updater = FakeLongTermMemoryUpdater()
    recent_profile_updater = FakeRecentProfileMemoryUpdater()
    experience = FakeExperienceLessonMemory()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "post_turn_jobs": {"enabled": True}},
        ),
        runtime=FakeRuntime(),
        short_term_queue=queue,
        long_term_memory_updater=long_term_updater,
        recent_profile_memory_updater=recent_profile_updater,
        experience_lesson_memory=experience,
    )
    request = ChatStreamRequest(
        session_id="abc",
        user_id="user-1",
        message="hello",
        source="tui",
        trace_id="trace-durable",
    )

    async def run() -> None:
        """Record a turn and allow any accidental local background tasks to run."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(FakePostTurnStore.created_turns) == 1
    assert queue.turns == []
    assert long_term_updater.turns == []
    assert recent_profile_updater.turns == []
    assert experience.turns == []


def test_record_successful_turn_falls_back_locally_when_durable_jobs_disabled() -> None:
    """Verify disabled durable jobs keep the existing in-process memory fallback."""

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
        message="hello",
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



def test_agent_chat_stream_emits_tool_trace_and_records_tool_calls() -> None:
    queue = FakeShortTermQueue()
    client = TestClient(create_app(agent=_agent_with_short_term(ToolRuntime(), queue)))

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
    assert {"session_id": "abc", "content": "Hel"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc", "content": "lo"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    assert '{"query": "orange"}' not in response.text
    assert "line 1" not in response.text
    assert len(queue.turns) == 1
    assert queue.turns[0].tool_calls == [
        {
            "name": "lookup",
            "input": '{"query": "orange"}',
            "output": "line 1\nline 2\n[... ...]\nline 4\nline 5",
        }
    ]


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



def test_agent_chat_stream_emits_report_progress_planning_trace() -> None:
    queue = FakeShortTermQueue()
    runtime = ProgressReportRuntime(
        {"message": "1. Inspect files\n2. Patch tests", "kind": "planning"}
    )
    client = TestClient(create_app(agent=_agent_with_short_term(runtime, queue)))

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
    assert len(queue.turns) == 1
    assert queue.turns[0].tool_calls == []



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
    client = TestClient(
        create_app(
            agent=_agent_with_short_term(runtime, queue, expose_thinking=False)
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert "event: trace" not in response.text
    assert {"session_id": "abc", "content": "done"} in _event_payloads(response.text, "delta")
    assert len(queue.turns) == 1
    assert queue.turns[0].tool_calls == []



def test_agent_chat_stream_omits_graph_node_trace_when_expose_thinking_disabled() -> None:
    deepagents_runtime = RecordingRuntime()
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
    assert runtime.inputs[0]["config"]["recursion_limit"] == 100
    assert runtime.inputs[0]["context"]["user_id"] == "user-1"
    assert runtime.inputs[0]["context"]["session_id"] == "abc"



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
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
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
    context = json.loads(messages[0]["content"])
    assert context["short_term_memory_summary"]["recent_turns"] == [
        {
            "turn_id": "turn-3",
            "user_message": "recent user",
            "agent_message": "recent agent",
        }
    ]
    assert "tool output must not leak" not in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "fix pytest tests"}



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
    context = json.loads(messages[0]["content"])
    assert "short_term_memory_summary" not in context
    assert context["user_long_term_memory"] == {
        "user_preferences": [{"text": "User prefers concise answers."}]
    }
    assert messages[1] == {"role": "user", "content": "你讲的很棒啊"}
    log_messages = [record.getMessage() for record in caplog.records]
    assert not _logged(log_messages, "职业规划")



def test_agent_chat_stream_correction_keeps_short_history_but_drops_unrelated_long_term() -> None:
    """Correction keeps short-term history but still drops non-stable long-term topics."""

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
    # Non-stable long-term topic is still downgraded away.
    assert "长期无关话题ZZZ" not in system_text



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
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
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
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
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
        "query_rewrite",
        "intent_split",
        "intent_memory_recall",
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
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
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
        "query_rewrite",
        "intent_split",
        "intent_memory_recall",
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
    assert _logged(log_messages, "message_count=2")
    assert _logged(log_messages, "总结之前的 full context")
    deepagents_context_log = next(
        message for message in log_messages if "agent.graph.deepagents.context" in message
    )
    assert "previous context" in deepagents_context_log
    assert "short_term_memory_summary" in deepagents_context_log
    messages = deepagents_runtime.inputs[0]["input"]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {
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
        graph_config=GraphConfig(),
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
        graph_config=GraphConfig(),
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



def test_agent_chat_stream_does_not_load_long_term_memory_in_service_context() -> None:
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
    client = TestClient(
        create_app(agent=_agent_with_context(runtime, queue, store, memory_enabled=True))
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert runtime.inputs[0]["input"] == {"messages": [{"role": "user", "content": "hello"}]}
    assert store.gets == []
    assert store.calls == []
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
    assert store.profile_calls == []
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
        {
            "user_preferences": [{"text": "User prefers concise answers."}],
            "long_term_rules": [{"text": "Always use pytest."}],
            "recent_interested_topics": [],
            "explicit_memories": [],
        }
    )
    intent_node = FixedIntentSplitNode(
        [{"sub_intent": "pytest tests", "keywords": ["pytest", "tests"], "intent_type": "read"}],
        expected_rewrite="rewritten pytest tests",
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
    graph_runtime.short_term_memory_load_node = short_term_node
    graph_runtime.long_term_memory_load_node = memory_node
    query_rewrite_node = FixedQueryRewriteNode("rewritten pytest tests")
    graph_runtime.query_rewrite_node = query_rewrite_node
    graph_runtime.intent_split_node = intent_node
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
    context = json.loads(messages[0]["content"])
    assert context["short_term_memory_summary"] == {
        "recent_turns": [
            {
                "turn_id": "turn-1",
                "user_message": "previous user",
                "agent_message": "previous agent",
            }
        ]
    }
    assert context["user_long_term_memory"] == {
        "user_preferences": [{"text": "User prefers concise answers."}],
        "long_term_rules": [{"text": "Always use pytest."}],
    }
    assert context["user_long_term_memory_metadata"]["storage_scope"] == "mongo_virtual_memory"
    assert context["user_long_term_memory_metadata"]["internal_key_namespace"] == "/memories/"
    assert context["user_long_term_memory_metadata"]["workspace_access"] == "none"
    assert context["query_rewrite"] == "rewritten pytest tests"
    assert context["intent_split"] == intent_node.result
    assert context["intent_memory_recall"] == recall_node.result
    assert messages[1] == {"role": "user", "content": "fix pytest tests"}
    assert short_term_node.calls[0]["user_id"] == "user-1"
    assert short_term_node.calls[0]["session_id"] == "abc"
    assert memory_node.calls[0]["user_id"] == "user-1"
    assert memory_node.calls[0]["session_id"] == "abc"
    assert memory_node.calls[0][SHORT_TERM_MEMORY_STATE_KEY] == short_term_node.memory
    assert query_rewrite_node.calls[0][USER_LONG_TERM_MEMORY_STATE_KEY] == memory_node.memory
    assert query_rewrite_node.calls[0]["messages"] == [
        {"role": "user", "content": "fix pytest tests"}
    ]
    assert intent_node.calls[0][USER_LONG_TERM_MEMORY_STATE_KEY] == memory_node.memory
    assert intent_node.calls[0][QUERY_REWRITE_STATE_KEY] == "rewritten pytest tests"
    assert intent_node.calls[0]["messages"] == [{"role": "user", "content": "fix pytest tests"}]
    assert recall_node.calls[0][INTENT_SPLIT_STATE_KEY] == intent_node.result
    assert recall_node.calls[0][QUERY_REWRITE_STATE_KEY] == "rewritten pytest tests"
    assert QUERY_REWRITE_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert INTENT_SPLIT_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert INTENT_MEMORY_RECALL_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert SHORT_TERM_MEMORY_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    assert USER_LONG_TERM_MEMORY_STATE_KEY not in deepagents_runtime.inputs[0]["input"]
    log_messages = [record.getMessage() for record in caplog.records]
    assert any(
        "node=query_rewrite" in message
        and '"original_input": "fix pytest tests"' in message
        and '"rewrite_fallback_reason": ""' in message
        and '"rewritten_query": "rewritten pytest tests"' in message
        for message in log_messages
    )
    assert any(
        "node=intent_split" in message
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
        and '"injected_memory_count": 2' in message
        and '"long_term_rules": 1' in message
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

    assert _event_payloads(response_text, "ask") == [
        {
            "session_id": "abc",
            "interrupt_id": "",
            "kind": "choice",
            "message": "你希望我具体帮你做什么？",
            "options": ["说明任务", "补充对象", "提供上下文"],
        }
    ]
    assert "event: done" not in response_text
    assert query_node.calls == []
    assert intent_node.calls == []
    assert deepagents_runtime.inputs == []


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

    assert _event_payloads(response_text, "ask") == [
        {
            "session_id": "abc",
            "interrupt_id": "",
            "kind": "choice",
            "message": "你想让我处理哪个对象？",
            "options": ["补充对象", "说明目标"],
        }
    ]
    assert "event: done" not in response_text
    assert len(query_node.calls) == 1
    assert intent_node.calls == []
    assert deepagents_runtime.inputs == []


def test_agent_chat_stream_full_recall_keeps_existing_rewrite_split_recall_flow() -> None:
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
    query_node = FixedQueryRewriteNode("rewritten pytest tests")
    intent_node = FixedIntentSplitNode(
        [{"sub_intent": "pytest tests", "keywords": ["pytest"], "intent_type": "read"}],
        expected_rewrite="rewritten pytest tests",
    )
    recall_node = FixedIntentMemoryRecallNode([])
    graph_runtime.query_rewrite_node = query_node
    graph_runtime.intent_split_node = intent_node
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
    assert len(query_node.calls) == 1
    assert len(intent_node.calls) == 1
    assert len(recall_node.calls) == 1
    assert MEMORY_ROUTE_RESULT_STATE_KEY not in deepagents_runtime.inputs[0]["input"]



def test_agent_chat_stream_continues_when_memory_load_fails() -> None:
    deepagents_runtime = RecordingRuntime()
    queue = FailingContextQueue(cached=None)
    store = ContextMemoryStore(fail=True)
    graph_runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=SimpleNamespace(
            nodes=SimpleNamespace(compliance_review=SimpleNamespace(enabled=False))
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
    context = json.loads(messages[0]["content"])
    assert context["current_user_message_has_priority"] is True
    assert context["background_context_must_not_override_current_request"] is True
    assert context["query_rewrite"] == "总结之前的 hello"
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



def test_agent_chat_stream_schedules_long_term_memory_after_success() -> None:
    queue = FakeShortTermQueue()
    updater = FakeLongTermMemoryUpdater()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=FakeRuntime(),
                short_term_queue=queue,
                long_term_memory_updater=updater,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    _wait_for_background(lambda: len(updater.turns) == 1)
    assert len(updater.turns) == 1
    assert updater.turns[0].user_id == "user-1"
    assert updater.turns[0].session_id == "abc"
    assert updater.turns[0].user_message == "hello"
    assert updater.turns[0].mentioned_at



def test_agent_chat_stream_schedules_recent_profile_memory_after_success() -> None:
    updater = FakeRecentProfileMemoryUpdater()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=FakeRuntime(),
                recent_profile_memory_updater=updater,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    _wait_for_background(lambda: len(updater.turns) == 1)
    assert len(updater.turns) == 1
    turn = updater.turns[0]
    assert turn.user_id == "user-1"
    assert turn.session_id == "abc"
    assert turn.user_message == "hello"
    assert turn.agent_output == "Hello"
    assert turn.source_turn_id.startswith("abc:")



def test_agent_chat_stream_continues_when_long_term_memory_update_fails() -> None:
    updater = FakeLongTermMemoryUpdater(fail=True)
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=FakeRuntime(),
                long_term_memory_updater=updater,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    _wait_for_background(lambda: len(updater.turns) == 1)
    assert len(updater.turns) == 1



def test_agent_chat_stream_continues_when_recent_profile_memory_update_fails() -> None:
    updater = FakeRecentProfileMemoryUpdater(fail=True)
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=FakeRuntime(),
                recent_profile_memory_updater=updater,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    _wait_for_background(lambda: len(updater.turns) == 1)
    assert len(updater.turns) == 1



def test_agent_chat_stream_schedules_experience_memory_after_success() -> None:
    experience = FakeExperienceLessonMemory()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    memory={"short_term": {"tool_output_line_limit": 4}},
                ),
                runtime=ToolRuntime(),
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    _wait_for_background(lambda: len(experience.turns) == 1)
    assert len(experience.turns) == 1
    turn = experience.turns[0]
    assert turn.user_id == "user-1"
    assert turn.session_id == "abc"
    assert turn.user_message == "hello"
    assert turn.agent_output == "Hello"
    assert turn.tool_calls == [
        {
            "name": "lookup",
            "input": '{"query": "orange"}',
            "output": "line 1\nline 2\n[... ...]\nline 4\nline 5",
        }
    ]
    assert turn.runtime_events[0]["event"] == "on_tool_start"
    assert turn.source_turn_id.startswith("abc:")



def test_agent_chat_stream_passes_recent_history_before_current_turn_to_experience() -> None:
    experience = FakeExperienceLessonMemory()
    queue = ContextQueue(
        recent=[
            {"turn_id": f"history-{index}", "user_message": f"user {index}"}
            for index in range(7)
        ]
    )
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                    memory={"experience": {"extraction_history_turns": 5}},
                ),
                runtime=FakeRuntime(),
                short_term_queue=queue,
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    _wait_for_background(lambda: len(experience.turns) == 1 and len(queue.turns) == 1)
    assert len(experience.turns) == 1
    assert [turn["turn_id"] for turn in experience.turns[0].recent_history] == [
        "history-2",
        "history-3",
        "history-4",
        "history-5",
        "history-6",
    ]
    assert queue.turns[0].user_message == "hello"
    assert all(turn.get("user_message") != "hello" for turn in experience.turns[0].recent_history)



def test_agent_chat_stream_records_safe_runtime_event_summaries() -> None:
    experience = FakeExperienceLessonMemory()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=LargeRuntimeEventRuntime(),
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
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
    experience = FakeExperienceLessonMemory()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=ToolErrorRecoveryRuntime(),
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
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
    experience = FakeExperienceLessonMemory()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=FailingRuntime(),
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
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
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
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
    notice_json = json.dumps("我正在从历史经验中寻找解决办法，找到后发起重试。")
    assert {"session_id": "abc", "content": "before"} in _event_payloads(response.text, "delta")
    assert f'"content":{notice_json}' in response.text
    assert {"session_id": "abc", "content": "fixed"} in _event_payloads(response.text, "delta")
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
    experience = FakeExperienceLessonMemory(fail=True)
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=FakeRuntime(),
                experience_lesson_memory=experience,
            )
        )
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
    )

    assert response.status_code == 200
    assert {"session_id": "abc", "content": "Hel"} in _event_payloads(response.text, "delta")
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    _wait_for_background(lambda: len(experience.turns) == 1)
    assert len(experience.turns) == 1



def test_agent_chat_stream_schedules_compression_after_snapshot() -> None:
    snapshot = [{"turn_id": "turn-1", "user_id": "user-1", "session_id": "abc"}]
    queue = FakeShortTermQueue(snapshot=snapshot)
    compressor = FakeMemoryCompressor()
    client = TestClient(create_app(agent=_agent_with_short_term(FakeRuntime(), queue, compressor)))

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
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
    client = TestClient(
        create_app(agent=_agent_with_context(runtime, queue, store, compressor))
    )

    response = client.post(
        "/v1/chat/stream",
        json={"session_id": "abc", "user_id": "user-1", "message": "hello", "source": "tui"},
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
