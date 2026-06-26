# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403

def test_create_scheduled_task_rejects_after_heartbeat_same_trace(monkeypatch) -> None:  # noqa: ANN001
    """Verify same trace cannot create a scheduled task after HEARTBEAT was written."""

    posted_payloads: list[dict[str, object]] = []

    def fake_post(agent_config: AgentConfig, payload: dict[str, object]) -> dict[str, object]:
        """Capture unexpected gateway writes for mutual-exclusion assertions."""

        posted_payloads.append(payload)
        return {"task_id": "task-1", "timezone": payload["timezone"]}

    clear_intents_for_tests()
    register_intent("trace-1", "heartbeat")
    monkeypatch.setattr("orange_agent.scheduled_task_tools._post_scheduled_task", fake_post)
    tools = build_scheduled_task_tools(
        AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="gpt-5.5",
            scheduled_tasks={"gateway_url": "http://gateway.test"},
        )
    )

    result = tools[0].invoke(
        {
            "task_content": "提醒我开会",
            "schedule_type": "once",
            "first_fire_at": "2026-06-13T16:00:00+08:00",
        },
        config={
            "configurable": {
                "user_id": "user-1",
                "session_id": "session-1",
                "timezone": "Asia/Shanghai",
                "trace_id": "trace-1",
            }
        },
    )

    assert "This turn already created a HEARTBEAT behavior" in result
    assert posted_payloads == []



def test_record_successful_turn_suppresses_explicit_memories_for_heartbeat() -> None:
    """Verify heartbeat tool success suppresses explicit long-term memories."""

    clear_intents_for_tests()
    register_intent("trace-heartbeat", "heartbeat")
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
        message="Check on this later.",
        source="tui",
        trace_id="trace-heartbeat",
    )

    async def run() -> None:
        """Record a heartbeat creation turn and allow long-term memory to run."""

        await _record_successful_turn(request, agent, "done", [], [])
        await asyncio.sleep(0)

    asyncio.run(run())

    assert len(updater.turns) == 1
    assert updater.turns[0].suppress_explicit_memories is True



def test_agent_chat_stream_skips_experience_memory_for_heartbeat_source() -> None:
    """Verify heartbeat-originated success turns do not launch lesson extraction."""

    experience = FakeExperienceLessonMemory()
    queue = ContextQueue()
    long_term_updater = FakeLongTermMemoryUpdater()
    recent_profile_updater = FakeRecentProfileMemoryUpdater()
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
            "source": "heartbeat",
        },
    )

    assert response.status_code == 200
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    assert queue.turns == []
    assert queue.recent_reads == []
    assert long_term_updater.turns == []
    assert recent_profile_updater.turns == []
    assert experience.turns == []



def test_agent_chat_stream_skips_experience_memory_for_heartbeat_message_prefix() -> None:
    """Verify HEARTBEAT-prefixed turns skip lessons even when source is not heartbeat."""

    experience = FakeExperienceLessonMemory()
    queue = ContextQueue()
    long_term_updater = FakeLongTermMemoryUpdater()
    recent_profile_updater = FakeRecentProfileMemoryUpdater()
    client = TestClient(
        create_app(
            agent=AgentHandle(
                config=AgentConfig(
                    provider_name="gpt1",
                    api_key="secret-key",
                    base_url="https://example.test/v1",
                    model="fake-model",
                ),
                runtime=RecordingRuntime(),
                short_term_queue=queue,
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
            "message": "   HEARTBEAT: check proactive behaviors",
            "source": "tui",
        },
    )

    assert response.status_code == 200
    assert {"session_id": "abc"} in _event_payloads(response.text, "done")
    assert queue.turns == []
    assert queue.recent_reads == []
    assert long_term_updater.turns == []
    assert recent_profile_updater.turns == []
    assert experience.turns == []



def test_agent_chat_stream_logs_wait_heartbeat_without_changing_success(caplog) -> None:  # noqa: ANN001
    client = TestClient(
        create_app(
            agent=_agent(
                SlowSuccessfulRuntime(),
                runtime={
                    "first_token_timeout_seconds": 0.2,
                    "response_timeout_seconds": 1,
                    "deepagents_wait_debug_interval_seconds": 0.01,
                },
            )
        )
    )

    with caplog.at_level(DEBUG, logger="orange_agent"):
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
    assert _event_payloads(response.text, "delta") == [{"session_id": "abc", "content": "ok"}]
    messages = [record.getMessage() for record in caplog.records]
    heartbeat_messages = [
        message for message in messages if "DeepAgents 仍在等待事件：" in message
    ]
    assert heartbeat_messages
    assert all("阶段=first_activity" in message for message in heartbeat_messages)
    assert all("已有响应片段=False" in message for message in heartbeat_messages)


