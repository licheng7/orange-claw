# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403

def test_chat_cancel_returns_not_found_for_inactive_session() -> None:
    client = TestClient(create_app(agent=_agent(RecordingRuntime())))

    response = client.post(
        "/v1/chat/cancel",
        json={"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_found",
        "session_id": "abc",
        "canceled_count": 0,
        "trace_id": "trace-1",
    }



def test_active_run_registry_cancels_only_matching_user_session() -> None:
    async def run_registry_checks() -> None:
        registry = ActiveRunRegistry()
        matching_1 = ActiveRunHandle(
            session_id="session-abc",
            user_id="user-1",
            trace_id="trace-1",
            event=asyncio.Event(),
        )
        matching_2 = ActiveRunHandle(
            session_id="session-abc",
            user_id="user-1",
            trace_id="trace-2",
            event=asyncio.Event(),
        )
        other_user = ActiveRunHandle(
            session_id="session-abc",
            user_id="user-2",
            trace_id="trace-3",
            event=asyncio.Event(),
        )
        other_session = ActiveRunHandle(
            session_id="session-other",
            user_id="user-1",
            trace_id="trace-4",
            event=asyncio.Event(),
        )
        for handle in (matching_1, matching_2, other_user, other_session):
            await registry.register(handle)

        wrong_user_count = await registry.cancel_session("user-2", "session-other")
        canceled_count = await registry.cancel_session("user-1", "session-abc")

        assert wrong_user_count == 0
        assert canceled_count == 2
        assert matching_1.is_canceled()
        assert matching_2.is_canceled()
        assert not other_user.is_canceled()
        assert not other_session.is_canceled()

    asyncio.run(run_registry_checks())



def test_active_run_registry_wrong_user_does_not_cancel_matching_session_id() -> None:
    async def run_registry_checks() -> None:
        registry = ActiveRunRegistry()
        handle = ActiveRunHandle(
            session_id="session-abc",
            user_id="user-1",
            trace_id="trace-1",
            event=asyncio.Event(),
        )
        await registry.register(handle)

        canceled_count = await registry.cancel_session("user-2", "session-abc")

        assert canceled_count == 0
        assert not handle.is_canceled()

    asyncio.run(run_registry_checks())


class RecordingCancelBus:
    """Cancel bus test double that records publish requests."""

    def __init__(self) -> None:
        """Initialize publish capture."""

        self.published: list[dict[str, object]] = []

    async def publish_cancel(self, request, *, trace_id: str) -> None:  # noqa: ANN001
        """Record the cancel publish request."""

        self.published.append(
            {
                "session_id": request.session_id,
                "user_id": request.user_id,
                "trace_id": request.trace_id,
                "effective_trace_id": trace_id,
            }
        )


class FailingCancelBus:
    """Cancel bus test double that raises on publish."""

    async def publish_cancel(self, request, *, trace_id: str) -> None:  # noqa: ANN001, ARG002
        """Raise a deterministic Redis publish failure."""

        raise RuntimeError("redis unavailable")


class StartupRecordingCancelBus:
    """Cancel bus test double that records lifecycle calls."""

    instances: list["StartupRecordingCancelBus"] = []

    def __init__(self, *, config, registry) -> None:  # noqa: ANN001
        """Store startup dependencies and initialize lifecycle counters."""

        self.config = config
        self.registry = registry
        self.started = 0
        self.stopped = 0
        self.__class__.instances.append(self)

    @classmethod
    def from_config(cls, *, config, registry):  # noqa: ANN001
        """Mirror RedisCancelBus construction only when config enables the bus."""

        if config is None or not config.cancel_bus.enabled:
            return None
        return cls(config=config, registry=registry)

    async def start(self) -> None:
        """Record startup without connecting to Redis."""

        self.started += 1

    async def stop(self) -> None:
        """Record shutdown without connecting to Redis."""

        self.stopped += 1


class StartupFailingCancelBus(StartupRecordingCancelBus):
    """Cancel bus test double that fails during startup."""

    async def start(self) -> None:
        """Raise a deterministic startup failure."""

        self.started += 1
        raise RuntimeError("redis unavailable")



def test_default_app_startup_resolves_config_and_starts_enabled_cancel_bus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify create_app() resolves YAML during startup before starting cancel bus."""

    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
api_keys:
  bailian:
    api_key: "secret-key"
    base_url: "https://example.test/v1"
    model: "fake-model"
agent:
  cancel_bus:
    enabled: true
    host: "redis.test"
    channel: "orange:test:cancel"
""",
        encoding="utf-8",
    )
    StartupRecordingCancelBus.instances = []
    monkeypatch.setattr(
        "orange_agent.service.app.RedisCancelBus",
        StartupRecordingCancelBus,
    )

    app = create_app(config_path=str(config_path))

    with TestClient(app):
        assert len(StartupRecordingCancelBus.instances) == 1
        bus = StartupRecordingCancelBus.instances[0]
        assert bus.config.cancel_bus.enabled
        assert bus.config.cancel_bus.host == "redis.test"
        assert bus.config.cancel_bus.channel == "orange:test:cancel"
        assert bus.started == 1
        assert app.state.config is bus.config

    assert bus.stopped == 1


def test_cancel_bus_start_failure_marks_agent_ready_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify optional cancel bus startup failures are visible in readiness."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        cancel_bus=AgentCancelBusConfig(enabled=True),
    )
    monkeypatch.setattr(
        "orange_agent.service.app.RedisCancelBus",
        StartupFailingCancelBus,
    )
    app = create_app(config=config)

    with TestClient(app) as client:
        payload = client.get("/ready").json()

    assert payload["status"] == "degraded"
    assert payload["components"]["cancel_bus"]["status"] == "degraded"



def test_startup_keeps_cancel_bus_disabled_without_connecting_redis() -> None:
    """Verify disabled cancel bus config leaves the listener unattached on startup."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        cancel_bus=AgentCancelBusConfig(enabled=False),
    )
    app = create_app(config=config)

    with TestClient(app):
        assert app.state.cancel_bus is None



def test_chat_cancel_publishes_redis_cancel_event_when_bus_enabled() -> None:
    app = create_app(agent=_agent(RecordingRuntime()))
    bus = RecordingCancelBus()
    app.state.cancel_bus = bus
    client = TestClient(app)

    response = client.post(
        "/v1/chat/cancel",
        json={"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
    )

    assert response.status_code == 200
    assert bus.published == [
        {
            "session_id": "abc",
            "user_id": "user-1",
            "trace_id": "trace-1",
            "effective_trace_id": "trace-1",
        }
    ]



def test_chat_cancel_publish_failure_keeps_local_cancel_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(agent=_agent(RecordingRuntime()))
    app.state.cancel_bus = FailingCancelBus()
    client = TestClient(app)

    with caplog.at_level("WARNING", logger="orange_agent"):
        response = client.post(
            "/v1/chat/cancel",
            json={"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "not_found"
    assert any(
        "agent.cancel_bus.publish_failed trace_id=trace-1" in record.getMessage()
        for record in caplog.records
    )



def test_redis_cancel_bus_received_event_cancels_matching_local_run() -> None:
    async def run_bus_check() -> None:
        registry = ActiveRunRegistry()
        handle = ActiveRunHandle(
            session_id="abc",
            user_id="user-1",
            trace_id="trace-local",
            event=asyncio.Event(),
        )
        await registry.register(handle)
        config = AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            cancel_bus=AgentCancelBusConfig(enabled=True),
        )
        bus = RedisCancelBus(config=config, registry=registry)

        await bus._handle_message(
            json.dumps(
                {
                    "session_id": "abc",
                    "user_id": "user-1",
                    "trace_id": "trace-remote",
                    "requested_at": "2026-01-01T00:00:00+00:00",
                }
            )
        )

        assert handle.is_canceled()

    asyncio.run(run_bus_check())



def test_cancel_bus_disabled_does_not_attach_listener() -> None:
    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
    )
    app = create_app(config=config)

    assert app.state.cancel_bus is None



def test_chat_cancel_active_stream_emits_canceled_and_skips_memory_writes() -> None:
    runtime = CancelableRuntime()
    queue = FakeShortTermQueue(snapshot=[{"turn_id": "turn-1"}])
    compressor = FakeMemoryCompressor()
    updater = FakeLongTermMemoryUpdater()
    experience = FakeExperienceLessonMemory()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            observability={"enabled": False},
        ),
        runtime=runtime,
        short_term_queue=queue,
        memory_compressor=compressor,
        long_term_memory_updater=updater,
        experience_lesson_memory=experience,
    )

    async def run_stream_and_cancel() -> tuple[int, list[tuple[str, dict[str, object]]]]:
        app = create_app(agent=agent)
        request = ChatStreamRequest(
            session_id="abc",
            user_id="user-1",
            trace_id="trace-1",
            message="hello",
            source="tui",
        )
        chunks: list[str] = []

        async def consume_stream() -> None:
            async for chunk in _agent_stream(request, app):
                chunks.append(chunk)

        stream_task = asyncio.create_task(consume_stream())
        assert await asyncio.to_thread(runtime.started.wait, 2)
        canceled_count = await app.state.active_runs.cancel_session("user-1", "abc")
        await asyncio.wait_for(stream_task, timeout=2)
        return canceled_count, _sse_events_with_trace("".join(chunks))

    canceled_count, events = asyncio.run(run_stream_and_cancel())

    assert canceled_count == 1
    assert events == [
        (
            "delta",
            {
                "session_id": "abc",
                "trace_id": "trace-1",
                "content": "partial",
            },
        ),
        ("canceled", {"session_id": "abc", "trace_id": "trace-1"}),
    ]
    assert runtime.closed
    assert queue.turns == []
    assert compressor.snapshots == []
    assert updater.turns == []
    assert experience.turns == []


def _agent_with_short_term(
    runtime_obj,  # noqa: ANN001
    queue,
    compressor=None,  # noqa: ANN001
    memory_store=None,  # noqa: ANN001
    **config_overrides,
) -> AgentHandle:
    config_values = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "observability": {"enabled": False},
        "memory": {"short_term": {"tool_output_line_limit": 4}},
        **config_overrides,
    }
    return AgentHandle(
        config=AgentConfig(**config_values),
        runtime=runtime_obj,
        short_term_queue=queue,
        memory_store=memory_store,
        memory_compressor=compressor,
    )


def _agent_with_context(
    runtime_obj,  # noqa: ANN001
    queue,
    memory_store=None,  # noqa: ANN001
    compressor=None,  # noqa: ANN001
    updater=None,  # noqa: ANN001
    memory_enabled: bool = False,
    expose_thinking: bool = True,
    **config_overrides,
) -> AgentHandle:
    """Build an agent handle with graph-context dependencies for service tests."""

    return AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            observability={"enabled": False},
            expose_thinking=expose_thinking,
            memory={
                "enabled": memory_enabled,
                "namespace_prefix": "orange-agent",
                "short_term": {
                    "tool_output_line_limit": 4,
                }
            },
            **config_overrides,
        ),
        runtime=runtime_obj,
        short_term_queue=queue,
        memory_store=memory_store,
        memory_compressor=compressor,
        long_term_memory_updater=updater,
    )


def _tool_names(tools) -> list[str]:  # noqa: ANN001
    """Return readable names for function and object tools in build_agent assertions."""

    names = []
    for tool in tools:
        if isinstance(tool, str):
            names.append(tool)
        elif isinstance(tool, dict):
            names.append(tool.get("name", tool.get("type", type(tool).__name__)))
        else:
            names.append(getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__)))
    return names


def _runtime_for_user(user_id: str = "user-1") -> SimpleNamespace:
    """Build a minimal DeepAgents runtime object with request user context."""

    return SimpleNamespace(context={"user_id": user_id})


class FakeCodeInterpreterMiddleware:
    """Capture QuickJS middleware constructor arguments in build_agent tests."""

    created: list[dict[str, object]] = []

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        self.kwargs = kwargs
        self.created.append(kwargs)

    async def awrap_model_call(self, request, handler):  # noqa: ANN001
        """Prepare PTC before delegating to the supplied async model handler."""

        self._prepare_for_call(request)
        return await handler(request)

    def _prepare_for_call(self, request) -> str:  # noqa: ANN001
        """Record tools that the QuickJS PTC preparation step can inspect."""

        self.prepared_tools = list(getattr(request, "tools", []) or [])
        if any(isinstance(tool, dict) for tool in self.prepared_tools):
            raise AttributeError("'dict' object has no attribute 'name'")
        return "prompt"


class FakeBaseTool(BaseTool):
    """Concrete BaseTool used to verify QuickJS PTC object preservation."""

    name: str = "tavily_search"
    description: str = "fake search"

    def _run(self, *args, **kwargs) -> str:  # noqa: ANN002, ANN003
        return "ok"


class FakeQuickJSBase:
    """Fake QuickJS base class for diagnostic boundary tests."""

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        self.kwargs = kwargs
        self._ptc_tools_by_thread = {}

    async def abefore_agent(self, state, runtime):  # noqa: ANN001
        return {"restored": True}

    async def awrap_model_call(self, request, handler):  # noqa: ANN001
        self._prepare_for_call(request)
        return await handler(request)

    def _prepare_for_call(self, request) -> str:  # noqa: ARG002, ANN001
        self._ptc_tools_by_thread = {
            "thread-1": tuple(getattr(request, "tools", []) or [])
        }
        return "prompt"

    async def aafter_agent(self, state, runtime):  # noqa: ARG002, ANN001
        return {"_quickjs_snapshot_payload": b"snapshot"}



def test_scheduled_task_tools_list_update_and_cancel_with_runtime_identity(
    monkeypatch,
) -> None:  # noqa: ANN001
    requests: list[dict[str, object]] = []

    def fake_request(
        agent_config: AgentConfig,
        method: str,
        url: str,
        *,
        params: dict[str, object] | None = None,
        json: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Capture gateway request metadata and return route-specific responses."""

        requests.append({"method": method, "url": url, "params": params, "json": json})
        if method == "GET":
            return {
                "tasks": [
                    {
                        "task_id": "task-1",
                        "task_content": "喝水",
                        "status": "active",
                        "next_fire_at": "2026-06-13T08:00:00Z",
                        "timezone": "Asia/Shanghai",
                        "schedule_type": "once",
                    }
                ]
            }
        if method == "PATCH":
            return {
                "task_id": "task-1",
                "status": "active",
                "next_fire_at": "2026-06-13T09:00:00Z",
                "timezone": "Asia/Shanghai",
            }
        return {"task_id": "task-1", "status": "canceled", "user_id": "user-1"}

    monkeypatch.setattr("orange_agent.scheduled_task_tools._request_scheduled_task", fake_request)
    tools = build_scheduled_task_tools(
        AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="gpt-5.5",
            scheduled_tasks={"gateway_url": "http://gateway.test"},
        )
    )
    tool_by_name = {tool.name: tool for tool in tools}
    runtime_config = {
        "configurable": {
            "user_id": "user-1",
            "session_id": "session-1",
            "timezone": "Asia/Shanghai",
        }
    }

    list_result = tool_by_name["list_scheduled_tasks"].invoke(
        {"status": "active"},
        config=runtime_config,
    )
    update_result = tool_by_name["update_scheduled_task"].invoke(
        {
            "task_id": "task-1",
            "task_content": "喝水两杯",
            "expected_next_fire_at": "2026-06-13T08:00:00Z",
            "expected_task_content": "喝水",
            "first_fire_at": "2026-06-13T17:00:00+08:00",
            "recurrence_kind": "hourly",
            "recurrence_rule": {"kind": "hourly", "interval_hours": 2},
        },
        config=runtime_config,
    )
    cancel_result = tool_by_name["cancel_scheduled_task"].invoke(
        {
            "task_id": "task-1",
            "expected_next_fire_at": "2026-06-13T09:00:00Z",
            "expected_task_content": "喝水两杯",
        },
        config=runtime_config,
    )

    assert "task_id=task-1" in list_result
    assert "next_fire_at_local=2026-06-13 16:00 Asia/Shanghai" in list_result
    assert "next_fire_at_utc=2026-06-13T08:00:00Z" in list_result
    assert "定时任务已更新" in update_result
    assert "定时任务已取消" in cancel_result
    assert requests[0]["method"] == "GET"
    assert requests[0]["params"] == {"user_id": "user-1", "status": "active"}
    assert requests[1]["method"] == "PATCH"
    assert requests[1]["params"] == {
        "user_id": "user-1",
        "expected_next_fire_at": "2026-06-13T08:00:00+00:00",
        "expected_task_content": "喝水",
    }
    assert requests[1]["json"] == {
        "task_content": "喝水两杯",
        "first_fire_at": "2026-06-13T17:00:00+08:00",
        "recurrence_kind": "hourly",
        "recurrence_rule": {"kind": "hourly", "interval_hours": 2},
    }
    assert requests[2]["method"] == "DELETE"
    assert requests[2]["params"] == {
        "user_id": "user-1",
        "expected_next_fire_at": "2026-06-13T09:00:00+00:00",
        "expected_task_content": "喝水两杯",
    }
