# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403
from orange_agent.middleware.hook_lifecycle import HookLifecycleMiddleware
from orange_agent.middleware.route_tool_policy import RouteToolPolicyMiddleware
from orange_agent.middleware.subagent_task_guard import SubAgentTaskGuardMiddleware
from orange_agent.middleware.tool_argument_validation import ToolArgumentValidationMiddleware
from orange_agent.middleware.workspace_write_guard import WorkspaceWriteGuardMiddleware

def test_bailian_chat_openai_bind_tools_preserves_builtin_and_converts_functions(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify Bailian built-ins pass through while ordinary tools become functions."""

    captured = {}

    def fake_bind(self, **kwargs):  # noqa: ANN001, ANN003, ANN202
        captured.update(kwargs)
        return kwargs

    def lookup(query: str) -> str:
        """Look up a short test string."""

        return query

    monkeypatch.setattr(BailianChatOpenAI, "bind", fake_bind)
    model = BailianChatOpenAI.model_construct()

    model.bind_tools([{"type": "web_extractor"}, lookup])

    assert captured["tools"][0] == {"type": "web_extractor"}
    assert captured["tools"][1]["type"] == "function"
    assert captured["tools"][1]["function"]["name"] == "lookup"


def _install_fake_quickjs(monkeypatch) -> None:  # noqa: ANN001
    """Install a fake langchain_quickjs module for default-on interpreter tests."""

    FakeCodeInterpreterMiddleware.created = []
    monkeypatch.setitem(
        sys.modules,
        "langchain_quickjs",
        type(
            "FakeLangChainQuickJS",
            (),
            {"CodeInterpreterMiddleware": FakeCodeInterpreterMiddleware},
        ),
    )


def _subagent_by_name(subagents, name: str):  # noqa: ANN001, ANN202
    """Return one DeepAgents subagent spec by name for focused assertions."""

    return next(subagent for subagent in subagents if subagent["name"] == name)



def test_build_agent_passes_reasoning_effort(monkeypatch) -> None:  # noqa: ANN001
    created_models = []
    registered_profiles = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_models.append(kwargs)

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "deepagents._models",
        type(
            "FailingDeepAgentsModels",
            (),
            {
                "resolve_model": staticmethod(
                    lambda model: (_ for _ in ()).throw(
                        AssertionError(f"unexpected provider inference for {model}")
                    )
                )
            },
        ),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        reasoning_effort="high",
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert agent.runtime["model"] is not None
    assert _tool_names(agent.runtime["tools"]) == [
        "ask_user",
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "code_interpreter",
        "send_session_mailbox_message",
    ]
    assert "定时任务路由" in agent.runtime["system_prompt"]
    assert "先用 execute/Shell 获取当前时间" in agent.runtime["system_prompt"]
    assert "不要问用户当前时间或当前日期" in agent.runtime["system_prompt"]
    assert "先计算出具体的带时区 first_fire_at" in agent.runtime["system_prompt"]
    assert 'recurrence_kind="hourly"' in agent.runtime["system_prompt"]
    assert '"interval_hours": N' in agent.runtime["system_prompt"]
    assert len(agent.runtime["middleware"]) == 9
    assert isinstance(agent.runtime["middleware"][0], ExecutionLoggingMiddleware)
    assert isinstance(agent.runtime["middleware"][1], RouteToolPolicyMiddleware)
    assert isinstance(agent.runtime["middleware"][2], SubAgentTaskGuardMiddleware)
    assert isinstance(agent.runtime["middleware"][3], HookLifecycleMiddleware)
    assert isinstance(agent.runtime["middleware"][4], WorkspaceWriteGuardMiddleware)
    assert isinstance(agent.runtime["middleware"][5], ToolArgumentValidationMiddleware)
    assert isinstance(agent.runtime["middleware"][6], ToolLoopGuardMiddleware)
    assert isinstance(agent.runtime["middleware"][7], DangerousExecuteApprovalMiddleware)
    assert agent.runtime["middleware"][7].workspace_dir is None
    assert agent.runtime["middleware"][7].workspace_manager is not None
    assert isinstance(agent.runtime["middleware"][8], FakeCodeInterpreterMiddleware)
    assert type(agent.runtime["middleware"][8]) is not FakeCodeInterpreterMiddleware
    assert FakeCodeInterpreterMiddleware.created[0]["tool_name"] == "eval"
    assert FakeCodeInterpreterMiddleware.created[0]["timeout"] == 5.0
    assert FakeCodeInterpreterMiddleware.created[0]["memory_limit"] == 67_108_864
    assert FakeCodeInterpreterMiddleware.created[0]["max_result_chars"] == 4_000
    assert FakeCodeInterpreterMiddleware.created[0]["max_ptc_calls"] == 64
    assert FakeCodeInterpreterMiddleware.created[0]["capture_console"]
    assert FakeCodeInterpreterMiddleware.created[0]["mode"] == "thread"
    ptc_tools = FakeCodeInterpreterMiddleware.created[0]["ptc"]
    assert all(isinstance(tool, str | BaseTool) for tool in ptc_tools)
    assert _tool_names(ptc_tools) == [
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "send_session_mailbox_message",
    ]
    assert created_models[0]["model"] == "gpt-5.5"
    assert created_models[0]["reasoning_effort"] == "high"
    assert len(registered_profiles) == 1
    profile_name, profile = registered_profiles[0][0]
    assert profile_name == "openai"
    assert "excluded_tools" not in profile.kwargs
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": True}
    assert "use_responses_api" not in created_models[0]
    assert "extra_body" not in created_models[0]


def test_build_agent_enables_bailian_responses_api_only_for_bailian_provider(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify Bailian provider builds the Responses API model while others do not."""

    created_models = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_models.append(kwargs)

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    gpt_config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
    )
    build_agent(gpt_config)
    assert "use_responses_api" not in created_models[0]
    assert "extra_body" not in created_models[0]

    created_models.clear()
    bailian_config = AgentConfig(
        provider_name="bailian",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="qwen3.7-max",
        skills={"paths": []},
    )
    build_agent(bailian_config)
    assert created_models[0]["use_responses_api"] is True
    assert created_models[0]["extra_body"] == {"enable_thinking": True}
    assert created_models[1]["model"] == "qwen3.7-max"
    assert created_models[1]["base_url"] == "https://example.test/v1"
    assert created_models[1]["use_responses_api"] is True
    assert created_models[1]["extra_body"] == {"enable_thinking": True}


def test_build_agent_registers_builtin_branch_task_without_definitions(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify default SubAgent registry registers the built-in branch task."""

    registered_profiles = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
    )

    agent = build_agent(config)

    subagents = agent.runtime["subagents"]
    assert [subagent["name"] for subagent in subagents] == ["branch_task"]
    branch_task = subagents[0]
    assert "isolated" in branch_task["description"]
    assert "simple chat" in branch_task["description"]
    assert _tool_names(branch_task["tools"]) == ["read_document", "code_interpreter"]
    assert branch_task["model"] == "gpt-5.5"
    assert branch_task["middleware"][0].run_limit == 12
    assert "skills" not in branch_task
    profile = registered_profiles[0][0][1]
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": True}


def test_build_agent_skips_builtin_branch_task_when_disabled(monkeypatch) -> None:  # noqa: ANN001
    """Verify branch_task_enabled=false keeps the sync SubAgent list empty."""

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        subagents={"branch_task_enabled": False},
    )

    agent = build_agent(config)

    assert agent.runtime["subagents"] == []


def test_build_agent_passes_empty_subagents_when_registry_disabled(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify explicit registry disable skips configured custom SubAgents."""

    registered_profiles = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        subagents={
            "enabled": False,
            "definitions": [
                {
                    "name": "document-reviewer",
                    "description": "Review documents.",
                    "system_prompt": "Review the document and report findings.",
                    "tools": ["read_document"],
                },
            ],
        },
    )

    agent = build_agent(config)

    assert agent.runtime["subagents"] == []
    profile = registered_profiles[0][0][1]
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": True}


def test_build_agent_passes_configured_subagents(monkeypatch) -> None:  # noqa: ANN001
    """Verify enabled SubAgent definitions are converted to DeepAgents specs."""

    registered_profiles = []
    resolved_models = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeResolvedModel:
        def __init__(self, model: str) -> None:
            """Store the resolved model spec and capture later bind calls."""

            self.model = model
            self.bind_calls = []

        def bind(self, **kwargs):  # noqa: ANN001
            """Record bind kwargs and return the captured payload."""

            self.bind_calls.append(kwargs)
            return kwargs

    class FakeStoreBackend:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": FakeStoreBackend}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "deepagents._models",
        type(
            "FakeDeepAgentsModels",
            (),
            {
                "resolve_model": staticmethod(
                    lambda model: resolved_models.append(FakeResolvedModel(model))
                    or resolved_models[-1]
                )
            },
        ),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="bailian",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": [Path("/tmp/shared-skills")]},
        subagents={
            "enabled": True,
            "definitions": [
                {
                    "name": "document-reviewer",
                    "description": "Review documents.",
                    "system_prompt": "Review the document and report findings.",
                    "tools": ["read_document", "memory_search"],
                    "model": None,
                },
                {
                    "name": "scheduler",
                    "description": "Schedule tasks.",
                    "system_prompt": "Prepare scheduled task requests.",
                    "tools": ["scheduled_tasks"],
                    "model": "openai:gpt-5.5",
                    "response_format": {"type": "json_object"},
                },
            ],
        },
        memory={"enabled": True, "search": {"enabled": True}},
        interpreter={"enabled": False},
    )

    fake_store = object()
    monkeypatch.setattr(
        "orange_agent.agent.MongoMemoryStore.from_config",
        lambda config: fake_store,
    )

    agent = build_agent(config)

    subagents = agent.runtime["subagents"]
    assert [subagent["name"] for subagent in subagents] == [
        "branch_task",
        "document-reviewer",
        "scheduler",
    ]
    branch_task = _subagent_by_name(subagents, "branch_task")
    assert isinstance(branch_task["model"], FakeChatOpenAI)
    assert branch_task["model"].kwargs["model"] == "gpt-5.5"
    assert branch_task["model"].kwargs["base_url"] == "https://example.test/v1"
    assert branch_task["model"].kwargs["use_responses_api"] is True
    assert branch_task["skills"] == ["/skills/shared-skills/"]
    assert branch_task["middleware"][0].run_limit == 12
    assert "write_document" not in _tool_names(branch_task["tools"])
    assert "send_session_mailbox_message" not in _tool_names(branch_task["tools"])
    assert _tool_names(branch_task["tools"]) == [
        "read_document",
        "memory_search",
        "read_short_term_memory_by_id",
        "recall_full_short_term_memory_by_id",
        "code_interpreter",
    ]
    document_reviewer = _subagent_by_name(subagents, "document-reviewer")
    assert document_reviewer["description"] == "Review documents."
    assert document_reviewer["system_prompt"] == "Review the document and report findings."
    assert _tool_names(document_reviewer["tools"]) == ["read_document", "memory_search"]
    assert isinstance(document_reviewer["model"], FakeChatOpenAI)
    assert document_reviewer["model"].kwargs["model"] == "gpt-5.5"
    assert document_reviewer["model"].kwargs["base_url"] == "https://example.test/v1"
    assert document_reviewer["model"].kwargs["use_responses_api"] is True
    assert document_reviewer["skills"] == ["/skills/shared-skills/"]
    scheduler = _subagent_by_name(subagents, "scheduler")
    assert _tool_names(scheduler["tools"]) == [
        "cancel_scheduled_task",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
    ]
    assert isinstance(scheduler["model"], FakeResolvedModel)
    assert scheduler["model"].model == "openai:gpt-5.5"
    assert scheduler["response_format"] == {"type": "json_object"}
    profile = registered_profiles[0][0][1]
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": True}
    assert len(resolved_models) == 1
    scheduler["model"].bind_tools([{"type": "web_extractor"}, lambda x: x])
    assert scheduler["model"].bind_calls[0]["tools"][0] == {"type": "web_extractor"}
    assert scheduler["model"].bind_calls[0]["tools"][1]["type"] == "function"


def test_build_agent_passes_configured_async_subagents(monkeypatch) -> None:  # noqa: ANN001
    """Verify enabled AsyncSubAgent definitions are converted to DeepAgents specs."""

    registered_profiles = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        async_subagents={
            "enabled": True,
            "definitions": [
                {
                    "name": "document-reviewer-async",
                    "description": "Review documents asynchronously.",
                    "graph_id": "document-reviewer-graph",
                    "url": "https://async-agent.example.invalid",
                    "headers": {"authorization": "Bearer test-token"},
                    "callback": {
                        "enabled": True,
                        "topic": "orange-claw.agent.async-subagent.completed",
                    },
                },
            ],
        },
    )

    agent = build_agent(config)

    async_subagents = [
        subagent for subagent in agent.runtime["subagents"] if "graph_id" in subagent
    ]
    assert len(async_subagents) == 1
    assert async_subagents[0]["name"] == "document-reviewer-async"
    assert async_subagents[0]["description"] == "Review documents asynchronously."
    assert async_subagents[0]["graph_id"] == "document-reviewer-graph"
    assert async_subagents[0]["url"] == "https://async-agent.example.invalid"
    assert async_subagents[0]["headers"] == {"authorization": "Bearer test-token"}
    assert async_subagents[0]["callback"] == {
        "enabled": True,
        "topic": "orange-claw.agent.async-subagent.completed",
    }
    profile = registered_profiles[0][0][1]
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": True}


def test_build_agent_keeps_non_bailian_subagent_model_as_string(monkeypatch) -> None:  # noqa: ANN001
    """Verify non-Bailian providers keep SubAgent model strings for DeepAgents resolution."""

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": [Path("/tmp/shared-skills")]},
        subagents={
            "enabled": True,
            "definitions": [
                {
                    "name": "scheduler",
                    "description": "Schedule tasks.",
                    "system_prompt": "Prepare scheduled task requests.",
                    "tools": ["scheduled_tasks"],
                    "model": "openai:gpt-5.5",
                },
            ],
        },
    )

    agent = build_agent(config)

    scheduler = _subagent_by_name(agent.runtime["subagents"], "scheduler")
    assert scheduler["model"] == "openai:gpt-5.5"


def test_build_agent_enables_general_purpose_profile_when_configured(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify the harness profile follows agent.subagents.general_purpose_enabled."""

    registered_profiles = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        subagents={"general_purpose_enabled": True},
    )

    build_agent(config)

    profile = registered_profiles[0][0][1]
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": True}


def test_build_agent_disables_general_purpose_profile_when_configured(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify explicit config can disable the default general-purpose profile."""

    registered_profiles = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            registered_profiles.append((args, kwargs))

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        subagents={"general_purpose_enabled": False},
    )

    build_agent(config)

    profile = registered_profiles[0][0][1]
    assert profile.kwargs["general_purpose_subagent"].kwargs == {"enabled": False}


def test_build_agent_rejects_unavailable_subagent_tools(monkeypatch) -> None:  # noqa: ANN001
    """Verify allowlists cannot reference tools absent from the built tool set."""

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        subagents={
            "enabled": True,
            "definitions": [
                {
                    "name": "document-reviewer",
                    "description": "Review documents.",
                    "system_prompt": "Review documents.",
                    "tools": ["memory_search"],
                },
            ],
        },
    )

    with pytest.raises(ValueError, match="unavailable tools: memory_search"):
        build_agent(config)



def test_build_agent_registers_tavily_tools_when_web_enabled(monkeypatch) -> None:  # noqa: ANN001
    created_models = []
    created_tavily_tools = []
    created_exa_tools = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_models.append(kwargs)

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    class FakeTavilySearch:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs
            created_tavily_tools.append(("search", kwargs))

    class FakeTavilyExtract:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs
            created_tavily_tools.append(("extract", kwargs))

    class FakeTavilyMap:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs
            created_tavily_tools.append(("map", kwargs))

    class FakeTavilyCrawl:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs
            created_tavily_tools.append(("crawl", kwargs))

    class FakeExaSearchResults:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs
            created_exa_tools.append(kwargs)

        def _run(self, **kwargs):  # noqa: ANN003, ANN202
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_tavily",
        type(
            "FakeLangChainTavily",
            (),
            {
                "TavilySearch": FakeTavilySearch,
                "TavilyExtract": FakeTavilyExtract,
                "TavilyMap": FakeTavilyMap,
                "TavilyCrawl": FakeTavilyCrawl,
            },
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_exa",
        type("FakeLangChainExa", (), {"ExaSearchResults": FakeExaSearchResults}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        web={
            "enabled": True,
            "provider": "tavily",
            "tavily_api_key": "tvly-test",
            "search_max_results": 8,
            "search_topic": "finance",
            "extract_depth": "advanced",
            "tavily_crawl_enabled": True,
            "tavily_map_enabled": True,
            "tavily_crawl_max_depth": 2,
            "tavily_crawl_max_breadth": 3,
            "tavily_crawl_limit": 4,
            "tavily_map_max_depth": 5,
            "tavily_map_max_breadth": 6,
            "tavily_map_limit": 7,
            "exa_enabled": True,
            "exa_api_key": "exa-test",
            "exa_max_results": 9,
        },
    )

    agent = build_agent(config)

    assert agent.runtime["model"] is not None
    assert agent.runtime["tools"][0] is ask_user
    assert agent.runtime["tools"][1] is report_progress
    assert _tool_names(agent.runtime["tools"][:5]) == [
        "ask_user",
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
    ]
    assert _tool_names(agent.runtime["tools"][5:]) == [
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "code_interpreter",
        "extract_page_images",
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
        "send_session_mailbox_message",
    ]
    assert agent.runtime["tools"][9] == {"type": "code_interpreter"}
    assert agent.runtime["tools"][10].name == "extract_page_images"
    assert isinstance(agent.runtime["tools"][11], FakeTavilySearch)
    assert isinstance(agent.runtime["tools"][12], FakeTavilyExtract)
    assert isinstance(agent.runtime["tools"][13], FakeTavilyMap)
    assert isinstance(agent.runtime["tools"][14], FakeTavilyCrawl)
    assert isinstance(agent.runtime["tools"][15], FakeExaSearchResults)
    assert agent.runtime["tools"][16].name == "send_session_mailbox_message"
    assert created_tavily_tools == [
        (
            "search",
            {
                "name": "tavily_search",
                "description": (
                    "Use when you do not know the URL and need to find web pages, news, "
                    "or reference material by keyword query."
                ),
                "tavily_api_key": "tvly-test",
                "max_results": 8,
                "topic": "finance",
            },
        ),
        (
            "extract",
            {
                "name": "tavily_extract",
                "description": (
                    "Use when you already have one or more specific URLs and need to "
                    "extract the page content."
                ),
                "tavily_api_key": "tvly-test",
                "extract_depth": "advanced",
            },
        ),
        (
            "map",
            {
                "name": "tavily_map_site",
                "description": (
                    "Use when you already have a site root URL and need to discover "
                    "the site's URL structure, directories, or documentation pages."
                ),
                "tavily_api_key": "tvly-test",
                "max_depth": 5,
                "max_breadth": 6,
                "limit": 7,
            },
        ),
        (
            "crawl",
            {
                "name": "tavily_crawl_site",
                "description": (
                    "Use when you already have a site root URL and need to read "
                    "content from multiple linked pages on that site."
                ),
                "tavily_api_key": "tvly-test",
                "max_depth": 2,
                "max_breadth": 3,
                "limit": 4,
                "extract_depth": "advanced",
            },
        ),
    ]
    assert created_exa_tools == [
        {
            "name": "exa_semantic_search",
            "description": (
                "Use for semantic search, deep research, or finding highly relevant "
                "articles and references when keyword search is not enough."
            ),
            "exa_api_key": "exa-test",
        }
    ]
    assert agent.runtime["tools"][15]._run(query="semantic query")["num_results"] == 9
    ptc_tools = FakeCodeInterpreterMiddleware.created[0]["ptc"]
    assert all(isinstance(tool, str | BaseTool) for tool in ptc_tools)
    assert _tool_names(ptc_tools) == [
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
        "send_session_mailbox_message",
    ]
    assert "execute" not in ptc_tools
    assert created_models[0]["model"] == "gpt-5.5"



def test_build_agent_registers_bailian_web_tools_when_web_enabled(monkeypatch) -> None:  # noqa: ANN001
    created_models = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            created_models.append(kwargs)

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="bailian",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        web={"enabled": True, "provider": "bailian"},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert _tool_names(agent.runtime["tools"]) == [
        "ask_user",
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "code_interpreter",
        "extract_page_images",
        "web_search",
        "web_extractor",
        "send_session_mailbox_message",
    ]
    assert agent.runtime["tools"][9] == {"type": "code_interpreter"}
    assert agent.runtime["tools"][10].name == "extract_page_images"
    assert agent.runtime["tools"][11] == {"type": "web_search"}
    assert agent.runtime["tools"][12] == {"type": "web_extractor"}
    assert agent.runtime["tools"][13].name == "send_session_mailbox_message"
    assert created_models[0]["use_responses_api"] is True
    assert created_models[0]["extra_body"] == {"enable_thinking": True}



@pytest.mark.asyncio
async def test_quickjs_middleware_filters_bailian_dict_tools_only_for_ptc(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify QuickJS PTC ignores model-side dict tools without hiding them from the model."""

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)
    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        web={"enabled": True, "provider": "bailian"},
        skills={"paths": []},
    )
    agent = build_agent(config)
    middleware = agent.runtime["middleware"][8]
    request = ModelRequest(
        model=SimpleNamespace(),
        messages=[HumanMessage(content="summarize this URL")],
        system_message=None,
        tools=agent.runtime["tools"],
    )
    handled_tools = []

    async def handler(next_request):  # noqa: ANN001
        handled_tools.extend(next_request.tools)
        return ModelResponse(result=[AIMessage(content="ok")])

    await middleware.awrap_model_call(request, handler)

    assert _tool_names(middleware.prepared_tools) == [
        "ask_user",
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "extract_page_images",
        "send_session_mailbox_message",
    ]
    assert _tool_names(handled_tools) == [
        "ask_user",
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "code_interpreter",
        "extract_page_images",
        "web_search",
        "web_extractor",
        "send_session_mailbox_message",
    ]



def test_build_agent_preserves_basetool_instances_in_quickjs_ptc(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    base_tool = FakeBaseTool()

    class FakeTavilySearch:
        def __new__(cls, **kwargs):  # noqa: ANN003
            base_tool.name = kwargs.get("name", base_tool.name)
            return base_tool

    class FakeTavilyExtract:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)

    class FakeUnusedTavilyTool:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_tavily",
        type(
            "FakeLangChainTavily",
            (),
                {
                    "TavilyCrawl": FakeUnusedTavilyTool,
                    "TavilySearch": FakeTavilySearch,
                    "TavilyExtract": FakeTavilyExtract,
                    "TavilyMap": FakeUnusedTavilyTool,
                },
            ),
        )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        web={
            "enabled": True,
            "provider": "tavily",
            "tavily_api_key": "tvly-test",
            "tavily_crawl_enabled": False,
            "tavily_map_enabled": False,
        },
        skills={"paths": []},
    )

    build_agent(config)

    ptc_tools = FakeCodeInterpreterMiddleware.created[0]["ptc"]
    assert all(isinstance(tool, str | BaseTool) for tool in ptc_tools)
    assert _tool_names(ptc_tools) == [
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "tavily_search",
        "tavily_extract",
        "send_session_mailbox_message",
    ]
    assert ptc_tools[8] is base_tool



def test_create_scheduled_task_tool_posts_identity_scoped_payload(monkeypatch) -> None:  # noqa: ANN001
    posted_payloads: list[dict[str, object]] = []

    def fake_post(agent_config: AgentConfig, payload: dict[str, object]) -> dict[str, object]:
        """Capture the gateway payload and return a minimal task response."""

        posted_payloads.append(payload)
        return {
            "task_id": "task-1",
            "first_fire_at": "2026-06-13T08:00:00Z",
            "next_fire_at": "2026-06-13T08:00:00Z",
            "timezone": payload["timezone"],
        }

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
            "task_content": "提醒我有面试",
            "schedule_type": "once",
            "first_fire_at": "2026-06-13T16:00:00+08:00",
        },
        config={
            "configurable": {
                "user_id": "user-1",
                "session_id": "session-1",
                "timezone": "Asia/Shanghai",
            }
        },
    )

    assert "task_id=task-1" in result
    assert "first_fire_at_local=2026-06-13 16:00 Asia/Shanghai" in result
    assert "next_fire_at_utc=2026-06-13T08:00:00Z" in result
    assert posted_payloads[0]["user_id"] == "user-1"
    assert posted_payloads[0]["source_session_id"] == "session-1"
    assert posted_payloads[0]["timezone"] == "Asia/Shanghai"
    assert posted_payloads[0]["created_by"] == "agent"
    assert posted_payloads[0]["task_content"] == "提醒我有面试"



def test_create_scheduled_task_tool_posts_hourly_recurrence_payload(monkeypatch) -> None:  # noqa: ANN001
    posted_payloads: list[dict[str, object]] = []

    def fake_post(agent_config: AgentConfig, payload: dict[str, object]) -> dict[str, object]:
        """Capture a recurring gateway payload and return a minimal task response."""

        posted_payloads.append(payload)
        return {
            "task_id": "task-hourly",
            "next_fire_at": "2026-06-13T08:00:00Z",
            "timezone": payload["timezone"],
        }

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
            "task_content": "喝水",
            "schedule_type": "recurring",
            "first_fire_at": "2026-06-13T16:00:00+08:00",
            "recurrence_kind": "hourly",
            "recurrence_rule": {"kind": "hourly", "interval_hours": 2},
        },
        config={
            "configurable": {
                "user_id": "user-1",
                "session_id": "session-1",
                "timezone": "Asia/Shanghai",
            }
        },
    )

    assert "task_id=task-hourly" in result
    assert posted_payloads[0]["schedule_type"] == "recurring"
    assert posted_payloads[0]["recurrence_kind"] == "hourly"
    assert posted_payloads[0]["recurrence_rule"] == {"kind": "hourly", "interval_hours": 2}


def test_create_scheduled_task_tool_coerces_stringified_recurrence_rule(monkeypatch) -> None:  # noqa: ANN001
    """Verify stringified JSON recurrence rules are normalized before posting."""

    posted_payloads: list[dict[str, object]] = []

    def fake_post(agent_config: AgentConfig, payload: dict[str, object]) -> dict[str, object]:
        """Capture a recurring gateway payload and return a minimal task response."""

        posted_payloads.append(payload)
        return {
            "task_id": "task-weekly",
            "next_fire_at": "2026-06-13T08:00:00Z",
            "timezone": payload["timezone"],
        }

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
            "task_content": "工作日晚9点半提醒我打车",
            "schedule_type": "recurring",
            "first_fire_at": "2026-06-13T16:00:00+08:00",
            "recurrence_kind": "weekly",
            "recurrence_rule": '{"days_of_week": [1, 2, 3, 4, 5], "hour": 21, "minute": 30}',
        },
        config={
            "configurable": {
                "user_id": "user-1",
                "session_id": "session-1",
                "timezone": "Asia/Shanghai",
            }
        },
    )

    assert "task_id=task-weekly" in result
    assert posted_payloads[0]["recurrence_rule"] == {
        "days_of_week": [1, 2, 3, 4, 5],
        "hour": 21,
        "minute": 30,
    }


def test_create_scheduled_task_gateway_failure_does_not_register_trace(monkeypatch) -> None:  # noqa: ANN001
    """Verify failed scheduled task creation does not block later heartbeat add."""

    def fake_post(agent_config: AgentConfig, payload: dict[str, object]) -> dict[str, object]:
        """Raise a gateway failure before registry state can be written."""

        raise RuntimeError("gateway down")

    clear_intents_for_tests()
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

    failed = tools[0].invoke(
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
                "trace_id": "trace-failed",
            }
        },
    )

    assert failed == "Scheduled task error: gateway down"
    assert current_intent("trace-failed") is None



def test_scheduled_task_tool_schema_describes_hourly_recurrence() -> None:
    def recurrence_kind_values(schema: dict[str, object]) -> list[str]:
        """Return recurrence kind enum values from the generated tool JSON schema."""

        field = schema["properties"]["recurrence_kind"]
        assert isinstance(field, dict)
        any_of = field.get("anyOf")
        assert isinstance(any_of, list)
        enum_schema = next(item for item in any_of if isinstance(item, dict) and "enum" in item)
        values = enum_schema["enum"]
        assert isinstance(values, list)
        return [str(value) for value in values]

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

    create_schema = tool_by_name["create_scheduled_task"].args_schema.model_json_schema()
    update_schema = tool_by_name["update_scheduled_task"].args_schema.model_json_schema()

    assert "hourly" in recurrence_kind_values(create_schema)
    assert "interval_hours" in create_schema["properties"]["recurrence_rule"]["description"]
    assert "hourly" in recurrence_kind_values(update_schema)
    assert "interval_hours" in update_schema["properties"]["recurrence_rule"]["description"]



def test_scheduled_task_tool_errors_are_user_readable(monkeypatch) -> None:  # noqa: ANN001
    def fake_request(*args, **kwargs) -> dict[str, object]:  # noqa: ANN002, ANN003
        """Raise a gateway-shaped tool error from the shared request helper."""

        raise RuntimeError("boom")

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

    result = tools[1].invoke(
        {},
        config={"configurable": {"user_id": "user-1"}},
    )

    assert result == "Scheduled task error: boom"


def _model_request(messages, **overrides) -> ModelRequest:  # noqa: ANN001, ANN003
    """Build a minimal ModelRequest for middleware tests."""

    values = {
        "model": SimpleNamespace(model_name="fake-model"),
        "messages": messages,
        "system_message": SystemMessage(content="Base system."),
        "tools": [SimpleNamespace(name="tavily_search"), SimpleNamespace(name="lookup")],
        "tool_choice": "auto",
        "runtime": SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "thread_id": "thread-1",
            }
        ),
    }
    values.update(overrides)
    return ModelRequest(**values)


def _web_call(name: str = "tavily_search") -> AIMessage:
    """Return an AI message containing one named tool call."""

    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": f"{name}-1"}],
    )


def _execute_call(command: str, tool_call_id: str = "execute-1") -> dict[str, object]:
    """Return an execute tool call dictionary for middleware tests."""

    return {"name": "execute", "args": {"command": command}, "id": tool_call_id}


def _workspace(tmp_path: Path) -> Path:
    """Return a test workspace directory."""

    workspace = tmp_path / "orange_workspace"
    workspace.mkdir()
    return workspace


def _user_workspace(tmp_path: Path, user_id: str = "user-1") -> Path:
    """Return a concrete per-user workspace directory for middleware tests."""

    workspace = tmp_path / "orange_workspace" / user_id
    workspace.mkdir(parents=True)
    return workspace


class FakeShellAudit(ShellAuditClient):
    """Test shell audit client that returns queued results or raises queued errors."""

    def __init__(self, *results: object) -> None:
        """Store fake audit outcomes and captured commands for assertions."""

        self.results = list(results)
        self.commands: list[str] = []

    @property
    def enabled(self) -> bool:
        """Return true so middleware exercises the audit path."""

        return True

    def audit(self, command: str, workspace_dir: Path) -> ShellAuditResult:
        """Return or raise the next queued audit result."""

        self.commands.append(command)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        assert isinstance(result, ShellAuditResult)
        return result



def test_build_agent_skips_tavily_tools_when_dependency_missing(
    monkeypatch,
    caplog,
) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if name == "langchain_tavily":
            raise ImportError("missing langchain_tavily")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "langchain_tavily", raising=False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        web={"enabled": True, "provider": "tavily", "tavily_api_key": "tvly-test"},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        agent = build_agent(config)

    assert _tool_names(agent.runtime["tools"]) == [
        "ask_user",
        "report_progress",
        "read_document",
        "write_document",
        "edit_document",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "code_interpreter",
        "extract_page_images",
        "send_session_mailbox_message",
    ]
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.web.disabled_missing_dependency")



def test_build_agent_skips_tavily_crawl_and_map_by_default(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    class FakeTool:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_tavily",
        type(
            "FakeLangChainTavily",
            (),
            {
                "TavilySearch": FakeTool,
                "TavilyExtract": FakeTool,
                "TavilyMap": FakeTool,
                "TavilyCrawl": FakeTool,
            },
        ),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        web={
            "enabled": True,
            "provider": "tavily",
            "tavily_api_key": "tvly-test",
        },
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert "tavily_search" in _tool_names(agent.runtime["tools"])
    assert "tavily_extract" in _tool_names(agent.runtime["tools"])
    assert "tavily_map_site" not in _tool_names(agent.runtime["tools"])
    assert "tavily_crawl_site" not in _tool_names(agent.runtime["tools"])



def test_build_agent_skips_exa_tool_when_dependency_missing(monkeypatch, caplog) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    class FakeTool:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.name = kwargs.get("name", type(self).__name__)
            self.kwargs = kwargs

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if name == "langchain_exa":
            raise ImportError("missing langchain_exa")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "langchain_exa", raising=False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_tavily",
        type(
            "FakeLangChainTavily",
            (),
            {
                "TavilySearch": FakeTool,
                "TavilyExtract": FakeTool,
                "TavilyMap": FakeTool,
                "TavilyCrawl": FakeTool,
            },
        ),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        web={
            "enabled": True,
            "provider": "tavily",
            "tavily_api_key": "tvly-test",
            "exa_enabled": True,
            "exa_api_key": "exa-test",
        },
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    with caplog.at_level(INFO, logger="orange_agent"):
        agent = build_agent(config)

    assert "exa_semantic_search" not in _tool_names(agent.runtime["tools"])
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.web.exa.disabled_missing_dependency")



def test_build_agent_skips_document_tools_when_disabled(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        documents={"enabled": False},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert _tool_names(agent.runtime["tools"]) == [
        "ask_user",
        "report_progress",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
        "code_interpreter",
        "send_session_mailbox_message",
    ]



def test_build_agent_omits_progress_tool_and_prompt_when_exposure_disabled(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        system_prompt="Base prompt.",
        expose_thinking=False,
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert agent.runtime["tools"][0] is ask_user
    assert report_progress not in agent.runtime["tools"]
    assert "ask_user 是澄清工具" in agent.runtime["system_prompt"]
    assert "无法理解用户的准确意图" in agent.runtime["system_prompt"]
    assert "必须先调用 ask_user 澄清" in agent.runtime["system_prompt"]
    assert "2-3 个可能方向" in agent.runtime["system_prompt"]
    assert "不要擅自执行工具、写文件、创建任务、搜索或修改记忆" in agent.runtime[
        "system_prompt"
    ]
    assert "公开计划/进度报告" not in agent.runtime["system_prompt"]
    description = convert_to_openai_tool(ask_user)["function"]["description"]
    assert "clarify missing information" in description
    assert "approval" in description
    assert "dangerous-operation confirmation" in description



def test_ask_user_interrupts_with_structured_payload(monkeypatch) -> None:  # noqa: ANN001
    captured_payloads = []

    def fake_interrupt(payload):  # noqa: ANN001
        captured_payloads.append(payload)
        return "A"

    monkeypatch.setattr("orange_agent.agent.interrupt", fake_interrupt)

    assert ask_user("Pick one", "choice", ["A", "B"]) == "A"
    assert captured_payloads == [
        {
            "kind": "choice",
            "message": "Pick one",
            "options": ["A", "B"],
            "tool": "ask_user",
        }
    ]



def test_ask_user_tool_description_frames_clarification_not_approval() -> None:
    """Verify the exported tool description keeps ask_user in clarification territory."""

    description = convert_to_openai_tool(ask_user)["function"]["description"]

    assert "clarify missing information" in description
    assert "approval" in description
    assert "dangerous-operation confirmation" in description



def test_build_agent_passes_persistence_to_deepagents(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeStoreBackend:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    fake_store = object()
    from langgraph.checkpoint.memory import InMemorySaver

    fake_checkpointer = InMemorySaver()
    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(
        "orange_agent.agent.MongoMemoryStore.from_config",
        lambda config: fake_store,
    )
    monkeypatch.setattr(
        "orange_agent.agent.PlainRedisCheckpointSaver.from_config",
        lambda config: fake_checkpointer,
    )
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": FakeStoreBackend}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        memory={
            "enabled": True,
            "source_path": "config/ORANGE-AGENT.md",
            "inspect": {"enabled": True},
        },
        checkpoint={"enabled": True},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert agent.memory_store is fake_store
    assert agent.checkpointer is fake_checkpointer
    assert agent.runtime["store"] is fake_store
    assert agent.runtime["backend"] is None
    assert agent.runtime["memory"] is None
    assert agent.runtime["checkpointer"] is fake_checkpointer
    assert "memory_search" in _tool_names(agent.runtime["tools"])
    assert "long_term_memory_manager" in _tool_names(agent.runtime["tools"])
    assert "query_rewrite" not in _tool_names(agent.runtime["tools"])
    assert "路径命名空间规则" in agent.runtime["system_prompt"]
    assert "orange_workspace 和沙箱 workspace" in agent.runtime["system_prompt"]
    assert "按用户隔离的任务工作区" in agent.runtime["system_prompt"]
    assert "不是记忆存储" in agent.runtime["system_prompt"]
    assert "attachment、deliverable 或 coding" in agent.runtime["system_prompt"]
    assert "MongoDB 内部记忆键" in agent.runtime["system_prompt"]
    assert "不是 workspace 路径" in agent.runtime["system_prompt"]
    assert "记忆检索路由" in agent.runtime["system_prompt"]
    assert "长期记忆检查路由" in agent.runtime["system_prompt"]
    assert "查看、列出、检查、审计、核对或枚举" in agent.runtime["system_prompt"]
    assert "不要暴露工具 JSON" in agent.runtime["system_prompt"]
    assert "query 改写" in agent.runtime["system_prompt"]
    assert "选择理由" in agent.runtime["system_prompt"]
    assert "未来自行触发" in agent.runtime["system_prompt"]
    assert "主动发起互动" in agent.runtime["system_prompt"]
    assert "edit_document 或 write_document" in agent.runtime["system_prompt"]
    assert "以后记得多和我互动" in agent.runtime["system_prompt"]
    assert agent.long_term_memory_updater is not None
    assert agent.recent_profile_memory_updater is not None



def test_build_agent_skips_memory_manager_when_inspect_disabled(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeStoreBackend:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr("orange_agent.agent.MongoMemoryStore.from_config", lambda config: object())
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": FakeStoreBackend}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        memory={"enabled": True, "inspect": {"enabled": False}},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert "memory_search" in _tool_names(agent.runtime["tools"])
    assert "long_term_memory_manager" not in _tool_names(agent.runtime["tools"])
    assert "长期记忆检查路由" not in agent.runtime["system_prompt"]



def test_build_agent_passes_sandbox_backend_to_deepagents(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    created_sandbox_configs = []
    fake_sandbox = object()
    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(
        "orange_agent.agent.OrangeSandboxBackend.from_config",
        lambda config: created_sandbox_configs.append(config) or fake_sandbox,
    )
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        sandbox={"enabled": True, "workspace_dir": tmp_path},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    backend = agent.runtime["backend"]
    assert callable(backend)
    assert backend(_runtime_for_user("user-1")) is fake_sandbox
    assert created_sandbox_configs[0].workspace_dir == tmp_path.resolve() / "user-1"



def test_build_agent_keeps_memory_out_of_filesystem_backend(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    fake_store = object()
    created_sandbox_configs = []
    fake_sandbox = object()
    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(
        "orange_agent.agent.MongoMemoryStore.from_config",
        lambda config: fake_store,
    )
    monkeypatch.setattr(
        "orange_agent.agent.OrangeSandboxBackend.from_config",
        lambda config: created_sandbox_configs.append(config) or fake_sandbox,
    )
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        memory={"enabled": True, "source_path": "config/ORANGE-AGENT.md"},
        sandbox={"enabled": True, "workspace_dir": tmp_path},
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    backend = agent.runtime["backend"]
    assert callable(backend)
    assert backend(_runtime_for_user("user-1")) is fake_sandbox
    assert created_sandbox_configs[0].workspace_dir == tmp_path.resolve() / "user-1"
    assert agent.runtime["store"] is fake_store
    assert agent.runtime["memory"] is None
    assert "路径命名空间规则" in agent.runtime["system_prompt"]
    assert "orange_workspace" in agent.runtime["system_prompt"]
    assert "/memories/..." in agent.runtime["system_prompt"]



def test_build_agent_keeps_skills_out_of_filesystem_backend(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    skill_root = tmp_path / "skills"

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        interpreter={"enabled": False},
        skills={"paths": [skill_root]},
    )

    agent = build_agent(config)

    assert agent.runtime["skills"] == ["/skills/skills/"]
    backend = agent.runtime["backend"]
    assert backend is not None
    assert type(backend).__name__ == "CompositeBackend"
    assert type(backend.default).__name__ == "StateBackend"
    assert set(backend.routes) == {"/skills/skills/"}
    assert str(skill_root) not in str(agent.runtime)



def test_build_agent_keeps_memory_and_skills_out_of_workspace_backend(
    monkeypatch,
    tmp_path,
) -> None:  # noqa: ANN001
    skill_one = tmp_path / "skill-one"
    skill_two = tmp_path / "skill-two"

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    fake_store = object()
    created_sandbox_configs = []
    fake_sandbox = object()
    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(
        "orange_agent.agent.MongoMemoryStore.from_config",
        lambda config: fake_store,
    )
    monkeypatch.setattr(
        "orange_agent.agent.OrangeSandboxBackend.from_config",
        lambda config: created_sandbox_configs.append(config) or fake_sandbox,
    )
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        memory={"enabled": True, "source_path": "config/ORANGE-AGENT.md"},
        sandbox={"enabled": True, "workspace_dir": tmp_path},
        interpreter={"enabled": False},
        skills={"paths": [skill_one, skill_two]},
    )

    agent = build_agent(config)

    assert agent.runtime["skills"] == ["/skills/skill-one/", "/skills/skill-two/"]
    backend = agent.runtime["backend"]
    assert callable(backend)
    resolved_backend = backend(_runtime_for_user("user-1"))
    assert type(resolved_backend).__name__ == "CompositeBackend"
    assert resolved_backend.default is fake_sandbox
    assert set(resolved_backend.routes) == {"/skills/skill-one/", "/skills/skill-two/"}
    assert created_sandbox_configs[0].workspace_dir == tmp_path.resolve() / "user-1"
    assert agent.runtime["store"] is fake_store
    assert agent.runtime["memory"] is None
    assert str(skill_one) not in str(agent.runtime)
    assert str(skill_two) not in str(agent.runtime)



def test_build_agent_omits_skills_when_paths_empty(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert agent.runtime["skills"] is None
    assert agent.runtime["backend"] is None


def test_build_agent_subagent_inherits_main_skills_and_model_when_omitted(
    monkeypatch,
) -> None:  # noqa: ANN001
    """Verify a subagent without explicit skills or model inherits the main agent settings."""

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    monkeypatch.setitem(
        sys.modules,
        "deepagents._models",
        type(
            "FakeDeepAgentsModels",
            (),
            {
                "resolve_model": staticmethod(lambda model: model),
            },
        ),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
        subagents={
            "enabled": True,
            "definitions": [
                {
                    "name": "inherit-all",
                    "description": "Inherit the main agent capabilities.",
                    "system_prompt": "Use the shared model and skills.",
                    "tools": ["read_document"],
                },
            ],
        },
    )

    agent = build_agent(config)

    subagent = _subagent_by_name(agent.runtime["subagents"], "inherit-all")
    assert subagent["model"] == "gpt-5.5"
    assert "skills" not in subagent


def test_build_agent_subagent_explicit_empty_skills_stays_empty(monkeypatch) -> None:  # noqa: ANN001
    """Verify an explicit empty skills list disables subagent skills loading."""

    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )
    _install_fake_quickjs(monkeypatch)

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": [Path("/tmp/shared-skills")]},
        subagents={
            "enabled": True,
            "definitions": [
                {
                    "name": "empty-skills",
                    "description": "Keep this subagent skills-free.",
                    "system_prompt": "Do not load skills.",
                    "tools": ["read_document"],
                    "skills": [],
                },
            ],
        },
    )

    agent = build_agent(config)

    subagent = _subagent_by_name(agent.runtime["subagents"], "empty-skills")
    assert subagent["skills"] == []



def test_build_agent_omits_interpreter_when_disabled(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        interpreter={"enabled": False},
        skills={"paths": []},
    )

    agent = build_agent(config)

    assert len(agent.runtime["middleware"]) == 8
    assert isinstance(agent.runtime["middleware"][0], ExecutionLoggingMiddleware)
    assert isinstance(agent.runtime["middleware"][1], RouteToolPolicyMiddleware)
    assert isinstance(agent.runtime["middleware"][2], SubAgentTaskGuardMiddleware)
    assert isinstance(agent.runtime["middleware"][3], HookLifecycleMiddleware)
    assert isinstance(agent.runtime["middleware"][4], WorkspaceWriteGuardMiddleware)
    assert isinstance(agent.runtime["middleware"][5], ToolArgumentValidationMiddleware)
    assert isinstance(agent.runtime["middleware"][6], ToolLoopGuardMiddleware)
    assert isinstance(agent.runtime["middleware"][7], DangerousExecuteApprovalMiddleware)
    assert agent.runtime["middleware"][7].workspace_dir is None
    assert agent.runtime["middleware"][7].workspace_manager is not None



def test_build_agent_reports_missing_interpreter_dependency(monkeypatch) -> None:  # noqa: ANN001
    class FakeChatOpenAI:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs

    class FakeDeepAgents:
        class HarnessProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        class GeneralPurposeSubagentProfile:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003
                self.kwargs = kwargs

        @staticmethod
        def register_harness_profile(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

        @staticmethod
        def create_deep_agent(**kwargs):  # noqa: ANN003, ANN205
            return kwargs

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if name == "langchain_quickjs":
            raise ImportError("missing langchain_quickjs")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("orange_agent.agent._OPENAI_HARNESS_PROFILE_REGISTERED", False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "langchain_quickjs", raising=False)
    monkeypatch.setitem(sys.modules, "deepagents", FakeDeepAgents)
    monkeypatch.setitem(
        sys.modules,
        "deepagents.backends.store",
        type("FakeStoreModule", (), {"StoreBackend": object}),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        type("FakeLangChainOpenAI", (), {"ChatOpenAI": FakeChatOpenAI}),
    )

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="gpt-5.5",
        skills={"paths": []},
    )

    with pytest.raises(RuntimeError, match="agent.interpreter.enabled is true"):
        build_agent(config)
