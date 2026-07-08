# ruff: noqa: I001,F403,F405
import asyncio

from tests.agent_fakes import *  # noqa: F403
from orange_agent.cancellation import AgentRunCanceled
from orange_agent.config import AgentHooksConfig
from orange_agent.hooks import BEFORE_FINAL_ANSWER, HookContext, build_default_hook_runner
from orange_agent.middleware.hook_lifecycle import HookLifecycleMiddleware
from orange_agent.middleware.legacy import _is_execute_approval
from orange_agent.middleware.workspace_write_guard import (
    WORKSPACE_TOOL_GUARD_MESSAGE,
    WorkspaceWriteGuardMiddleware,
)
from orange_agent.middleware.route_tool_policy import RouteToolPolicyMiddleware
from orange_agent.middleware.subagent_task_guard import (
    TASK_GUARD_BLOCK_MESSAGE,
    SubAgentTaskGuardMiddleware,
)

@pytest.mark.parametrize("command", ["echo ok", "ls /"])
def test_shell_danger_classifier_allows_low_risk_commands(command: str) -> None:
    assert classify_dangerous_shell_command(command) is None


@pytest.mark.parametrize(
    ("command", "reason_part"),
    [
        ("rm file", "删除"),
        ("echo x > file", "重定向"),
        ("mv a b", "移动"),
        ("chmod -R 777 .", "权限"),
        ("find . -delete", "find -delete"),
        ("git clean -fd", "git clean"),
    ],
)

def test_shell_danger_classifier_flags_risky_commands(
    command: str,
    reason_part: str,
) -> None:
    match = classify_dangerous_shell_command(command)

    assert match is not None
    assert reason_part in match.reason
    assert match.action == "approval_required"


def test_before_final_answer_blocks_timed_reminder_without_scheduled_tool() -> None:
    """Timed reminder answers must be backed by an actual scheduled-task tool call."""

    runner = build_default_hook_runner(AgentHooksConfig())

    result = runner.run(
        HookContext(
            event=BEFORE_FINAL_ANSWER,
            payload={
                "message": "一分钟后提醒我喝水",
                "answer": "已为你设置好一分钟后喝水提醒。",
                "tool_calls": [],
            },
        )
    )

    assert not result.allow
    assert result.reason == "scheduled_task_tool_missing"
    assert "没有成功调用定时任务工具" in result.message


def test_before_final_answer_allows_timed_reminder_with_scheduled_tool() -> None:
    """Timed reminder answers can pass after a scheduled-task tool invocation."""

    runner = build_default_hook_runner(AgentHooksConfig())

    result = runner.run(
        HookContext(
            event=BEFORE_FINAL_ANSWER,
            payload={
                "message": "一分钟后提醒我喝水",
                "answer": "已为你设置好一分钟后喝水提醒。",
                "tool_calls": [{"name": "create_scheduled_task"}],
            },
        )
    )

    assert result.allow


@pytest.mark.parametrize(
    "command",
    [
        "echo x > file",
        "mv file renamed",
        "chmod 600 file",
        "curl https://example.test/file -o file",
        "wget https://example.test/file",
    ],
)

def test_shell_danger_classifier_allows_workspace_targets(
    tmp_path: Path,
    command: str,
) -> None:
    """Workspace-local non-delete filesystem mutations do not require approval."""

    assert classify_dangerous_shell_command(command, _user_workspace(tmp_path)) is None


@pytest.mark.parametrize(
    "command",
    [
        "rm file",
        "rm /tmp/file",
        'rm -f "/tmp/file"',
        "rm -rf /orange_workspace/baidu-clone /orange_workspace/baidu-clone-v2",
        "rmdir empty_dir",
        'bash -c \'rm "/tmp/file"\'',
        "find . -delete",
        "find . -exec rm -f {} \\;",
        "git clean -fd",
    ],
)

def test_shell_danger_classifier_requires_approval_for_workspace_deletes(
    tmp_path: Path,
    command: str,
) -> None:
    """Workspace-local rm/rmdir deletes require explicit human approval."""

    match = classify_dangerous_shell_command(command, _user_workspace(tmp_path))

    assert match is not None
    if "/tmp/" in command or "../" in command:
        assert match.action == "blocked"
    else:
        assert match.action == "approval_required"
        assert any(part in match.reason for part in ("删除", "git clean"))


@pytest.mark.parametrize(
    "command",
    [
        "rmdir ../outside",
        "rm ../outside.txt",
        "echo x > ../outside.txt",
        "cat /tmp/file",
        "cat orange_workspace/user-2/file",
        "curl https://example.test/file -o /tmp/file",
        "wget https://example.test/file -O ../file",
        "sudo rm /tmp/file",
    ],
)

def test_shell_danger_classifier_blocks_unsafe_delete_forms(
    tmp_path: Path,
    command: str,
) -> None:
    """Outside-workspace paths are blocked by the workspace boundary."""

    match = classify_dangerous_shell_command(command, _user_workspace(tmp_path))

    assert match is not None
    assert match.action == "blocked"


@pytest.mark.parametrize(
    "command",
    [
        "rm ../outside.txt",
        "rm /tmp/outside.txt",
        "chmod /etc/passwd",
        "bash -c 'rm ../outside.txt'",
        "bash -c 'rm /tmp/outside.txt'",
    ],
)

def test_shell_danger_classifier_blocks_outside_workspace_targets(
    tmp_path: Path,
    command: str,
) -> None:
    """Clearly outside-workspace high-risk commands are rejected without approval."""

    match = classify_dangerous_shell_command(command, _user_workspace(tmp_path))

    assert match is not None
    assert match.action == "blocked"
    assert "超出当前用户 workspace" in match.reason


@pytest.mark.parametrize(
    "command",
    [
        "python script.py",
        "python3 script.py",
        "python3 /orange_workspace/script.py",
        "deno run script.ts",
    ],
)

def test_review_execute_command_allows_safe_script_fast_lane(
    tmp_path: Path,
    command: str,
) -> None:
    """Workspace-local single-script commands bypass shell audit and approval."""

    audit = FakeShellAudit(ShellAuditResult(False, "should not be called"))

    result = review_execute_command(command, _user_workspace(tmp_path), audit)

    assert result.action == "allow"
    assert result.category == "allow_fast_script"
    assert audit.commands == []


@pytest.mark.parametrize(
    "command",
    [
        "python3 -c 'print(1)'",
        "python3 script.py && rm x",
        "deno run ../script.ts",
    ],
)

def test_review_execute_command_rejects_unsafe_script_fast_lane_shapes(
    tmp_path: Path,
    command: str,
) -> None:
    """Only strict single-script forms are eligible for the fast lane."""

    result = review_execute_command(command, _user_workspace(tmp_path))

    assert result.category != "allow_fast_script"
    if "../" in command:
        assert result.action == "blocked"


@pytest.mark.parametrize(
    "command",
    [
        "python -c 'print(1)'",
        "python3 -c 'print(1)'",
        "node -e 'console.log(1)'",
        "perl -e 'print 1'",
        "ruby -e 'puts 1'",
    ],
)

def test_review_execute_command_requires_approval_for_inline_interpreters(
    tmp_path: Path,
    command: str,
) -> None:
    """Inline interpreter code must stay on the approval path."""

    result = review_execute_command(command, _user_workspace(tmp_path))

    assert result.action == "approval_required"
    assert result.category == "approval_required"



def test_review_execute_command_can_disable_safe_script_fast_lane(tmp_path: Path) -> None:
    """Disabling the fast lane sends script commands through the normal allow path."""

    result = review_execute_command(
        "python script.py",
        _user_workspace(tmp_path),
        sandbox_config=AgentSandboxConfig(safe_script_fast_lane_enabled=False),
    )

    assert result.action == "allow"
    assert result.category == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "ls",
        "cat file.txt",
        "rg pattern .",
        "date",
        "mkdir -p reports",
        "pytest tests",
        "python -m pytest tests/test_agent_service.py",
        "npm run build",
    ],
)

def test_review_execute_command_allows_safe_shell_allowlist(
    tmp_path: Path,
    command: str,
) -> None:
    """Low-risk allowlisted shell commands skip shell audit inside the workspace."""

    audit = FakeShellAudit(ShellAuditResult(False, "should not be called"))

    result = review_execute_command(command, _user_workspace(tmp_path), audit)

    assert result.action == "allow"
    assert result.category == "allow_safe_shell"
    assert audit.commands == []


@pytest.mark.parametrize(
    "command",
    [
        "echo alias > agent_config.md",
        "mkdir -p notes",
        "python script.py",
    ],
)
def test_review_execute_command_requires_approval_for_workspace_writes_when_mode_none(
    tmp_path: Path,
    command: str,
) -> None:
    """Non-workspace turns ask before persisting files or running workspace tasks."""

    result = review_execute_command(
        command,
        _user_workspace(tmp_path),
        workspace_mode="none",
    )

    assert result.action == "approval_required"
    assert result.category == "blocked_workspace_mode"
    assert "workspace_mode=none" in result.reason


def test_review_execute_command_treats_legacy_memory_only_as_mode_none(
    tmp_path: Path,
) -> None:
    """The removed memory-only mode no longer has special execute semantics."""

    result = review_execute_command(
        "echo alias > agent_config.md",
        _user_workspace(tmp_path),
        workspace_mode="memory_only",
    )

    assert result.action == "approval_required"
    assert result.category == "blocked_workspace_mode"
    assert "workspace_mode=none" in result.reason


def test_review_execute_command_allows_workspace_writes_when_mode_coding(
    tmp_path: Path,
) -> None:
    """Coding turns continue through the original execute review rules."""

    result = review_execute_command(
        "echo alias > agent_config.md",
        _user_workspace(tmp_path),
        workspace_mode="coding",
    )

    assert result.action == "allow"


def test_review_execute_command_uses_cached_workspace_write_approval(
    tmp_path: Path,
) -> None:
    """Cached one-turn workspace approval bypasses mode-none write blocking."""

    result = review_execute_command(
        "rm stale.txt",
        _user_workspace(tmp_path),
        workspace_mode="none",
        workspace_write_approved=True,
    )

    assert result.action == "allow"



def test_review_execute_command_does_not_allow_empty_safe_shell_allowlist(
    tmp_path: Path,
) -> None:
    """An empty allowlist disables automatic shell allowlisting."""

    result = review_execute_command(
        "ls",
        _user_workspace(tmp_path),
        sandbox_config=AgentSandboxConfig(safe_shell_command_allowlist=[]),
    )

    assert result.category != "allow_safe_shell"


@pytest.mark.parametrize(
    "command",
    [
        "cat ../secret.txt",
        "ls /tmp",
        "cat file.txt | head",
        "echo x > file.txt",
        "pytest ../tests",
    ],
)

def test_review_execute_command_does_not_allow_unsafe_safe_shell_forms(
    tmp_path: Path,
    command: str,
) -> None:
    """Allowlisted commands still reject shell escapes, external paths, and writes."""

    result = review_execute_command(command, _user_workspace(tmp_path))

    assert result.category != "allow_safe_shell"
    assert result.action in {"approval_required", "blocked", "allow"}
    if ".." in command or "/tmp" in command:
        assert result.action == "blocked"


@pytest.mark.parametrize(
    ("answer", "approved"),
    [
        ("approve", True),
        ("reject", False),
        ("1", True),
        ("2", False),
        ("", False),
        ("   ", False),
        ("3", False),
        ("yes", True),
        ("no", False),
    ],
)
def test_execute_approval_parser_handles_explicit_choices(answer: str, approved: bool) -> None:
    """Map interrupt replies through the explicit approval parser only."""

    assert _is_execute_approval(answer) is approved



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_allows_safe_execute_without_interrupt(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    response = AIMessage(content="", tool_calls=[_execute_call("echo ok")])
    interrupts = []

    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload),
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return response

    result = await middleware.awrap_model_call(request, handler)

    assert result is response
    assert interrupts == []



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_blocks_missing_user_id(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Middleware fails closed when no runtime user_id can identify a user workspace."""

    from orange_agent.workspace import UserWorkspaceManager

    middleware = DangerousExecuteApprovalMiddleware(
        workspace_manager=UserWorkspaceManager(tmp_path / "orange_workspace")
    )
    request = _model_request([HumanMessage(content="run")], runtime=SimpleNamespace(context={}))
    ai_message = AIMessage(content="", tool_calls=[_execute_call("echo ok")])
    interrupts = []
    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload),
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert interrupts == []
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.status == "error"
    assert DANGEROUS_EXECUTE_WORKSPACE_ESCAPE in str(rejection.content)
    assert "user_id" in str(rejection.content)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_uses_runtime_user_workspace(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Middleware resolves execute paths against workspace_dir/<user_id>."""

    from orange_agent.workspace import UserWorkspaceManager

    middleware = DangerousExecuteApprovalMiddleware(
        workspace_manager=UserWorkspaceManager(tmp_path / "orange_workspace")
    )
    request = _model_request(
        [HumanMessage(content="run")],
        runtime=SimpleNamespace(context={"user_id": "user-1", "workspace_mode": "coding"}),
    )
    ai_message = AIMessage(content="", tool_calls=[_execute_call("echo x > file")])
    interrupts = []
    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload),
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert result is ai_message
    assert interrupts == []
    assert (tmp_path / "orange_workspace" / "user-1").is_dir()


@pytest.mark.asyncio
async def test_dangerous_execute_middleware_confirms_workspace_write_when_mode_none(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Runtime workspace_mode=none asks once before allowing workspace writes."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    runtime = SimpleNamespace(context={"workspace_mode": "none"})
    request = _model_request(
        [HumanMessage(content="run")],
        runtime=runtime,
    )
    ai_message = AIMessage(
        content="",
        tool_calls=[
            _execute_call("echo alias > agent_config.md", "execute-1"),
            _execute_call("mkdir -p notes", "execute-2"),
        ],
    )
    interrupts = []

    def approve(payload):  # noqa: ANN001
        interrupts.append(payload)
        return "approve"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", approve)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert result is ai_message
    assert len(interrupts) == 1
    assert "orange_workspace 执行增删改" in interrupts[0]["message"]
    assert runtime.context["orange_workspace_write_approval"] == "approved"


@pytest.mark.asyncio
async def test_dangerous_execute_middleware_reuses_rejected_workspace_write_state(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Rejected mode-none workspace authorization blocks later writes without re-asking."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    runtime = SimpleNamespace(context={"workspace_mode": "none"})
    request = _model_request(
        [HumanMessage(content="run")],
        runtime=runtime,
    )
    ai_message = AIMessage(
        content="",
        tool_calls=[
            _execute_call("echo alias > agent_config.md", "execute-1"),
            _execute_call("mkdir -p notes", "execute-2"),
        ],
    )
    interrupts = []

    def reject(payload):  # noqa: ANN001
        interrupts.append(payload)
        return "reject"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", reject)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert len(interrupts) == 1
    assert runtime.context["orange_workspace_write_approval"] == "rejected"
    rejections = result.result[1:]
    assert len(rejections) == 2
    assert all(isinstance(rejection, ToolMessage) for rejection in rejections)
    assert all(
        DANGEROUS_EXECUTE_WORKSPACE_POLICY in str(rejection.content)
        for rejection in rejections
    )



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_preserves_approved_execute(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    response = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])
    interrupts = []

    def approve(payload):  # noqa: ANN001
        interrupts.append(payload)
        return "approve"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", approve)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return response

    result = await middleware.awrap_model_call(request, handler)

    assert result is response
    assert interrupts[0]["kind"] == "choice"
    assert interrupts[0]["options"] == ["approve", "reject"]
    assert "kill 12345" in interrupts[0]["message"]


@pytest.mark.asyncio
async def test_dangerous_execute_middleware_accepts_numeric_choice_one(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Numeric reply 1 should map to approve."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    response = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])
    prompts = []

    def answer(payload):  # noqa: ANN001
        prompts.append(payload)
        return "1"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", answer)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return response

    result = await middleware.awrap_model_call(request, handler)

    assert result is response
    assert len(prompts) == 1


@pytest.mark.asyncio
async def test_dangerous_execute_middleware_rejects_numeric_choice_two(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Numeric reply 2 should cancel the current run."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])
    prompts = []

    def answer(payload):  # noqa: ANN001
        prompts.append(payload)
        return "2"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", answer)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    with pytest.raises(AgentRunCanceled) as excinfo:
        await middleware.awrap_model_call(request, handler)

    assert len(prompts) == 1
    assert DANGEROUS_EXECUTE_REJECTION in str(excinfo.value)
    assert "kill 12345" in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_reply", ["", "   ", "3", "no"])
async def test_dangerous_execute_middleware_rejects_blank_or_invalid_interrupt_reply(
    monkeypatch,
    tmp_path: Path,
    interrupt_reply: str,
) -> None:  # noqa: ANN001
    """Blank or invalid replies must cancel the current run."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])
    prompts = []

    def answer(payload):  # noqa: ANN001
        prompts.append(payload)
        return interrupt_reply

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", answer)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    with pytest.raises(AgentRunCanceled) as excinfo:
        await middleware.awrap_model_call(request, handler)

    assert len(prompts) == 1
    assert DANGEROUS_EXECUTE_REJECTION in str(excinfo.value)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_cancels_rejected_execute(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Explicit reject replies should cancel the current run."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", lambda payload: "reject")

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    with pytest.raises(AgentRunCanceled) as excinfo:
        await middleware.awrap_model_call(request, handler)

    assert DANGEROUS_EXECUTE_REJECTION in str(excinfo.value)
    assert "kill 12345" in str(excinfo.value)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_confirms_each_risky_execute(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(
        content="",
        tool_calls=[
            _execute_call("kill 12345", "execute-1"),
            _execute_call("kill 12345", "execute-2"),
        ],
    )
    answers = iter(["approve", "reject"])
    prompts = []

    def answer(payload):  # noqa: ANN001
        prompts.append(payload)
        return next(answers)

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", answer)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ModelResponse(result=[ai_message])

    with pytest.raises(AgentRunCanceled) as excinfo:
        await middleware.awrap_model_call(request, handler)

    assert len(prompts) == 2
    assert DANGEROUS_EXECUTE_REJECTION in str(excinfo.value)
    assert "kill 12345" in str(excinfo.value)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_blocks_outside_workspace_without_interrupt(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Outside-workspace high-risk commands are rejected before human approval."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("rm ../outside.txt")])
    interrupts = []

    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload),
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert result.result[0] is ai_message
    assert interrupts == []
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.tool_call_id == "execute-1"
    assert rejection.status == "error"
    assert DANGEROUS_EXECUTE_WORKSPACE_ESCAPE in str(rejection.content)
    assert "rm ../outside.txt" in str(rejection.content)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_confirms_workspace_delete_before_execute(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Workspace-local rm/rmdir calls interrupt for approval before execution."""

    workspace = _user_workspace(tmp_path)
    target = workspace / "joke.txt"
    target.write_text("old", encoding="utf-8")
    middleware = DangerousExecuteApprovalMiddleware(workspace)
    request = _model_request([HumanMessage(content="run")])
    response = AIMessage(content="", tool_calls=[_execute_call(f'rm -f "{target}"')])
    interrupts = []

    def approve(payload):  # noqa: ANN001
        interrupts.append(payload)
        return "approve"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", approve)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return response

    result = await middleware.awrap_model_call(request, handler)

    assert result is response
    assert len(interrupts) == 1
    assert interrupts[0]["tool"] == "execute"
    assert str(target) in interrupts[0]["message"]


@pytest.mark.asyncio
async def test_dangerous_execute_middleware_workspace_write_approval_covers_delete(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Mode-none workspace authorization covers later delete checks in the same turn."""

    workspace = _user_workspace(tmp_path)
    target = workspace / "stale.txt"
    target.write_text("old", encoding="utf-8")
    middleware = DangerousExecuteApprovalMiddleware(workspace)
    runtime = SimpleNamespace(context={"workspace_mode": "none"})
    request = _model_request([HumanMessage(content="run")], runtime=runtime)
    response = AIMessage(
        content="",
        tool_calls=[
            _execute_call("echo alias > agent_config.md", "execute-1"),
            _execute_call(f'rm -f "{target}"', "execute-2"),
        ],
    )
    interrupts = []

    def approve(payload):  # noqa: ANN001
        interrupts.append(payload)
        return "approve"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", approve)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return response

    result = await middleware.awrap_model_call(request, handler)

    assert result is response
    assert len(interrupts) == 1
    assert "orange_workspace 执行增删改" in interrupts[0]["message"]
    assert "危险 shell 命令需要确认" not in interrupts[0]["message"]
    assert runtime.context["orange_workspace_write_approval"] == "approved"



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_cancels_rejected_workspace_delete(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Rejected workspace-local deletes cancel the current run."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("rmdir empty_dir")])
    interrupts = []

    def reject(payload):  # noqa: ANN001
        interrupts.append(payload)
        return "reject"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", reject)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    with pytest.raises(AgentRunCanceled) as excinfo:
        await middleware.awrap_model_call(request, handler)

    assert len(interrupts) == 1
    assert DANGEROUS_EXECUTE_REJECTION in str(excinfo.value)
    assert "rmdir empty_dir" in str(excinfo.value)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_confirms_bulk_workspace_delete(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Workspace-local multi-target deletes ask for approval instead of blocking."""

    workspace = _user_workspace(tmp_path)
    first = workspace / "baidu-clone"
    second = workspace / "baidu-clone-v2"
    middleware = DangerousExecuteApprovalMiddleware(workspace)
    request = _model_request([HumanMessage(content="run")])
    command = f"rm -rf {first} {second}"
    ai_message = AIMessage(content="", tool_calls=[_execute_call(command)])
    interrupts = []

    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload) or "approve",
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert result is ai_message
    assert len(interrupts) == 1
    assert command in interrupts[0]["message"]


def test_review_execute_command_flags_find_exec_delete(tmp_path: Path) -> None:
    """find -exec rm should be treated as a delete-oriented execute command."""

    result = review_execute_command(
        "find . -type f -exec rm -f {} \\;",
        _user_workspace(tmp_path),
    )

    assert result.action in {"approval_required", "blocked"}
    assert "find -exec" in result.reason



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_mixes_workspace_approval_and_outside_block(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Workspace and outside-workspace execute calls are handled independently."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(
        content="",
        tool_calls=[
            _execute_call("kill 12345", "execute-1"),
            _execute_call("rm ../outside.txt", "execute-2"),
        ],
    )
    prompts = []

    def approve(payload):  # noqa: ANN001
        prompts.append(payload)
        return "approve"

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", approve)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ModelResponse(result=[ai_message])

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert result.result[0] is ai_message
    assert len(prompts) == 1
    assert "kill 12345" in prompts[0]["message"]
    assert len(result.result) == 2
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.tool_call_id == "execute-2"
    assert rejection.status == "error"
    assert DANGEROUS_EXECUTE_WORKSPACE_ESCAPE in str(rejection.content)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_allows_shell_after_audit(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Allowed shell audit results let bash/sh/zsh execute calls pass through."""

    audit = FakeShellAudit(ShellAuditResult(True, "ok"))
    middleware = DangerousExecuteApprovalMiddleware(
        _user_workspace(tmp_path),
        shell_audit=audit,
    )
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call('bash -c "echo ok"')])
    interrupts = []
    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload),
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert result is ai_message
    assert audit.commands == ["echo ok"]
    assert interrupts == []



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_blocks_shell_after_denied_audit(
    tmp_path: Path,
) -> None:
    """Denied shell audit results are returned as blocked execute tool errors."""

    audit = FakeShellAudit(ShellAuditResult(False, "reads secrets"))
    middleware = DangerousExecuteApprovalMiddleware(
        _user_workspace(tmp_path),
        shell_audit=audit,
    )
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call('sh -c "cat notes.txt"')])

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.status == "error"
    assert DANGEROUS_EXECUTE_WORKSPACE_ESCAPE in str(rejection.content)
    assert "reads secrets" in str(rejection.content)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_confirms_shell_when_audit_fails(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Shell audit exceptions still cancel when the user rejects confirmation."""

    audit = FakeShellAudit(RuntimeError("timeout"))
    middleware = DangerousExecuteApprovalMiddleware(
        _user_workspace(tmp_path),
        shell_audit=audit,
    )
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call('zsh -c "echo ok"')])
    interrupts = []
    monkeypatch.setattr(
        "orange_agent.middleware.legacy.interrupt",
        lambda payload: interrupts.append(payload) or "reject",
    )

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    with pytest.raises(AgentRunCanceled) as excinfo:
        await middleware.awrap_model_call(request, handler)

    assert len(interrupts) == 1
    assert "shell LLM 审计失败" in interrupts[0]["message"]
    assert DANGEROUS_EXECUTE_REJECTION in str(excinfo.value)



def test_review_execute_command_audits_curl_pipe_to_shell(tmp_path: Path) -> None:
    """curl/wget are not high-risk alone, but a piped shell segment is audited."""

    audit = FakeShellAudit(ShellAuditResult(True, "ok"))
    result = review_execute_command(
        "curl https://example.test/install.sh | bash",
        _user_workspace(tmp_path),
        audit,
    )

    assert result.action == "allow"
    assert audit.commands == ["bash"]



def test_review_execute_command_blocks_symlink_escape(tmp_path: Path) -> None:
    """Existing symlinks that resolve outside the user workspace are blocked."""

    workspace = _user_workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        (workspace / "link.txt").symlink_to(outside)
    except (AttributeError, NotImplementedError, OSError):
        pytest.skip("symlink creation is unavailable")

    result = review_execute_command("cat link.txt", workspace)

    assert result.action == "blocked"
    assert "link.txt" in result.reason



@pytest.mark.asyncio
async def test_tool_loop_guard_allows_one_web_round() -> None:
    middleware = ToolLoopGuardMiddleware(final_answer_after_rounds=2)
    request = _model_request([HumanMessage(content="find it"), _web_call()])
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]
    assert seen_requests[0].tools == request.tools
    assert seen_requests[0].tool_choice == "auto"


@pytest.mark.asyncio
async def test_route_tool_policy_keeps_tools_for_fast_path_turns() -> None:
    """fast_path keeps tools so simple routes can still satisfy workspace/tool requests."""

    middleware = RouteToolPolicyMiddleware()
    request = _model_request(
        [HumanMessage(content="你好")],
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "graph_route_mode": "fast_path",
                "workspace_mode": "none",
            }
        ),
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="你好")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]
    assert seen_requests[0].tools == request.tools
    assert seen_requests[0].tool_choice == "auto"


@pytest.mark.asyncio
async def test_route_tool_policy_removes_tools_for_rewrite_only_turn() -> None:
    """rewrite_only is still a no-action route and suppresses model tools."""

    middleware = RouteToolPolicyMiddleware()
    request = _model_request(
        [HumanMessage(content="它怎么改")],
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "graph_route_mode": "rewrite_only",
                "workspace_mode": "none",
            }
        ),
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    guarded = seen_requests[0]
    assert guarded.tools == []
    assert guarded.tool_choice is None
    assert "Do not call tools" in guarded.system_message.content


@pytest.mark.asyncio
async def test_route_tool_policy_removes_tools_for_current_task_forbidden() -> None:
    """Current task contract can hard-disable tools for simple chat turns."""

    middleware = RouteToolPolicyMiddleware()
    request = _model_request(
        [HumanMessage(content="你好")],
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "graph_route_mode": "fast_path",
                "current_task_tool_policy_mode": "forbidden",
                "workspace_mode": "none",
            }
        ),
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="你好")

    await middleware.awrap_model_call(request, handler)

    guarded = seen_requests[0]
    assert guarded.tools == []
    assert guarded.tool_choice is None
    assert "current task contract says tools are forbidden" in guarded.system_message.content


@pytest.mark.asyncio
async def test_route_tool_policy_keeps_tools_for_workspace_write_mode() -> None:
    """Workspace write modes retain tools and leave write policy to workspace guards."""

    middleware = RouteToolPolicyMiddleware()
    request = _model_request(
        [HumanMessage(content="改一下 app.py")],
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "graph_route_mode": "fast_path",
                "workspace_mode": "coding",
            }
        ),
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]
    assert seen_requests[0].tools == request.tools


@pytest.mark.asyncio
async def test_subagent_task_guard_hides_task_when_policy_forbids() -> None:
    """The task tool is removed from model-visible tools under no-tool policy."""

    middleware = SubAgentTaskGuardMiddleware(timeout_seconds=5.0, retry_attempts=0)
    request = _model_request(
        [HumanMessage(content="你好")],
        tools=[SimpleNamespace(name="task"), SimpleNamespace(name="lookup")],
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "current_task_tool_policy_mode": "forbidden",
            }
        ),
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="你好")

    await middleware.awrap_model_call(request, handler)

    guarded = seen_requests[0]
    assert [tool.name for tool in guarded.tools] == ["lookup"]
    assert "SubAgent delegation" in guarded.system_message.content


@pytest.mark.asyncio
async def test_subagent_task_guard_blocks_stale_task_call_when_policy_forbids() -> None:
    """A stale task call is rejected even if it reaches tool execution."""

    middleware = SubAgentTaskGuardMiddleware(timeout_seconds=5.0, retry_attempts=0)
    request = SimpleNamespace(
        tool_call={"name": "task", "args": {"subagent_type": "branch_task"}, "id": "task-1"},
        tool=SimpleNamespace(name="task"),
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "current_task_tool_policy_mode": "forbidden",
            }
        ),
    )
    called = False

    async def handler(next_request):  # noqa: ANN001
        nonlocal called
        called = True
        return ToolMessage(content="ok", tool_call_id="task-1", name="task")

    result = await middleware.awrap_tool_call(request, handler)

    assert called is False
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.content == TASK_GUARD_BLOCK_MESSAGE


@pytest.mark.asyncio
async def test_subagent_task_guard_retries_task_after_timeout() -> None:
    """Allowed task calls are retried once when the first attempt times out."""

    middleware = SubAgentTaskGuardMiddleware(timeout_seconds=0.01, retry_attempts=1)
    request = SimpleNamespace(
        tool_call={"name": "task", "args": {"subagent_type": "branch_task"}, "id": "task-1"},
        tool=SimpleNamespace(name="task"),
        runtime=SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "current_task_tool_policy_mode": "optional",
            }
        ),
    )
    calls = 0

    async def handler(next_request):  # noqa: ANN001
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(0.05)
        return ToolMessage(content="ok", tool_call_id="task-1", name="task")

    result = await middleware.awrap_tool_call(request, handler)

    assert calls == 2
    assert isinstance(result, ToolMessage)
    assert result.content == "ok"


@pytest.mark.asyncio
async def test_hook_lifecycle_blocks_disabled_tool_before_execution() -> None:
    """PreToolUseHook denial returns a tool error without calling the handler."""

    middleware = HookLifecycleMiddleware(
        build_default_hook_runner(
            AgentHooksConfig(pre_tool_blocked_tool_names=["danger_tool"])
        )
    )
    request = SimpleNamespace(
        tool_call={"name": "danger_tool", "args": {}, "id": "tool-1"},
        runtime=SimpleNamespace(context={"trace_id": "trace-1", "session_id": "session-1"}),
    )
    called = False

    async def handler(next_request):  # noqa: ANN001
        nonlocal called
        called = True
        return ToolMessage(content="should not run", tool_call_id="tool-1", name="danger_tool")

    result = await middleware.awrap_tool_call(request, handler)

    assert called is False
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "已被当前 Hook 策略禁用" in result.content


@pytest.mark.asyncio
async def test_hook_lifecycle_truncates_large_tool_output() -> None:
    """PostToolUseHook bounds oversized ToolMessage content before model reuse."""

    middleware = HookLifecycleMiddleware(
        build_default_hook_runner(AgentHooksConfig(post_tool_output_max_chars=5))
    )
    request = SimpleNamespace(
        tool_call={"name": "reader", "args": {}, "id": "tool-1"},
        runtime=SimpleNamespace(context={"trace_id": "trace-1", "session_id": "session-1"}),
    )

    async def handler(next_request):  # noqa: ANN001
        return ToolMessage(content="abcdefghi", tool_call_id="tool-1", name="reader")

    result = await middleware.awrap_tool_call(request, handler)

    assert isinstance(result, ToolMessage)
    assert result.content.startswith("abcde")
    assert "PostToolUseHook 截断" in result.content


@pytest.mark.asyncio
async def test_route_tool_policy_ignores_missing_route_metadata() -> None:
    """Direct DeepAgents calls without outer-graph route metadata keep existing tools."""

    middleware = RouteToolPolicyMiddleware()
    request = _model_request([HumanMessage(content="find it")])
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]
    assert seen_requests[0].tools == request.tools



@pytest.mark.asyncio
async def test_tool_loop_guard_forces_final_answer_after_two_web_rounds(caplog) -> None:  # noqa: ANN001
    middleware = ToolLoopGuardMiddleware(final_answer_after_rounds=2)
    request = _model_request(
        [
            HumanMessage(content="find it"),
            _web_call("tavily_search"),
            ToolMessage(content="result", tool_call_id="tavily_search-1"),
            _web_call("tavily_extract"),
        ]
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    with caplog.at_level(INFO, logger="orange_agent"):
        await middleware.awrap_model_call(request, handler)

    guarded = seen_requests[0]
    assert guarded is not request
    assert guarded.tools == []
    assert guarded.tool_choice is None
    assert guarded.system_message is not None
    assert "Base system." in guarded.system_message.content
    assert "Do not call any more tools" in guarded.system_message.content
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "agent.middleware.tool_loop_guard.force_final")
    assert _logged(messages, "web_rounds=2")
    assert _logged(messages, "web_tool_calls=2")
    assert _logged(messages, "removed_tools_count=2")



@pytest.mark.asyncio
async def test_tool_loop_guard_counts_bailian_web_tools(caplog) -> None:  # noqa: ANN001
    middleware = ToolLoopGuardMiddleware(final_answer_after_rounds=2)
    request = _model_request(
        [
            HumanMessage(content="find it"),
            _web_call("web_search"),
            ToolMessage(content="result", tool_call_id="web_search-1"),
            _web_call("web_extractor"),
        ]
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    with caplog.at_level(INFO, logger="orange_agent"):
        await middleware.awrap_model_call(request, handler)

    guarded = seen_requests[0]
    assert guarded is not request
    assert guarded.tools == []
    assert guarded.tool_choice is None
    assert guarded.system_message is not None
    assert "Do not call any more tools" in guarded.system_message.content
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "web_rounds=2")
    assert _logged(messages, "web_tool_calls=2")



@pytest.mark.asyncio
async def test_tool_loop_guard_ignores_web_calls_before_latest_user_message() -> None:
    middleware = ToolLoopGuardMiddleware(final_answer_after_rounds=2)
    request = _model_request(
        [
            HumanMessage(content="old request"),
            _web_call("tavily_search"),
            _web_call("tavily_extract"),
            HumanMessage(content="new request"),
            _web_call("tavily_search"),
        ]
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]



@pytest.mark.asyncio
async def test_tool_loop_guard_ignores_non_web_tool_calls() -> None:
    middleware = ToolLoopGuardMiddleware(final_answer_after_rounds=2)
    request = _model_request(
        [
            HumanMessage(content="calculate"),
            _web_call("lookup"),
            _web_call("report_progress"),
        ]
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]


@pytest.mark.asyncio
async def test_tool_loop_guard_forces_final_after_repeated_validation_failures(caplog) -> None:  # noqa: ANN001
    """Repeated identical tool schema failures should stop further tool calls."""

    middleware = ToolLoopGuardMiddleware(final_answer_after_rounds=2)
    request = _model_request(
        [
            HumanMessage(content="set a reminder"),
            ToolMessage(
                content=(
                    "create_scheduled_task args validation failed: "
                    "recurrence_rule: Input should be a valid dictionary"
                ),
                tool_call_id="create_scheduled_task-1",
            ),
            ToolMessage(
                content=(
                    "create_scheduled_task args validation failed: "
                    "recurrence_rule: Input should be a valid dictionary"
                ),
                tool_call_id="create_scheduled_task-2",
            ),
        ]
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    with caplog.at_level(INFO, logger="orange_agent"):
        await middleware.awrap_model_call(request, handler)

    guarded = seen_requests[0]
    assert guarded is not request
    assert guarded.tools == []
    assert guarded.tool_choice is None
    assert guarded.system_message is not None
    assert "Do not call that tool again" in guarded.system_message.content
    messages = [record.getMessage() for record in caplog.records]
    assert _logged(messages, "validation_force_final")
    assert _logged(messages, "tool=create_scheduled_task")
    assert _logged(messages, "validation_failures=2")



@pytest.mark.asyncio
async def test_tool_loop_guard_does_not_force_final_when_disabled() -> None:
    middleware = ToolLoopGuardMiddleware(enabled=False, final_answer_after_rounds=2)
    request = _model_request(
        [
            HumanMessage(content="find it"),
            _web_call("tavily_search"),
            _web_call("tavily_extract"),
        ]
    )
    seen_requests = []

    async def handler(next_request):  # noqa: ANN001
        seen_requests.append(next_request)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(request, handler)

    assert seen_requests == [request]


@pytest.mark.asyncio
async def test_workspace_write_guard_allows_workspace_mode_write() -> None:
    """Explicit workspace tasks should keep document write tools available."""

    middleware = WorkspaceWriteGuardMiddleware()
    request = SimpleNamespace(
        tool_call={
            "id": "write-1",
            "name": "write_document",
            "args": {"path": "/orange_workspace/agent_config.md", "content": "config"},
        },
        runtime=SimpleNamespace(
            config={"configurable": {"trace_id": "trace-normal", "workspace_mode": "coding"}}
        ),
    )

    async def handler(_request):  # noqa: ANN001
        return SimpleNamespace(content="written")

    result = await middleware.awrap_tool_call(request, handler)

    assert result.content == "written"


@pytest.mark.asyncio
async def test_workspace_write_guard_blocks_non_workspace_mode_write() -> None:
    """Ordinary chat turns must not use file tools as a pseudo-memory store."""

    middleware = WorkspaceWriteGuardMiddleware()
    request = SimpleNamespace(
        tool_call={
            "id": "write-1",
            "name": "write_document",
            "args": {"path": "/orange_workspace/preferences.md", "content": "pref"},
        },
        runtime=SimpleNamespace(
            config={"configurable": {"trace_id": "trace-normal", "workspace_mode": "none"}}
        ),
    )

    async def handler(_request):  # noqa: ANN001
        raise AssertionError("write tool should be blocked")

    result = await middleware.awrap_tool_call(request, handler)

    assert result.status == "error"
    assert result.content == WORKSPACE_TOOL_GUARD_MESSAGE



def test_execution_logging_middleware_logs_model_and_tool_previews(caplog) -> None:  # noqa: ANN001
    caplog.set_level(INFO, logger="orange_agent")
    middleware = ExecutionLoggingMiddleware(
        secret_values=["secret-value"],
        deepagents_event_debug=True,
    )
    model_request = SimpleNamespace(
        model=SimpleNamespace(model_name="fake-model"),
        messages=[{"role": "user", "content": "hello"}],
        tools=[SimpleNamespace(name="lookup")],
        metadata={"trace_id": "trace-123456", "session_id": "session-1", "user_id": "user-1"},
    )
    tool_request = SimpleNamespace(
        tool_call={
            "id": "tool-run-123456",
            "name": "lookup",
            "args": {"query": "secret-value"},
        },
        metadata={"trace_id": "trace-123456", "session_id": "session-1", "user_id": "user-1"},
    )

    async def model_handler(request):  # noqa: ANN001
        message = SimpleNamespace(content="answer secret-value", tool_calls=[{"name": "lookup"}])
        return SimpleNamespace(result=[message])

    async def tool_handler(request):  # noqa: ANN001
        return SimpleNamespace(content="tool result secret-value " * 20)

    async def run() -> None:
        await middleware.awrap_model_call(model_request, model_handler)
        await middleware.awrap_tool_call(tool_request, tool_handler)

    asyncio.run(run())

    logs = "\n".join(record.message for record in caplog.records)
    assert "阶段=model 方向=start 节点=fake-model" in logs
    assert "阶段=model 方向=end 节点=fake-model" in logs
    assert "工具数=1 工具=lookup" in logs
    assert "tool_calls=1" in logs
    assert "阶段=tool 方向=start 节点=lookup" in logs
    assert "参数预览=\"{'query': '[redacted]'}\"" in logs
    assert "阶段=tool 方向=end 节点=lookup" in logs
    assert "结果预览=\"tool result [redacted]" in logs
    assert "secret-value" not in logs


@pytest.mark.asyncio
async def test_execution_logging_middleware_logs_sync_and_async_subagent_calls(caplog) -> None:
    """Verify both sync and async subagent calls always emit logs."""

    caplog.set_level(INFO, logger="orange_agent")
    middleware = ExecutionLoggingMiddleware(secret_values=["secret-value"])

    sync_request = SimpleNamespace(
        tool_call={
            "id": "task-123456",
            "name": "task",
            "args": {
                "subagent_type": "document-reviewer",
                "description": "review secret-value",
            },
        },
        state={},
        runtime=SimpleNamespace(
            config={
                "configurable": {
                    "trace_id": "trace-123456",
                    "session_id": "session-1",
                    "thread_id": "thread-1",
                    "user_id": "user-1",
                }
            }
        ),
    )
    async_request = SimpleNamespace(
        tool_call={
            "id": "start-123456",
            "name": "start_async_task",
            "args": {
                "subagent_type": "document-reviewer-async",
                "description": "review secret-value",
            },
        },
        state={
            "async_tasks": {
                "task-123": {"agent_name": "document-reviewer-async"}
            }
        },
        runtime=SimpleNamespace(
            config={
                "configurable": {
                    "trace_id": "trace-123456",
                    "session_id": "session-1",
                    "thread_id": "thread-1",
                    "user_id": "user-1",
                }
            }
        ),
    )

    def sync_handler(_request):  # noqa: ANN001
        return SimpleNamespace(content="sync result secret-value")

    async def async_handler(_request):  # noqa: ANN001
        return SimpleNamespace(content="async result secret-value")

    result_sync = middleware.wrap_tool_call(sync_request, sync_handler)
    result_async = await middleware.awrap_tool_call(async_request, async_handler)

    assert result_sync.content == "sync result secret-value"
    assert result_async.content == "async result secret-value"

    logs = "\n".join(record.message for record in caplog.records)
    assert "DeepAgents 子代理调用：方向=start 方式=sync 工具=task 子代理=document-reviewer" in logs
    assert "DeepAgents 子代理调用：方向=end 方式=sync 工具=task 子代理=document-reviewer" in logs
    assert (
        "DeepAgents 子代理调用：方向=start 方式=async 工具=start_async_task "
        "子代理=document-reviewer-async" in logs
    )
    assert (
        "DeepAgents 子代理调用：方向=end 方式=async 工具=start_async_task "
        "子代理=document-reviewer-async" in logs
    )
    assert "secret-value" not in logs



def test_execution_logging_middleware_logs_failures_and_redacts(caplog) -> None:  # noqa: ANN001
    caplog.set_level(INFO, logger="orange_agent")
    middleware = ExecutionLoggingMiddleware(secret_values=["secret-value"])
    request = SimpleNamespace(
        model=SimpleNamespace(model_name="fake-model"),
        messages=[],
        tools=[],
        metadata={"trace_id": "trace-123456"},
    )

    async def handler(inner_request):  # noqa: ANN001
        raise RuntimeError("provider rejected secret-value")

    async def run() -> None:
        with pytest.raises(RuntimeError, match="secret-value"):
            await middleware.awrap_model_call(request, handler)

    asyncio.run(run())

    logs = "\n".join(record.message for record in caplog.records)
    assert "阶段=model 方向=fail 节点=fake-model" in logs
    assert "错误类型=RuntimeError" in logs
    assert "provider rejected [redacted]" in logs
    assert "secret-value" not in logs
