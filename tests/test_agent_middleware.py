# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403
from orange_agent.middleware.legacy import _is_execute_approval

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
        runtime=SimpleNamespace(context={"user_id": "user-1"}),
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
    """Numeric reply 2 should map to reject."""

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

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert len(prompts) == 1
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert DANGEROUS_EXECUTE_REJECTION in str(rejection.content)


@pytest.mark.asyncio
async def test_dangerous_execute_middleware_rejects_blank_interrupt_reply(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Blank replies must fail closed."""

    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])
    prompts = []

    def answer(payload):  # noqa: ANN001
        prompts.append(payload)
        return "   "

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", answer)

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert len(prompts) == 1
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert DANGEROUS_EXECUTE_REJECTION in str(rejection.content)



@pytest.mark.asyncio
async def test_dangerous_execute_middleware_marks_rejected_execute_as_error(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    middleware = DangerousExecuteApprovalMiddleware(_user_workspace(tmp_path))
    request = _model_request([HumanMessage(content="run")])
    ai_message = AIMessage(content="", tool_calls=[_execute_call("kill 12345")])

    monkeypatch.setattr("orange_agent.middleware.legacy.interrupt", lambda payload: "reject")

    async def handler(next_request):  # noqa: ANN001
        assert next_request is request
        return ai_message

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert result.result[0] is ai_message
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.tool_call_id == "execute-1"
    assert rejection.name == "execute"
    assert rejection.status == "error"
    assert DANGEROUS_EXECUTE_REJECTION in str(rejection.content)
    assert "kill 12345" in str(rejection.content)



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

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert result.result[0] is ai_message
    assert len(prompts) == 2
    assert len(result.result) == 2
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.tool_call_id == "execute-2"
    assert rejection.status == "error"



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
async def test_dangerous_execute_middleware_marks_rejected_workspace_delete_as_error(
    monkeypatch,
    tmp_path: Path,
) -> None:  # noqa: ANN001
    """Rejected workspace-local deletes produce an execute error tool message."""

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

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert result.result[0] is ai_message
    assert len(interrupts) == 1
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert rejection.tool_call_id == "execute-1"
    assert rejection.status == "error"
    assert DANGEROUS_EXECUTE_REJECTION in str(rejection.content)
    assert "rmdir empty_dir" in str(rejection.content)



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
    """Shell audit exceptions downgrade to user confirmation rather than execution."""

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

    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert len(interrupts) == 1
    assert "shell LLM 审计失败" in interrupts[0]["message"]
    rejection = result.result[1]
    assert isinstance(rejection, ToolMessage)
    assert DANGEROUS_EXECUTE_REJECTION in str(rejection.content)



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
