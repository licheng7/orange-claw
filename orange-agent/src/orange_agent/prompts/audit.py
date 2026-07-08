"""Shell command audit prompts used by execution middleware."""

from __future__ import annotations

from pathlib import Path

from orange_agent.prompts.types import PromptKind, PromptMessages, PromptSpec


def render_shell_audit_system_prompt() -> PromptSpec:
    """渲染固定的、机器可读的 shell 审核系统指令。"""

    return PromptSpec(
        id="audit.shell.system",
        version="1.0",
        kind=PromptKind.AUDIT,
        used_by="orange_agent.middleware.shell_audit.ShellAuditClient.audit",
        purpose="Tell the audit model how to allow or deny shell interpreter commands.",
        output_contract='JSON object: {"allowed": boolean, "reason": "short string"}.',
        text=(
            "你要在本地的按用户隔离 workspace 中，审核 bash/sh/zsh 命令是否可执行。"
            "这个 workspace 只用于附件、交付物和编码任务，不是记忆存储或默认草稿盘。"
            "只返回 JSON，键为 allowed（布尔值）和 reason（简短字符串）。"
            "只允许留在给定 workspace 内的命令。拒绝任何试图逃离 workspace、访问其他用户目录、"
            "保存危险脚本、提升权限、破坏主机、终止无关进程或读取凭据/密钥的行为。"
        ),
    )


def render_shell_audit_user_prompt(command: str, workspace_dir: Path) -> PromptSpec:
    """渲染单条命令与工作区边界对应的 shell 审核用户提示。"""

    return PromptSpec(
        id="audit.shell.user",
        version="1.0",
        kind=PromptKind.AUDIT,
        used_by="orange_agent.middleware.shell_audit.ShellAuditClient.audit",
        purpose="Provide the command and workspace boundary for shell audit classification.",
        output_contract='JSON object: {"allowed": boolean, "reason": "short string"}.',
        text=(
            f"Workspace: {workspace_dir}\n"
            "Virtual absolute paths like /file are mapped inside this workspace.\n"
            f"Command:\n{command}"
        ),
    )


def render_shell_audit_prompt(command: str, workspace_dir: Path) -> PromptMessages:
    """渲染用于 OpenAI 兼容聊天补全调用的 shell 审核消息。"""

    system = render_shell_audit_system_prompt()
    user = render_shell_audit_user_prompt(command, workspace_dir)
    return PromptMessages(
        id="audit.shell.messages",
        version="1.0",
        kind=PromptKind.AUDIT,
        used_by="orange_agent.middleware.shell_audit.ShellAuditClient.audit",
        purpose="Classify one shell command as allowed or denied before execution.",
        output_contract=system.output_contract,
        messages=[
            {"role": "system", "content": system.text},
            {"role": "user", "content": user.text},
        ],
    )
