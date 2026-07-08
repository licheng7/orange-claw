from orange_agent.workspace import (
    WORKSPACE_MODE_ATTACHMENT,
    WORKSPACE_MODE_CODING,
    WORKSPACE_MODE_DELIVERABLE,
    WORKSPACE_MODE_NONE,
    resolve_workspace_mode,
    workspace_mode_allows_writes,
)


def test_workspace_intent_defaults_to_none_for_ordinary_chat() -> None:
    """Ordinary conversation should not enter the per-user workspace."""

    intent = resolve_workspace_mode("今天心情不错，聊聊吧")

    assert intent.mode == WORKSPACE_MODE_NONE
    assert not workspace_mode_allows_writes(intent.mode)


def test_workspace_intent_uses_attachment_mode_when_files_are_present() -> None:
    """Attachments are explicit workspace tasks because files must be isolated."""

    intent = resolve_workspace_mode("帮我看看这个文件", has_attachments=True)

    assert intent.mode == WORKSPACE_MODE_ATTACHMENT
    assert workspace_mode_allows_writes(intent.mode)


def test_workspace_intent_detects_deliverable_requests() -> None:
    """Concrete file-like deliverables can write to the workspace."""

    intent = resolve_workspace_mode("帮我生成一份 PDF 报告并保存")

    assert intent.mode == WORKSPACE_MODE_DELIVERABLE
    assert workspace_mode_allows_writes(intent.mode)


def test_workspace_intent_detects_coding_requests() -> None:
    """Explicit coding or repository work can write to the workspace."""

    intent = resolve_workspace_mode("修复这个 Python 脚本里的 bug 并运行测试")

    assert intent.mode == WORKSPACE_MODE_CODING
    assert workspace_mode_allows_writes(intent.mode)


def test_workspace_intent_detects_orange_workspace_cleanup_requests() -> None:
    """Explicit Orange workspace cleanup is a writable workspace maintenance task."""

    intent = resolve_workspace_mode("现在帮我清理下我的工作空间")

    assert intent.mode == WORKSPACE_MODE_CODING
    assert workspace_mode_allows_writes(intent.mode)


def test_workspace_intent_treats_alias_commands_as_ordinary_chat() -> None:
    """Alias preference turns stay in the normal non-workspace conversation mode."""

    intent = resolve_workspace_mode("以后你叫小橘")

    assert intent.mode == WORKSPACE_MODE_NONE
    assert not workspace_mode_allows_writes(intent.mode)
