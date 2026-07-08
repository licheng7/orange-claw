"""Runtime intent classification for per-user workspace access."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

WorkspaceMode = Literal["none", "attachment", "deliverable", "coding"]

WORKSPACE_MODE_NONE: WorkspaceMode = "none"
WORKSPACE_MODE_ATTACHMENT: WorkspaceMode = "attachment"
WORKSPACE_MODE_DELIVERABLE: WorkspaceMode = "deliverable"
WORKSPACE_MODE_CODING: WorkspaceMode = "coding"
WORKSPACE_WRITE_MODES = frozenset(
    {WORKSPACE_MODE_ATTACHMENT, WORKSPACE_MODE_DELIVERABLE, WORKSPACE_MODE_CODING}
)

_ALL_WORKSPACE_MODES: set[str] = {
    WORKSPACE_MODE_NONE,
    WORKSPACE_MODE_ATTACHMENT,
    WORKSPACE_MODE_DELIVERABLE,
    WORKSPACE_MODE_CODING,
}

_CODE_FILE_RE = re.compile(
    r"\.(py|js|jsx|ts|tsx|java|go|rs|c|cc|cpp|h|hpp|cs|php|rb|swift|kt|sh|sql|"
    r"ya?ml|toml|json)\b",
    flags=re.IGNORECASE,
)
_CODING_ACTION_RE = re.compile(
    r"(实现|修复|修改|新增|添加|运行|调试|重构|测试|改一下|写代码|"
    r"\b(implement|fix|debug|refactor|test|run|add|update|modify|code|build)\b)",
    flags=re.IGNORECASE,
)
_CODING_OBJECT_RE = re.compile(
    r"(代码|代码库|仓库|项目|脚本|函数|方法|类|接口|单测|测试|bug|模块|"
    r"\b(repo|repository|code|script|function|method|class|api|test|pytest|ruff|"
    r"npm|package|module|bug|cli|fastapi)\b)",
    flags=re.IGNORECASE,
)
_DELIVERABLE_ACTION_RE = re.compile(
    r"(创建|生成|写一份|写一个|撰写|保存|导出|制作|整理|更新|修改|产出|"
    r"\b(create|generate|write|save|export|draft|prepare|update|edit|produce)\b)",
    flags=re.IGNORECASE,
)
_DELIVERABLE_OBJECT_RE = re.compile(
    r"(报告|文档|文件|表格|简历|方案|周报|交付物|草稿|"
    r"\b(readme|report|document|file|pdf|docx|xlsx|csv|markdown|md|deliverable|"
    r"spreadsheet|brief|draft)\b)",
    flags=re.IGNORECASE,
)
_WORKSPACE_WRITE_ACTION_RE = re.compile(
    r"(清理|清空|删除|移除|擦除|重置|整理|"
    r"\b(cleanup|clean\s*up|clear|delete|remove|wipe|reset|purge)\b)",
    flags=re.IGNORECASE,
)
_WORKSPACE_REFERENCE_RE = re.compile(
    r"(工作空间|工作目录|orange[_\-\s]*workspace|"
    r"(?<![a-z0-9_])workspace(?![a-z0-9_]))",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class WorkspaceIntent:
    """Classified workspace mode plus a short diagnostic reason."""

    mode: WorkspaceMode
    reason: str


def resolve_workspace_mode(
    message: str,
    *,
    has_attachments: bool = False,
) -> WorkspaceIntent:
    """Classify the current turn into the runtime workspace access mode.

    The classifier is intentionally conservative: attachments, explicit coding
    work, and concrete deliverable creation can write to the per-user workspace.
    Ordinary conversation and preference statements stay out of workspace
    persistence so MongoDB/Redis remain the only memory stores.
    """

    if has_attachments:
        return WorkspaceIntent(WORKSPACE_MODE_ATTACHMENT, "request includes attachments")

    normalized = _normalize_message(message)
    if is_explicit_workspace_write_request(normalized):
        return WorkspaceIntent(WORKSPACE_MODE_CODING, "explicit Orange workspace maintenance task")
    if _is_coding_request(normalized):
        return WorkspaceIntent(WORKSPACE_MODE_CODING, "explicit coding workspace task")
    if _is_deliverable_request(normalized):
        return WorkspaceIntent(WORKSPACE_MODE_DELIVERABLE, "explicit deliverable workspace task")
    return WorkspaceIntent(WORKSPACE_MODE_NONE, "ordinary conversation without workspace intent")


def normalize_workspace_mode(value: object) -> WorkspaceMode:
    """Return a supported workspace mode, defaulting unknown values to ``none``."""

    mode = str(value or "").strip().lower()
    if mode in _ALL_WORKSPACE_MODES:
        return mode  # type: ignore[return-value]
    return WORKSPACE_MODE_NONE


def workspace_mode_allows_writes(value: object) -> bool:
    """Return whether a workspace mode permits persistent workspace writes."""

    return normalize_workspace_mode(value) in WORKSPACE_WRITE_MODES


def is_explicit_workspace_write_request(message: str) -> bool:
    """Return whether the message explicitly asks to mutate the Orange workspace."""

    normalized = _normalize_message(message)
    return bool(
        _WORKSPACE_WRITE_ACTION_RE.search(normalized)
        and _WORKSPACE_REFERENCE_RE.search(normalized)
    )


def _normalize_message(message: str) -> str:
    """Collapse whitespace before applying small keyword classifiers."""

    return " ".join(str(message or "").split())


def _is_coding_request(message: str) -> bool:
    """Return whether the message clearly asks for code or repo work."""

    if _CODE_FILE_RE.search(message):
        return True
    return bool(_CODING_ACTION_RE.search(message) and _CODING_OBJECT_RE.search(message))


def _is_deliverable_request(message: str) -> bool:
    """Return whether the message asks for a concrete file-like deliverable."""

    return bool(_DELIVERABLE_ACTION_RE.search(message) and _DELIVERABLE_OBJECT_RE.search(message))
