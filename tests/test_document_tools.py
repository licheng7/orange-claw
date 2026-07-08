import builtins
from pathlib import Path

import orange_agent.document_tools as document_tools
import pytest
from orange_agent.config import AgentConfig
from orange_agent.document_tools import build_document_tools


def _invoke(
    tool,  # noqa: ANN001
    args: dict,
    user_id: str | None = "user-1",
    workspace_mode: str | None = "deliverable",
) -> str:
    """Invoke a document tool with the same runtime config shape as the service."""

    configurable = {}
    if user_id is not None:
        configurable["user_id"] = user_id
    if workspace_mode is not None:
        configurable["workspace_mode"] = workspace_mode
    config = {"configurable": configurable} if configurable else {}
    return tool.invoke(args, config=config)


def _document_tools(tmp_path: Path, **document_overrides):  # noqa: ANN003, ANN202
    """Build document tools keyed by function name for direct unit testing."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        sandbox={"workspace_dir": tmp_path},
        documents=document_overrides,
    )
    return {tool.name: tool for tool in build_document_tools(config)}


def test_document_tools_restrict_paths_to_workspace(tmp_path: Path) -> None:
    tools = _document_tools(tmp_path)

    assert _invoke(tools["write_document"], {"path": "nested/allowed.txt", "content": "ok"}) == (
        "Document written: nested/allowed.txt"
    )
    assert (tmp_path / "user-1" / "nested" / "allowed.txt").read_text(encoding="utf-8") == "ok"

    parent_escape = _invoke(
        tools["write_document"],
        {"path": "../escape.txt", "content": "bad"},
    )
    absolute_escape = _invoke(
        tools["write_document"],
        {"path": str(tmp_path.parent / "escape.txt"), "content": "bad"},
    )

    assert parent_escape.startswith("Document tool error:")
    assert "Parent directory" in parent_escape
    assert absolute_escape.startswith("Document tool error:")
    assert "Absolute paths" in absolute_escape


def test_document_tools_reject_memories_namespace_as_non_workspace_path(tmp_path: Path) -> None:
    """Ensure virtual memory paths are not treated as local workspace documents."""

    tools = _document_tools(tmp_path)

    result = _invoke(
        tools["write_document"],
        {"path": "/memories/AGENTS.md", "content": "bad"},
    )

    assert result.startswith("Document tool error:")
    assert "Absolute paths" in result
    assert "workspace-relative paths" in result
    assert not (tmp_path / "memories" / "AGENTS.md").exists()


def test_document_tool_docstrings_explain_workspace_only_boundary(tmp_path: Path) -> None:
    """Verify model-facing function descriptions separate workspace files from memories."""

    tools = _document_tools(tmp_path)

    for tool_name in ("read_document", "write_document", "edit_document"):
        description = tools[tool_name].description or ""
        assert "agent.sandbox.workspace_dir" in description
        assert "/memories/..." in description
        assert "MongoDB-backed virtual memory" in description
    assert "attachment, deliverable, or coding" in (tools["write_document"].description or "")


def test_document_write_rejects_non_workspace_mode(tmp_path: Path) -> None:
    """Reject document persistence when runtime marks the turn as ordinary chat."""

    tools = _document_tools(tmp_path)

    result = _invoke(
        tools["write_document"],
        {"path": "memory.md", "content": "bad"},
        workspace_mode="none",
    )

    assert result.startswith("Document tool error:")
    assert "workspace_mode=none" in result
    assert not (tmp_path / "user-1" / "memory.md").exists()


def test_document_tools_reject_symlink_workspace_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    user_workspace = tmp_path / "user-1"
    user_workspace.mkdir()
    symlink_path = user_workspace / "linked"
    try:
        symlink_path.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    tools = _document_tools(tmp_path)

    result = _invoke(
        tools["write_document"],
        {"path": "linked/escape.txt", "content": "bad"},
    )

    assert result.startswith("Document tool error:")
    assert "escapes" in result
    assert not (outside / "escape.txt").exists()


def test_markdown_text_write_read_append_and_replace(tmp_path: Path) -> None:
    pytest.importorskip("langchain_community")
    tools = _document_tools(tmp_path)

    assert _invoke(tools["write_document"], {"path": "notes.md", "content": "alpha"}) == (
        "Document written: notes.md"
    )
    assert _invoke(tools["read_document"], {"path": "notes.md"}) == "alpha"
    assert _invoke(
        tools["edit_document"],
        {"path": "notes.md", "operation": "append_text", "text": "beta"},
    ) == (
        "Document edited: notes.md"
    )
    assert _invoke(
        tools["edit_document"],
        {
            "path": "notes.md",
            "operation": "replace_text",
            "old_text": "alpha",
            "new_text": "ALPHA",
        },
    ) == "Document edited: notes.md"

    assert _invoke(tools["read_document"], {"path": "notes.md"}) == "ALPHA\nbeta"


def test_document_tools_isolate_different_user_ids(tmp_path: Path) -> None:
    """Ensure document tools never share files between runtime users."""

    pytest.importorskip("langchain_community")
    tools = _document_tools(tmp_path)

    assert _invoke(
        tools["write_document"],
        {"path": "notes.txt", "content": "alpha"},
        user_id="user-1",
    ) == "Document written: notes.txt"

    missing = _invoke(tools["read_document"], {"path": "notes.txt"}, user_id="user-2")

    assert missing.startswith("Document tool error:")
    assert "does not exist" in missing
    assert (tmp_path / "user-1" / "notes.txt").read_text(encoding="utf-8") == "alpha"
    assert not (tmp_path / "user-2" / "notes.txt").exists()


def test_document_tools_require_valid_user_id(tmp_path: Path) -> None:
    """Return a tool error when runtime config does not contain a safe user_id."""

    tools = _document_tools(tmp_path)

    missing = _invoke(tools["write_document"], {"path": "a.txt", "content": "bad"}, None)
    invalid = _invoke(
        tools["write_document"],
        {"path": "a.txt", "content": "bad"},
        "../user-2",
    )

    assert missing.startswith("Document tool error:")
    assert "Invalid user_id" in missing
    assert invalid.startswith("Document tool error:")
    assert "Invalid user_id" in invalid
    assert not (tmp_path / "a.txt").exists()


def test_word_write_read_append_and_replace(tmp_path: Path) -> None:
    pytest.importorskip("docx")
    pytest.importorskip("docx2txt")
    pytest.importorskip("langchain_community")
    tools = _document_tools(tmp_path)

    assert _invoke(
        tools["write_document"],
        {"path": "brief.docx", "content": "# Title\nFirst line"},
    ) == (
        "Document written: brief.docx"
    )
    assert "First line" in _invoke(tools["read_document"], {"path": "brief.docx"})
    assert _invoke(
        tools["edit_document"],
        {"path": "brief.docx", "operation": "append_text", "text": "Second line"},
    ) == (
        "Document edited: brief.docx"
    )
    assert _invoke(
        tools["edit_document"],
        {
            "path": "brief.docx",
            "operation": "replace_text",
            "old_text": "First",
            "new_text": "Updated",
        },
    ) == "Document edited: brief.docx"

    text = _invoke(tools["read_document"], {"path": "brief.docx"})
    assert "Updated line" in text
    assert "Second line" in text


def test_excel_write_read_append_replace_sheet_and_set_cell(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    tools = _document_tools(tmp_path)

    assert _invoke(
        tools["write_document"],
        {"path": "data.xlsx", "sheet_rows": [["name", "score"], ["orange", 1]]},
    ) == "Document written: data.xlsx"
    assert "orange" in _invoke(tools["read_document"], {"path": "data.xlsx"})
    assert _invoke(
        tools["edit_document"],
        {"path": "data.xlsx", "operation": "append_rows", "sheet_rows": [["claw", 2]]},
    ) == "Document edited: data.xlsx"
    assert "claw" in _invoke(tools["read_document"], {"path": "data.xlsx"})
    assert _invoke(
        tools["edit_document"],
        {
            "path": "data.xlsx",
            "operation": "replace_sheet",
            "sheet_rows": [["name", "score"], ["reset", 3]],
        },
    ) == "Document edited: data.xlsx"
    assert _invoke(
        tools["edit_document"],
        {"path": "data.xlsx", "operation": "set_cell", "cell": "B2", "value": 4},
    ) == (
        "Document edited: data.xlsx"
    )

    text = _invoke(tools["read_document"], {"path": "data.xlsx"})
    assert "reset" in text
    assert "4" in text
    assert "claw" not in text


def test_pdf_write_read_append_and_regenerate(tmp_path: Path) -> None:
    pytest.importorskip("langchain_community")
    pytest.importorskip("pypdf")
    pytest.importorskip("reportlab")
    tools = _document_tools(tmp_path)

    assert _invoke(
        tools["write_document"],
        {"path": "report.pdf", "content": "First PDF page"},
    ) == (
        "Document written: report.pdf"
    )
    assert "First PDF page" in _invoke(tools["read_document"], {"path": "report.pdf"})
    assert _invoke(
        tools["edit_document"],
        {"path": "report.pdf", "operation": "append_text", "text": "Second PDF page"},
    ) == (
        "Document edited: report.pdf"
    )
    appended_text = _invoke(tools["read_document"], {"path": "report.pdf"})
    assert "First PDF page" in appended_text
    assert "Second PDF page" in appended_text
    assert _invoke(
        tools["edit_document"],
        {"path": "report.pdf", "operation": "regenerate_pdf", "text": "Fresh PDF"},
    ) == (
        "Document edited: report.pdf"
    )
    assert "Fresh PDF" in _invoke(tools["read_document"], {"path": "report.pdf"})


def test_pdf_write_reads_chinese_text(tmp_path: Path) -> None:
    """Verify PDF generation embeds a readable font for Chinese content."""

    pytest.importorskip("langchain_community")
    pytest.importorskip("pypdf")
    pytest.importorskip("reportlab")
    if not document_tools._find_cjk_pdf_font_paths():
        pytest.skip("No local CJK PDF font candidates available.")
    tools = _document_tools(tmp_path)

    assert _invoke(
        tools["write_document"],
        {"path": "chinese.pdf", "content": "Moka vs 北森 中文报告"},
    ) == (
        "Document written: chinese.pdf"
    )

    text = _invoke(tools["read_document"], {"path": "chinese.pdf"})
    assert "北森" in text
    assert "中文报告" in text
    assert text.count("■") < 3


def test_pdf_append_and_regenerate_read_chinese_text(tmp_path: Path) -> None:
    """Cover appended and regenerated PDF pages with Chinese text rendering."""

    pytest.importorskip("langchain_community")
    pytest.importorskip("pypdf")
    pytest.importorskip("reportlab")
    if not document_tools._find_cjk_pdf_font_paths():
        pytest.skip("No local CJK PDF font candidates available.")
    tools = _document_tools(tmp_path)

    assert _invoke(
        tools["write_document"],
        {"path": "mixed.pdf", "content": "Initial PDF page"},
    ) == (
        "Document written: mixed.pdf"
    )
    assert _invoke(
        tools["edit_document"],
        {"path": "mixed.pdf", "operation": "append_text", "text": "追加 北森 中文报告"},
    ) == (
        "Document edited: mixed.pdf"
    )
    appended_text = _invoke(tools["read_document"], {"path": "mixed.pdf"})
    assert "Initial PDF page" in appended_text
    assert "北森" in appended_text
    assert "中文报告" in appended_text
    assert appended_text.count("■") < 3

    assert _invoke(
        tools["edit_document"],
        {"path": "mixed.pdf", "operation": "regenerate_pdf", "text": "重写 中文报告"},
    ) == (
        "Document edited: mixed.pdf"
    )
    regenerated_text = _invoke(tools["read_document"], {"path": "mixed.pdf"})
    assert "重写" in regenerated_text
    assert "中文报告" in regenerated_text
    assert regenerated_text.count("■") < 3


def test_pdf_write_chinese_returns_tool_error_without_cjk_font(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Return an explicit tool error instead of writing garbled Chinese PDFs."""

    pytest.importorskip("reportlab")
    monkeypatch.setattr(document_tools, "_find_cjk_pdf_font_paths", lambda: [])
    tools = _document_tools(tmp_path)

    result = _invoke(
        tools["write_document"],
        {"path": "missing-font.pdf", "content": "北森 中文报告"},
    )

    assert result.startswith("Document tool error:")
    assert "Missing CJK font for PDF writing" in result
    assert not (tmp_path / "user-1" / "missing-font.pdf").exists()


def test_read_limits_large_text_files(tmp_path: Path) -> None:
    pytest.importorskip("langchain_community")
    tools = _document_tools(tmp_path, max_read_chars=5)

    _invoke(tools["write_document"], {"path": "long.txt", "content": "abcdefg"})

    result = _invoke(tools["read_document"], {"path": "long.txt"})

    assert result.startswith("abcde")
    assert "Document truncated" in result


def test_read_limits_large_xlsx_tables(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    tools = _document_tools(tmp_path, max_table_rows=2)

    _invoke(
        tools["write_document"],
        {"path": "table.xlsx", "sheet_rows": [["row", 1], ["row", 2], ["row", 3]]},
    )

    result = _invoke(tools["read_document"], {"path": "table.xlsx"})

    assert "Table truncated" in result


def test_missing_read_dependency_returns_tool_error(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    user_workspace = tmp_path / "user-1"
    user_workspace.mkdir()
    (user_workspace / "notes.txt").write_text("hello", encoding="utf-8")
    tools = _document_tools(tmp_path)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if name == "langchain_community.document_loaders":
            raise ImportError("missing langchain_community")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    result = _invoke(tools["read_document"], {"path": "notes.txt"})

    assert result.startswith("Document tool error:")
    assert "Missing dependency" in result


def test_unsupported_format_returns_tool_error(tmp_path: Path) -> None:
    tools = _document_tools(tmp_path)

    result = _invoke(tools["write_document"], {"path": "archive.zip", "content": "bad"})

    assert result.startswith("Document tool error:")
    assert "Unsupported write format" in result
