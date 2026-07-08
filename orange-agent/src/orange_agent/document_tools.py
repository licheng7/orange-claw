"""Workspace-scoped document read, write, and edit tools for Orange Agent."""

from __future__ import annotations

import csv
import io
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from orange_agent.config import AgentConfig, AgentDocumentsConfig
from orange_agent.workspace import (
    UserWorkspaceError,
    UserWorkspaceManager,
    normalize_workspace_mode,
    workspace_mode_allows_writes,
)

logger = logging.getLogger("orange_agent")

DocumentEditOperation = Literal[
    "append_text",
    "replace_text",
    "append_rows",
    "replace_sheet",
    "set_cell",
    "regenerate_pdf",
]

_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
_READ_SUFFIXES = _TEXT_SUFFIXES | {".pdf", ".docx", ".xlsx", ".xls"}
_WRITE_SUFFIXES = _TEXT_SUFFIXES | {".pdf", ".docx", ".xlsx"}
_PDF_DEFAULT_FONT = "Helvetica"
_PDF_FONT_SIZE = 10
_PDF_CJK_FONT_CANDIDATES = (
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
    Path("/System/Library/Fonts/STHeiti Medium.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/System/Library/Fonts/Songti.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf"),
    Path("/usr/share/fonts/opentype/source-han-sans/SourceHanSansCN-Regular.otf"),
)


def build_document_tools(config: AgentConfig) -> list[BaseTool]:
    """Create document tools that resolve the user workspace at tool runtime."""

    workspace_manager = UserWorkspaceManager(config.sandbox.workspace_dir)
    document_config = config.documents

    def read_document(path: str, config: RunnableConfig) -> str:
        """Read a document from the current user's workspace only.

        The path must be relative to the user workspace under the shared
        agent.sandbox.workspace_dir root. Do not pass /memories/... here; that
        namespace is MongoDB-backed virtual memory, not a local document path.
        """

        return _call_tool(
            "read_document",
            lambda: _read_document(
                path,
                _workspace_from_config(config, workspace_manager),
                document_config,
            ),
        )

    def write_document(
        path: str,
        content: str = "",
        sheet_rows: list[list[Any]] | None = None,
        sheet_name: str = "Sheet1",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        """Create or replace a document inside the current user's workspace.

        The path must be relative to the user workspace under the shared
        agent.sandbox.workspace_dir root. Do not pass /memories/... here; that
        namespace is MongoDB-backed virtual memory, not a local document path.
        Only call this during attachment, deliverable, or coding workspace tasks;
        ordinary chat and memory updates must use the MongoDB/Redis memory flow.
        """

        def action() -> str:
            """Validate workspace write policy and create the requested document."""

            _ensure_workspace_write_allowed(config)
            return _write_document(
                path,
                content,
                sheet_rows,
                sheet_name,
                _workspace_from_config(config, workspace_manager),
            )

        return _call_tool(
            "write_document",
            action,
        )

    def edit_document(
        path: str,
        operation: DocumentEditOperation,
        text: str = "",
        old_text: str = "",
        new_text: str = "",
        sheet_rows: list[list[Any]] | None = None,
        sheet_name: str = "Sheet1",
        cell: str = "",
        value: Any = "",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        """Edit one document inside the current user's workspace.

        The path must be relative to the user workspace under the shared
        agent.sandbox.workspace_dir root. Do not pass /memories/... here; that
        namespace is MongoDB-backed virtual memory, not a local document path.
        Only call this during attachment, deliverable, or coding workspace tasks;
        ordinary chat and memory updates must use the MongoDB/Redis memory flow.
        """

        def action() -> str:
            """Validate workspace write policy and edit the requested document."""

            _ensure_workspace_write_allowed(config)
            return _edit_document(
                path=path,
                operation=operation,
                text=text,
                old_text=old_text,
                new_text=new_text,
                sheet_rows=sheet_rows,
                sheet_name=sheet_name,
                cell=cell,
                value=value,
                workspace_dir=_workspace_from_config(config, workspace_manager),
            )

        return _call_tool(
            "edit_document",
            action,
        )

    return [
        StructuredTool.from_function(
            read_document,
            name="read_document",
            description=read_document.__doc__,
            args_schema=ReadDocumentArgs,
        ),
        StructuredTool.from_function(
            write_document,
            name="write_document",
            description=write_document.__doc__,
            args_schema=WriteDocumentArgs,
        ),
        StructuredTool.from_function(
            edit_document,
            name="edit_document",
            description=edit_document.__doc__,
            args_schema=EditDocumentArgs,
        ),
    ]


class ReadDocumentArgs(BaseModel):
    """Public argument schema for reading one workspace document."""

    path: str = Field(description="Workspace-relative document path.")


class WriteDocumentArgs(BaseModel):
    """Public argument schema for writing one workspace document."""

    path: str = Field(description="Workspace-relative document path.")
    content: str = Field(default="", description="Text, Markdown, CSV, Word, or PDF content.")
    sheet_rows: list[list[Any]] | None = Field(
        default=None,
        description="Optional explicit rows for .xlsx generation.",
    )
    sheet_name: str = Field(default="Sheet1", description="Excel worksheet name.")


class EditDocumentArgs(BaseModel):
    """Public argument schema for editing one workspace document."""

    path: str = Field(description="Workspace-relative document path.")
    operation: DocumentEditOperation = Field(description="Document edit operation.")
    text: str = Field(default="", description="Text to append or render.")
    old_text: str = Field(default="", description="Text to replace.")
    new_text: str = Field(default="", description="Replacement or regenerated text.")
    sheet_rows: list[list[Any]] | None = Field(
        default=None,
        description="Optional explicit rows for Excel edits.",
    )
    sheet_name: str = Field(default="Sheet1", description="Excel worksheet name.")
    cell: str = Field(default="", description="A1-style cell reference for set_cell.")
    value: Any = Field(default="", description="Cell value for set_cell.")


def _call_tool(tool_name: str, action: Callable[[], str]) -> str:
    """Return user-readable tool failures instead of leaking Python tracebacks."""

    try:
        return action()
    except DocumentToolError as exc:
        logger.warning("agent.documents.%s_failed error=%s", tool_name, exc)
        return f"Document tool error: {exc}"
    except Exception as exc:  # pragma: no cover - defensive boundary for agent tools.
        logger.exception("agent.documents.%s_unhandled", tool_name)
        detail = str(exc).strip() or type(exc).__name__
        return f"Document tool error: {detail}"


class DocumentToolError(RuntimeError):
    """Raised for expected document tool failures that should be returned to the model."""


def _workspace_from_config(
    config: RunnableConfig | None,
    workspace_manager: UserWorkspaceManager,
) -> Path:
    """Resolve runnable config metadata to a validated per-user workspace path."""

    user_id = _config_value(config, "user_id")
    try:
        return workspace_manager.workspace_for(user_id)
    except UserWorkspaceError as exc:
        raise DocumentToolError(f"Invalid user_id for document workspace: {exc}") from exc


def _ensure_workspace_write_allowed(config: RunnableConfig | None) -> None:
    """Raise a tool error when the current turn is not allowed to persist workspace files."""

    workspace_mode = _config_value(config, "workspace_mode")
    if workspace_mode_allows_writes(workspace_mode):
        return
    normalized = normalize_workspace_mode(workspace_mode)
    raise DocumentToolError(
        "Workspace writes are allowed only for attachment, deliverable, or coding tasks; "
        f"current workspace_mode={normalized}. Use memory tools for /memories/... data."
    )


def _config_value(config: RunnableConfig | None, key: str) -> object:
    """Read one request-scoped value from configurable first, then metadata."""

    if not isinstance(config, dict):
        return None
    configurable = config.get("configurable")
    if isinstance(configurable, dict) and key in configurable:
        return configurable[key]
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        return metadata.get(key)
    return None


def _read_document(
    path: str,
    workspace_dir: Path,
    config: AgentDocumentsConfig,
) -> str:
    """Read a supported file and apply configured text/table/page limits."""

    document_path = _resolve_workspace_path(path, workspace_dir, must_exist=True)
    suffix = document_path.suffix.lower()
    if suffix not in _READ_SUFFIXES:
        raise DocumentToolError(f"Unsupported read format: {suffix or '<none>'}.")

    if suffix in _TEXT_SUFFIXES:
        text = _read_text_with_loader(document_path)
    elif suffix == ".pdf":
        text = _read_pdf(document_path, config.max_pdf_pages)
    elif suffix == ".docx":
        text = _read_docx(document_path)
    elif suffix in {".xlsx", ".xls"}:
        text = _read_excel(document_path, config.max_table_rows)
    else:  # pragma: no cover - guarded by suffix check above.
        raise DocumentToolError(f"Unsupported read format: {suffix}.")

    return _limit_chars(text, config.max_read_chars)


def _write_document(
    path: str,
    content: str,
    sheet_rows: list[list[Any]] | None,
    sheet_name: str,
    workspace_dir: Path,
) -> str:
    """Write supported text, Word, Excel, or PDF documents."""

    document_path = _resolve_workspace_path(path, workspace_dir, must_exist=False)
    suffix = document_path.suffix.lower()
    if suffix not in _WRITE_SUFFIXES:
        raise DocumentToolError(f"Unsupported write format: {suffix or '<none>'}.")

    document_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix in _TEXT_SUFFIXES:
        document_path.write_text(content, encoding="utf-8")
    elif suffix == ".docx":
        _write_docx(document_path, content)
    elif suffix == ".xlsx":
        _write_xlsx(document_path, _coerce_sheet_rows(content, sheet_rows), sheet_name)
    elif suffix == ".pdf":
        _write_pdf(document_path, content)

    return f"Document written: {_workspace_relative(document_path, workspace_dir)}"


def _edit_document(
    *,
    path: str,
    operation: DocumentEditOperation,
    text: str,
    old_text: str,
    new_text: str,
    sheet_rows: list[list[Any]] | None,
    sheet_name: str,
    cell: str,
    value: Any,
    workspace_dir: Path,
) -> str:
    """Apply a conservative in-place edit to a supported document."""

    document_path = _resolve_workspace_path(path, workspace_dir, must_exist=True)
    suffix = document_path.suffix.lower()
    if suffix in _TEXT_SUFFIXES:
        _edit_text_file(document_path, operation, text, old_text, new_text)
    elif suffix == ".docx":
        _edit_docx(document_path, operation, text, old_text, new_text)
    elif suffix == ".xlsx":
        _edit_xlsx(document_path, operation, text, sheet_rows, sheet_name, cell, value)
    elif suffix == ".pdf":
        _edit_pdf(document_path, operation, text, old_text, new_text)
    else:
        raise DocumentToolError(f"Unsupported edit format: {suffix or '<none>'}.")

    return f"Document edited: {_workspace_relative(document_path, workspace_dir)}"


def _resolve_workspace_path(path: str, workspace_dir: Path, *, must_exist: bool) -> Path:
    """Resolve a tool path and reject absolute, parent, and symlink workspace escapes."""

    if not isinstance(path, str) or not path.strip():
        raise DocumentToolError("path must be a non-empty relative path.")
    requested = Path(path)
    if requested.is_absolute():
        raise DocumentToolError(
            "Absolute paths are not allowed; document tools only accept "
            "workspace-relative paths inside agent.sandbox.workspace_dir."
        )
    if ".." in requested.parts:
        raise DocumentToolError("Parent directory segments are not allowed.")

    workspace_root = workspace_dir.expanduser().resolve()
    candidate = workspace_root / requested
    if must_exist:
        if not candidate.exists():
            raise DocumentToolError(f"Document does not exist: {path}.")
        resolved = candidate.resolve()
    else:
        parent = candidate.parent
        resolved_parent = parent.resolve() if parent.exists() else _resolve_existing_parent(parent)
        resolved = resolved_parent / candidate.name

    if not _is_relative_to(resolved, workspace_root):
        raise DocumentToolError("Path escapes the configured document workspace.")
    return resolved


def _resolve_existing_parent(path: Path) -> Path:
    """Resolve the nearest existing parent so symlinked ancestors cannot escape."""

    missing_parts: list[str] = []
    current = path
    while not current.exists():
        missing_parts.append(current.name)
        parent = current.parent
        if parent == current:
            raise DocumentToolError("Unable to resolve document parent directory.")
        current = parent
    resolved = current.resolve()
    for part in reversed(missing_parts):
        resolved /= part
    return resolved


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether path is inside parent across supported Python versions."""

    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _workspace_relative(path: Path, workspace_dir: Path) -> str:
    """Return a display path relative to the configured workspace."""

    return str(path.resolve().relative_to(workspace_dir.expanduser().resolve()))


def _limit_chars(text: str, max_chars: int) -> str:
    """Truncate parsed document text with a clear notice when needed."""

    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n\n[Document truncated: omitted {omitted} characters.]"


def _read_text_with_loader(path: Path) -> str:
    """Read Markdown or text with LangChain TextLoader when available."""

    try:
        from langchain_community.document_loaders import TextLoader
    except ImportError as exc:
        raise DocumentToolError(
            "Missing dependency for text parsing: langchain-community."
        ) from exc

    docs = TextLoader(str(path), encoding="utf-8").load()
    return "\n\n".join(doc.page_content for doc in docs)


def _read_pdf(path: Path, max_pdf_pages: int) -> str:
    """Read PDF pages with LangChain PyPDFLoader and apply the page cap."""

    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for PDF parsing: langchain-community.") from exc

    docs = PyPDFLoader(str(path)).load()
    truncated = len(docs) > max_pdf_pages
    selected_docs = docs[:max_pdf_pages]
    text = "\n\n".join(doc.page_content for doc in selected_docs)
    if truncated:
        text += f"\n\n[PDF truncated: read first {max_pdf_pages} of {len(docs)} pages.]"
    return text


def _read_docx(path: Path) -> str:
    """Read Word document text with LangChain Docx2txtLoader."""

    try:
        from langchain_community.document_loaders import Docx2txtLoader
    except ImportError as exc:
        raise DocumentToolError(
            "Missing dependency for Word parsing: langchain-community."
        ) from exc

    docs = Docx2txtLoader(str(path)).load()
    return "\n\n".join(doc.page_content for doc in docs)


def _read_excel(path: Path, max_table_rows: int) -> str:
    """Read Excel content with LangChain and fall back to openpyxl for .xlsx files."""

    try:
        from langchain_community.document_loaders import UnstructuredExcelLoader

        docs = UnstructuredExcelLoader(str(path), mode="elements").load()
        text = "\n\n".join(doc.page_content for doc in docs)
        if text.strip():
            return _limit_table_lines(text, max_table_rows)
    except ImportError as exc:
        if path.suffix.lower() != ".xlsx":
            raise DocumentToolError(
                "Missing dependency for legacy Excel parsing: langchain-community and unstructured."
            ) from exc
        logger.warning("agent.documents.excel_loader_missing fallback=openpyxl error=%s", exc)
    except Exception as exc:
        if path.suffix.lower() != ".xlsx":
            raise DocumentToolError(f"Excel parser failed: {exc}") from exc
        logger.warning("agent.documents.excel_loader_failed fallback=openpyxl error=%s", exc)

    return _read_xlsx_with_openpyxl(path, max_table_rows)


def _limit_table_lines(text: str, max_table_rows: int) -> str:
    """Limit table-like loader output by rows when no workbook structure is available."""

    lines = text.splitlines()
    if len(lines) <= max_table_rows:
        return text
    omitted = len(lines) - max_table_rows
    return "\n".join(lines[:max_table_rows]) + f"\n[Table truncated: omitted {omitted} rows.]"


def _read_xlsx_with_openpyxl(path: Path, max_table_rows: int) -> str:
    """Read .xlsx worksheets with openpyxl as a structured fallback."""

    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for Excel parsing: openpyxl.") from exc

    workbook = load_workbook(path, data_only=True, read_only=True)
    parts: list[str] = []
    omitted = 0
    emitted = 0
    for worksheet in workbook.worksheets:
        parts.append(f"Sheet: {worksheet.title}")
        for row in worksheet.iter_rows(values_only=True):
            if emitted >= max_table_rows:
                omitted += 1
                continue
            parts.append("\t".join("" if value is None else str(value) for value in row))
            emitted += 1
    if omitted:
        parts.append(f"[Table truncated: omitted {omitted} rows.]")
    return "\n".join(parts)


def _write_docx(path: Path, content: str) -> None:
    """Create a simple Word document from lines of text and Markdown-style headings."""

    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for Word writing: python-docx.") from exc

    document = Document()
    for line in content.splitlines() or [""]:
        stripped = line.strip()
        if stripped.startswith("### "):
            document.add_heading(stripped[4:], level=3)
        elif stripped.startswith("## "):
            document.add_heading(stripped[3:], level=2)
        elif stripped.startswith("# "):
            document.add_heading(stripped[2:], level=1)
        else:
            document.add_paragraph(line)
    document.save(path)


def _coerce_sheet_rows(content: str, sheet_rows: list[list[Any]] | None) -> list[list[Any]]:
    """Use explicit rows or parse CSV text content for Excel generation."""

    if sheet_rows is not None:
        return sheet_rows
    if not content:
        return []
    reader = csv.reader(io.StringIO(content))
    return [list(row) for row in reader]


def _write_xlsx(path: Path, rows: list[list[Any]], sheet_name: str) -> None:
    """Create an .xlsx workbook with one sheet."""

    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for Excel writing: openpyxl.") from exc

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = _validate_sheet_name(sheet_name)
    for row in rows:
        worksheet.append(row)
    workbook.save(path)


def _write_pdf(path: Path, content: str) -> None:
    """Create a simple text PDF using reportlab with Unicode font fallback."""

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for PDF writing: reportlab.") from exc

    _render_pdf(path, content, canvas, letter, pdfmetrics, TTFont)


def _render_pdf(
    path: Path,
    content: str,
    canvas: Any,
    pagesize: tuple[float, float],
    pdfmetrics: Any,
    tt_font: Any,
) -> None:
    """Render wrapped plain text to a PDF file with a content-appropriate font."""

    pdf = canvas.Canvas(str(path), pagesize=pagesize)
    _draw_pdf_content(pdf, content, pagesize, pdfmetrics, tt_font)
    pdf.save()


def _draw_pdf_content(
    pdf: Any,
    content: str,
    pagesize: tuple[float, float],
    pdfmetrics: Any,
    tt_font: Any,
) -> None:
    """Draw wrapped plain text onto a ReportLab canvas and paginate as needed."""

    font_name = _select_pdf_font(content, pdfmetrics, tt_font)
    pdf.setFont(font_name, _PDF_FONT_SIZE)
    width, height = pagesize
    left = 72
    top = height - 72
    line_height = 14
    max_width = width - 2 * left
    y = top
    for raw_line in content.splitlines() or [""]:
        for line in _wrap_pdf_text(raw_line, max_width, font_name, _PDF_FONT_SIZE, pdfmetrics):
            if y < 72:
                pdf.showPage()
                pdf.setFont(font_name, _PDF_FONT_SIZE)
                y = top
            pdf.drawString(left, y, line)
            y -= line_height


def _select_pdf_font(content: str, pdfmetrics: Any, tt_font: Any) -> str:
    """Select Helvetica for Latin-1 text or register a CJK font for Unicode text."""

    if not _requires_cjk_pdf_font(content):
        return _PDF_DEFAULT_FONT

    font_name = _register_cjk_pdf_font(pdfmetrics, tt_font)
    if font_name:
        return font_name
    raise DocumentToolError(
        "Missing CJK font for PDF writing; install a CJK TrueType/OpenType font "
        "such as STHeiti, Arial Unicode, Noto Sans CJK, or Source Han Sans."
    )


def _requires_cjk_pdf_font(content: str) -> bool:
    """Return whether PDF content needs a font beyond ReportLab's Latin-1 defaults."""

    try:
        content.encode("latin-1")
    except UnicodeEncodeError:
        return True
    return False


def _register_cjk_pdf_font(pdfmetrics: Any, tt_font: Any) -> str | None:
    """Register the first usable local CJK font and return its ReportLab font name."""

    registered_names = set(pdfmetrics.getRegisteredFontNames())
    for index, font_path in enumerate(_find_cjk_pdf_font_paths()):
        font_name = f"OrangeClawCJK{index}"
        if font_name in registered_names:
            return font_name
        try:
            pdfmetrics.registerFont(tt_font(font_name, str(font_path)))
        except Exception as exc:
            logger.debug(
                "agent.documents.cjk_pdf_font_unusable path=%s error=%s",
                font_path,
                exc,
            )
            continue
        return font_name
    return None


def _find_cjk_pdf_font_paths() -> list[Path]:
    """Return existing CJK font candidates in the preferred registration order."""

    return [font_path for font_path in _PDF_CJK_FONT_CANDIDATES if font_path.exists()]


def _wrap_pdf_text(
    text: str,
    max_width: float,
    font_name: str,
    font_size: int,
    pdfmetrics: Any,
) -> list[str]:
    """Wrap one text line according to actual ReportLab font metrics."""

    if not text:
        return [""]
    chunks: list[str] = []
    remaining = text
    while _pdf_text_width(remaining, font_name, font_size, pdfmetrics) > max_width:
        split_at = _pdf_wrap_index(remaining, max_width, font_name, font_size, pdfmetrics)
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    chunks.append(remaining)
    return chunks


def _pdf_wrap_index(
    text: str,
    max_width: float,
    font_name: str,
    font_size: int,
    pdfmetrics: Any,
) -> int:
    """Find a line break index that fits the current PDF font metrics."""

    best = 1
    for index in range(1, len(text) + 1):
        if _pdf_text_width(text[:index], font_name, font_size, pdfmetrics) > max_width:
            break
        best = index
    split_at = text.rfind(" ", 0, best + 1)
    if split_at > 0:
        return split_at
    return best


def _pdf_text_width(text: str, font_name: str, font_size: int, pdfmetrics: Any) -> float:
    """Measure text width using the same font that will be drawn into the PDF."""

    return pdfmetrics.stringWidth(text, font_name, font_size)


def _edit_text_file(
    path: Path,
    operation: str,
    text: str,
    old_text: str,
    new_text: str,
) -> None:
    """Apply append or replace edits to Markdown/text files."""

    content = path.read_text(encoding="utf-8")
    if operation == "append_text":
        separator = "" if not content or content.endswith("\n") else "\n"
        path.write_text(f"{content}{separator}{text}", encoding="utf-8")
        return
    if operation == "replace_text":
        _require_old_text(old_text)
        path.write_text(content.replace(old_text, new_text), encoding="utf-8")
        return
    raise DocumentToolError(f"Unsupported text edit operation: {operation}.")


def _edit_docx(path: Path, operation: str, text: str, old_text: str, new_text: str) -> None:
    """Apply append or text replacement edits to Word paragraphs and table cells."""

    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for Word editing: python-docx.") from exc

    document = Document(path)
    if operation == "append_text":
        for line in text.splitlines() or [""]:
            document.add_paragraph(line)
    elif operation == "replace_text":
        _require_old_text(old_text)
        for paragraph in document.paragraphs:
            if old_text in paragraph.text:
                paragraph.text = paragraph.text.replace(old_text, new_text)
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if old_text in cell.text:
                        cell.text = cell.text.replace(old_text, new_text)
    else:
        raise DocumentToolError(f"Unsupported Word edit operation: {operation}.")
    document.save(path)


def _edit_xlsx(
    path: Path,
    operation: str,
    text: str,
    sheet_rows: list[list[Any]] | None,
    sheet_name: str,
    cell: str,
    value: Any,
) -> None:
    """Apply row, sheet, or cell edits to .xlsx files."""

    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for Excel editing: openpyxl.") from exc

    workbook = load_workbook(path)
    target_sheet = _validate_sheet_name(sheet_name)
    worksheet = workbook[target_sheet] if target_sheet in workbook.sheetnames else workbook.active

    if operation == "append_rows":
        for row in _coerce_sheet_rows(text, sheet_rows):
            worksheet.append(row)
    elif operation == "replace_sheet":
        rows = _coerce_sheet_rows(text, sheet_rows)
        if target_sheet in workbook.sheetnames:
            index = workbook.sheetnames.index(target_sheet)
            del workbook[target_sheet]
            worksheet = workbook.create_sheet(target_sheet, index)
        else:
            worksheet = workbook.create_sheet(target_sheet)
        for row in rows:
            worksheet.append(row)
    elif operation == "set_cell":
        if not re.fullmatch(r"[A-Za-z]{1,3}[1-9][0-9]*", cell.strip()):
            raise DocumentToolError("cell must be an A1-style reference such as B2.")
        worksheet[cell.strip().upper()] = value
    else:
        raise DocumentToolError(f"Unsupported Excel edit operation: {operation}.")
    workbook.save(path)


def _edit_pdf(path: Path, operation: str, text: str, old_text: str, new_text: str) -> None:
    """Apply PDF v1 edits by appending a page or regenerating from text."""

    if operation == "append_text":
        _append_pdf_text_page(path, text)
        return
    if operation == "regenerate_pdf":
        content = new_text if new_text else text
        _write_pdf(path, content)
        return
    raise DocumentToolError(f"Unsupported PDF edit operation: {operation}.")


def _append_pdf_text_page(path: Path, text: str) -> None:
    """Append a generated text page to an existing PDF."""

    try:
        from pypdf import PdfReader, PdfWriter
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas
    except ImportError as exc:
        raise DocumentToolError("Missing dependency for PDF editing: pypdf and reportlab.") from exc

    packet = io.BytesIO()
    _render_pdf_to_buffer(packet, text, canvas, letter, pdfmetrics, TTFont)
    packet.seek(0)

    reader = PdfReader(str(path))
    appended_reader = PdfReader(packet)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    for page in appended_reader.pages:
        writer.add_page(page)
    with path.open("wb") as file:
        writer.write(file)


def _render_pdf_to_buffer(
    buffer: io.BytesIO,
    content: str,
    canvas: Any,
    pagesize: tuple[float, float],
    pdfmetrics: Any,
    tt_font: Any,
) -> None:
    """Render wrapped plain text PDF content into an in-memory buffer."""

    pdf = canvas.Canvas(buffer, pagesize=pagesize)
    _draw_pdf_content(pdf, content, pagesize, pdfmetrics, tt_font)
    pdf.save()


def _require_old_text(old_text: str) -> None:
    """Require a search string for replace operations."""

    if not old_text:
        raise DocumentToolError("old_text is required for replace_text.")


def _validate_sheet_name(sheet_name: str) -> str:
    """Validate an Excel sheet name before handing it to openpyxl."""

    normalized = sheet_name.strip()
    if not normalized:
        raise DocumentToolError("sheet_name must not be empty.")
    if len(normalized) > 31 or any(char in normalized for char in r"[]:*?/\\"):
        raise DocumentToolError("sheet_name is not a valid Excel worksheet name.")
    return normalized
