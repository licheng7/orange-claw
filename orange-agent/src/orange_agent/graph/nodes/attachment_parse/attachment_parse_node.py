"""Parse uploaded attachment metadata inside the outer LangGraph flow."""

from __future__ import annotations

import asyncio
import base64
import html
import logging
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from orange_agent.attachments import ATTACHMENT_CONTEXT_STATE_KEY
from orange_agent.attachments.processor import AttachmentProcessingError, StoredAttachment
from orange_agent.config import AgentConfig, AttachmentParseNodeConfig
from orange_agent.prompts.attachment import (
    render_attachment_document_summary_prompt,
    render_attachment_image_prompt,
)

logger = logging.getLogger("orange_agent")

ATTACHMENT_PARSE_RESULT_STATE_KEY = "attachment_parse_result"
ATTACHMENT_PARSE_COMPLETE_STATE_KEY = "attachment_parse_complete"

_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
_HTML_EXTENSIONS = {".html", ".htm"}
_IMAGE_PROMPT = render_attachment_image_prompt().text
_DOCUMENT_SUMMARY_PROMPT = render_attachment_document_summary_prompt("").text.strip()


@dataclass(frozen=True)
class ParsedAttachment:
    """Container for one parsed attachment result before graph-state serialization."""

    parsed_text: str
    parse_mode: str
    parsed_units: list[dict[str, Any]]
    complete: bool
    limits: dict[str, Any]


class AttachmentParseNode:
    """Parse stored attachment files and write structured parse results to graph state."""

    def __init__(
        self,
        config: AttachmentParseNodeConfig,
        *,
        agent_config: AgentConfig | None = None,
    ) -> None:
        """Store node and workspace configuration used to locate uploaded files."""

        self._config = config
        self._agent_config = agent_config

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Parse the optional attachment after compliance review has allowed the turn."""

        if not self._config.enabled:
            return {
                ATTACHMENT_PARSE_RESULT_STATE_KEY: [],
                ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
            }
        attachment = state.get(ATTACHMENT_CONTEXT_STATE_KEY)
        if not isinstance(attachment, dict) or not attachment:
            return {
                ATTACHMENT_PARSE_RESULT_STATE_KEY: [],
                ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
            }
        return await asyncio.to_thread(self._parse_sync, attachment)

    def _parse_sync(self, attachment: dict[str, Any]) -> dict[str, Any]:
        """Run blocking file and provider parsing work for one attachment.

        Any failure (missing/illegal path, corrupt file, parser-library or model
        error) degrades to an ``unsupported`` result with ``complete=False`` so the
        turn continues instead of failing; expected errors are degraded quietly while
        unexpected ones are logged with a stack trace before degrading.
        """

        try:
            stored = self._stored_attachment_from_context(attachment)
            parsed = self._parse_stored_attachment(stored)
        except AttachmentProcessingError as exc:
            parsed = self._failed_parse(str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.graph.attachment_parse.failed filename=%s mime=%s",
                attachment.get("filename"),
                attachment.get("mime_type"),
                exc_info=exc,
            )
            parsed = self._failed_parse(f"附件解析失败：{exc}")
        result = {
            **attachment,
            "parsed_text": parsed.parsed_text,
            "parse_mode": parsed.parse_mode,
            "parsed_units": parsed.parsed_units,
            "limits": parsed.limits,
        }
        return {
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [result],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: parsed.complete,
        }

    def _failed_parse(self, message: str) -> ParsedAttachment:
        """Return a degraded parse result that keeps the turn alive on parse failure."""

        return ParsedAttachment(
            parsed_text=message,
            parse_mode="unsupported",
            parsed_units=[],
            complete=False,
            limits=self._base_limits(),
        )

    def _stored_attachment_from_context(self, attachment: dict[str, Any]) -> StoredAttachment:
        """Rehydrate stored attachment path data from JSON-safe graph metadata."""

        if self._agent_config is None:
            raise AttachmentProcessingError("附件解析失败：缺少 agent workspace 配置。")
        relative_path = str(attachment.get("temporary_relative_path") or "").strip()
        if not relative_path:
            raise AttachmentProcessingError("附件解析失败：缺少附件临时路径。")
        workspace_root = self._agent_config.sandbox.workspace_dir.resolve()
        absolute_path = (workspace_root / relative_path).resolve()
        if workspace_root != absolute_path and workspace_root not in absolute_path.parents:
            raise AttachmentProcessingError("附件解析失败：附件路径非法。")
        if not absolute_path.exists() or not absolute_path.is_file():
            raise AttachmentProcessingError("附件解析失败：附件文件不存在。")
        original_filename = str(attachment.get("filename") or absolute_path.name)
        return StoredAttachment(
            original_filename=original_filename,
            safe_filename=absolute_path.name,
            mime_type=str(attachment.get("mime_type") or ""),
            size_bytes=int(attachment.get("size_bytes") or absolute_path.stat().st_size),
            absolute_path=absolute_path,
            relative_path=relative_path,
        )

    def _parse_stored_attachment(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Dispatch a stored attachment to the format-specific parser."""

        suffix = Path(attachment.original_filename).suffix.lower()
        mime_type = attachment.mime_type
        if mime_type.startswith("image/"):
            return self._parse_image(attachment)
        if suffix in _TEXT_EXTENSIONS or mime_type in {"text/plain", "text/markdown"}:
            parse_mode = "markdown" if suffix in {".md", ".markdown"} else "text"
            return self._parse_text_attachment(attachment, parse_mode=parse_mode)
        if suffix in _HTML_EXTENSIONS or mime_type == "text/html":
            return self._parse_html(attachment)
        if suffix == ".pdf" or mime_type == "application/pdf":
            return self._parse_pdf(attachment)
        if suffix == ".docx":
            return self._parse_docx(attachment)
        if suffix == ".doc":
            raise AttachmentProcessingError(
                "附件解析失败：暂不支持旧版 .doc Word 格式，请转换为 .docx。"
            )
        if suffix == ".xlsx":
            return self._parse_xlsx(attachment)
        if suffix == ".xls":
            raise AttachmentProcessingError(
                "附件解析失败：暂不支持旧版 .xls Excel 格式，请转换为 .xlsx。"
            )
        raise AttachmentProcessingError(f"附件解析失败：不支持的附件类型 {mime_type or suffix}。")

    def _parse_image(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Parse an image attachment through an OpenAI-compatible multimodal model."""

        text = self._call_openai_compatible_model(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self._image_data_url(attachment)},
                        },
                        {"type": "text", "text": _IMAGE_PROMPT},
                    ],
                }
            ]
        )
        return ParsedAttachment(
            parsed_text=text,
            parse_mode="image_multimodal",
            parsed_units=[{"kind": "image", "index": 1}],
            complete=True,
            limits=self._base_limits(),
        )

    def _parse_text_attachment(
        self,
        attachment: StoredAttachment,
        *,
        parse_mode: str,
    ) -> ParsedAttachment:
        """Extract UTF-8 text, preserving Markdown structure and edge truncating."""

        text = attachment.absolute_path.read_text(encoding="utf-8", errors="replace")
        limited, complete = self._edge_limited_text(text)
        return ParsedAttachment(
            parsed_text=limited,
            parse_mode=parse_mode,
            parsed_units=[{"kind": "text", "chars": len(limited)}],
            complete=complete,
            limits=self._base_limits(),
        )

    def _parse_html(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Extract visible text from HTML while ignoring script and style content."""

        raw = attachment.absolute_path.read_text(encoding="utf-8", errors="replace")
        parser = VisibleTextHTMLParser()
        parser.feed(raw)
        text = parser.visible_text()
        limited, complete = self._edge_limited_text(text)
        return ParsedAttachment(
            parsed_text=limited,
            parse_mode="html_text",
            parsed_units=[{"kind": "html_text", "chars": len(limited)}],
            complete=complete,
            limits=self._base_limits(),
        )

    def _parse_pdf(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Extract the configured leading PDF pages and summarize when model is configured."""

        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise AttachmentProcessingError("附件解析失败：pypdf 未安装，无法解析 PDF。") from exc
        reader = PdfReader(str(attachment.absolute_path))
        total_pages = len(reader.pages)
        page_limit = min(self._config.max_document_pages, total_pages)
        units = []
        for index in range(page_limit):
            text = reader.pages[index].extract_text() or ""
            units.append({"kind": "page", "page": index + 1, "text": text.strip()})
        combined = self._units_text(units)
        if combined.strip():
            parsed_text, summarized = self._summarize_document_text(combined)
        else:
            parsed_text, summarized = "", False
        return ParsedAttachment(
            parsed_text=parsed_text,
            parse_mode=f"pdf_{'summary' if summarized else 'text'}",
            parsed_units=units,
            complete=total_pages <= self._config.max_document_pages,
            limits={**self._base_limits(), "total_pages": total_pages},
        )

    def _parse_docx(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Extract DOCX paragraphs and summarize them when model settings are present."""

        text = self._docx_text(attachment.absolute_path)
        chunks = self._document_chunks(text)
        if text.strip():
            parsed_text, summarized = self._summarize_document_text(self._chunks_text(chunks))
        else:
            parsed_text, summarized = "", False
        return ParsedAttachment(
            parsed_text=parsed_text,
            parse_mode=f"docx_{'summary' if summarized else 'text'}",
            parsed_units=chunks,
            complete=True,
            limits=self._base_limits(),
        )

    def _parse_xlsx(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Extract XLSX sheet rows and summarize them when model settings are present."""

        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise AttachmentProcessingError(
                "附件解析失败：openpyxl 未安装，无法解析 XLSX。"
            ) from exc
        workbook = load_workbook(str(attachment.absolute_path), read_only=True, data_only=True)
        units: list[dict[str, Any]] = []
        for sheet in workbook.worksheets:
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                rows.append("\t".join(values).rstrip())
            sheet_text = "\n".join(row for row in rows if row.strip())
            if sheet_text.strip():
                units.append({"kind": "sheet", "sheet": sheet.title, "text": sheet_text})
        if units:
            parsed_text, summarized = self._summarize_document_text(self._units_text(units))
        else:
            parsed_text, summarized = "", False
        return ParsedAttachment(
            parsed_text=parsed_text,
            parse_mode=f"xlsx_{'summary' if summarized else 'text'}",
            parsed_units=units,
            complete=True,
            limits=self._base_limits(),
        )

    def _docx_text(self, path: Path) -> str:
        """Extract text from a DOCX file using available lightweight libraries."""

        try:
            import docx2txt
        except ImportError:
            docx2txt = None
        if docx2txt is not None:
            return str(docx2txt.process(str(path)) or "")
        try:
            from docx import Document
        except ImportError as exc:
            raise AttachmentProcessingError(
                "附件解析失败：docx2txt 或 python-docx 未安装，无法解析 DOCX。"
            ) from exc
        document = Document(str(path))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    def _summarize_document_text(self, text: str) -> tuple[str, bool]:
        """Summarize extracted document text when a model is configured, else truncate.

        Returns ``(text, summarized)`` where ``summarized`` is True only when the model
        actually produced a summary, so callers can label the parse mode accurately
        instead of claiming a summary for plain edge-truncated text.
        """

        limited, _ = self._edge_limited_text(text)
        if not self._config.is_model_configured():
            return limited, False
        model_input = self._context_window_limited_text(limited)
        summary = self._call_openai_compatible_model(
            messages=[
                {
                    "role": "user",
                    "content": render_attachment_document_summary_prompt(model_input).text,
                }
            ]
        )
        return summary, True

    def _context_window_limited_text(self, text: str) -> str:
        """Return extracted text bounded by the configured model context window."""

        if len(text) <= self._config.context_window:
            return text
        return text[: self._config.context_window]

    def _call_openai_compatible_model(self, *, messages: list[dict[str, Any]]) -> str:
        """Call the configured OpenAI-compatible chat model and return assistant text."""

        if not self._config.is_model_configured():
            raise AttachmentProcessingError("附件解析失败：附件解析模型未配置。")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise AttachmentProcessingError(
                "附件解析失败：openai 未安装，无法调用解析模型。"
            ) from exc
        client = OpenAI(
            api_key=self._config.api_key.get_secret_value() if self._config.api_key else "",
            base_url=self._config.url,
            timeout=self._config.model_timeout_seconds,
            max_retries=0,
        )
        try:
            response = client.chat.completions.create(
                model=str(self._config.model),
                messages=messages,
            )
        except Exception as exc:
            raise AttachmentProcessingError(f"附件解析失败：模型调用失败（{exc}）。") from exc
        text = self._extract_response_text(response)
        if not text.strip():
            raise AttachmentProcessingError("附件解析失败：模型未返回文本。")
        return text.strip()

    def _extract_response_text(self, response: Any) -> str:
        """Extract assistant content from common OpenAI-compatible response shapes."""

        choices = _mapping_get(response, "choices")
        if isinstance(choices, list) and choices:
            message = _mapping_get(choices[0], "message")
            content = _mapping_get(message, "content")
            return self._content_text(content)
        dumped = _model_dump(response)
        if dumped is not None:
            choices = dumped.get("choices")
            if isinstance(choices, list) and choices:
                message = _mapping_get(choices[0], "message")
                return self._content_text(_mapping_get(message, "content"))
        return self._content_text(_mapping_get(response, "content"))

    def _content_text(self, content: Any) -> str:
        """Normalize OpenAI-compatible content parts into text."""

        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(part.strip() for part in parts if part.strip())
        if isinstance(content, dict) and isinstance(content.get("text"), str):
            return content["text"].strip()
        return ""

    def _edge_limited_text(self, text: str) -> tuple[str, bool]:
        """Return whole text or leading/trailing edges with an omission marker."""

        edge_chars = self._config.text_edge_chars
        if len(text) <= edge_chars * 2:
            return text, True
        return f"{text[:edge_chars]}\n...\n{text[-edge_chars:]}", False

    def _document_chunks(self, text: str) -> list[dict[str, Any]]:
        """Split extracted document text into edge-limited chunks for state output."""

        limited, complete = self._edge_limited_text(text)
        return [{"kind": "chunk", "index": 1, "text": limited, "complete": complete}]

    def _units_text(self, units: list[dict[str, Any]]) -> str:
        """Render extracted units into stable text for summarization."""

        parts: list[str] = []
        for unit in units:
            label = unit.get("page") or unit.get("sheet") or unit.get("index") or len(parts) + 1
            text = str(unit.get("text") or "").strip()
            if text:
                parts.append(f"[{label}]\n{text}")
        return "\n\n".join(parts)

    def _chunks_text(self, chunks: list[dict[str, Any]]) -> str:
        """Render chunk dictionaries into text for downstream summarization."""

        return self._units_text(chunks)

    def _image_data_url(self, attachment: StoredAttachment) -> str:
        """Return a data URL for the stored image file."""

        content = attachment.absolute_path.read_bytes()
        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{attachment.mime_type};base64,{encoded}"

    def _base_limits(self) -> dict[str, int]:
        """Return configured parser limits included with every parse result."""

        return {
            "text_edge_chars": self._config.text_edge_chars,
            "max_document_pages": self._config.max_document_pages,
            "context_window": self._config.context_window,
        }


class VisibleTextHTMLParser(HTMLParser):
    """Collect visible HTML text while skipping script and style subtrees."""

    def __init__(self) -> None:
        """Initialize parser buffers and skip-depth tracking."""

        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track script/style sections whose text should be ignored."""

        _ = attrs
        if tag.lower() in {"script", "style"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        """Leave ignored script/style sections when their end tag appears."""

        if tag.lower() in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        """Append visible text data outside ignored sections."""

        if self._skip_depth == 0 and data.strip():
            self._parts.append(html.unescape(data.strip()))

    def visible_text(self) -> str:
        """Return normalized visible text collected from the HTML document."""

        return "\n".join(self._parts)


def _mapping_get(value: Any, key: str) -> Any:
    """Read a key from dict-like or SDK object response values."""

    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _model_dump(value: Any) -> dict[str, Any] | None:
    """Return a Pydantic/OpenAI SDK dump when available."""

    dump = getattr(value, "model_dump", None)
    if not callable(dump):
        return None
    dumped = dump()
    return dumped if isinstance(dumped, dict) else None
