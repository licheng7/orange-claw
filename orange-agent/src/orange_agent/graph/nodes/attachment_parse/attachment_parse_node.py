"""Parse uploaded attachment metadata inside the outer LangGraph flow."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import html
import io
import json
import logging
import mimetypes
import re
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from orange_agent.attachments import ATTACHMENT_CONTEXT_STATE_KEY
from orange_agent.attachments.contracts import MAX_ATTACHMENT_BYTES
from orange_agent.attachments.processor import AttachmentProcessingError, StoredAttachment
from orange_agent.config import AgentConfig, AttachmentParseNodeConfig
from orange_agent.prompts.attachment import (
    render_attachment_document_summary_prompt,
    render_attachment_image_prompt,
    render_attachment_visual_unit_prompt,
)

logger = logging.getLogger("orange_agent")

ATTACHMENT_PARSE_RESULT_STATE_KEY = "attachment_parse_result"
ATTACHMENT_PARSE_COMPLETE_STATE_KEY = "attachment_parse_complete"

_TEXT_EXTENSIONS = {".txt"}
_MARKDOWN_EXTENSIONS = {".md", ".markdown"}
_HTML_EXTENSIONS = {".html", ".htm"}
_IMAGE_PROMPT = render_attachment_image_prompt().text
_DOCUMENT_SUMMARY_PROMPT = render_attachment_document_summary_prompt("").text.strip()
_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*]\(([^)\s]+)(?:\s+[^)]*)?\)")
_HTML_IMAGE_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*[\"']([^\"']+)[\"'][^>]*>",
    re.IGNORECASE,
)
_REMOTE_IMAGE_SCHEMES = {"http", "https"}
_PARSE_CACHE_VERSION = "v1"
_PARSE_CACHE_DIR = ".orange_agent/attachment_parse_cache"


@dataclass(frozen=True)
class ParsedAttachment:
    """Container for one parsed attachment result before graph-state serialization."""

    parsed_text: str
    parse_mode: str
    parsed_units: list[dict[str, Any]]
    complete: bool
    limits: dict[str, Any]
    has_multimodal_content: bool = False
    multimodal_reasons: list[str] | None = None
    rendered_units: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class MarkdownImageReference:
    """Describe one image reference discovered in Markdown text."""

    raw_url: str
    source: str
    is_remote: bool


class AttachmentParseNode:
    """Parse stored attachment files and write structured parse results to graph state."""

    def __init__(
        self,
        config: AttachmentParseNodeConfig,
        *,
        agent_config: AgentConfig | None = None,
    ) -> None:
        """Store node/workspace configuration and initialize parse-result caching."""

        self._config = config
        self._agent_config = agent_config
        self._parse_cache: dict[str, ParsedAttachment] = {}
        self._parse_cache_lock = threading.RLock()

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Parse the optional attachment after compliance review has allowed the turn.

        Remote Markdown images are skipped by default because interrupt replies
        cannot carry the original attachment context; the Markdown text remains
        available to the current turn with a skipped-remote-image status marker.
        """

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
        return await asyncio.to_thread(
            self._parse_sync,
            attachment,
        )

    def _parse_sync(
        self,
        attachment: dict[str, Any],
    ) -> dict[str, Any]:
        """Run blocking file and provider parsing work for one attachment.

        Any failure (missing/illegal path, corrupt file, parser-library or model
        error) degrades to an ``unsupported`` result with ``complete=False`` so the
        turn continues instead of failing; expected errors are degraded quietly while
        unexpected ones are logged with a stack trace before degrading.
        """

        try:
            stored = self._stored_attachment_from_context(attachment)
            parsed = self._parse_stored_attachment_cached(stored)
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
            "has_multimodal_content": parsed.has_multimodal_content,
            "multimodal_reasons": parsed.multimodal_reasons or [],
            "rendered_units": parsed.rendered_units or [],
        }
        return {
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [result],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: parsed.complete,
        }

    def _parse_stored_attachment_cached(
        self,
        attachment: StoredAttachment,
        *,
        remote_images_approved: bool | None = False,
    ) -> ParsedAttachment:
        """Parse an attachment once per content/config signature and cache the result.

        Successful parses and degraded ``unsupported`` failures use the same cache
        path so a replayed message does not repeatedly invoke parser libraries or
        multimodal models for identical attachment bytes.
        """

        cache_key = self._attachment_parse_cache_key(
            attachment,
            remote_images_approved=remote_images_approved,
        )
        cached = self._read_cached_parse(cache_key)
        if cached is not None:
            return cached
        try:
            if remote_images_approved is True:
                parsed = self._parse_stored_attachment(
                    attachment,
                    remote_images_approved=True,
                )
            else:
                parsed = self._parse_stored_attachment(attachment)
        except AttachmentProcessingError as exc:
            parsed = self._failed_parse(str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "agent.graph.attachment_parse.failed filename=%s mime=%s",
                attachment.original_filename,
                attachment.mime_type,
                exc_info=exc,
            )
            parsed = self._failed_parse(f"附件解析失败：{exc}")
        self._write_cached_parse(cache_key, parsed)
        return self._copy_parsed_attachment(parsed)

    def _attachment_parse_cache_key(
        self,
        attachment: StoredAttachment,
        *,
        remote_images_approved: bool | None,
    ) -> str:
        """Return a stable cache key for attachment content and parser settings."""

        fingerprint = {
            "version": _PARSE_CACHE_VERSION,
            "sha256": self._attachment_sha256(attachment.absolute_path),
            "filename_suffix": Path(attachment.original_filename).suffix.lower(),
            "mime_type": attachment.mime_type,
            "remote_images_approved": remote_images_approved is True,
            "limits": self._base_limits(),
            "model": self._config.model or "",
            "url": self._config.url or "",
        }
        rendered = json.dumps(fingerprint, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    def _attachment_sha256(self, path: Path) -> str:
        """Return the SHA-256 digest for a stored attachment file."""

        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _read_cached_parse(self, cache_key: str) -> ParsedAttachment | None:
        """Return a cached parse result from memory or disk when available."""

        with self._parse_cache_lock:
            cached = self._parse_cache.get(cache_key)
            if cached is not None:
                return self._copy_parsed_attachment(cached)
        disk_cached = self._read_disk_cached_parse(cache_key)
        if disk_cached is None:
            return None
        with self._parse_cache_lock:
            self._parse_cache[cache_key] = self._copy_parsed_attachment(disk_cached)
        return disk_cached

    def _write_cached_parse(self, cache_key: str, parsed: ParsedAttachment) -> None:
        """Store a parse result in memory and best-effort persistent disk cache."""

        parsed_copy = self._copy_parsed_attachment(parsed)
        with self._parse_cache_lock:
            self._parse_cache[cache_key] = parsed_copy
        self._write_disk_cached_parse(cache_key, parsed_copy)

    def _read_disk_cached_parse(self, cache_key: str) -> ParsedAttachment | None:
        """Load a persistent parse result, returning None when cache is absent/invalid."""

        path = self._disk_cache_path(cache_key)
        if path is None or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return self._parsed_attachment_from_cache_payload(payload)
        except Exception:  # noqa: BLE001
            logger.info(
                "agent.graph.attachment_parse.cache_read_failed cache_key=%s",
                cache_key,
                exc_info=True,
            )
            return None

    def _write_disk_cached_parse(
        self,
        cache_key: str,
        parsed: ParsedAttachment,
    ) -> None:
        """Persist one parse result to the workspace cache on a best-effort basis."""

        path = self._disk_cache_path(cache_key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    self._cache_payload_from_parsed_attachment(parsed),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001
            logger.info(
                "agent.graph.attachment_parse.cache_write_failed cache_key=%s",
                cache_key,
                exc_info=True,
            )

    def _disk_cache_path(self, cache_key: str) -> Path | None:
        """Return the workspace-local persistent cache path, or None when unavailable."""

        if self._agent_config is None:
            return None
        return self._agent_config.sandbox.workspace_dir.resolve() / _PARSE_CACHE_DIR / (
            f"{cache_key}.json"
        )

    def _cache_payload_from_parsed_attachment(
        self,
        parsed: ParsedAttachment,
    ) -> dict[str, Any]:
        """Serialize a parsed attachment for persistent cache storage."""

        return {
            "parsed_text": parsed.parsed_text,
            "parse_mode": parsed.parse_mode,
            "parsed_units": parsed.parsed_units,
            "complete": parsed.complete,
            "limits": parsed.limits,
            "has_multimodal_content": parsed.has_multimodal_content,
            "multimodal_reasons": parsed.multimodal_reasons or [],
            "rendered_units": parsed.rendered_units or [],
        }

    def _parsed_attachment_from_cache_payload(
        self,
        payload: Any,
    ) -> ParsedAttachment:
        """Deserialize and validate a persistent cache payload."""

        if not isinstance(payload, dict):
            raise ValueError("cached attachment parse payload must be an object")
        parsed_units = payload.get("parsed_units")
        multimodal_reasons = payload.get("multimodal_reasons")
        rendered_units = payload.get("rendered_units")
        limits = payload.get("limits")
        return ParsedAttachment(
            parsed_text=str(payload.get("parsed_text") or ""),
            parse_mode=str(payload.get("parse_mode") or "unsupported"),
            parsed_units=parsed_units if isinstance(parsed_units, list) else [],
            complete=bool(payload.get("complete", False)),
            limits=limits if isinstance(limits, dict) else self._base_limits(),
            has_multimodal_content=bool(payload.get("has_multimodal_content", False)),
            multimodal_reasons=(
                multimodal_reasons if isinstance(multimodal_reasons, list) else []
            ),
            rendered_units=rendered_units if isinstance(rendered_units, list) else [],
        )

    def _copy_parsed_attachment(self, parsed: ParsedAttachment) -> ParsedAttachment:
        """Return a defensive deep copy of cached parsed attachment data."""

        return copy.deepcopy(parsed)

    def _failed_parse(self, message: str) -> ParsedAttachment:
        """Return a degraded parse result that keeps the turn alive on parse failure."""

        return ParsedAttachment(
            parsed_text=message,
            parse_mode="unsupported",
            parsed_units=[],
            complete=False,
            limits=self._base_limits(),
            has_multimodal_content=False,
            multimodal_reasons=[],
            rendered_units=[],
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

    def _parse_stored_attachment(
        self,
        attachment: StoredAttachment,
        *,
        remote_images_approved: bool | None = False,
    ) -> ParsedAttachment:
        """Dispatch a stored attachment to the format-specific parser."""

        suffix = Path(attachment.original_filename).suffix.lower()
        mime_type = attachment.mime_type
        if mime_type.startswith("image/"):
            return self._parse_image(attachment)
        if suffix in _TEXT_EXTENSIONS or mime_type == "text/plain":
            return self._parse_text_attachment(attachment, parse_mode="text")
        if suffix in _MARKDOWN_EXTENSIONS or mime_type == "text/markdown":
            return self._parse_markdown(
                attachment,
                remote_images_approved=remote_images_approved,
            )
        if suffix in _HTML_EXTENSIONS or mime_type == "text/html":
            return self._parse_html(attachment)
        if suffix == ".pdf" or mime_type == "application/pdf":
            return self._parse_pdf(attachment)
        if suffix == ".docx":
            return self._parse_docx(attachment)
        if suffix == ".doc":
            raise AttachmentProcessingError(
                "附件解析失败：旧版 .doc Word 格式本期不支持，请转为 DOCX 或 PDF 后上传。"
            )
        if suffix == ".xlsx":
            return self._parse_xlsx(attachment)
        if suffix == ".xls":
            raise AttachmentProcessingError(
                "附件解析失败：旧版 .xls Excel 格式本期不支持，请转为 XLSX 或 PDF 后上传。"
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
            has_multimodal_content=True,
            multimodal_reasons=["image_attachment"],
            rendered_units=[
                {
                    "kind": "image",
                    "index": 1,
                    "source": attachment.original_filename,
                    "mime_type": attachment.mime_type,
                }
            ],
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

    def _parse_markdown(
        self,
        attachment: StoredAttachment,
        *,
        remote_images_approved: bool | None,
    ) -> ParsedAttachment:
        """Parse Markdown text and optionally describe referenced images visually."""

        text = attachment.absolute_path.read_text(encoding="utf-8", errors="replace")
        limited_text, text_complete = self._edge_limited_text(text)
        image_refs = self._markdown_image_references(text)
        if not image_refs:
            return ParsedAttachment(
                parsed_text=limited_text,
                parse_mode="markdown",
                parsed_units=[{"kind": "text", "chars": len(limited_text)}],
                complete=text_complete,
                limits=self._base_limits(),
            )

        try:
            local_units = self._markdown_local_image_units(attachment, image_refs)
            remote_units = self._markdown_remote_image_units(
                image_refs,
                approved=remote_images_approved is True,
            )
        except AttachmentProcessingError as exc:
            if limited_text.strip():
                return self._visual_text_fallback(
                    text=limited_text,
                    parse_mode="markdown_text_fallback",
                    parsed_units=[
                        {
                            "kind": "markdown_text",
                            "text": limited_text,
                            "complete": text_complete,
                            "chars": len(limited_text),
                        }
                    ],
                    text_complete=text_complete,
                    limits=self._base_limits(),
                    reasons=["markdown_image_prepare_failed"],
                    failure_message=str(exc),
                )
            raise
        reasons = self._markdown_multimodal_reasons(
            image_refs,
            local_units=local_units,
            remote_units=remote_units,
            remote_images_approved=remote_images_approved,
        )
        visual_units = local_units + remote_units
        if not visual_units:
            return ParsedAttachment(
                parsed_text=limited_text,
                parse_mode="markdown",
                parsed_units=[{"kind": "text", "chars": len(limited_text)}],
                complete=self._markdown_text_complete(text_complete, reasons),
                limits=self._base_limits(),
                has_multimodal_content=True,
                multimodal_reasons=reasons,
                rendered_units=[],
            )

        try:
            self._ensure_multimodal_model_configured()
        except AttachmentProcessingError as exc:
            if limited_text.strip():
                return self._visual_text_fallback(
                    text=limited_text,
                    parse_mode="markdown_text_fallback",
                    parsed_units=[
                        {
                            "kind": "markdown_text",
                            "text": limited_text,
                            "complete": text_complete,
                            "chars": len(limited_text),
                        }
                    ],
                    text_complete=text_complete,
                    limits=self._base_limits(),
                    reasons=reasons,
                    failure_message=str(exc),
                )
            raise
        image_parts: list[str] = []
        parsed_units: list[dict[str, Any]] = [
            {
                "kind": "markdown_text",
                "text": limited_text,
                "complete": text_complete,
                "chars": len(limited_text),
            }
        ]
        rendered_units: list[dict[str, Any]] = []
        for index, unit in enumerate(visual_units, start=1):
            try:
                description = self._call_multimodal_unit_model(
                    data_url=str(unit["data_url"]),
                    context=f"Markdown 图片 {index}，来源：{unit['source']}",
                )
            except AttachmentProcessingError as exc:
                if limited_text.strip():
                    return self._visual_text_fallback(
                        text=limited_text,
                        parse_mode="markdown_text_fallback",
                        parsed_units=parsed_units,
                        text_complete=text_complete,
                        limits=self._base_limits(),
                        reasons=reasons,
                        failure_message=str(exc),
                    )
                raise
            image_parts.append(f"[image={index} source={unit['source']}]\n{description}")
            parsed_units.append(
                {
                    "kind": "markdown_image",
                    "index": index,
                    "source": unit["source"],
                    "text": description,
                }
            )
            rendered_units.append(
                {
                    "kind": "markdown_image",
                    "index": index,
                    "source": unit["source"],
                    "mime_type": unit["mime_type"],
                    "remote": bool(unit["remote"]),
                }
            )
        parsed_text = "\n\n".join(
            part for part in [limited_text, *image_parts] if part.strip()
        )
        return ParsedAttachment(
            parsed_text=parsed_text,
            parse_mode="markdown_multimodal",
            parsed_units=parsed_units,
            complete=self._markdown_text_complete(text_complete, reasons),
            limits=self._base_limits(),
            has_multimodal_content=True,
            multimodal_reasons=reasons,
            rendered_units=rendered_units,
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
        """Extract PDF text or render pages when image content requires vision."""

        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise AttachmentProcessingError("附件解析失败：pypdf 未安装，无法解析 PDF。") from exc
        reader = PdfReader(str(attachment.absolute_path))
        total_pages = len(reader.pages)
        page_limit = min(self._config.max_document_pages, total_pages)
        units = []
        has_images = False
        text_extraction_failed = False
        for index in range(page_limit):
            page = reader.pages[index]
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
                text_extraction_failed = True
            has_images = has_images or self._pdf_page_has_images(page)
            units.append({"kind": "page", "page": index + 1, "text": text.strip()})
        combined = self._units_text(units)
        reasons = []
        if has_images:
            reasons.append("pdf_embedded_image")
        if text_extraction_failed:
            reasons.append("pdf_text_extract_failed")
        if not combined.strip():
            reasons.append("pdf_text_empty")
        if reasons:
            try:
                return self._parse_pdf_multimodal(
                    attachment,
                    page_limit=page_limit,
                    total_pages=total_pages,
                    reasons=reasons,
                )
            except AttachmentProcessingError as exc:
                if combined.strip():
                    return self._visual_text_fallback(
                        text=combined,
                        parse_mode="pdf_text_fallback",
                        parsed_units=units,
                        limits={**self._base_limits(), "total_pages": total_pages},
                        reasons=reasons,
                        failure_message=str(exc),
                    )
                raise
        parsed_text, text_complete = self._edge_limited_text(combined)
        return ParsedAttachment(
            parsed_text=parsed_text,
            parse_mode="pdf_text",
            parsed_units=units,
            complete=total_pages <= self._config.max_document_pages and text_complete,
            limits={**self._base_limits(), "total_pages": total_pages},
        )

    def _parse_pdf_multimodal(
        self,
        attachment: StoredAttachment,
        *,
        page_limit: int,
        total_pages: int,
        reasons: list[str],
    ) -> ParsedAttachment:
        """Render PDF pages to images and parse each page with the vision model."""

        self._ensure_multimodal_model_configured()
        rendered_pages = self._render_pdf_pages_as_data_urls(attachment, page_limit)
        parsed_units: list[dict[str, Any]] = []
        rendered_units: list[dict[str, Any]] = []
        parts: list[str] = []
        for rendered in rendered_pages:
            page_number = int(rendered["page"])
            description = self._call_multimodal_unit_model(
                data_url=str(rendered["data_url"]),
                context=f"PDF 第 {page_number} 页",
            )
            parts.append(f"[page={page_number}]\n{description}")
            parsed_units.append(
                {"kind": "page", "page": page_number, "text": description}
            )
            rendered_units.append(
                {"kind": "pdf_page_image", "page": page_number, "mime_type": "image/png"}
            )
        return ParsedAttachment(
            parsed_text="\n\n".join(parts),
            parse_mode="pdf_multimodal",
            parsed_units=parsed_units,
            complete=total_pages <= self._config.max_document_pages,
            limits={**self._base_limits(), "total_pages": total_pages},
            has_multimodal_content=True,
            multimodal_reasons=reasons,
            rendered_units=rendered_units,
        )

    def _parse_docx(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Extract DOCX text and reject visual DOCX content for this release."""

        if self._docx_has_media(attachment.absolute_path):
            raise AttachmentProcessingError(
                "附件解析失败：DOCX 中包含图片或嵌入媒体，"
                "本期暂不支持 DOCX 视觉解析，请转为 PDF 后上传。"
            )
        text = self._docx_text(attachment.absolute_path)
        chunks = self._document_chunks(text)
        parsed_text, text_complete = self._edge_limited_text(self._chunks_text(chunks))
        chunks_complete = all(bool(chunk.get("complete", True)) for chunk in chunks)
        return ParsedAttachment(
            parsed_text=parsed_text,
            parse_mode="docx_text",
            parsed_units=chunks,
            complete=text_complete and chunks_complete,
            limits=self._base_limits(),
        )

    def _parse_xlsx(self, attachment: StoredAttachment) -> ParsedAttachment:
        """Extract XLSX sheet rows or render sheets when visual content is present."""

        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise AttachmentProcessingError(
                "附件解析失败：openpyxl 未安装，无法解析 XLSX。"
            ) from exc
        workbook = load_workbook(str(attachment.absolute_path), read_only=False, data_only=True)
        try:
            text_extraction_failed = False
            try:
                units = self._xlsx_text_units(workbook)
            except Exception:
                units = []
                text_extraction_failed = True
            combined = self._units_text(units)
            has_visual_media = self._xlsx_has_visual_media(workbook)
            reasons = []
            if has_visual_media:
                reasons.append("xlsx_embedded_media")
            if text_extraction_failed:
                reasons.append("xlsx_text_extract_failed")
            if not combined.strip():
                reasons.append("xlsx_text_empty")
            if reasons:
                try:
                    return self._parse_xlsx_multimodal(workbook, reasons=reasons)
                except AttachmentProcessingError as exc:
                    if combined.strip():
                        return self._visual_text_fallback(
                            text=combined,
                            parse_mode="xlsx_text_fallback",
                            parsed_units=units,
                            limits=self._base_limits(),
                            reasons=reasons,
                            failure_message=str(exc),
                        )
                    raise
            parsed_text, complete = self._edge_limited_text(combined)
            return ParsedAttachment(
                parsed_text=parsed_text,
                parse_mode="xlsx_text",
                parsed_units=units,
                complete=complete,
                limits=self._base_limits(),
            )
        finally:
            workbook.close()

    def _parse_xlsx_multimodal(self, workbook: Any, *, reasons: list[str]) -> ParsedAttachment:
        """Render workbook sheets as approximate PNGs and parse them visually."""

        self._ensure_multimodal_model_configured()
        rendered_sheets = self._render_xlsx_sheets_as_data_urls(workbook)
        parsed_units: list[dict[str, Any]] = []
        rendered_units: list[dict[str, Any]] = []
        parts: list[str] = []
        for rendered in rendered_sheets:
            sheet_name = str(rendered["sheet"])
            description = self._call_multimodal_unit_model(
                data_url=str(rendered["data_url"]),
                context=f"XLSX 工作表 {sheet_name}",
            )
            parts.append(f"[sheet={sheet_name}]\n{description}")
            parsed_units.append({"kind": "sheet", "sheet": sheet_name, "text": description})
            rendered_units.append(
                {"kind": "xlsx_sheet_image", "sheet": sheet_name, "mime_type": "image/png"}
            )
        return ParsedAttachment(
            parsed_text="\n\n".join(parts),
            parse_mode="xlsx_multimodal",
            parsed_units=parsed_units,
            complete=True,
            limits=self._base_limits(),
            has_multimodal_content=True,
            multimodal_reasons=reasons,
            rendered_units=rendered_units,
        )

    def _markdown_image_references(self, text: str) -> list[MarkdownImageReference]:
        """Extract Markdown and HTML image references from Markdown text."""

        refs: list[MarkdownImageReference] = []
        for match in _MARKDOWN_IMAGE_RE.finditer(text):
            raw_url = match.group(1).strip()
            if raw_url:
                refs.append(self._markdown_image_reference(raw_url))
        for match in _HTML_IMAGE_RE.finditer(text):
            raw_url = match.group(1).strip()
            if raw_url:
                refs.append(self._markdown_image_reference(raw_url))
        return refs

    def _markdown_image_reference(self, raw_url: str) -> MarkdownImageReference:
        """Classify one Markdown image URL as remote or local-ish."""

        parsed = urllib.parse.urlparse(raw_url)
        return MarkdownImageReference(
            raw_url=raw_url,
            source=raw_url,
            is_remote=parsed.scheme.lower() in _REMOTE_IMAGE_SCHEMES,
        )

    def _markdown_local_image_units(
        self,
        attachment: StoredAttachment,
        image_refs: list[MarkdownImageReference],
    ) -> list[dict[str, Any]]:
        """Resolve workspace-local Markdown images into data URLs for the model."""

        units: list[dict[str, Any]] = []
        for ref in image_refs:
            if ref.is_remote:
                continue
            data_url = self._local_markdown_image_data_url(attachment, ref.raw_url)
            if data_url is None:
                continue
            units.append(
                {
                    "data_url": data_url,
                    "source": ref.source,
                    "mime_type": self._data_url_mime_type(data_url),
                    "remote": False,
                }
            )
        return units

    def _markdown_remote_image_units(
        self,
        image_refs: list[MarkdownImageReference],
        *,
        approved: bool,
    ) -> list[dict[str, Any]]:
        """Download approved remote Markdown images into bounded data URL units."""

        if not approved:
            return []
        units: list[dict[str, Any]] = []
        for ref in image_refs:
            if not ref.is_remote:
                continue
            data_url = self._fetch_remote_image_data_url(ref.raw_url)
            units.append(
                {
                    "data_url": data_url,
                    "source": ref.source,
                    "mime_type": self._data_url_mime_type(data_url),
                    "remote": True,
                }
            )
        return units

    def _markdown_multimodal_reasons(
        self,
        image_refs: list[MarkdownImageReference],
        *,
        local_units: list[dict[str, Any]],
        remote_units: list[dict[str, Any]],
        remote_images_approved: bool | None,
    ) -> list[str]:
        """Return stable reason labels for Markdown multimodal preflight state."""

        reasons: list[str] = []
        if local_units:
            reasons.append("markdown_local_image")
        if remote_units:
            reasons.append("markdown_remote_image")
        if any(ref.is_remote for ref in image_refs) and remote_images_approved is False:
            reasons.append("markdown_remote_image_skipped")
        if image_refs and not reasons:
            reasons.append("markdown_image_reference_unresolved")
        return reasons

    def _local_markdown_image_data_url(
        self,
        attachment: StoredAttachment,
        raw_url: str,
    ) -> str | None:
        """Return a data URL for a Markdown image that resolves inside the workspace."""

        parsed = urllib.parse.urlparse(raw_url)
        if parsed.scheme and parsed.scheme != "file":
            return None
        raw_path = urllib.parse.unquote(parsed.path or raw_url)
        image_path = Path(raw_path)
        if not image_path.is_absolute():
            image_path = attachment.absolute_path.parent / image_path
        try:
            resolved = image_path.resolve()
            workspace_root = self._workspace_root()
        except AttachmentProcessingError:
            return None
        if workspace_root != resolved and workspace_root not in resolved.parents:
            return None
        if not resolved.exists() or not resolved.is_file():
            return None
        content = resolved.read_bytes()
        mime_type = self._image_mime_type(
            mimetypes.guess_type(resolved.name)[0] or "",
            content,
        )
        if not mime_type.startswith("image/"):
            return None
        return self._data_url_from_bytes(content, mime_type=mime_type)

    def _fetch_remote_image_data_url(self, url: str) -> str:
        """Download one approved remote image under the attachment byte limit."""

        parsed = urllib.parse.urlparse(url)
        if parsed.scheme.lower() not in _REMOTE_IMAGE_SCHEMES:
            raise AttachmentProcessingError("附件解析失败：远程 Markdown 图片仅支持 http/https。")
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "orange-claw-attachment-parser/1.0"},
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self._config.model_timeout_seconds,
            ) as response:
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_ATTACHMENT_BYTES:
                    raise AttachmentProcessingError(
                        "附件解析失败：远程 Markdown 图片超过大小限制。"
                    )
                content = response.read(MAX_ATTACHMENT_BYTES + 1)
                if len(content) > MAX_ATTACHMENT_BYTES:
                    raise AttachmentProcessingError(
                        "附件解析失败：远程 Markdown 图片超过大小限制。"
                    )
                declared_mime = response.headers.get_content_type()
        except AttachmentProcessingError:
            raise
        except Exception as exc:
            raise AttachmentProcessingError(
                f"附件解析失败：远程 Markdown 图片下载失败（{exc}）。"
            ) from exc
        mime_type = self._image_mime_type(declared_mime, content)
        if not mime_type.startswith("image/"):
            raise AttachmentProcessingError("附件解析失败：远程 Markdown 链接不是可解析图片。")
        return self._data_url_from_bytes(content, mime_type=mime_type)

    def _docx_has_media(self, path: Path) -> bool:
        """Return whether a DOCX contains inline shapes or image relationships."""

        try:
            from docx import Document
        except ImportError as exc:
            raise AttachmentProcessingError(
                "附件解析失败：python-docx 未安装，无法检测 DOCX 媒体。"
            ) from exc
        document = Document(str(path))
        if len(document.inline_shapes) > 0:
            return True
        for relationship in document.part.rels.values():
            reltype = str(getattr(relationship, "reltype", ""))
            target = str(getattr(relationship, "target_ref", ""))
            if "image" in reltype.lower() or target.lower().startswith("media/"):
                return True
        return False

    def _xlsx_text_units(self, workbook: Any) -> list[dict[str, Any]]:
        """Extract tab-delimited sheet text from an openpyxl workbook."""

        units: list[dict[str, Any]] = []
        for sheet in workbook.worksheets:
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                rows.append("\t".join(values).rstrip())
            sheet_text = "\n".join(row for row in rows if row.strip())
            if sheet_text.strip():
                units.append({"kind": "sheet", "sheet": sheet.title, "text": sheet_text})
        return units

    def _xlsx_has_visual_media(self, workbook: Any) -> bool:
        """Return whether an XLSX workbook has sheet images or charts."""

        for sheet in workbook.worksheets:
            if getattr(sheet, "_images", None):
                return True
            if getattr(sheet, "_charts", None):
                return True
        return False

    def _render_xlsx_sheets_as_data_urls(self, workbook: Any) -> list[dict[str, Any]]:
        """Render each worksheet as an approximate PNG data URL."""

        return [
            {
                "sheet": sheet.title,
                "data_url": self._render_worksheet_as_data_url(sheet),
            }
            for sheet in workbook.worksheets
        ]

    def _render_worksheet_as_data_url(self, sheet: Any) -> str:
        """Draw one worksheet grid and embedded media hints into a PNG data URL."""

        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError as exc:
            raise AttachmentProcessingError("附件解析失败：Pillow 未安装，无法渲染 XLSX。") from exc
        max_row = max(1, min(int(sheet.max_row or 1), 40))
        max_col = max(1, min(int(sheet.max_column or 1), 10))
        cell_width = 160
        cell_height = 30
        media_height = (
            180
            if getattr(sheet, "_images", None) or getattr(sheet, "_charts", None)
            else 0
        )
        width = max_col * cell_width + 1
        height = max_row * cell_height + media_height + 1
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        for row_index in range(1, max_row + 1):
            for col_index in range(1, max_col + 1):
                left = (col_index - 1) * cell_width
                top = (row_index - 1) * cell_height
                right = left + cell_width
                bottom = top + cell_height
                draw.rectangle((left, top, right, bottom), outline="#B8C2CC")
                value = sheet.cell(row=row_index, column=col_index).value
                if value is not None:
                    draw.text(
                        (left + 5, top + 8),
                        self._truncate_cell_text(str(value)),
                        fill="#111827",
                        font=font,
                    )
        self._draw_worksheet_media_strip(
            draw,
            image,
            sheet,
            top=max_row * cell_height + 8,
            font=font,
        )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self._data_url_from_bytes(buffer.getvalue(), mime_type="image/png")

    def _draw_worksheet_media_strip(
        self,
        draw: Any,
        image: Any,
        sheet: Any,
        *,
        top: int,
        font: Any,
    ) -> None:
        """Draw embedded image thumbnails and chart placeholders below the table grid."""

        images = list(getattr(sheet, "_images", []) or [])
        charts = list(getattr(sheet, "_charts", []) or [])
        if not images and not charts:
            return
        draw.text((5, top), "Embedded media detected", fill="#111827", font=font)
        cursor_x = 5
        cursor_y = top + 24
        for image_obj in images[:4]:
            pasted = self._paste_openpyxl_image_thumbnail(
                image,
                image_obj,
                left=cursor_x,
                top=cursor_y,
            )
            if pasted:
                cursor_x += 130
            else:
                draw.rectangle(
                    (cursor_x, cursor_y, cursor_x + 110, cursor_y + 90),
                    outline="#64748B",
                )
                draw.text((cursor_x + 8, cursor_y + 36), "Image", fill="#334155", font=font)
                cursor_x += 130
        for chart in charts[:3]:
            draw.rectangle(
                (cursor_x, cursor_y, cursor_x + 130, cursor_y + 90),
                outline="#64748B",
            )
            title = str(getattr(chart, "title", "") or "Chart")
            draw.text(
                (cursor_x + 8, cursor_y + 36),
                self._truncate_cell_text(title),
                fill="#334155",
                font=font,
            )
            cursor_x += 145

    def _paste_openpyxl_image_thumbnail(
        self,
        canvas: Any,
        image_obj: Any,
        *,
        left: int,
        top: int,
    ) -> bool:
        """Paste an openpyxl embedded image thumbnail when bytes are accessible."""

        data_method = getattr(image_obj, "_data", None)
        if not callable(data_method):
            return False
        try:
            from PIL import Image

            embedded = Image.open(io.BytesIO(data_method())).convert("RGB")
            embedded.thumbnail((110, 90))
            canvas.paste(embedded, (left, top))
        except Exception:
            return False
        return True

    def _render_pdf_pages_as_data_urls(
        self,
        attachment: StoredAttachment,
        page_limit: int,
    ) -> list[dict[str, Any]]:
        """Render leading PDF pages to PNG data URLs with PyMuPDF."""

        try:
            import fitz
        except ImportError as exc:
            raise AttachmentProcessingError("附件解析失败：PyMuPDF 未安装，无法渲染 PDF。") from exc
        rendered: list[dict[str, Any]] = []
        with fitz.open(str(attachment.absolute_path)) as document:
            for index in range(min(page_limit, len(document))):
                page = document.load_page(index)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                png_bytes = pixmap.tobytes("png")
                rendered.append(
                    {
                        "page": index + 1,
                        "data_url": self._data_url_from_bytes(
                            png_bytes,
                            mime_type="image/png",
                        ),
                    }
                )
        return rendered

    def _pdf_page_has_images(self, page: Any) -> bool:
        """Detect image XObjects in a pypdf page without extracting image bytes."""

        resources = self._pdf_resolve(self._pdf_get(page, "/Resources"))
        xobjects = self._pdf_resolve(self._pdf_get(resources, "/XObject"))
        if not isinstance(xobjects, dict):
            return False
        for value in xobjects.values():
            if self._pdf_xobject_has_image(value):
                return True
        return False

    def _pdf_xobject_has_image(self, value: Any) -> bool:
        """Return whether a PDF XObject or nested form contains an image."""

        resolved = self._pdf_resolve(value)
        subtype = str(self._pdf_get(resolved, "/Subtype") or "")
        if subtype == "/Image":
            return True
        if subtype == "/Form":
            resources = self._pdf_resolve(self._pdf_get(resolved, "/Resources"))
            nested = self._pdf_resolve(self._pdf_get(resources, "/XObject"))
            if isinstance(nested, dict):
                return any(self._pdf_xobject_has_image(item) for item in nested.values())
        return False

    def _pdf_get(self, value: Any, key: str) -> Any:
        """Read a PDF dictionary key from pypdf objects and simple test doubles."""

        if value is None:
            return None
        getter = getattr(value, "get", None)
        if callable(getter):
            return getter(key)
        if isinstance(value, dict):
            return value.get(key)
        return None

    def _pdf_resolve(self, value: Any) -> Any:
        """Dereference pypdf indirect objects when the method is available."""

        get_object = getattr(value, "get_object", None)
        if callable(get_object):
            try:
                return get_object()
            except Exception:
                return value
        return value

    def _call_multimodal_unit_model(self, *, data_url: str, context: str) -> str:
        """Call the configured vision model for one rendered attachment unit."""

        self._ensure_multimodal_model_configured()
        prompt = render_attachment_visual_unit_prompt(context).text
        return self._call_openai_compatible_model(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
        )

    def _ensure_multimodal_model_configured(self) -> None:
        """Fail before visual rendering when no multimodal model is configured."""

        if not self._config.is_model_configured():
            raise AttachmentProcessingError("附件解析失败：附件解析模型未配置。")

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
        instead of claiming a summary for plain edge-truncated text. If the summary
        model fails after extraction succeeded, fall back to the bounded extracted text
        so the attachment remains usable for the current turn.
        """

        limited, _ = self._edge_limited_text(text)
        if not self._config.is_model_configured():
            return limited, False
        model_input = self._context_window_limited_text(limited)
        try:
            summary = self._call_openai_compatible_model(
                messages=[
                    {
                        "role": "user",
                        "content": render_attachment_document_summary_prompt(model_input).text,
                    }
                ]
            )
        except AttachmentProcessingError as exc:
            logger.warning(
                "agent.graph.attachment_parse.summary_failed_fallback error=%s",
                exc,
            )
            return limited, False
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

    def _visual_text_fallback(
        self,
        *,
        text: str,
        parse_mode: str,
        parsed_units: list[dict[str, Any]],
        limits: dict[str, Any],
        reasons: list[str],
        failure_message: str,
        text_complete: bool | None = None,
    ) -> ParsedAttachment:
        """Return extracted text when optional visual parsing cannot complete."""

        limited, edge_complete = self._edge_limited_text(text)
        complete = edge_complete if text_complete is None else text_complete and edge_complete
        fallback_reasons = list(reasons)
        if "visual_parse_failed" not in fallback_reasons:
            fallback_reasons.append("visual_parse_failed")
        return ParsedAttachment(
            parsed_text=(
                f"{limited}\n\n"
                f"（部分视觉内容未解析：{failure_message}）"
            ).strip(),
            parse_mode=parse_mode,
            parsed_units=parsed_units,
            complete=False if fallback_reasons else complete,
            limits=limits,
            has_multimodal_content=True,
            multimodal_reasons=fallback_reasons,
            rendered_units=[],
        )

    def _markdown_text_complete(self, text_complete: bool, reasons: list[str]) -> bool:
        """Return whether Markdown text plus referenced images were fully represented."""

        if "markdown_remote_image_skipped" in reasons:
            return False
        if "markdown_image_reference_unresolved" in reasons:
            return False
        return text_complete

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
        mime_type = self._image_mime_type(attachment.mime_type, content)
        return self._data_url_from_bytes(content, mime_type=mime_type)

    def _data_url_from_bytes(self, content: bytes, *, mime_type: str) -> str:
        """Return a base64 data URL for bytes sent to the vision model."""

        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    def _image_mime_type(self, declared_mime_type: str, content: bytes) -> str:
        """Prefer image magic headers when upload or response MIME metadata is weak."""

        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if content.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if content.startswith(b"GIF87a") or content.startswith(b"GIF89a"):
            return "image/gif"
        if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
            return "image/webp"
        return declared_mime_type or "application/octet-stream"

    def _data_url_mime_type(self, data_url: str) -> str:
        """Extract the MIME type prefix from a data URL for metadata only."""

        if not data_url.startswith("data:"):
            return ""
        header = data_url.split(",", 1)[0]
        return header[5:].split(";", 1)[0]

    def _workspace_root(self) -> Path:
        """Return the configured sandbox workspace root for local image resolution."""

        if self._agent_config is None:
            raise AttachmentProcessingError("附件解析失败：缺少 agent workspace 配置。")
        return self._agent_config.sandbox.workspace_dir.resolve()

    def _truncate_cell_text(self, value: str, limit: int = 24) -> str:
        """Return a compact cell label that fits the approximate XLSX rendering."""

        value = value.replace("\n", " ").strip()
        if len(value) <= limit:
            return value
        return f"{value[: limit - 3]}..."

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
