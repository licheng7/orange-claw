"""Attachment preparation helpers for local chat uploads."""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import shlex
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}


class AttachmentError(ValueError):
    """Raised when a pasted local file cannot be attached to the chat turn."""


@dataclass(frozen=True)
class PreparedAttachment:
    """Wire-format metadata and encoded content for one local attachment."""

    filename: str
    mime_type: str
    size_bytes: int
    content_base64: str

    def to_payload(self) -> dict[str, object]:
        """Return the JSON-serializable chat attachment payload."""

        return {
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "content_base64": self.content_base64,
        }


@dataclass(frozen=True)
class PreparedSubmission:
    """Cleaned chat content plus attachment payloads ready for gateway submission."""

    content: str
    attachments: list[dict[str, object]]


class ChatAttachmentManager:
    """Prepare and track the single attachment allowed for the next chat message."""

    def __init__(self, max_size_bytes: int = MAX_ATTACHMENT_BYTES) -> None:
        """Store upload limits and initialize the empty attachment slot."""

        self._max_size_bytes = max_size_bytes
        self._attachment: PreparedAttachment | None = None

    @property
    def attachment(self) -> PreparedAttachment | None:
        """Return the currently attached file, if one is pending."""

        return self._attachment

    def attach_pasted_path(self, pasted_text: str) -> PreparedAttachment:
        """Attach a single file path or file URI parsed from terminal paste text."""

        if self._attachment is not None:
            raise AttachmentError("一次只能附加 1 个文件，请先清除当前附件。")
        path = _single_path_from_paste(pasted_text)
        attachment = self._prepare_file(path)
        self._attachment = attachment
        return attachment

    async def attach_pasted_path_async(self, pasted_text: str) -> PreparedAttachment:
        """Async variant that runs file read + base64 off the event loop.

        Reading and base64-encoding a file (up to 10 MiB) is blocking and CPU-bound;
        running it in the default thread executor keeps the single-threaded Textual
        UI responsive while a large attachment is prepared.
        """

        if self._attachment is not None:
            raise AttachmentError("一次只能附加 1 个文件，请先清除当前附件。")
        path = _single_path_from_paste(pasted_text)
        attachment = await asyncio.to_thread(self._prepare_file, path)
        self._attachment = attachment
        return attachment

    def clear(self) -> None:
        """Remove any pending attachment from the next chat message."""

        self._attachment = None

    def payloads(self) -> list[dict[str, object]]:
        """Return the pending attachment as a one-element wire payload list."""

        if self._attachment is None:
            return []
        return [self._attachment.to_payload()]

    def prepare_submission(self, content: str) -> PreparedSubmission:
        """Extract one file-path-only input line and return cleaned send payload data."""

        stripped_content = content.strip()
        file_line_indexes = self._local_file_line_indexes(stripped_content)
        if not file_line_indexes:
            return PreparedSubmission(stripped_content, self.payloads())
        if self._attachment is not None:
            raise AttachmentError("已有附件，请先清除附件后再粘贴文件路径或 file:// URI。")
        if len(file_line_indexes) > 1:
            raise AttachmentError("一次只能附加 1 个文件。")

        lines = stripped_content.splitlines()
        file_line_index = file_line_indexes[0]
        path = _single_path_from_paste(lines[file_line_index])
        self._attachment = self._prepare_file(path)
        cleaned_content = "\n".join(
            line for index, line in enumerate(lines) if index != file_line_index
        ).strip()
        return PreparedSubmission(cleaned_content, self.payloads())

    async def prepare_submission_async(self, content: str) -> PreparedSubmission:
        """Async variant of :meth:`prepare_submission`.

        Path detection is cheap, but reading + base64-encoding the attached file is
        offloaded to a thread so submitting a message with a large attachment does
        not block the Textual event loop.
        """

        stripped_content = content.strip()
        file_line_indexes = self._local_file_line_indexes(stripped_content)
        if not file_line_indexes:
            return PreparedSubmission(stripped_content, self.payloads())
        if self._attachment is not None:
            raise AttachmentError("已有附件，请先清除附件后再粘贴文件路径或 file:// URI。")
        if len(file_line_indexes) > 1:
            raise AttachmentError("一次只能附加 1 个文件。")

        lines = stripped_content.splitlines()
        file_line_index = file_line_indexes[0]
        path = _single_path_from_paste(lines[file_line_index])
        self._attachment = await asyncio.to_thread(self._prepare_file, path)
        cleaned_content = "\n".join(
            line for index, line in enumerate(lines) if index != file_line_index
        ).strip()
        return PreparedSubmission(cleaned_content, self.payloads())

    def _local_file_line_indexes(self, content: str) -> list[int]:
        """Return indexes of lines that contain only local file path token(s)."""

        indexes: list[int] = []
        for index, line in enumerate(content.splitlines()):
            paths = _path_candidates_from_text(line)
            if not paths:
                continue
            existing_files = [path for path in paths if path.is_file()]
            if len(paths) == len(existing_files):
                indexes.extend([index] * len(existing_files))
        return indexes

    def _prepare_file(self, path: Path) -> PreparedAttachment:
        """Validate a local file and return encoded attachment metadata."""

        if not path.exists():
            raise AttachmentError(f"文件不存在：{path}")
        if not path.is_file():
            raise AttachmentError(f"不是可附加的文件：{path}")
        extension = path.suffix.lower()
        mime_type = SUPPORTED_EXTENSIONS.get(extension)
        if mime_type is None:
            raise AttachmentError(f"暂不支持该文件类型：{extension or '无扩展名'}")
        size_bytes = path.stat().st_size
        if size_bytes > self._max_size_bytes:
            raise AttachmentError("附件不能超过 10 MiB。")
        detected_mime = mimetypes.guess_type(path.name)[0]
        if detected_mime and extension not in {".md", ".markdown"}:
            mime_type = SUPPORTED_EXTENSIONS.get(extension, detected_mime)
        return PreparedAttachment(
            filename=path.name,
            mime_type=mime_type,
            size_bytes=size_bytes,
            content_base64=base64.b64encode(path.read_bytes()).decode("ascii"),
        )


def is_single_local_file_paste(pasted_text: str) -> bool:
    """Return whether paste text appears to be exactly one existing local file path."""

    paths = _path_candidates_from_text(pasted_text)
    return len(paths) == 1 and paths[0].is_file()


def _single_path_from_paste(pasted_text: str) -> Path:
    """Parse terminal paste text into exactly one local path or file URI."""

    paths = _path_candidates_from_text(pasted_text)
    if not paths:
        raise AttachmentError("未识别到可附加的文件路径或 file:// URI。")
    if len(paths) != 1:
        raise AttachmentError("一次只能拖拽或粘贴 1 个文件路径或 file:// URI。")
    return paths[0]


def _path_candidates_from_text(text: str) -> list[Path]:
    """Return local path candidates parsed from terminal path or URI text."""

    return [_path_from_token(token) for token in _split_path_tokens(text)]


def _split_path_tokens(text: str) -> list[str]:
    """Split possible path-only text while preserving unmatched quote fallbacks."""

    stripped = text.strip()
    if not stripped:
        return []
    try:
        return shlex.split(stripped)
    except ValueError:
        return [stripped]


def _path_from_token(token: str) -> Path:
    """Convert one terminal token into a local filesystem path candidate."""

    parsed = urlparse(token)
    if parsed.scheme == "file":
        return _path_from_file_uri(parsed.netloc, parsed.path)
    return Path(token).expanduser()


def _path_from_file_uri(netloc: str, uri_path: str) -> Path:
    """Decode a local file URI into a filesystem path without accepting remote hosts."""

    if netloc and netloc.lower() != "localhost":
        return Path(f"file://{netloc}{uri_path}")
    return Path(unquote(uri_path)).expanduser()
