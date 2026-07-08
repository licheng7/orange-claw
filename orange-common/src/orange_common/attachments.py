"""Shared chat attachment upload contract used by agent, gateway, and channels."""

from __future__ import annotations

import base64
import binascii
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Raw attachment bytes accepted before base64 encoding.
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
    ".html": "text/html",
    ".htm": "text/html",
}

SUPPORTED_MIME_TYPES = set(SUPPORTED_EXTENSIONS.values())


@dataclass(frozen=True)
class StoredUploadAttachment:
    """Describe an uploaded attachment persisted in a user-scoped workspace."""

    original_filename: str
    safe_filename: str
    mime_type: str
    size_bytes: int
    absolute_path: Path
    relative_path: str


class AttachmentStorageError(RuntimeError):
    """Raised when an uploaded attachment cannot be safely written to workspace storage."""


def stored_attachment_summary(attachment: dict[str, Any]) -> dict[str, Any]:
    """Return attachment metadata that is safe to persist or forward without raw bytes."""

    summary = {
        "filename": attachment.get("filename", ""),
        "mime_type": attachment.get("mime_type", ""),
        "size_bytes": attachment.get("size_bytes", 0),
    }
    relative_path = attachment.get("temporary_relative_path")
    if isinstance(relative_path, str) and relative_path.strip():
        summary["temporary_relative_path"] = relative_path.strip()
    return summary


def store_base64_attachment(
    *,
    attachment: dict[str, Any],
    user_id: str,
    workspace_dir: Path,
) -> StoredUploadAttachment:
    """Decode one validated upload payload into a unique workspace upload path."""

    filename = str(attachment.get("filename") or "").strip()
    mime_type = str(attachment.get("mime_type") or "").strip()
    size_bytes = attachment.get("size_bytes")
    content_base64 = str(attachment.get("content_base64") or "").strip()
    if not filename or not mime_type or not isinstance(size_bytes, int) or not content_base64:
        raise AttachmentStorageError("附件上传字段不完整。")
    try:
        content = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AttachmentStorageError("附件内容不是有效 base64。") from exc
    if len(content) != size_bytes:
        raise AttachmentStorageError("附件大小与实际内容不一致。")

    safe_user_id = _safe_path_part(user_id, fallback="default")
    safe_filename = _safe_filename(filename)
    workspace_root = workspace_dir.resolve()
    upload_dir = workspace_root / safe_user_id / "upload" / uuid.uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = (upload_dir / safe_filename).resolve()
    upload_root = upload_dir.resolve()
    if upload_root != destination.parent or workspace_root not in destination.parents:
        raise AttachmentStorageError("附件上传路径非法。")
    destination.write_bytes(content)
    return StoredUploadAttachment(
        original_filename=filename,
        safe_filename=safe_filename,
        mime_type=mime_type,
        size_bytes=size_bytes,
        absolute_path=destination,
        relative_path=destination.relative_to(workspace_root).as_posix(),
    )


def _safe_filename(filename: str) -> str:
    """Return a safe leaf filename while preserving a supported extension."""

    original = Path(filename).name.strip()
    extension = Path(original).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise AttachmentStorageError("附件文件扩展名不受支持。")
    stem = original[: -len(extension)] if extension else original
    return f"{_safe_path_part(stem, fallback='attachment')}{extension}"


def _safe_path_part(value: str, *, fallback: str) -> str:
    """Normalize one path component so it cannot express traversal."""

    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    normalized = normalized.strip("._-")
    return normalized or fallback
