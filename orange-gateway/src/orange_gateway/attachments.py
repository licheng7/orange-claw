"""Validation helpers for chat attachment payloads."""

import base64
import binascii
from typing import Any

MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024

SUPPORTED_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/bmp",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel",
    "text/markdown",
    "text/plain",
}


def coerce_attachments(value: Any) -> list[dict[str, Any]]:
    """Validate optional chat attachments and return the original wire fields."""

    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Attachments must be a list.")
    if len(value) > 1:
        raise ValueError("Only one attachment is supported.")
    if not value:
        return []
    attachment = value[0]
    if not isinstance(attachment, dict):
        raise ValueError("Attachment must be an object.")
    filename = _required_text(attachment.get("filename"), "Attachment filename")
    mime_type = _required_text(attachment.get("mime_type"), "Attachment MIME type")
    if mime_type not in SUPPORTED_MIME_TYPES:
        raise ValueError("Attachment MIME type is not supported.")
    size_bytes = attachment.get("size_bytes")
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0:
        raise ValueError("Attachment size must be a non-negative integer.")
    if size_bytes > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment exceeds the 10 MiB limit.")
    content_base64 = _required_text(attachment.get("content_base64"), "Attachment content")
    try:
        decoded = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Attachment content must be valid base64.") from exc
    if len(decoded) != size_bytes:
        raise ValueError("Attachment size does not match decoded content.")
    return [
        {
            "filename": filename,
            "mime_type": mime_type,
            "size_bytes": size_bytes,
            "content_base64": content_base64,
        }
    ]


def attachment_audit_summary(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return log-safe attachment metadata without encoded content."""

    return [
        {
            "filename": attachment.get("filename", ""),
            "mime_type": attachment.get("mime_type", ""),
            "size_bytes": attachment.get("size_bytes", 0),
        }
        for attachment in attachments
    ]


def _required_text(value: Any, label: str) -> str:
    """Strip and return a required attachment text field."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must not be empty.")
    return value.strip()
