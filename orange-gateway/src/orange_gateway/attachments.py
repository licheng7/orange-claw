"""Validation helpers for chat attachment payloads."""

import base64
import binascii
from pathlib import Path
from typing import Any

from orange_common.attachments import (
    MAX_ATTACHMENT_BYTES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MIME_TYPES,
    AttachmentStorageError,
    store_base64_attachment,
    stored_attachment_summary,
)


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
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Attachment file extension is not supported.")
    if mime_type != SUPPORTED_EXTENSIONS[extension]:
        raise ValueError("Attachment MIME type does not match file extension.")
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

    return attachment_persistence_summary(attachments)


def attachment_persistence_summary(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return persisted attachment metadata without encoded content."""

    return [stored_attachment_summary(attachment) for attachment in attachments]


def persist_attachments_to_workspace(
    attachments: list[dict[str, Any]],
    *,
    user_id: str,
    workspace_dir: Path,
) -> list[dict[str, Any]]:
    """Store raw upload bytes in workspace and return path-only attachment metadata."""

    persisted: list[dict[str, Any]] = []
    for attachment in attachments:
        if "content_base64" not in attachment:
            persisted.append(stored_attachment_summary(attachment))
            continue
        try:
            stored = store_base64_attachment(
                attachment=attachment,
                user_id=user_id,
                workspace_dir=workspace_dir,
            )
        except AttachmentStorageError as exc:
            raise ValueError(str(exc)) from exc
        persisted.append(
            {
                "filename": stored.original_filename,
                "mime_type": stored.mime_type,
                "size_bytes": stored.size_bytes,
                "temporary_relative_path": stored.relative_path,
            }
        )
    return persisted


def persist_payload_attachments(
    payload: dict[str, Any],
    *,
    workspace_dir: Path,
) -> dict[str, Any]:
    """Return an Agent payload whose attachments are workspace path references only."""

    attachments = payload.get("attachments")
    if not isinstance(attachments, list) or not attachments:
        return dict(payload)
    persisted = persist_attachments_to_workspace(
        [attachment for attachment in attachments if isinstance(attachment, dict)],
        user_id=str(payload.get("user_id") or "default"),
        workspace_dir=workspace_dir,
    )
    updated = dict(payload)
    updated["attachments"] = persisted
    return updated


def _required_text(value: Any, label: str) -> str:
    """Strip and return a required attachment text field."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must not be empty.")
    return value.strip()
