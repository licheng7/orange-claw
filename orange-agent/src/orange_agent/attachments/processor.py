"""Decode and store single-turn chat attachments."""

from __future__ import annotations

import base64
import binascii
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from orange_agent.attachments.contracts import (
    MAX_ATTACHMENT_BYTES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MIME_TYPES,
)
from orange_agent.config import AgentConfig

ATTACHMENT_CONTEXT_STATE_KEY = "attachment_context"


class AttachmentProcessingError(RuntimeError):
    """Raised when an uploaded attachment cannot be validated, stored, or parsed."""


class ChatAttachment(BaseModel):
    """Validated chat attachment payload accepted by the agent service."""

    filename: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    size_bytes: int = Field(ge=0, le=MAX_ATTACHMENT_BYTES)
    content_base64: str | None = Field(default=None, min_length=1)
    temporary_relative_path: str | None = Field(default=None, min_length=1)

    @field_validator("filename", "mime_type")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Strip required text fields and reject blank attachment metadata."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("content_base64", "temporary_relative_path")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Strip optional attachment transport fields and reject blank supplied values."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("mime_type")
    @classmethod
    def _validate_supported_mime_type(cls, value: str) -> str:
        """Reject attachment MIME types that the upload contract does not support."""

        if value not in SUPPORTED_MIME_TYPES:
            raise ValueError("Attachment MIME type is not supported.")
        return value

    @model_validator(mode="after")
    def _validate_content(self) -> ChatAttachment:
        """Require either raw upload content or an existing workspace path reference."""

        extension = Path(self.filename).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError("Attachment file extension is not supported.")
        expected_mime = SUPPORTED_EXTENSIONS[extension]
        if self.mime_type != expected_mime:
            raise ValueError("Attachment MIME type does not match file extension.")
        if self.temporary_relative_path is not None:
            self._validate_relative_path(self.temporary_relative_path)
            return self
        if self.content_base64 is None:
            raise ValueError("Attachment content or temporary path is required.")

        try:
            decoded = base64.b64decode(self.content_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Attachment content must be valid base64.") from exc
        if len(decoded) != self.size_bytes:
            raise ValueError("Attachment size does not match decoded content.")
        return self

    def decoded_bytes(self) -> bytes:
        """Return decoded attachment bytes after model validation has succeeded."""

        if self.content_base64 is None:
            raise AttachmentProcessingError("附件缺少可解码内容。")
        return base64.b64decode(self.content_base64, validate=True)

    def _validate_relative_path(self, value: str) -> None:
        """Reject absolute or traversal paths before workspace resolution."""

        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Attachment temporary path is invalid.")


@dataclass(frozen=True)
class StoredAttachment:
    """Local workspace path information for one decoded attachment."""

    original_filename: str
    safe_filename: str
    mime_type: str
    size_bytes: int
    absolute_path: Path
    relative_path: str


class AttachmentProcessor:
    """Persist a single attachment under the user's upload workspace directory."""

    def __init__(self, workspace_dir: Path) -> None:
        """Store the workspace root used for user-scoped uploaded files."""

        self._workspace_dir = workspace_dir

    def store(self, attachment: ChatAttachment, user_id: str) -> StoredAttachment:
        """Decode and write an attachment into a unique per-upload workspace path."""

        safe_user_id = self._safe_path_part(user_id, fallback="default")
        safe_filename = self._safe_filename(attachment.filename)
        upload_dir = self._workspace_dir / safe_user_id / "upload" / uuid.uuid4().hex
        upload_dir.mkdir(parents=True, exist_ok=True)
        destination = (upload_dir / safe_filename).resolve()
        root = upload_dir.resolve()
        if root not in destination.parents:
            raise AttachmentProcessingError("附件上传路径非法。")
        destination.write_bytes(attachment.decoded_bytes())
        return StoredAttachment(
            original_filename=attachment.filename,
            safe_filename=safe_filename,
            mime_type=attachment.mime_type,
            size_bytes=attachment.size_bytes,
            absolute_path=destination,
            relative_path=destination.relative_to(self._workspace_dir.resolve()).as_posix(),
        )

    def _safe_filename(self, filename: str) -> str:
        """Return a filesystem-safe filename while preserving the original extension."""

        original = Path(filename).name.strip()
        extension = Path(original).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise AttachmentProcessingError("附件文件扩展名不受支持。")
        stem = original[: -len(extension)] if extension else original
        safe_stem = self._safe_path_part(stem, fallback="attachment")
        return f"{safe_stem}{extension}"

    def _safe_path_part(self, value: str, *, fallback: str) -> str:
        """Normalize one path component so it cannot express traversal."""

        normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
        normalized = normalized.strip("._-")
        return normalized or fallback


class AttachmentContextBuilder:
    """Build graph context from stored attachment metadata."""

    def build(
        self,
        *,
        stored: StoredAttachment,
    ) -> dict[str, Any]:
        """Return JSON-safe attachment metadata for the current chat turn."""

        return {
            "filename": stored.original_filename,
            "mime_type": stored.mime_type,
            "size_bytes": stored.size_bytes,
            "temporary_relative_path": stored.relative_path,
        }

    def build_from_reference(self, attachment: ChatAttachment) -> dict[str, Any]:
        """Return graph metadata for an attachment already stored in workspace upload."""

        if attachment.temporary_relative_path is None:
            raise AttachmentProcessingError("附件缺少临时路径。")
        return {
            "filename": attachment.filename,
            "mime_type": attachment.mime_type,
            "size_bytes": attachment.size_bytes,
            "temporary_relative_path": attachment.temporary_relative_path,
        }


async def prepare_attachment_context(
    *,
    attachments: list[ChatAttachment],
    user_id: str,
    config: AgentConfig,
) -> dict[str, Any] | None:
    """Store the optional single attachment and return graph-state metadata."""

    if not attachments:
        return None
    if len(attachments) > 1:
        raise AttachmentProcessingError("一次只能处理 1 个附件。")
    if attachments[0].temporary_relative_path is not None:
        return AttachmentContextBuilder().build_from_reference(attachments[0])
    # OC_ATTACHMENT_UPLOAD: Keep attachment bytes in upload storage only; never log content.
    stored = AttachmentProcessor(config.sandbox.workspace_dir).store(attachments[0], user_id)
    return AttachmentContextBuilder().build(stored=stored)


async def process_attachment_context(
    *,
    attachments: list[ChatAttachment],
    user_id: str,
    config: AgentConfig,
    parser: Any,
) -> dict[str, Any] | None:
    """Store attachments without parsing, preserving the legacy call signature."""

    _ = parser
    return await prepare_attachment_context(
        attachments=attachments,
        user_id=user_id,
        config=config,
    )
