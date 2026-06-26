"""Attachment upload support for agent chat turns."""

from orange_agent.attachments.processor import (
    ATTACHMENT_CONTEXT_STATE_KEY,
    AttachmentProcessingError,
    AttachmentProcessor,
    ChatAttachment,
    StoredAttachment,
    prepare_attachment_context,
    process_attachment_context,
)

__all__ = [
    "ATTACHMENT_CONTEXT_STATE_KEY",
    "AttachmentProcessingError",
    "AttachmentProcessor",
    "ChatAttachment",
    "StoredAttachment",
    "prepare_attachment_context",
    "process_attachment_context",
]
