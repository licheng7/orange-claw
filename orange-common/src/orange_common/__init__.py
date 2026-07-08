"""Shared infrastructure helpers for Orange Claw packages."""

from orange_common.attachments import (
    MAX_ATTACHMENT_BYTES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MIME_TYPES,
    AttachmentStorageError,
    StoredUploadAttachment,
    store_base64_attachment,
    stored_attachment_summary,
)
from orange_common.logging import setup_logging
from orange_common.middleware import (
    KafkaAgentCompletionMiddleware,
    KafkaCompletionPublisher,
)
from orange_common.onboarding import IDENTITY_FIELD_KEYS, identity_field_keys
from orange_common.runtime import (
    BackgroundTaskManager,
    RuntimeHealth,
    close_background_task_manager,
    default_or_template_config_path,
    get_background_task_manager,
)

__all__ = [
    "BackgroundTaskManager",
    "IDENTITY_FIELD_KEYS",
    "AttachmentStorageError",
    "KafkaAgentCompletionMiddleware",
    "KafkaCompletionPublisher",
    "MAX_ATTACHMENT_BYTES",
    "RuntimeHealth",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_MIME_TYPES",
    "StoredUploadAttachment",
    "close_background_task_manager",
    "default_or_template_config_path",
    "get_background_task_manager",
    "identity_field_keys",
    "setup_logging",
    "store_base64_attachment",
    "stored_attachment_summary",
]
