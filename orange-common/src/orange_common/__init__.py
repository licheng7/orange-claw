"""Shared infrastructure helpers for Orange Claw packages."""

from orange_common.logging import setup_logging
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
    "RuntimeHealth",
    "close_background_task_manager",
    "default_or_template_config_path",
    "get_background_task_manager",
    "identity_field_keys",
    "setup_logging",
]
