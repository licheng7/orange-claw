"""Gateway maintenance task package."""

from orange_gateway.maintenance.constants import (
    ONBOARDING_PENDING_NORMALIZATION_TASK_ID,
    ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
    SYSTEM_TASK_LOST_LOCK_ERROR_MESSAGE,
    SYSTEM_TASK_RUN_STATUS_FAILED,
    SYSTEM_TASK_RUN_STATUS_RUNNING,
    SYSTEM_TASK_RUN_STATUS_SUCCEEDED,
    SYSTEM_TASK_STATUS_ACTIVE,
)
from orange_gateway.maintenance.executors.onboarding_normalization import (
    OnboardingPendingNormalizationExecutor,
)
from orange_gateway.maintenance.factory import (
    default_system_task_registry,
)
from orange_gateway.maintenance.registry import (
    SystemTaskExecutor,
    SystemTaskRegistry,
    SystemTaskResult,
)
from orange_gateway.maintenance.store import (
    MongoSystemTaskStore,
)
from orange_gateway.maintenance.utils import (
    duration_ms,
    execution_duration_ms,
    utc_now,
)

__all__ = [
    "SYSTEM_TASK_STATUS_ACTIVE",
    "SYSTEM_TASK_RUN_STATUS_RUNNING",
    "SYSTEM_TASK_RUN_STATUS_SUCCEEDED",
    "SYSTEM_TASK_RUN_STATUS_FAILED",
    "SYSTEM_TASK_LOST_LOCK_ERROR_MESSAGE",
    "ONBOARDING_PENDING_NORMALIZATION_TASK_ID",
    "ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE",
    "default_system_task_registry",
    "SystemTaskResult",
    "SystemTaskExecutor",
    "SystemTaskRegistry",
    "MongoSystemTaskStore",
    "utc_now",
    "duration_ms",
    "execution_duration_ms",
    "OnboardingPendingNormalizationExecutor",
]
