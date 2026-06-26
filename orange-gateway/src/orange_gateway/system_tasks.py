"""Compatibility exports for Gateway maintenance system tasks."""

from __future__ import annotations

from typing import Any

import httpx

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


async def normalize_and_write_onboarding_memory(
    gateway_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST pending onboarding cleanup to the Gateway-owned internal system-task route."""

    target_url = (
        gateway_url.rstrip("/") + "/v1/internal/system-tasks/onboarding-normalization"
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(target_url, json=payload)
        response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise RuntimeError("Gateway onboarding normalization response was not an object.")
    return data


__all__ = [
    "normalize_and_write_onboarding_memory",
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
