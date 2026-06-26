"""Factory helpers for Gateway maintenance task registries."""

from __future__ import annotations

from orange_gateway.maintenance.constants import ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE
from orange_gateway.maintenance.executors.onboarding_normalization import (
    OnboardingPendingNormalizationExecutor,
)
from orange_gateway.maintenance.registry import SystemTaskRegistry
from orange_gateway.session_store import MongoSessionStore


def default_system_task_registry(
    *,
    session_store: MongoSessionStore,
    gateway_url: str,
    batch_size: int,
) -> SystemTaskRegistry:
    """Build the default Gateway system task registry."""

    registry = SystemTaskRegistry()
    registry.register(
        ONBOARDING_PENDING_NORMALIZATION_TASK_TYPE,
        OnboardingPendingNormalizationExecutor(
            session_store=session_store,
            gateway_url=gateway_url,
            batch_size=batch_size,
        ),
    )
    return registry

