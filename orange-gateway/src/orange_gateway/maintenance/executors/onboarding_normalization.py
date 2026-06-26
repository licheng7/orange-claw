"""Pending onboarding normalization maintenance executor."""

from __future__ import annotations

import logging
import sys
from typing import Any

from orange_gateway.maintenance.registry import SystemTaskResult
from orange_gateway.onboarding.state import user_address
from orange_gateway.session_store import DEFAULT_SESSION_ID, MongoSessionStore

logger = logging.getLogger("orange_gateway.system_tasks")


async def _post_gateway_onboarding_normalization(
    gateway_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST one pending onboarding normalization request to Gateway."""

    compatibility_module = sys.modules.get("orange_gateway.system_tasks")
    compatibility_callable = getattr(
        compatibility_module,
        "normalize_and_write_onboarding_memory",
        None,
    )
    if compatibility_callable is not None:
        return await compatibility_callable(gateway_url, payload)
    raise RuntimeError("Gateway onboarding normalization helper is unavailable.")


class OnboardingPendingNormalizationExecutor:
    """Normalize pending onboarding data through Gateway and complete Gateway users."""

    def __init__(
        self,
        *,
        session_store: MongoSessionStore,
        gateway_url: str | None = None,
        agent_url: str | None = None,
        batch_size: int,
        request_poster: Any | None = None,
    ) -> None:
        """Store dependencies used for one pending-normalization scan."""

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        resolved_gateway_url = gateway_url or agent_url
        if resolved_gateway_url is None:
            raise ValueError("gateway_url is required.")
        self._session_store = session_store
        self._gateway_url = resolved_gateway_url
        self._batch_size = batch_size
        self._request_poster = request_poster or _post_gateway_onboarding_normalization

    async def execute(self, task: dict[str, Any], run: dict[str, Any]) -> SystemTaskResult:
        """Process a bounded batch of pending onboarding users and continue on item errors."""

        pending_users = self._session_store.list_pending_onboarding_normalization_users(
            limit=self._batch_size
        )
        failures: list[dict[str, str]] = []
        succeeded_count = 0
        skipped_count = 0
        for user in pending_users:
            user_id = str(user.get("user_id") or "").strip()
            if not user_id:
                skipped_count += 1
                continue
            onboarding_data = (
                dict(user.get("onboarding_data"))
                if isinstance(user.get("onboarding_data"), dict)
                else {}
            )
            session_id = str(user.get("onboarding_session_id") or DEFAULT_SESSION_ID).strip()
            if not session_id:
                session_id = DEFAULT_SESSION_ID
            try:
                result = await self._request_poster(
                    self._gateway_url,
                    {
                        "user_id": user_id,
                        "session_id": session_id,
                        "onboarding_id": f"onboarding:{user_id}",
                        "onboarding_data": onboarding_data,
                        "execution_id": f"{run.get('run_id')}:{user_id}",
                    },
                )
                if not isinstance(result, dict):
                    raise RuntimeError(
                        "Gateway onboarding normalization response was not an object."
                    )
                normalized_data = (
                    dict(result["onboarding_data"])
                    if isinstance(result.get("onboarding_data"), dict)
                    else dict(result)
                )
                normalized_data["user_address"] = user_address(normalized_data)
                self._session_store.complete_pending_onboarding_normalization(
                    user_id=user_id,
                    onboarding_data=normalized_data,
                )
                succeeded_count += 1
            except Exception as exc:
                logger.warning(
                    "gateway.system_task.onboarding_normalization_failed "
                    "task_id=%s run_id=%s user_id=%s error=%s",
                    task.get("task_id"),
                    run.get("run_id"),
                    user_id,
                    exc,
                )
                failures.append({"user_id": user_id, "error_message": str(exc)[:500]})
        return SystemTaskResult(
            scanned_count=len(pending_users),
            succeeded_count=succeeded_count,
            failed_count=len(failures),
            skipped_count=skipped_count,
            metadata={"failures": failures},
        )
