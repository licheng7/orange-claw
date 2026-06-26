"""Small orchestration service for Gateway-owned onboarding state transitions."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from orange_gateway.agent_client import AgentMemoryError
from orange_gateway.onboarding.payloads import (
    ask_payload,
    completed_payload,
    error_payload,
    memory_payload,
    started_payload,
)
from orange_gateway.onboarding.replies import (
    is_abandon_reply,
    is_confirmation_reply,
    is_final_confirmation_step,
    is_skip_reply,
    is_skippable_reply,
    is_start_confirmation_step,
)
from orange_gateway.onboarding.state import apply_reply, user_address
from orange_gateway.onboarding.steps import START_CONFIRMATION_STEP, step_for_name

MemoryWriter = Callable[[str, dict[str, Any]], Awaitable[None]]
OnboardingNormalizer = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
IdentityInitializer = Callable[[str, dict[str, Any]], Awaitable[None]]
NORMALIZATION_ATTEMPTS = 2


@dataclass(frozen=True)
class OnboardingResult:
    """Gateway onboarding result events plus whether chat may proceed on this socket."""

    events: list[dict[str, Any]]
    deferred_user_id: str | None = None


class OnboardingService:
    """Coordinate client hello and onboarding replies while preserving wire messages."""

    def __init__(
        self,
        *,
        session_store: Any,
        agent_url: str,
        memory_writer: MemoryWriter,
        onboarding_normalizer: OnboardingNormalizer,
        identity_initializer: IdentityInitializer | None = None,
    ) -> None:
        """Store onboarding dependencies owned by the current Gateway app instance."""

        self._session_store = session_store
        self._agent_url = agent_url
        self._memory_writer = memory_writer
        self._onboarding_normalizer = onboarding_normalizer
        self._identity_initializer = identity_initializer

    async def hello_events(
        self,
        *,
        user_id: str,
        requested_session_id: str,
        terminal_info: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Ensure a user for hello and return onboarding events when required."""

        context = await asyncio.to_thread(
            self._session_store.ensure_user_for_hello,
            user_id=user_id,
            requested_session_id=requested_session_id,
            terminal_info=terminal_info,
        )
        if context.get("created") and self._identity_initializer is not None:
            try:
                await self._identity_initializer(
                    self._agent_url,
                    {
                        "user_id": user_id,
                        "session_id": str(context["session_id"]),
                        "source": "gateway_user_created",
                    },
                )
            except (AgentMemoryError, RuntimeError) as exc:
                return context, [
                    error_payload(
                        session_id=str(context["session_id"]),
                        user_id=user_id,
                        onboarding_id=str(context["onboarding_id"]),
                        message=str(exc),
                    )
                ]
        if not context["should_onboard"]:
            return context, []
        events = self.prompt_events(
            session_id=str(context["session_id"]),
            user_id=user_id,
            onboarding_id=str(context["onboarding_id"]),
            step_name=str(context["onboarding_step"]),
            onboarding_data=dict(context.get("onboarding_data") or {}),
            include_started=True,
        )
        return context, events

    def prompt_events(
        self,
        *,
        session_id: str,
        user_id: str,
        onboarding_id: str,
        step_name: str,
        onboarding_data: dict[str, Any] | None = None,
        include_started: bool = False,
    ) -> list[dict[str, Any]]:
        """Return onboarding start and ask events for the current stored step."""

        events: list[dict[str, Any]] = []
        if include_started:
            events.append(
                started_payload(
                    session_id=session_id,
                    user_id=user_id,
                    onboarding_id=onboarding_id,
                )
            )
        events.append(
            ask_payload(
                session_id=session_id,
                user_id=user_id,
                onboarding_id=onboarding_id,
                step=step_for_name(step_name),
                onboarding_data=onboarding_data,
            )
        )
        return events

    async def handle_reply(self, reply: dict[str, str]) -> OnboardingResult:
        """Validate and apply one onboarding.reply payload against stored progress."""

        current_user = self._session_store.get_user(reply["user_id"])
        if current_user is None:
            return self._error_result(reply, "Onboarding session not found.")
        if str(current_user.get("onboarding_status")) == "completed":
            return OnboardingResult(events=[self._completed(reply)])

        current_step = str(current_user.get("onboarding_step") or "greeting")
        if reply["step"] != current_step:
            return self._error_result(reply, "Onboarding step does not match current progress.")
        if is_start_confirmation_step(current_step):
            return await self._handle_start_confirmation(reply, current_step)
        if is_final_confirmation_step(current_step):
            return await self._handle_final_confirmation(reply, current_user, current_step)
        if is_skippable_reply(current_step, reply["content"]):
            return await self._defer(
                reply,
                current_step,
                dict(current_user.get("onboarding_data") or {}),
            )
        return await self._advance(reply, current_user, current_step)

    async def _handle_start_confirmation(
        self,
        reply: dict[str, str],
        current_step: str,
    ) -> OnboardingResult:
        """Apply the yes/skip gate before formal onboarding questions."""

        if is_confirmation_reply(reply["content"]):
            await asyncio.to_thread(
                self._session_store.update_onboarding_progress,
                user_id=reply["user_id"],
                onboarding_step="assistant_name",
                onboarding_data={},
            )
            return OnboardingResult(
                events=[
                    ask_payload(
                        session_id=reply["session_id"],
                        user_id=reply["user_id"],
                        onboarding_id=reply["onboarding_id"],
                        step=step_for_name("assistant_name"),
                        onboarding_data={},
                    )
                ]
            )
        if is_skip_reply(reply["content"]):
            return await self._defer(reply, current_step, {})
        return self._error_result(reply, "回复 yes 开始，或回复 skip 跳过本次初始化。")

    async def _handle_final_confirmation(
        self,
        reply: dict[str, str],
        current_user: dict[str, Any],
        current_step: str,
    ) -> OnboardingResult:
        """Persist approved onboarding answers or defer abandoned answers."""

        current_onboarding_data = dict(current_user.get("onboarding_data") or {})
        if is_confirmation_reply(reply["content"]):
            try:
                await self._memory_writer(
                    self._agent_url,
                    memory_payload(
                        user_id=reply["user_id"],
                        session_id=reply["session_id"],
                        onboarding_id=reply["onboarding_id"],
                        onboarding_data=current_onboarding_data,
                    ),
                )
            except (AgentMemoryError, RuntimeError) as exc:
                return self._error_result(reply, str(exc))
            await asyncio.to_thread(
                self._session_store.complete_onboarding,
                user_id=reply["user_id"],
                onboarding_data=current_onboarding_data,
            )
            return OnboardingResult(events=[self._completed(reply)])
        if is_abandon_reply(reply["content"]):
            return await self._defer(reply, current_step, {})
        return self._error_result(
            reply,
            "回复确认词完成初始化，或回复 放弃/abandon/cancel 放弃。",
        )

    async def _advance(
        self,
        reply: dict[str, str],
        current_user: dict[str, Any],
        current_step: str,
    ) -> OnboardingResult:
        """Store one regular answer, normalizing data before final confirmation."""

        updated_data, next_step = apply_reply(
            onboarding_data=dict(current_user.get("onboarding_data") or {}),
            step_name=current_step,
            content=reply["content"],
        )
        if next_step is None:
            next_step = step_for_name(START_CONFIRMATION_STEP)
        if is_final_confirmation_step(next_step.name):
            return await self._advance_to_final_confirmation(
                reply=reply,
                updated_data=updated_data,
                next_step_name=next_step.name,
            )
        await asyncio.to_thread(
            self._session_store.update_onboarding_progress,
            user_id=reply["user_id"],
            onboarding_step=next_step.name,
            onboarding_data=updated_data,
        )
        return OnboardingResult(
            events=[
                ask_payload(
                    session_id=reply["session_id"],
                    user_id=reply["user_id"],
                    onboarding_id=reply["onboarding_id"],
                    step=next_step,
                    onboarding_data=updated_data,
                )
            ]
        )

    async def _advance_to_final_confirmation(
        self,
        *,
        reply: dict[str, str],
        updated_data: dict[str, Any],
        next_step_name: str,
    ) -> OnboardingResult:
        """Normalize collected answers before showing final confirmation or skip onboarding."""

        normalized_data = await self._normalize_with_retry(
            memory_payload(
                user_id=reply["user_id"],
                session_id=reply["session_id"],
                onboarding_id=reply["onboarding_id"],
                onboarding_data=updated_data,
            )
        )
        if normalized_data is None:
            await asyncio.to_thread(
                self._session_store.mark_onboarding_pending_normalization,
                user_id=reply["user_id"],
                onboarding_data=updated_data,
            )
            return OnboardingResult(
                events=[self._completed(reply)],
                deferred_user_id=reply["user_id"],
            )
        normalized_data = dict(normalized_data)
        normalized_data["user_address"] = user_address(normalized_data)
        await asyncio.to_thread(
            self._session_store.update_onboarding_progress,
            user_id=reply["user_id"],
            onboarding_step=next_step_name,
            onboarding_data=normalized_data,
        )
        return OnboardingResult(
            events=[
                ask_payload(
                    session_id=reply["session_id"],
                    user_id=reply["user_id"],
                    onboarding_id=reply["onboarding_id"],
                    step=step_for_name(next_step_name),
                    onboarding_data=normalized_data,
                )
            ]
        )

    async def _normalize_with_retry(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Call the Agent normalize-only endpoint up to the fixed retry limit."""

        for _ in range(NORMALIZATION_ATTEMPTS):
            try:
                return await self._onboarding_normalizer(self._agent_url, payload)
            except Exception:  # noqa: BLE001
                continue
        return None

    async def _defer(
        self,
        reply: dict[str, str],
        current_step: str,
        onboarding_data: dict[str, Any],
    ) -> OnboardingResult:
        """Mark onboarding deferred and emit the completion event that unblocks chat."""

        await asyncio.to_thread(
            self._session_store.defer_onboarding,
            user_id=reply["user_id"],
            onboarding_step=current_step,
            onboarding_data=onboarding_data,
        )
        return OnboardingResult(
            events=[self._completed(reply)],
            deferred_user_id=reply["user_id"],
        )

    def _error_result(self, reply: dict[str, str], message: str) -> OnboardingResult:
        """Return one onboarding.error result for a rejected reply."""

        return OnboardingResult(
            events=[
                error_payload(
                    session_id=reply["session_id"],
                    user_id=reply["user_id"],
                    onboarding_id=reply["onboarding_id"],
                    message=message,
                )
            ]
        )

    def _completed(self, reply: dict[str, str]) -> dict[str, Any]:
        """Return the standard onboarding.completed payload for the reply identity."""

        return completed_payload(
            session_id=reply["session_id"],
            user_id=reply["user_id"],
            onboarding_id=reply["onboarding_id"],
        )
