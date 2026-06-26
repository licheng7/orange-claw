"""Best-effort WebSocket input audit helpers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger("orange_gateway")

async def _create_input_record(
    session_store: Any,
    *,
    user_id: str,
    session_id: str,
    terminal_info: dict[str, Any],
    input_text: str,
    reply_to_interrupt_id: str | None = None,
) -> str | None:
    """Best-effort insert of a queued input audit record for a chat turn."""

    create = getattr(session_store, "create_input_record", None)
    if create is None:
        return None
    try:
        kwargs: dict[str, Any] = {
            "user_id": user_id,
            "session_id": session_id,
            "terminal_info": terminal_info,
            "input_text": input_text,
        }
        if reply_to_interrupt_id is not None:
            kwargs["reply_to_interrupt_id"] = reply_to_interrupt_id
        return await asyncio.to_thread(
            create,
            **kwargs,
        )
    except Exception:
        logger.exception("gateway.audit.create_failed session_id=%s", session_id)
        return None


async def _complete_input_record(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to succeeded."""

    if input_id is None:
        return
    complete = getattr(session_store, "complete_input_record", None)
    if complete is None:
        return
    try:
        await asyncio.to_thread(
            complete,
            input_id=input_id,
            result=result,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.complete_failed input_id=%s", input_id)


async def _fail_input_record(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    error_message: str,
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to failed."""

    if input_id is None:
        return
    fail = getattr(session_store, "fail_input_record", None)
    if fail is None:
        return
    try:
        await asyncio.to_thread(
            fail,
            input_id=input_id,
            result=result,
            error_message=error_message,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.fail_failed input_id=%s", input_id)


async def _cancel_input_record(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to canceled."""

    if input_id is None:
        return
    cancel = getattr(session_store, "cancel_input_record", None)
    if cancel is None:
        return
    try:
        await asyncio.to_thread(
            cancel,
            input_id=input_id,
            result=result,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.cancel_failed input_id=%s", input_id)


async def _mark_input_waiting_for_user(
    session_store: Any,
    *,
    input_id: str | None,
    result: str,
    interrupt_id: str,
    interrupt_kind: str,
    interrupt_message: str,
    interrupt_options: list[Any],
    response_time_ms: int,
) -> None:
    """Best-effort update of an input audit record to waiting for user input."""

    if input_id is None:
        return
    mark_waiting = getattr(session_store, "mark_input_waiting_for_user", None)
    if mark_waiting is None:
        return
    try:
        await asyncio.to_thread(
            mark_waiting,
            input_id=input_id,
            result=result,
            interrupt_id=interrupt_id,
            interrupt_kind=interrupt_kind,
            interrupt_message=interrupt_message,
            interrupt_options=interrupt_options,
            response_time_ms=response_time_ms,
        )
    except Exception:
        logger.exception("gateway.audit.waiting_for_user_failed input_id=%s", input_id)


