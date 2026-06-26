"""Scheduled task recurrence validation and next-fire calculation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from orange_gateway.scheduling.constants import (
    RECURRENCE_KIND_DAILY,
    RECURRENCE_KIND_HOURLY,
    RECURRENCE_KIND_MONTHLY,
    RECURRENCE_KIND_WEEKLY,
    RECURRENCE_KINDS,
)
from orange_gateway.scheduling.errors import ScheduledTaskError
from orange_gateway.scheduling.utils import (
    _next_month,
    _optional_text,
    normalize_utc,
    utc_now,
    validate_timezone,
)


def validate_recurrence_rule(
    rule: dict[str, Any],
    *,
    recurrence_kind: str | None = None,
) -> str:
    """Validate the controlled recurrence rule shape and return its normalized kind."""

    legacy_interval = rule.get("interval_seconds")
    if legacy_interval is not None:
        if not isinstance(legacy_interval, int) or legacy_interval < 60:
            raise ScheduledTaskError(
                "recurrence_rule.interval_seconds must be an integer of at least 60."
            )
        return _optional_text(recurrence_kind) or "interval"

    kind = _optional_text(recurrence_kind) or _optional_text(rule.get("kind"))
    if kind not in RECURRENCE_KINDS:
        raise ScheduledTaskError("recurrence_kind must be hourly, daily, weekly, or monthly.")
    if kind == RECURRENCE_KIND_HOURLY:
        interval_hours = rule.get("interval_hours")
        if (
            not isinstance(interval_hours, int)
            or isinstance(interval_hours, bool)
            or interval_hours < 1
        ):
            raise ScheduledTaskError(
                "recurrence_rule.interval_hours must be an integer of at least 1."
            )
        return kind
    hour = rule.get("hour")
    minute = rule.get("minute")
    if not isinstance(hour, int) or hour < 0 or hour > 23:
        raise ScheduledTaskError("recurrence_rule.hour must be an integer from 0 to 23.")
    if not isinstance(minute, int) or minute < 0 or minute > 59:
        raise ScheduledTaskError("recurrence_rule.minute must be an integer from 0 to 59.")
    if kind == RECURRENCE_KIND_WEEKLY:
        days = rule.get("days_of_week")
        if not isinstance(days, list) or not days:
            raise ScheduledTaskError("recurrence_rule.days_of_week must be a non-empty list.")
        if any(not isinstance(day, int) or day < 1 or day > 7 for day in days):
            raise ScheduledTaskError("recurrence_rule.days_of_week values must be 1 through 7.")
    if kind == RECURRENCE_KIND_MONTHLY:
        days = rule.get("days_of_month")
        if not isinstance(days, list) or not days:
            raise ScheduledTaskError("recurrence_rule.days_of_month must be a non-empty list.")
        if any(not isinstance(day, int) or day < 1 or day > 31 for day in days):
            raise ScheduledTaskError("recurrence_rule.days_of_month values must be 1 through 31.")
    return kind


def next_recurring_fire_at(task: dict[str, Any], *, now: datetime | None = None) -> datetime:
    """Return the next fire time for a recurring task using the configured DSL.

    The next fire is the first scheduled occurrence strictly after both the just-fired time and
    ``now``. Clamping to ``now`` means that if the worker was down for a long time, the task fires
    once on the next future slot instead of replaying every missed window back-to-back (catch-up
    storm). ``now`` defaults to the current UTC time and is accepted as a parameter for testing.
    """

    rule = task.get("recurrence_rule")
    if not isinstance(rule, dict):
        raise ScheduledTaskError("recurrence_rule is required for recurring tasks.")
    kind = validate_recurrence_rule(rule, recurrence_kind=task.get("recurrence_kind"))
    current_fire_at = normalize_utc(task["next_fire_at"], field_name="next_fire_at")
    now = normalize_utc(now, field_name="now") if now is not None else utc_now()
    # Advance past the just-fired slot AND past any windows already missed during an outage.
    threshold = max(current_fire_at, now)
    if "interval_seconds" in rule:
        step = timedelta(seconds=int(rule["interval_seconds"]))
        return _next_interval_fire(current_fire_at, step, threshold)
    if kind == RECURRENCE_KIND_HOURLY:
        step = timedelta(hours=int(rule["interval_hours"]))
        return _next_interval_fire(current_fire_at, step, threshold)
    timezone = ZoneInfo(validate_timezone(str(task.get("timezone") or "UTC")))
    return next_controlled_recurring_fire_at(
        current_fire_at=current_fire_at,
        recurrence_kind=kind,
        rule=rule,
        timezone=timezone,
        now=now,
    )


def _next_interval_fire(
    current_fire_at: datetime,
    step: timedelta,
    threshold: datetime,
) -> datetime:
    """Return the first fire on the fixed interval grid strictly after threshold.

    Preserves the original phase (multiples of ``step`` from ``current_fire_at``) so a clamped
    next fire still lands on the task's natural schedule rather than drifting by the outage length.
    """

    candidate = current_fire_at + step
    if candidate > threshold:
        return candidate
    elapsed = threshold - current_fire_at
    steps_to_skip = elapsed // step + 1
    return current_fire_at + step * steps_to_skip


def next_controlled_recurring_fire_at(
    *,
    current_fire_at: datetime,
    recurrence_kind: str,
    rule: dict[str, Any],
    timezone: ZoneInfo,
    now: datetime | None = None,
) -> datetime:
    """Compute the next local calendar-based occurrence strictly after the clamped threshold.

    The threshold is ``max(current_fire_at, now)`` so missed windows are skipped (the task fires
    once on the next future occurrence) rather than replayed. Searching from the threshold also
    allows a same-day fire when the configured time is still ahead, fixing the prior behavior that
    always jumped at least one calendar step from the stale scheduled time.
    """

    threshold = current_fire_at if now is None else max(current_fire_at, now)
    local_threshold = threshold.astimezone(timezone)
    hour = int(rule["hour"])
    minute = int(rule["minute"])
    if recurrence_kind == RECURRENCE_KIND_DAILY:
        for offset in range(0, 2):
            candidate_date = local_threshold.date() + timedelta(days=offset)
            candidate = _local_fire_datetime(candidate_date, hour, minute, timezone)
            if candidate.astimezone(timezone) > local_threshold:
                return candidate.astimezone(UTC)

    if recurrence_kind == RECURRENCE_KIND_WEEKLY:
        days = sorted({int(day) for day in rule["days_of_week"]})
        for offset in range(0, 8):
            candidate_date = local_threshold.date() + timedelta(days=offset)
            if candidate_date.isoweekday() not in days:
                continue
            candidate = _local_fire_datetime(candidate_date, hour, minute, timezone)
            if candidate.astimezone(timezone) > local_threshold:
                return candidate.astimezone(UTC)

    if recurrence_kind == RECURRENCE_KIND_MONTHLY:
        days = sorted({int(day) for day in rule["days_of_month"]})
        year = local_threshold.year
        month = local_threshold.month
        for month_offset in range(0, 370):
            if month_offset:
                year, month = _next_month(year, month)
            for day in days:
                try:
                    candidate = _local_fire_datetime_from_parts(
                        year, month, day, hour, minute, timezone
                    )
                except ValueError:
                    continue
                if candidate.astimezone(timezone) > local_threshold:
                    return candidate.astimezone(UTC)
    raise ScheduledTaskError("Unable to compute next recurring fire time.")


def _local_fire_datetime(
    candidate_date: Any,
    hour: int,
    minute: int,
    timezone: ZoneInfo,
) -> datetime:
    """Build an aware local fire datetime for a date, handling DST gaps safely.

    On a spring-forward gap the requested wall-clock time may not exist; ZoneInfo would otherwise
    yield an instant with the pre-transition offset. We detect the gap (the round-trip through UTC
    changes the wall time) and shift forward to the first valid instant so the fire still happens
    on that day rather than silently landing an hour off.
    """

    return _local_fire_datetime_from_parts(
        candidate_date.year,
        candidate_date.month,
        candidate_date.day,
        hour,
        minute,
        timezone,
    )


def _local_fire_datetime_from_parts(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    timezone: ZoneInfo,
) -> datetime:
    """Construct a DST-safe aware datetime, advancing out of any non-existent local time."""

    candidate = datetime(year, month, day, hour, minute, tzinfo=timezone)
    # Detect a spring-forward gap: a non-existent wall time round-trips to a different wall time.
    round_tripped = candidate.astimezone(UTC).astimezone(timezone)
    if (round_tripped.hour, round_tripped.minute) != (hour, minute):
        gap = round_tripped.utcoffset() - candidate.utcoffset()
        candidate = (candidate + gap) if gap else candidate
    return candidate


def scheduled_task_agent_message(task: dict[str, Any], run: dict[str, Any]) -> str:
    """Build the user-visible scheduler trigger message sent into the agent session."""

    content = str(task.get("task_content") or "").strip()
    if not content:
        payload = task.get("payload")
        if isinstance(payload, dict):
            content = str(payload.get("task_content") or payload.get("content") or "").strip()
    if not content:
        content = str(task.get("task_type") or "scheduled task")
    scheduled_fire_at = normalize_utc(run["scheduled_fire_at"], field_name="scheduled_fire_at")
    timezone = str(task.get("timezone") or "UTC")
    return (
        "定时任务已到点，请处理这项任务。\n"
        f"任务内容：{content}\n"
        f"计划触发时间(UTC)：{scheduled_fire_at.isoformat()}\n"
        f"用户时区：{timezone}"
    )

