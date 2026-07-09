"""Gateway-backed scheduled task tools for Orange Agent."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, field_validator

from orange_agent.config import AgentConfig
from orange_agent.tools.future_intent_registry import (
    current_intent,
    register_intent,
    trace_id_from_runtime,
)

logger = logging.getLogger("orange_agent")

ScheduleType = Literal["once", "recurring"]
RecurrenceKind = Literal["hourly", "daily", "weekly", "monthly"]


def _normalize_json_object_input(value: Any, field_name: str) -> Any:
    """Convert stringified JSON objects into mappings for tool schema fields."""

    if value is None or isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text:
        raise ValueError(f"{field_name} must be a JSON object or mapping.")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} must be a JSON object or mapping.") from exc
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"{field_name} must decode to a dictionary.")


class CreateScheduledTaskArgs(BaseModel):
    """Public argument schema for creating a scheduled task."""

    task_content: str = Field(description="User-facing reminder or scheduled task content.")
    schedule_type: ScheduleType = Field(default="once", description="once or recurring.")
    first_fire_at: datetime = Field(
        description="Timezone-aware local datetime for the first trigger."
    )
    recurrence_kind: RecurrenceKind | None = Field(
        default=None,
        description="hourly, daily, weekly, or monthly for recurring tasks.",
    )
    recurrence_rule: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Recurring DSL: hourly uses interval_hours >= 1; daily uses hour/minute; "
            "weekly adds days_of_week 1-7; monthly adds days_of_month 1-31. "
            "JSON object strings are accepted and normalized."
        ),
    )
    expires_at: datetime | None = Field(
        default=None,
        description="Optional timezone-aware local expiration datetime for recurring tasks.",
    )

    @field_validator("recurrence_rule", mode="before")
    @classmethod
    def _coerce_recurrence_rule(cls, value: Any) -> Any:
        """Allow LLMs to send recurrence_rule as a JSON string or object."""

        return _normalize_json_object_input(value, "recurrence_rule")


class ListScheduledTasksArgs(BaseModel):
    """Public argument schema for listing scheduled tasks."""

    status: str | None = Field(
        default=None,
        description="Optional status filter such as active, paused, canceled, or completed.",
    )


class UpdateScheduledTaskArgs(BaseModel):
    """Public argument schema for updating a scheduled task."""

    task_id: str = Field(description="Gateway scheduled task ID to update.")
    expected_next_fire_at: datetime | None = Field(
        default=None,
        description="Current next_fire_at from list_scheduled_tasks, used as a safety check.",
    )
    expected_task_content: str | None = Field(
        default=None,
        description="Current task content from list_scheduled_tasks, used as a safety check.",
    )
    task_content: str | None = Field(default=None, description="Updated task content.")
    schedule_type: ScheduleType | None = Field(default=None, description="once or recurring.")
    first_fire_at: datetime | None = Field(
        default=None,
        description="Optional timezone-aware local datetime for the next first trigger.",
    )
    timezone: str | None = Field(default=None, description="Optional IANA timezone override.")
    recurrence_kind: RecurrenceKind | None = Field(
        default=None,
        description="hourly, daily, weekly, or monthly for recurring tasks.",
    )
    recurrence_rule: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Updated recurring DSL: hourly uses interval_hours >= 1; daily uses "
            "hour/minute; weekly adds days_of_week; monthly adds days_of_month. "
            "JSON object strings are accepted and normalized."
        ),
    )
    expires_at: datetime | None = Field(
        default=None,
        description="Optional timezone-aware expiration datetime for recurring tasks.",
    )

    @field_validator("recurrence_rule", mode="before")
    @classmethod
    def _coerce_recurrence_rule(cls, value: Any) -> Any:
        """Allow LLMs to send recurrence_rule as a JSON string or object."""

        return _normalize_json_object_input(value, "recurrence_rule")


class CancelScheduledTaskArgs(BaseModel):
    """Public argument schema for canceling a scheduled task."""

    task_id: str = Field(description="Gateway scheduled task ID to cancel.")
    expected_next_fire_at: datetime | None = Field(
        default=None,
        description="Current next_fire_at from list_scheduled_tasks, used as a safety check.",
    )
    expected_task_content: str | None = Field(
        default=None,
        description="Current task content from list_scheduled_tasks, used as a safety check.",
    )


class ScheduledTaskToolError(RuntimeError):
    """Raised for expected scheduled task tool failures."""


def build_scheduled_task_tools(config: AgentConfig) -> list[BaseTool]:
    """Create scheduled task tools that resolve identity at tool runtime."""

    if not config.scheduled_tasks.enabled:
        return []

    def create_scheduled_task(
        task_content: str,
        schedule_type: ScheduleType = "once",
        first_fire_at: datetime | None = None,
        recurrence_kind: RecurrenceKind | None = None,
        recurrence_rule: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        """Create a gateway scheduled task for the current user and session.

        Use this only after reminder or recurring task intent has a clear trigger
        time. Ask the user first when date, time, recurrence, or timezone is
        ambiguous. The current user_id, session_id, and timezone come from
        runtime configuration and must not be invented from model text. Use
        recurrence_kind="hourly" with recurrence_rule.interval_hours for every
        N-hour recurring schedule. Do not call this for open-ended proactive
        monitoring; use heartbeat_manager only when the user explicitly
        authorizes future proactive behavior.
        """

        return _call_tool(
            lambda: _create_scheduled_task(
                agent_config=configured_agent,
                runnable_config=config,
                task_content=task_content,
                schedule_type=schedule_type,
                first_fire_at=first_fire_at,
                recurrence_kind=recurrence_kind,
                recurrence_rule=recurrence_rule,
                expires_at=expires_at,
            )
        )

    def list_scheduled_tasks(
        status: str | None = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        """List scheduled tasks for the current runtime user.

        Use this to find candidate task_id values before modifying or canceling
        a task. The current user_id comes from runtime configuration and must
        not be invented from model text.
        """

        return _call_tool(
            lambda: _list_scheduled_tasks(
                agent_config=configured_agent,
                runnable_config=config,
                status=status,
            )
        )

    def update_scheduled_task(
        task_id: str,
        expected_next_fire_at: datetime | None = None,
        expected_task_content: str | None = None,
        task_content: str | None = None,
        schedule_type: ScheduleType | None = None,
        first_fire_at: datetime | None = None,
        timezone: str | None = None,
        recurrence_kind: RecurrenceKind | None = None,
        recurrence_rule: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        """Update one scheduled task for the current runtime user.

        Use this only after the target task_id is known. If the user did not
        provide a task_id, call list_scheduled_tasks first and pass the matched
        task's next_fire_at and task_content as expected preconditions. Ask for
        confirmation when more than one task could match. Use
        recurrence_kind="hourly" with recurrence_rule.interval_hours when
        changing a task to every N hours.
        """

        return _call_tool(
            lambda: _update_scheduled_task(
                agent_config=configured_agent,
                runnable_config=config,
                task_id=task_id,
                expected_next_fire_at=expected_next_fire_at,
                expected_task_content=expected_task_content,
                task_content=task_content,
                schedule_type=schedule_type,
                first_fire_at=first_fire_at,
                timezone=timezone,
                recurrence_kind=recurrence_kind,
                recurrence_rule=recurrence_rule,
                expires_at=expires_at,
            )
        )

    def cancel_scheduled_task(
        task_id: str,
        expected_next_fire_at: datetime | None = None,
        expected_task_content: str | None = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        """Cancel one scheduled task for the current runtime user.

        This is a soft cancel that preserves task and run history. If the user
        did not provide a task_id, call list_scheduled_tasks first and pass the
        matched task's next_fire_at and task_content as expected preconditions.
        Ask for confirmation when more than one task could match.
        """

        return _call_tool(
            lambda: _cancel_scheduled_task(
                agent_config=configured_agent,
                runnable_config=config,
                task_id=task_id,
                expected_next_fire_at=expected_next_fire_at,
                expected_task_content=expected_task_content,
            )
        )

    configured_agent = config
    return [
        StructuredTool.from_function(
            create_scheduled_task,
            name="create_scheduled_task",
            description=create_scheduled_task.__doc__,
            args_schema=CreateScheduledTaskArgs,
        ),
        StructuredTool.from_function(
            list_scheduled_tasks,
            name="list_scheduled_tasks",
            description=list_scheduled_tasks.__doc__,
            args_schema=ListScheduledTasksArgs,
        ),
        StructuredTool.from_function(
            update_scheduled_task,
            name="update_scheduled_task",
            description=update_scheduled_task.__doc__,
            args_schema=UpdateScheduledTaskArgs,
        ),
        StructuredTool.from_function(
            cancel_scheduled_task,
            name="cancel_scheduled_task",
            description=cancel_scheduled_task.__doc__,
            args_schema=CancelScheduledTaskArgs,
        ),
    ]


def _create_scheduled_task(
    *,
    agent_config: AgentConfig,
    runnable_config: RunnableConfig | None,
    task_content: str,
    schedule_type: str,
    first_fire_at: datetime | None,
    recurrence_kind: str | None,
    recurrence_rule: dict[str, Any] | None,
    expires_at: datetime | None,
) -> str:
    """Validate tool inputs, post the task to gateway, and return a concise result."""

    trace_id = trace_id_from_runtime(runnable_config)
    _reject_after_heartbeat(trace_id)
    if first_fire_at is None:
        raise ScheduledTaskToolError("first_fire_at is required.")
    content = _required_text(task_content, "task_content")
    user_id = _required_text(_config_value(runnable_config, "user_id"), "user_id")
    session_id = _required_text(_config_value(runnable_config, "session_id"), "session_id")
    timezone = _config_text(
        runnable_config,
        "timezone",
        fallback=agent_config.scheduled_tasks.default_timezone,
    )
    source_channel = _config_text(
        runnable_config,
        "source",
        fallback="tui",
    )

    payload: dict[str, Any] = {
        "user_id": user_id,
        "task_type": "agent_reminder",
        "payload": {"task_content": content},
        "task_content": content,
        "source_session_id": session_id,
        "source_channel": source_channel,
        "created_by": "agent",
        "schedule_type": schedule_type,
        "timezone": timezone,
        "first_fire_at": first_fire_at.isoformat(),
        "max_lifetime_days": agent_config.scheduled_tasks.max_lifetime_days,
    }
    if schedule_type == "recurring":
        payload["recurrence_kind"] = _required_text(recurrence_kind, "recurrence_kind")
        payload["recurrence_rule"] = recurrence_rule or {}
        if expires_at is not None:
            payload["expires_at"] = expires_at.isoformat()

    task = _post_scheduled_task(agent_config, payload)
    register_intent(trace_id, "scheduled_task")
    timezone_note = "" if _config_value(runnable_config, "timezone") else " 使用了默认时区。"
    return (
        "定时任务已创建："
        f"task_id={task.get('task_id')}, "
        f"first_fire_at_local={_format_task_time(task, 'first_fire_at', local=True)}, "
        f"first_fire_at_utc={_format_task_time(task, 'first_fire_at', local=False)}, "
        f"next_fire_at_local={_format_task_time(task, 'next_fire_at', local=True)}, "
        f"next_fire_at_utc={_format_task_time(task, 'next_fire_at', local=False)}, "
        f"timezone={task.get('timezone')}.{timezone_note}"
    )


def _list_scheduled_tasks(
    *,
    agent_config: AgentConfig,
    runnable_config: RunnableConfig | None,
    status: str | None,
) -> str:
    """Fetch the current user's scheduled tasks and format a compact list."""

    user_id = _required_text(_config_value(runnable_config, "user_id"), "user_id")
    params: dict[str, Any] = {"user_id": user_id}
    if status is not None:
        params["status"] = _required_text(status, "status")
    data = _get_scheduled_tasks(agent_config, params)
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        raise ScheduledTaskToolError("Gateway scheduled task response was missing tasks.")
    if not tasks:
        return "没有找到匹配的定时任务。"
    lines = ["定时任务列表："]
    for task in tasks:
        if not isinstance(task, dict):
            continue
        lines.append(_format_task_summary(task))
    return "\n".join(lines)


def _update_scheduled_task(
    *,
    agent_config: AgentConfig,
    runnable_config: RunnableConfig | None,
    task_id: str,
    expected_next_fire_at: datetime | None,
    expected_task_content: str | None,
    task_content: str | None,
    schedule_type: str | None,
    first_fire_at: datetime | None,
    timezone: str | None,
    recurrence_kind: str | None,
    recurrence_rule: dict[str, Any] | None,
    expires_at: datetime | None,
) -> str:
    """Validate update inputs, patch the gateway task, and return the new schedule."""

    user_id = _required_text(_config_value(runnable_config, "user_id"), "user_id")
    resolved_task_id = _required_text(task_id, "task_id")
    payload: dict[str, Any] = {}
    if task_content is not None:
        payload["task_content"] = _required_text(task_content, "task_content")
    if schedule_type is not None:
        payload["schedule_type"] = schedule_type
    if first_fire_at is not None:
        payload["first_fire_at"] = first_fire_at.isoformat()
    if timezone is not None:
        payload["timezone"] = _required_text(timezone, "timezone")
    if recurrence_kind is not None:
        payload["recurrence_kind"] = recurrence_kind
    if recurrence_rule is not None:
        payload["recurrence_rule"] = recurrence_rule
    if expires_at is not None:
        payload["expires_at"] = expires_at.isoformat()
    if not payload:
        raise ScheduledTaskToolError("At least one scheduled task field must be updated.")

    task = _patch_scheduled_task(
        agent_config,
        resolved_task_id,
        user_id,
        payload,
        expected_next_fire_at=expected_next_fire_at,
        expected_task_content=expected_task_content,
    )
    return (
        "定时任务已更新："
        f"task_id={task.get('task_id')}, "
        f"status={task.get('status')}, "
        f"next_fire_at_local={_format_task_time(task, 'next_fire_at', local=True)}, "
        f"next_fire_at_utc={_format_task_time(task, 'next_fire_at', local=False)}, "
        f"timezone={task.get('timezone')}."
    )


def _cancel_scheduled_task(
    *,
    agent_config: AgentConfig,
    runnable_config: RunnableConfig | None,
    task_id: str,
    expected_next_fire_at: datetime | None,
    expected_task_content: str | None,
) -> str:
    """Cancel a gateway task for the runtime user and return the cancel status."""

    user_id = _required_text(_config_value(runnable_config, "user_id"), "user_id")
    resolved_task_id = _required_text(task_id, "task_id")
    task = _delete_scheduled_task(
        agent_config,
        resolved_task_id,
        user_id,
        expected_next_fire_at=expected_next_fire_at,
        expected_task_content=expected_task_content,
    )
    return (
        "定时任务已取消："
        f"task_id={task.get('task_id')}, "
        f"status={task.get('status')}, "
        f"user_id={task.get('user_id')}."
    )


def _post_scheduled_task(agent_config: AgentConfig, payload: dict[str, Any]) -> dict[str, Any]:
    """Post a scheduled task create request to the gateway API."""

    url = agent_config.scheduled_tasks.gateway_url.rstrip("/") + "/v1/scheduled-tasks"
    return _request_scheduled_task(agent_config, "POST", url, json=payload)


def _get_scheduled_tasks(agent_config: AgentConfig, params: dict[str, Any]) -> dict[str, Any]:
    """Get scheduled tasks from the gateway list API."""

    url = agent_config.scheduled_tasks.gateway_url.rstrip("/") + "/v1/scheduled-tasks"
    return _request_scheduled_task(agent_config, "GET", url, params=params)


def _patch_scheduled_task(
    agent_config: AgentConfig,
    task_id: str,
    user_id: str,
    payload: dict[str, Any],
    *,
    expected_next_fire_at: datetime | None = None,
    expected_task_content: str | None = None,
) -> dict[str, Any]:
    """Patch one scheduled task through the gateway API."""

    url = _scheduled_task_url(agent_config, task_id)
    params = _scheduled_task_precondition_params(
        user_id=user_id,
        expected_next_fire_at=expected_next_fire_at,
        expected_task_content=expected_task_content,
    )
    return _request_scheduled_task(
        agent_config,
        "PATCH",
        url,
        params=params,
        json=payload,
    )


def _delete_scheduled_task(
    agent_config: AgentConfig,
    task_id: str,
    user_id: str,
    *,
    expected_next_fire_at: datetime | None = None,
    expected_task_content: str | None = None,
) -> dict[str, Any]:
    """Delete via the gateway cancel endpoint, which performs a soft cancel."""

    url = _scheduled_task_url(agent_config, task_id)
    params = _scheduled_task_precondition_params(
        user_id=user_id,
        expected_next_fire_at=expected_next_fire_at,
        expected_task_content=expected_task_content,
    )
    return _request_scheduled_task(agent_config, "DELETE", url, params=params)


def _scheduled_task_precondition_params(
    *,
    user_id: str,
    expected_next_fire_at: datetime | None,
    expected_task_content: str | None,
) -> dict[str, Any]:
    """Build query params with optional current-task safety preconditions."""

    params: dict[str, Any] = {"user_id": user_id}
    if expected_next_fire_at is not None:
        params["expected_next_fire_at"] = expected_next_fire_at.isoformat()
    if expected_task_content is not None:
        params["expected_task_content"] = _required_text(
            expected_task_content,
            "expected_task_content",
        )
    return params


def _scheduled_task_url(agent_config: AgentConfig, task_id: str) -> str:
    """Return the gateway URL for one scheduled task resource."""

    return agent_config.scheduled_tasks.gateway_url.rstrip("/") + f"/v1/scheduled-tasks/{task_id}"


def _request_scheduled_task(
    agent_config: AgentConfig,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one scheduled task gateway request and normalize response failures."""

    try:
        with httpx.Client(timeout=agent_config.scheduled_tasks.request_timeout_seconds) as client:
            response = client.request(method, url, params=params, json=json)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise ScheduledTaskToolError(_response_error_message(exc.response)) from exc
    except httpx.HTTPError as exc:
        raise ScheduledTaskToolError(f"Gateway scheduled task request failed: {exc}") from exc
    except ValueError as exc:
        raise ScheduledTaskToolError("Gateway scheduled task response was not valid JSON.") from exc
    if not isinstance(data, dict):
        raise ScheduledTaskToolError("Gateway scheduled task response was not an object.")
    return data


def _reject_after_heartbeat(trace_id: str) -> None:
    """Reject same-turn scheduled creation after a heartbeat was already written."""

    if current_intent(trace_id) == "heartbeat":
        raise ScheduledTaskToolError(
            "This turn already created a HEARTBEAT behavior; ask the user to confirm "
            "before creating a scheduled task."
        )


def _format_task_summary(task: dict[str, Any]) -> str:
    """Return a one-line task summary suitable for disambiguation prompts."""

    rule = task.get("recurrence_rule")
    if isinstance(rule, dict) and rule:
        rule_summary = f"{task.get('schedule_type')}:{task.get('recurrence_kind')} {rule}"
    else:
        rule_summary = str(task.get("schedule_type") or "once")
    content = str(task.get("task_content") or "").strip()
    return (
        "- "
        f"task_id={task.get('task_id')}, "
        f"content={content or '(empty)'}, "
        f"status={task.get('status')}, "
        f"next_fire_at_local={_format_task_time(task, 'next_fire_at', local=True)}, "
        f"next_fire_at_utc={_format_task_time(task, 'next_fire_at', local=False)}, "
        f"rule={rule_summary}"
    )


def _format_task_time(task: dict[str, Any], field_name: str, *, local: bool) -> str:
    """Format one task datetime in local or UTC form, preserving raw invalid values."""

    raw_value = task.get(field_name)
    parsed = _parse_task_datetime(raw_value)
    if parsed is None:
        return "" if raw_value is None else str(raw_value)
    timestamp = parsed
    suffix = "Z"
    if local:
        timezone = str(task.get("timezone") or "UTC").strip() or "UTC"
        try:
            timestamp = parsed.astimezone(ZoneInfo(timezone))
        except ZoneInfoNotFoundError:
            return str(raw_value)
        suffix = f" {timezone}"
    return _compact_datetime_text(timestamp, suffix=suffix)


def _parse_task_datetime(value: object) -> datetime | None:
    """Parse gateway datetime values, treating naive values as UTC."""

    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            timestamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=UTC)
    return timestamp.astimezone(UTC)


def _compact_datetime_text(value: datetime, *, suffix: str) -> str:
    """Return minute-or-second precision text with a stable timezone suffix."""

    normalized = value.replace(microsecond=0)
    if normalized.second == 0:
        base = normalized.strftime("%Y-%m-%d %H:%M")
    else:
        base = normalized.strftime("%Y-%m-%d %H:%M:%S")
    if suffix == "Z":
        return normalized.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return f"{base}{suffix}"


def _call_tool(action: Any) -> str:
    """Return user-readable tool failures instead of leaking Python tracebacks."""

    try:
        return str(action())
    except ScheduledTaskToolError as exc:
        logger.warning("agent.scheduled_tasks.tool_failed error=%s", exc)
        return f"Scheduled task error: {exc}"
    except Exception as exc:  # pragma: no cover - defensive boundary for agent tools.
        logger.exception("agent.scheduled_tasks.tool_unhandled")
        detail = str(exc).strip() or type(exc).__name__
        return f"Scheduled task error: {detail}"


def _config_value(config: RunnableConfig | None, key: str) -> object:
    """Read one request-scoped value from configurable first, then metadata."""

    if not isinstance(config, dict):
        return None
    configurable = config.get("configurable")
    if isinstance(configurable, dict) and key in configurable:
        return configurable[key]
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        return metadata.get(key)
    return None


def _config_text(config: RunnableConfig | None, key: str, *, fallback: str) -> str:
    """Return a stripped config string or a stripped fallback value."""

    value = _config_value(config, key)
    if value is None:
        return _required_text(fallback, key)
    return _required_text(value, key)


def _required_text(value: object, field_name: str) -> str:
    """Return stripped text for a required tool field."""

    if value is None:
        raise ScheduledTaskToolError(f"{field_name} is required.")
    text = str(value).strip()
    if not text:
        raise ScheduledTaskToolError(f"{field_name} must not be empty.")
    return text


def _response_error_message(response: httpx.Response) -> str:
    """Return a compact gateway error detail from an HTTP error response."""

    try:
        data = response.json()
    except ValueError:
        data = {}
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
    return f"Gateway scheduled task request failed with HTTP {response.status_code}."
