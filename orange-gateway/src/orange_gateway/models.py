"""Gateway API models."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str = Field(description="Current service health status.")
    service: str = Field(description="Service identifier.")


class CapabilitiesResponse(BaseModel):
    capabilities: list[str] = Field(description="Gateway capability identifiers.")


class ChatCancelRequest(BaseModel):
    """Request body for canceling active agent runs in one session."""

    session_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    trace_id: str | None = Field(default=None)

    @field_validator("session_id", "user_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required string fields and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("trace_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional trace IDs and reject blank values when supplied."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class ChatCancelResponse(BaseModel):
    """Response body returned after proxying a session cancellation request."""

    status: str = Field(description="Cancellation status: canceled or not_found.")
    session_id: str = Field(description="Canceled session identifier.")
    canceled_count: int = Field(description="Number of agent runs signaled for cancellation.")
    trace_id: str = Field(description="Trace identifier for the cancellation request.")


class ScheduledTaskCreateRequest(BaseModel):
    """Request body for creating a user scheduled task."""

    user_id: str = Field(min_length=1)
    task_type: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    schedule_type: str = Field(default="once")
    timezone: str = Field(default="UTC", min_length=1)
    first_fire_at: datetime
    recurrence_rule: dict[str, Any] | None = Field(default=None)
    expires_at: datetime | None = Field(default=None)
    max_lifetime_days: int | None = Field(default=None, ge=1)
    retry_policy: dict[str, Any] | None = Field(default=None)

    @field_validator("user_id", "task_type", "schedule_type", "timezone")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required string fields and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class ScheduledTaskResponse(BaseModel):
    """Response body describing one scheduled task."""

    task_id: str
    user_id: str
    task_type: str
    payload: dict[str, Any]
    schedule_type: str
    timezone: str
    first_fire_at: datetime
    next_fire_at: datetime | None
    recurrence_rule: dict[str, Any] | None
    expires_at: datetime | None
    max_lifetime_days: int
    shard_id: int
    status: str
    retry_policy: dict[str, Any]
    attempt_count: int
    created_at: datetime
    updated_at: datetime


class ScheduledTaskListResponse(BaseModel):
    """Response body containing a user's scheduled tasks."""

    tasks: list[ScheduledTaskResponse]


class ScheduledTaskCancelResponse(BaseModel):
    """Response body returned after canceling a scheduled task."""

    status: str
    task_id: str
    user_id: str
