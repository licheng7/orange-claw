"""Gateway API models."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Gateway liveness response."""

    status: str = Field(description="Current service health status.")
    service: str = Field(description="Service identifier.")


class ReadinessResponse(BaseModel):
    """Gateway readiness response with runtime component details."""

    status: str = Field(description="Aggregate readiness status.")
    service: str = Field(description="Service identifier.")
    components: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Readiness details keyed by component name.",
    )


class CapabilitiesResponse(BaseModel):
    capabilities: list[str] = Field(description="Gateway capability identifiers.")


class SessionMailboxTargetCandidateResponse(BaseModel):
    """One resolved mailbox target candidate exposed by the internal resolver."""

    user_id: str = Field(description="Resolved user identifier.")
    session_id: str = Field(description="Resolved active session identifier.")
    user_name: str | None = Field(default=None, description="Normalized display name.")
    source: str = Field(description="How the target was resolved.")


class SessionMailboxResolveTargetRequest(BaseModel):
    """Request body for resolving mailbox delivery targets."""

    session_id: str | None = Field(default=None, description="Explicit session target.")
    user_id: str | None = Field(default=None, description="Explicit user target.")
    user_name: str | None = Field(default=None, description="Explicit display-name target.")

    @field_validator("session_id", "user_id", "user_name")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional target fields and reject blank values when supplied."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class SessionMailboxResolveTargetResponse(BaseModel):
    """Response body returned by the internal mailbox target resolver."""

    candidates: list[SessionMailboxTargetCandidateResponse] = Field(default_factory=list)
    detail: str = Field(default="", description="Resolver status or validation detail.")


class ChatCancelRequest(BaseModel):
    """Request body for canceling active agent runs in one session."""

    session_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    source: str = Field(default="tui", min_length=1)
    trace_id: str | None = Field(default=None)

    @field_validator("session_id", "user_id", "source")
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
    """Response body returned after accepting or proxying a session cancellation request."""

    status: str = Field(description="Cancellation status: accepted, canceled, or not_found.")
    session_id: str = Field(description="Canceled session identifier.")
    canceled_count: int = Field(description="Number of agent runs signaled for cancellation.")
    trace_id: str = Field(description="Trace identifier for the cancellation request.")


class ChannelMessageResponse(BaseModel):
    """Response body returned after accepting a Gateway channel command."""

    status: str = Field(description="Command handling status.")
    channel: str = Field(description="Normalized channel name.")
    tenant_id: str = Field(description="Tenant identity used for dedupe.")
    user_id: str = Field(description="User identity for the command.")
    conversation_id: str = Field(description="Conversation identity for orchestration.")
    session_id: str = Field(description="Session identity passed to the Agent.")
    trace_id: str = Field(description="Trace identifier for diagnostics.")
    message_id: str = Field(description="Gateway-generated canonical message ID.")
    upstream_message_id: str = Field(description="UI-provided or Gateway-generated upstream ID.")
    idempotency_key: str = Field(description="Stable channel+tenant+upstream dedupe key.")
    events: list[dict[str, Any]] = Field(default_factory=list)


class EvalDatasetUploadResponse(BaseModel):
    """Response body returned after storing an eval JSONL dataset."""

    dataset_id: str
    case_count: int
    status: str


class EvalRunCreateRequest(BaseModel):
    """Request body for creating an asynchronous eval run."""

    dataset_id: str = Field(min_length=1)
    concurrency: int | None = Field(default=None, ge=1)
    tags: list[str] = Field(default_factory=list)

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        """Trim dataset IDs and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: list[str]) -> list[str]:
        """Trim tags and reject blank values."""

        tags: list[str] = []
        for tag in value:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError("tags cannot contain blank values.")
            tags.append(tag.strip())
        return tags


class EvalRunCreateResponse(BaseModel):
    """Response body returned after accepting an eval run."""

    eval_run_id: str
    dataset_id: str
    status: str
    case_count: int


class EvalRunResponse(BaseModel):
    """Response body describing eval run progress and aggregate pass rate."""

    eval_run_id: str
    dataset_id: str
    status: str
    case_count: int
    pending_count: int
    running_count: int
    succeeded_count: int
    failed_count: int
    pass_count: int
    fail_count: int
    pass_rate: float
    concurrency: int
    tags: list[str] = Field(default_factory=list)
    error_message: str = ""
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = None
    updated_at: datetime


class EvalCaseResultResponse(BaseModel):
    """Response body describing one eval case result."""

    case_id: str
    trace_id: str
    agent_run_id: str = ""
    status: str
    passed: bool
    score: float
    output_preview: str = ""
    rule_result: dict[str, Any] = Field(default_factory=dict)
    judge_result: dict[str, Any] | None = None
    failure_reason: str = ""
    agent_final_event: str = ""
    agent_error_message: str = ""
    duration_ms: int | None = None


class EvalCaseResultsResponse(BaseModel):
    """Response body containing one page of eval case results."""

    eval_run_id: str
    offset: int
    limit: int
    results: list[EvalCaseResultResponse]


class ScheduledTaskCreateRequest(BaseModel):
    """Request body for creating a user scheduled task."""

    user_id: str = Field(min_length=1)
    task_type: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    schedule_type: str = Field(default="once")
    recurrence_kind: str | None = Field(default=None)
    timezone: str = Field(default="UTC", min_length=1)
    task_content: str | None = Field(default=None)
    source_session_id: str | None = Field(default=None)
    source_channel: str = Field(default="tui", min_length=1)
    created_by: str = Field(default="api", min_length=1)
    first_fire_at: datetime
    recurrence_rule: dict[str, Any] | None = Field(default=None)
    expires_at: datetime | None = Field(default=None)
    max_lifetime_days: int | None = Field(default=None, ge=1)
    retry_policy: dict[str, Any] | None = Field(default=None)

    @field_validator("user_id", "task_type", "schedule_type", "timezone", "created_by")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required string fields and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("recurrence_kind", "task_content", "source_session_id", "source_channel")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional string fields and reject blank values when supplied."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class ScheduledTaskUpdateRequest(BaseModel):
    """Request body for modifying editable scheduled task fields."""

    task_content: str | None = Field(default=None)
    schedule_type: str | None = Field(default=None)
    recurrence_kind: str | None = Field(default=None)
    timezone: str | None = Field(default=None)
    first_fire_at: datetime | None = Field(default=None)
    recurrence_rule: dict[str, Any] | None = Field(default=None)
    expires_at: datetime | None = Field(default=None)

    @field_validator("schedule_type", "recurrence_kind", "timezone", "task_content")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional update strings and reject blank values when supplied."""

        if value is None:
            return None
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
    recurrence_kind: str | None = None
    timezone: str
    task_content: str | None = None
    source_session_id: str | None = None
    source_channel: str = "tui"
    created_by: str = "api"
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


class ScheduledTaskRunResponse(BaseModel):
    """Response body describing one scheduled task run."""

    run_id: str
    task_id: str
    user_id: str
    scheduled_fire_at: datetime
    actual_fire_at: datetime
    status: str
    attempt: int
    worker_id: str
    target_session_id: str | None = None
    agent_trace_id: str = ""
    agent_final_event: str = ""
    agent_output_preview: str = ""
    agent_error_message: str = ""
    error_message: str = ""
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = None
    next_retry_at: datetime | None = None


class ScheduledTaskRunListResponse(BaseModel):
    """Response body containing recent scheduled task run records."""

    runs: list[ScheduledTaskRunResponse]


class HeartbeatRunResponse(BaseModel):
    """Response body describing one Gateway online heartbeat run."""

    run_id: str
    user_id: str
    session_id: str
    trace_id: str
    timezone: str
    triggered_at: str
    status: str
    prepare_request: dict[str, Any]
    prepare_response: dict[str, Any] | None = None
    agent_input: str = ""
    agent_output: str = ""
    agent_output_preview: str = ""
    selected_entries: list[Any] = Field(default_factory=list)
    skipped_reason: str = ""
    error_message: str = ""
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = None
    updated_at: datetime


class HeartbeatRunListResponse(BaseModel):
    """Response body containing recent Gateway heartbeat run records."""

    runs: list[HeartbeatRunResponse]
