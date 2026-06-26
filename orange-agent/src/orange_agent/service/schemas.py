"""Pydantic request and response models for the agent HTTP service."""

from typing import Any

from pydantic import BaseModel, Field, field_validator

from orange_agent.attachments import ChatAttachment


class HealthResponse(BaseModel):
    """Agent health response."""

    status: str = Field(description="Current service health status.")
    service: str = Field(description="Service identifier.")


class ReadinessResponse(BaseModel):
    """Agent readiness response with component-level runtime state."""

    status: str = Field(description="Aggregate readiness status.")
    service: str = Field(description="Service identifier.")
    components: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Readiness details keyed by component name.",
    )


class ChatStreamRequest(BaseModel):
    """Request body for streaming chat responses."""

    session_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    source: str = Field(default="tui", min_length=1)
    timezone: str = Field(default="UTC", min_length=1)
    trace_id: str | None = Field(default=None)
    execution_id: str | None = Field(default=None)
    reply_to_interrupt_id: str | None = Field(default=None)
    attachments: list[ChatAttachment] = Field(default_factory=list, max_length=1)

    @field_validator("session_id", "user_id", "message", "source", "timezone")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required chat request strings and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("trace_id", "execution_id", "reply_to_interrupt_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional chat request identifiers and reject blank values."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class ChatCancelRequest(BaseModel):
    """Request body for canceling active chat runs for one user session."""

    session_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    trace_id: str | None = Field(default=None)

    @field_validator("session_id", "user_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("trace_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class ChatCancelResponse(BaseModel):
    """Response body for a session cancellation request."""

    status: str = Field(description="Cancellation status: canceled or not_found.")
    session_id: str = Field(description="Canceled session identifier.")
    canceled_count: int = Field(description="Number of active runs signaled for cancellation.")
    trace_id: str = Field(description="Trace identifier for the cancellation request.")


class OnboardingMemoryRequest(BaseModel):
    """Request body for writing completed onboarding data to long-term memory."""

    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    onboarding_id: str = Field(min_length=1)
    onboarding_data: dict[str, Any] = Field(default_factory=dict)
    execution_id: str | None = Field(default=None)

    @field_validator("user_id", "session_id", "onboarding_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required onboarding memory identifiers and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("execution_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional idempotency identifiers and reject blank values."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class UserIdentityInitRequest(BaseModel):
    """Request body for initializing a fixed-key user identity memory document."""

    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    source: str = Field(default="gateway_user_created", min_length=1)
    execution_id: str | None = Field(default=None)

    @field_validator("user_id", "session_id", "source")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required identity initialization fields and reject blank values."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("execution_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None) -> str | None:
        """Trim optional idempotency identifiers and reject blank values."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class OnboardingMemoryResponse(BaseModel):
    """Response body returned after onboarding data is persisted."""

    status: str = Field(description="Write status.")
    key: str = Field(description="Long-term memory key updated by the request.")
    entries: int = Field(description="Number of entries in the updated document.")


class OnboardingNormalizeResponse(BaseModel):
    """Response body returned by the normalize-only onboarding endpoint."""

    status: str = Field(description="Normalization status.")
    onboarding_data: dict[str, Any] = Field(description="LLM-cleaned onboarding fields.")


class OnboardingNormalizeWriteResponse(BaseModel):
    """Response body returned after strict onboarding cleanup and memory write."""

    status: str = Field(description="Write status.")
    key: str = Field(description="Long-term memory key updated by the request.")
    entries: int = Field(description="Number of entries in the updated document.")
    onboarding_data: dict[str, Any] = Field(description="LLM-cleaned onboarding fields.")


class HeartbeatPrepareRequest(BaseModel):
    """Request body for preparing an online-session heartbeat run."""

    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    timezone: str = Field(default="UTC", min_length=1)
    triggered_at: str = Field(min_length=1)

    @field_validator("user_id", "session_id", "trace_id", "timezone", "triggered_at")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Trim required heartbeat request strings and reject blanks."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value


class HeartbeatPrepareResponse(BaseModel):
    """Response body returned by the heartbeat prepare endpoint."""

    should_run: bool
    agent_input: str = ""
    selected_entries: list[dict[str, Any]] = Field(default_factory=list)
    organized: bool = False
    skipped_reason: str | None = None

