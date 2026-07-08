"""Pydantic-based tool argument validation helpers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError


def validate_tool_args(
    *,
    tool_name: str,
    args_schema: type[BaseModel] | None,
    raw_args: dict[str, Any],
) -> tuple[BaseModel | dict[str, Any] | None, str | None]:
    """Validate one tool call payload before the tool executes.

    Returns a tuple of ``(validated_args, error_message)``. When validation
    succeeds, ``validated_args`` is either the Pydantic model instance or the
    original mapping if no schema was provided. When validation fails, the
    second element contains a compact error string for tool runtimes.
    """

    if args_schema is None:
        return raw_args, None
    try:
        return args_schema.model_validate(raw_args), None
    except ValidationError as exc:
        return None, _format_validation_error(tool_name, exc)


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    """Render a compact validation failure for tool execution logs."""

    details = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors()
    )
    return f"{tool_name} args validation failed: {details}"
