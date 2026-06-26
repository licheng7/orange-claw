"""DeepAgents-visible heartbeat memory manager tool."""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from orange_agent.config import AgentConfig
from orange_agent.heartbeat.store import HEARTBEAT_MEMORY_KEY, HeartbeatDocumentStore
from orange_agent.tools.future_intent_registry import (
    current_intent,
    register_intent,
)

HEARTBEAT_MANAGER_TOOL_NAME = "heartbeat_manager"


class HeartbeatManagerArgs(BaseModel):
    """Argument schema for the heartbeat manager tool."""

    action: Literal["add", "list"] = Field(description="Supported actions: add or list.")
    behavior: str | None = Field(default=None, description="Behavior to remember for add.")
    source_user_input: str | None = Field(
        default=None,
        description="Original user input that caused the add action.",
    )
    keyword: str | None = Field(default=None, description="Optional keyword filter for list.")
    limit: int = Field(default=20, ge=1, le=50, description="Maximum listed records.")


class HeartbeatManagerTool:
    """Create the add/list-only heartbeat memory tool for DeepAgents."""

    def __init__(self, *, config: AgentConfig, memory_store: Any) -> None:
        """Store agent config and memory store dependencies."""

        self._config = config
        self._document_store = HeartbeatDocumentStore(
            memory_store=memory_store,
            namespace_prefix=config.memory.namespace_prefix,
        )

    def as_tool(self) -> BaseTool:
        """Return the structured heartbeat manager tool."""

        manager = self

        def heartbeat_manager(
            action: Literal["add", "list"],
            behavior: str | None = None,
            source_user_input: str | None = None,
            keyword: str | None = None,
            limit: int = 20,
            config: RunnableConfig = None,  # type: ignore[assignment]
        ) -> str:
            """Add or list proactive heartbeat behaviors for the current user only.

            Use add after the model has classified the turn as heartbeat. The
            tool enforces same-turn mutual exclusion with scheduled tasks, but
            does not reclassify reminder or proactive intent from user wording.
            This tool cannot update, delete, or organize records.
            """

            return manager.run(
                action=action,
                behavior=behavior,
                source_user_input=source_user_input,
                keyword=keyword,
                limit=limit,
                runtime=config,
            )

        return StructuredTool.from_function(
            heartbeat_manager,
            name=HEARTBEAT_MANAGER_TOOL_NAME,
            description=heartbeat_manager.__doc__,
            args_schema=HeartbeatManagerArgs,
        )

    def run(
        self,
        *,
        action: str,
        behavior: str | None,
        source_user_input: str | None,
        keyword: str | None,
        limit: int,
        runtime: Any | None,
    ) -> str:
        """Execute one heartbeat manager action and return a compact JSON result."""

        try:
            if action == "add":
                return self._add(
                    behavior=behavior,
                    source_user_input=source_user_input,
                    runtime=runtime,
                )
            if action == "list":
                return self._list(keyword=keyword, limit=limit, runtime=runtime)
            return _json_result({"status": "error", "error": "unsupported_action"})
        except ValueError as exc:
            return _json_result({"status": "error", "error": str(exc)})

    def _add(
        self,
        *,
        behavior: str | None,
        source_user_input: str | None,
        runtime: Any | None,
    ) -> str:
        """Append one heartbeat entry after same-turn scheduled-task exclusion."""

        context = _runtime_context(runtime)
        resolved_source = _required_text(source_user_input, "source_user_input")
        resolved_behavior = _required_text(behavior, "behavior")
        _reject_after_scheduled_task(context["trace_id"])
        entry = self._document_store.add_entry(
            user_id=context["user_id"],
            session_id=context["session_id"],
            trace_id=context["trace_id"],
            behavior=resolved_behavior,
            source_user_input=resolved_source,
        )
        register_intent(context["trace_id"], "heartbeat")
        return _json_result(
            {
                "status": "ok",
                "key": HEARTBEAT_MEMORY_KEY,
                "heartbeat_id": entry["heartbeat_id"],
                "pending_organize": True,
            }
        )

    def _list(self, *, keyword: str | None, limit: int, runtime: Any | None) -> str:
        """Return current user's heartbeat entries, optionally keyword filtered."""

        context = _runtime_context(runtime)
        document = self._document_store.get(context["user_id"])
        entries = list(document.get("entries", []))
        normalized_keyword = str(keyword or "").strip().lower()
        if normalized_keyword:
            entries = [
                entry
                for entry in entries
                if normalized_keyword in str(entry.get("behavior", "")).lower()
                or normalized_keyword
                in str(entry.get("source", {}).get("user_input", "")).lower()
            ]
        bounded_limit = min(max(1, int(limit)), 50)
        return _json_result(
            {
                "status": "ok",
                "key": HEARTBEAT_MEMORY_KEY,
                "pending_organize": bool(document.get("pending_organize", False)),
                "entries": entries[:bounded_limit],
            }
        )


def _runtime_context(runtime: Any | None) -> dict[str, str]:
    """Read user/session/trace identity from RunnableConfig-like runtime data."""

    return {
        "user_id": _config_text(runtime, "user_id"),
        "session_id": _config_text(runtime, "session_id", fallback="default"),
        "trace_id": _config_text(runtime, "trace_id", fallback=""),
    }


def _config_text(runtime: Any | None, key: str, *, fallback: str = "") -> str:
    """Return a request-scoped config value from configurable, metadata, or fallback."""

    value: Any = None
    if isinstance(runtime, dict):
        configurable = runtime.get("configurable")
        if isinstance(configurable, dict) and key in configurable:
            value = configurable[key]
        else:
            metadata = runtime.get("metadata")
            if isinstance(metadata, dict):
                value = metadata.get(key)
    text = str(fallback if value is None else value).strip()
    if key != "trace_id" and not text:
        raise ValueError(f"{key} is required.")
    return text


def _required_text(value: Any, field_name: str) -> str:
    """Return stripped required text for heartbeat manager inputs."""

    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"{field_name} is required.")
    return text


def _reject_after_scheduled_task(trace_id: str) -> None:
    """Reject same-turn heartbeat creation after a scheduled task was written."""

    if current_intent(trace_id) == "scheduled_task":
        raise ValueError(
            "same_turn_scheduled_task_exists: ask the user to confirm before adding HEARTBEAT"
        )


def _json_result(payload: dict[str, Any]) -> str:
    """Serialize a tool result without ASCII escaping Chinese text."""

    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
