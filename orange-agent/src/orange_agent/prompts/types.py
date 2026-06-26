"""Shared prompt metadata types for model-facing Orange Agent prompts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class PromptKind(StrEnum):
    """Classify a prompt by the model-facing workflow that consumes it."""

    AGENT_SYSTEM = "agent_system"
    GRAPH_NODE = "graph_node"
    LLM_TASK = "llm_task"
    REPAIR = "repair"
    AUDIT = "audit"
    ATTACHMENT = "attachment"


@dataclass(frozen=True)
class PromptSpec:
    """Rendered single-text prompt plus stable metadata for audit and tests."""

    id: str
    version: str
    kind: PromptKind
    used_by: str
    purpose: str
    text: str
    output_contract: str = ""


@dataclass(frozen=True)
class PromptMessages:
    """Rendered chat-message prompt plus stable metadata for audit and tests."""

    id: str
    version: str
    kind: PromptKind
    used_by: str
    purpose: str
    messages: list[dict[str, Any]]
    output_contract: str = ""

