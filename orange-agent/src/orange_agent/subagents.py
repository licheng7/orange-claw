"""Configuration-driven DeepAgents SubAgent registry helpers."""

from collections.abc import Sequence
from typing import Any

from orange_agent.config import (
    AgentConfig,
    AgentSubAgentDefinitionConfig,
)
from orange_agent.tool_registry import SUBAGENT_TOOL_GROUPS, SUBAGENT_TOOL_NAMES


def build_subagents(
    config: AgentConfig,
    tools: Sequence[Any],
    skill_sources: Sequence[str],
    *,
    tool_name_resolver: Any,
) -> list[dict[str, Any]]:
    """Convert enabled YAML SubAgent definitions into DeepAgents specs.

    Bailian provider configs resolve custom SubAgent model strings to model instances so
    later bind_tools calls keep built-in tool dictionaries intact.
    """

    if not config.subagents.enabled:
        return []

    tools_by_name = _tools_by_name(tools, tool_name_resolver=tool_name_resolver)
    from orange_agent.agent import _resolve_subagent_model

    return [
        _build_subagent_definition(
            definition,
            tools_by_name=tools_by_name,
            skill_sources=skill_sources,
            provider_name=config.provider_name,
            subagent_model_resolver=_resolve_subagent_model,
        )
        for definition in config.subagents.definitions
    ]


def _build_subagent_definition(
    definition: AgentSubAgentDefinitionConfig,
    *,
    tools_by_name: dict[str, Any],
    skill_sources: Sequence[str],
    provider_name: str,
    subagent_model_resolver: Any,
) -> dict[str, Any]:
    """Build one DeepAgents SubAgent dictionary with an explicit tool subset.

    Bailian providers resolve the subagent model eagerly so the returned model instance
    preserves built-in tool dictionaries during later tool binding.
    """

    selected_tools = _select_tools(definition, tools_by_name)
    subagent: dict[str, Any] = {
        "name": definition.name,
        "description": definition.description,
        "system_prompt": definition.system_prompt,
        "tools": selected_tools,
    }
    if definition.model is not None:
        if provider_name == "bailian":
            subagent["model"] = subagent_model_resolver(definition.model, provider_name)
        else:
            subagent["model"] = definition.model
    if definition.skills:
        subagent["skills"] = _select_skills(definition.skills, skill_sources)
    elif skill_sources:
        subagent["skills"] = list(skill_sources)
    if definition.response_format is not None:
        subagent["response_format"] = definition.response_format
    return subagent


def _tools_by_name(tools: Sequence[Any], *, tool_name_resolver: Any) -> dict[str, Any]:
    """Index already-registered main-agent tools by their DeepAgents-visible names."""

    indexed: dict[str, Any] = {}
    for tool in tools:
        name = tool_name_resolver(tool)
        indexed.setdefault(name, tool)
    return indexed


def _select_tools(
    definition: AgentSubAgentDefinitionConfig,
    tools_by_name: dict[str, Any],
) -> list[Any]:
    """Resolve a SubAgent allowlist against actual available tool instances."""

    selected_names: list[str] = []
    allowed_tokens = SUBAGENT_TOOL_NAMES | set(SUBAGENT_TOOL_GROUPS)
    for token in definition.tools:
        if token not in allowed_tokens:
            raise ValueError(
                f"agent.subagents.definitions[{definition.name}].tools contains "
                f"unknown tool or group: {token}"
            )
        names = (
            sorted(SUBAGENT_TOOL_GROUPS[token])
            if token in SUBAGENT_TOOL_GROUPS
            else [token]
        )
        missing_names = [name for name in names if name not in tools_by_name]
        if missing_names:
            raise ValueError(
                f"agent.subagents.definitions[{definition.name}].tools references "
                "unavailable tools: "
                + ", ".join(missing_names)
            )
        selected_names.extend(names)

    unique_names = list(dict.fromkeys(selected_names))
    if not unique_names:
        raise ValueError(
            f"agent.subagents.definitions[{definition.name}].tools resolved to no tools."
        )
    return [tools_by_name[name] for name in unique_names]


def _select_skills(requested_skills: Sequence[str], skill_sources: Sequence[str]) -> list[str]:
    """Resolve SubAgent skill source names without creating new backend routes."""

    available_sources = set(skill_sources)
    missing_sources = [skill for skill in requested_skills if skill not in available_sources]
    if missing_sources:
        raise ValueError(
            "agent.subagents.definitions.skills references unavailable skill sources: "
            + ", ".join(missing_sources)
        )
    return list(requested_skills)
