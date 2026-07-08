"""Configuration-driven DeepAgents SubAgent registry helpers."""

from collections.abc import Sequence
from typing import Any

from langchain.agents.middleware import ModelCallLimitMiddleware

from orange_agent.config import (
    AgentAsyncSubAgentDefinitionConfig,
    AgentConfig,
    AgentSubAgentDefinitionConfig,
)
from orange_agent.skill_sources import SkillSourceSpec, match_skill_sources
from orange_agent.tool_registry import SUBAGENT_TOOL_GROUPS, SUBAGENT_TOOL_NAMES

BUILTIN_BRANCH_TASK_SUBAGENT_NAME = "branch_task"
BUILTIN_BRANCH_TASK_TOOL_NAMES = (
    "read_document",
    "memory_search",
    "long_term_memory_manager",
    "read_short_term_memory_by_id",
    "recall_full_short_term_memory_by_id",
    "code_interpreter",
    "web_search",
    "web_extractor",
    "tavily_search",
    "tavily_extract",
    "tavily_map_site",
    "tavily_crawl_site",
    "exa_semantic_search",
    "extract_page_images",
    "read_image",
)
BUILTIN_BRANCH_TASK_DESCRIPTION = (
    "Use this for isolated, bounded branch work that needs code, document, memory, "
    "web, log, or evidence investigation. Do not use for simple chat, direct replies, "
    "or tasks already answerable from the current user message."
)
BUILTIN_BRANCH_TASK_SYSTEM_PROMPT = (
    "You are branch_task, a bounded DeepAgents SubAgent for Orange.\n\n"
    "You help the main supervisor by doing isolated branch work only. Follow these rules:\n"
    "- Handle only the delegated objective. Ignore unrelated history, memory, templates, "
    "and preferences unless the delegation explicitly asks for them.\n"
    "- Do not answer the user directly, do not change the parent task contract, and do "
    "not invent missing facts.\n"
    "- Use tools only when they are necessary for the delegated objective. For simple "
    "reasoning, return directly.\n"
    "- Prefer read-only investigation. Do not perform side effects or cross-session "
    "communication.\n"
    "- Keep context isolated: return the smallest useful result, not a transcript dump.\n\n"
    "Return a concise structured report with:\n"
    "status: success | partial | blocked\n"
    "summary: one short paragraph\n"
    "findings: bullet list of concrete findings\n"
    "evidence: file paths, tool results, or source identifiers when available\n"
    "missing_info: required missing inputs, or empty\n"
    "recommended_next_steps: actionable next steps for the supervisor, or empty\n"
)


def build_subagents(
    config: AgentConfig,
    tools: Sequence[Any],
    skill_sources: Sequence[SkillSourceSpec],
    *,
    tool_name_resolver: Any,
) -> list[dict[str, Any]]:
    """Convert enabled YAML SubAgent definitions into DeepAgents specs.

    Bailian provider configs resolve custom and built-in SubAgent model strings to model
    instances so later bind_tools calls keep built-in tool dictionaries intact. The
    built-in branch task subagent is registered before YAML-defined subagents when
    enabled, while configured definitions still preserve their documented inheritance
    behavior for tools and skills.
    """

    if not config.subagents.enabled:
        return []

    tools_by_name = _tools_by_name(tools, tool_name_resolver=tool_name_resolver)
    from orange_agent.agent import _resolve_subagent_model

    subagents: list[dict[str, Any]] = []
    if config.subagents.branch_task_enabled:
        subagents.append(
            _build_builtin_branch_task_subagent(
                tools_by_name=tools_by_name,
                skill_sources=skill_sources,
                default_model=config.model,
                max_model_calls=config.subagents.branch_task_max_model_calls,
                config=config,
                subagent_model_resolver=_resolve_subagent_model,
            )
        )
    subagents.extend(
        _build_subagent_definition(
            definition,
            tools_by_name=tools_by_name,
            skill_sources=skill_sources,
            default_model=config.model,
            config=config,
            subagent_model_resolver=_resolve_subagent_model,
        )
        for definition in config.subagents.definitions
    )
    return subagents


def build_async_subagents(config: AgentConfig) -> list[dict[str, Any]]:
    """Convert enabled YAML AsyncSubAgent definitions into DeepAgents specs.

    Remote async subagents already carry their own deployment URL, so the
    returned specs preserve that remote metadata and keep the callback settings
    alongside the DeepAgents-compatible fields for future reuse.
    """

    if not config.async_subagents.enabled:
        return []

    return [
        _build_async_subagent_definition(definition)
        for definition in config.async_subagents.definitions
    ]


def _build_subagent_definition(
    definition: AgentSubAgentDefinitionConfig,
    *,
    tools_by_name: dict[str, Any],
    skill_sources: Sequence[SkillSourceSpec],
    default_model: str,
    config: AgentConfig,
    subagent_model_resolver: Any,
) -> dict[str, Any]:
    """Build one DeepAgents SubAgent dictionary with an explicit tool subset.

    Bailian providers resolve the subagent model eagerly so the returned model instance
    preserves built-in tool dictionaries during later tool binding. Omitted tools and
    skills inherit from the main agent; an explicit empty skills list disables skill
    loading for this subagent.
    """

    selected_tools = _select_tools(definition, tools_by_name)
    selected_skills = _resolve_subagent_skills(definition, skill_sources)
    subagent: dict[str, Any] = {
        "name": definition.name,
        "description": definition.description,
        "system_prompt": definition.system_prompt,
    }
    if definition.tools is not None:
        if not selected_tools:
            raise ValueError(
                f"agent.subagents.definitions[{definition.name}].tools must not be empty."
            )
        subagent["tools"] = selected_tools
    resolved_model = definition.model or default_model
    if config.provider_name == "bailian":
        subagent["model"] = subagent_model_resolver(resolved_model, config)
    else:
        subagent["model"] = resolved_model
    if selected_skills is not None:
        subagent["skills"] = selected_skills
    if definition.response_format is not None:
        subagent["response_format"] = definition.response_format
    return subagent


def _build_builtin_branch_task_subagent(
    *,
    tools_by_name: dict[str, Any],
    skill_sources: Sequence[SkillSourceSpec],
    default_model: str,
    max_model_calls: int,
    config: AgentConfig,
    subagent_model_resolver: Any,
) -> dict[str, Any]:
    """Build the built-in isolated branch-work SubAgent definition.

    The built-in SubAgent intentionally receives only read/research oriented tools plus
    code_interpreter when available. That keeps branch context isolation useful without
    granting mailbox, document mutation, or scheduled-task side effects by default. A
    model-call limit is always attached so delegated branch work cannot run unbounded.
    """

    subagent: dict[str, Any] = {
        "name": BUILTIN_BRANCH_TASK_SUBAGENT_NAME,
        "description": BUILTIN_BRANCH_TASK_DESCRIPTION,
        "system_prompt": BUILTIN_BRANCH_TASK_SYSTEM_PROMPT,
        "tools": _select_builtin_branch_task_tools(tools_by_name),
        "middleware": [
            ModelCallLimitMiddleware(
                run_limit=max_model_calls,
                exit_behavior="end",
            )
        ],
    }
    if config.provider_name == "bailian":
        subagent["model"] = subagent_model_resolver(default_model, config)
    else:
        subagent["model"] = default_model
    if skill_sources:
        subagent["skills"] = [source.path for source in skill_sources]
    return subagent


def _build_async_subagent_definition(
    definition: AgentAsyncSubAgentDefinitionConfig,
) -> dict[str, Any]:
    """Build one DeepAgents AsyncSubAgent dictionary from declarative config."""

    subagent: dict[str, Any] = {
        "name": definition.name,
        "description": definition.description,
        "graph_id": definition.graph_id,
        "url": definition.url,
    }
    if definition.headers is not None:
        subagent["headers"] = definition.headers
    subagent["callback"] = {
        "enabled": definition.callback.enabled,
        "topic": definition.callback.topic,
    }
    return subagent


def _tools_by_name(tools: Sequence[Any], *, tool_name_resolver: Any) -> dict[str, Any]:
    """Index already-registered main-agent tools by their DeepAgents-visible names."""

    indexed: dict[str, Any] = {}
    for tool in tools:
        name = tool_name_resolver(tool)
        indexed.setdefault(name, tool)
    return indexed


def _select_builtin_branch_task_tools(tools_by_name: dict[str, Any]) -> list[Any]:
    """Return available safe branch-task tools in stable priority order."""

    selected = [
        tools_by_name[name]
        for name in BUILTIN_BRANCH_TASK_TOOL_NAMES
        if name in tools_by_name
    ]
    if not selected:
        raise ValueError(
            "agent.subagents.branch_task_enabled requires at least one branch-safe tool."
        )
    return selected


def _select_tools(
    definition: AgentSubAgentDefinitionConfig,
    tools_by_name: dict[str, Any],
) -> list[Any]:
    """Resolve a SubAgent allowlist against actual available tool instances."""

    if definition.tools is None:
        return []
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


def _resolve_subagent_skills(
    definition: AgentSubAgentDefinitionConfig,
    skill_sources: Sequence[SkillSourceSpec],
) -> list[str] | None:
    """Resolve subagent skill sources or inherit the parent skill source list.

    `skills=None` means the subagent should inherit the main agent's configured skill
    sources. An explicit empty list keeps the subagent skill-less.
    """

    if definition.skills is None:
        if not skill_sources:
            return None
        return [source.path for source in skill_sources]
    return match_skill_sources(definition.skills, skill_sources)
