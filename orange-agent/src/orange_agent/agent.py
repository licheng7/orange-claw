"""Agent construction entry points."""

import logging
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

try:
    from langchain_openai import ChatOpenAI as _BaseChatOpenAI
except ImportError:  # pragma: no cover - reported by build_agent when construction is requested
    _BaseChatOpenAI = object
from langgraph.types import interrupt

from orange_agent.config import AgentConfig, AgentInterpreterConfig, GraphConfig, load_graph_config
from orange_agent.document_tools import build_document_tools
from orange_agent.experience.service import ExperienceLessonMemory
from orange_agent.graph.runtime import build_orange_graph_runtime
from orange_agent.heartbeat import HEARTBEAT_MANAGER_TOOL_NAME, HeartbeatManagerTool
from orange_agent.hooks import build_default_hook_runner
from orange_agent.long_term_memory import LongTermMemoryUpdater
from orange_agent.memory_compression import MemoryCompressor
from orange_agent.memory_conflict_resolution import MemoryConflictResolver
from orange_agent.memory_inspect import (
    LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
    LongTermMemoryManagerTool,
)
from orange_agent.memory_search import MEMORY_SEARCH_TOOL_NAME, MemorySearchTool
from orange_agent.memory_store import MongoMemoryStore
from orange_agent.middleware.dangerous_execute import DangerousExecuteApprovalMiddleware
from orange_agent.middleware.execution_logging import ExecutionLoggingMiddleware
from orange_agent.middleware.experience_retry import ToolFailureExperienceMiddleware
from orange_agent.middleware.hook_lifecycle import HookLifecycleMiddleware
from orange_agent.middleware.route_tool_policy import RouteToolPolicyMiddleware
from orange_agent.middleware.subagent_task_guard import SubAgentTaskGuardMiddleware
from orange_agent.middleware.tool_argument_validation import ToolArgumentValidationMiddleware
from orange_agent.middleware.tool_loop_guard import ToolLoopGuardMiddleware
from orange_agent.middleware.workspace_write_guard import WorkspaceWriteGuardMiddleware
from orange_agent.prompts.agent import render_agent_system_prompt
from orange_agent.recent_profile_memory import RecentProfileMemoryUpdater
from orange_agent.redis_checkpoint import PlainRedisCheckpointSaver
from orange_agent.reflection import ReflectionMemory
from orange_agent.sandbox import OrangeSandboxBackend
from orange_agent.scheduled_task_tools import build_scheduled_task_tools
from orange_agent.short_term_memory import ShortTermMemoryQueue
from orange_agent.skill_sources import (
    build_skill_backend,
    build_skill_source_paths,
    build_skill_source_specs,
)
from orange_agent.subagents import build_async_subagents, build_subagents
from orange_agent.tools.session_mailbox import (
    SESSION_MAILBOX_MESSAGE_TOOL_NAME,
    SessionMailboxMessageTool,
)
from orange_agent.tools.short_term_memory_reader import ShortTermMemoryReaderTool
from orange_agent.workspace import UserWorkspaceError, UserWorkspaceManager

logger = logging.getLogger("orange_agent")

_OPENAI_HARNESS_PROFILE_REGISTERED = False

BAILIAN_BUILTIN_TOOL_TYPES = frozenset(
    {"web_search", "web_extractor", "code_interpreter"}
)


def _runtime_user_id(runtime: Any | None) -> str:
    """Return a required runtime user ID for memory and workspace routing."""

    candidates = [
        runtime,
        getattr(runtime, "context", None),
        getattr(runtime, "config", None),
        getattr(runtime, "metadata", None),
    ]
    user_id = None
    for candidate in candidates:
        if isinstance(candidate, dict):
            if candidate.get("user_id"):
                user_id = candidate["user_id"]
                break
            configurable = candidate.get("configurable")
            if isinstance(configurable, dict) and configurable.get("user_id"):
                user_id = configurable["user_id"]
                break
    if not isinstance(user_id, str) or not user_id.strip():
        raise RuntimeError("user_id is required for agent runtime operations.")
    return user_id.strip()


class BailianChatOpenAI(_BaseChatOpenAI):  # type: ignore[misc, valid-type]
    """ChatOpenAI variant that preserves Bailian Responses API built-in tools."""

    def bind_tools(
        self,
        tools: list[Any],
        *,
        tool_choice: dict | str | bool | None = None,
        strict: bool | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Bind tools while passing Bailian built-in tool dictionaries unchanged."""

        return _bind_bailian_tools(
            self,
            tools,
            tool_choice=tool_choice,
            strict=strict,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
            **kwargs,
        )


def _bailian_chat_openai_class(base_class: type[Any]) -> type[Any]:
    """Return a Bailian-compatible ChatOpenAI subclass for the active import target."""

    class RuntimeBailianChatOpenAI(base_class):  # type: ignore[misc, valid-type]
        """Runtime ChatOpenAI subclass preserving Bailian built-in tool schemas."""

        def bind_tools(
            self,
            tools: list[Any],
            *,
            tool_choice: dict | str | bool | None = None,
            strict: bool | None = None,
            parallel_tool_calls: bool | None = None,
            response_format: Any | None = None,
            **kwargs: Any,
        ) -> Any:
            """Bind tools while passing Bailian built-ins through unchanged."""

            return _bind_bailian_tools(
                self,
                tools,
                tool_choice=tool_choice,
                strict=strict,
                parallel_tool_calls=parallel_tool_calls,
                response_format=response_format,
                **kwargs,
            )

    return RuntimeBailianChatOpenAI


def _chat_model_kwargs(config: AgentConfig, *, model: str) -> dict[str, Any]:
    """Return shared ChatOpenAI kwargs for main and local SubAgent models."""

    return {
        "model": model,
        "api_key": config.api_key,
        "base_url": config.base_url,
        "streaming": True,
        "reasoning_effort": config.reasoning_effort,
    }


def _build_bailian_chat_model(
    config: AgentConfig,
    chat_model_class: type[Any],
    *,
    model: str,
) -> Any:
    """Build a Bailian-compatible ChatOpenAI model without provider-name inference."""

    model_kwargs = _chat_model_kwargs(config, model=model)
    model_kwargs["use_responses_api"] = True
    model_kwargs["extra_body"] = {"enable_thinking": True}
    return _bailian_chat_openai_class(chat_model_class)(**model_kwargs)


def _build_chat_model(config: AgentConfig, chat_model_class: type[Any]) -> Any:
    """Build the main chat model and gate Bailian-only Responses API settings by provider."""

    if _is_bailian_provider(config):
        return _build_bailian_chat_model(config, chat_model_class, model=config.model)
    model_kwargs = _chat_model_kwargs(config, model=config.model)
    return chat_model_class(**model_kwargs)


def _is_bailian_provider(config: AgentConfig) -> bool:
    """Return whether the current provider should use Bailian-specific model settings."""

    return config.provider_name == "bailian"


def _has_explicit_model_provider(model: str) -> bool:
    """Return whether a model string asks LangChain to use an explicit provider."""

    return ":" in model


def _resolve_subagent_model(model: str, config: AgentConfig) -> Any:
    """Resolve a SubAgent model while keeping bare Bailian names provider-explicit.

    Bare Bailian model names such as ``qwen3.7-max`` are not recognized by
    LangChain's provider inference, so they must be constructed with the current
    OpenAI-compatible base URL and API key. Explicitly-prefixed model strings still
    use DeepAgents resolution so custom SubAgents can opt into another provider.
    """

    if not _is_bailian_provider(config):
        return model
    if _has_explicit_model_provider(model):
        from deepagents._models import resolve_model

        return _wrap_bailian_chat_model(resolve_model(model))
    from langchain_openai import ChatOpenAI

    return _build_bailian_chat_model(config, ChatOpenAI, model=model)


def _wrap_bailian_chat_model(model: Any) -> Any:
    """Return a chat model instance whose bind_tools keeps Bailian built-in dict tools."""

    model.__class__ = _bailian_chat_openai_class(type(model))
    return model


def _bind_bailian_tools(
    model: Any,
    tools: list[Any],
    *,
    tool_choice: dict | str | bool | None = None,
    strict: bool | None = None,
    parallel_tool_calls: bool | None = None,
    response_format: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Bind tools while preserving Responses API built-in dict tools."""

    if parallel_tool_calls is not None:
        kwargs["parallel_tool_calls"] = parallel_tool_calls
    formatted_tools = [_convert_bailian_tool(tool, strict=strict) for tool in tools]
    if tool_choice:
        kwargs["tool_choice"] = _normalize_tool_choice(tool_choice, formatted_tools)
    if response_format:
        kwargs["response_format"] = response_format
    return model.bind(tools=formatted_tools, **kwargs)


def ask_user(
    question: str,
    kind: Literal["question", "choice"] = "question",
    options: list[str] | None = None,
) -> str:
    """Interrupt execution to clarify missing information required to continue.

    This tool is only for model-initiated clarification when the agent lacks a
    necessary slot such as a time, recurrence rule, timezone, or choice among
    options. It is not an approval or dangerous-operation confirmation tool.
    """

    normalized_options = [str(option) for option in options or []]
    payload = {
        "kind": kind,
        "message": question,
        "options": normalized_options,
        "tool": "ask_user",
    }
    answer = interrupt(payload)
    return "" if answer is None else str(answer)


def report_progress(
    message: str,
    kind: Literal["planning", "progress"] = "progress",
) -> str:
    """Report a short public planning or progress update for the active user turn."""

    return f"Progress report accepted: {kind}"


@dataclass(frozen=True)
class AgentHandle:
    """Built agent runtime and its resolved configuration."""

    config: AgentConfig
    runtime: Any
    graph_config: GraphConfig | None = None
    deepagents_runtime: Any | None = None
    memory_store: Any | None = None
    checkpointer: Any | None = None
    short_term_queue: Any | None = None
    memory_compressor: Any | None = None
    memory_conflict_resolver: Any | None = None
    long_term_memory_updater: Any | None = None
    recent_profile_memory_updater: Any | None = None
    experience_lesson_memory: Any | None = None
    reflection_memory: Any | None = None

    @property
    def is_configured(self) -> bool:
        return bool(
            self.config.api_key.get_secret_value()
            and self.config.base_url
            and self.config.model
        )


def build_agent(
    config: AgentConfig | None = None,
    graph_config: GraphConfig | None = None,
) -> AgentHandle:
    """Build the Orange LangGraph runtime with provider-scoped DeepAgents setup.

    The returned runtime registers both synchronous `task` subagents and remote
    async subagents from `agent.subagents` and `agent.async_subagents`, so the
    main agent can delegate blocking and non-blocking work through the same
    DeepAgents runtime.
    """

    if config is None:
        raise RuntimeError("AgentConfig is required to build the agent runtime.")
    if graph_config is None:
        graph_config = load_graph_config()

    try:
        import deepagents
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "deepagents and langchain-openai are required to build the agent. "
            "Install the project dependencies first."
        ) from exc

    _register_openai_harness_profile(deepagents, config)

    chat_model = _build_chat_model(config, ChatOpenAI)

    memory_store = None
    backend = None
    sandbox_backend = None
    workspace_manager = UserWorkspaceManager(config.sandbox.workspace_dir)
    if config.memory.enabled:
        memory_store = MongoMemoryStore.from_config(config.memory.mongodb)

    if config.sandbox.enabled:
        sandbox_backend = _user_sandbox_backend_factory(config, workspace_manager)
        backend = sandbox_backend

    skill_source_specs = build_skill_source_specs(config.skills.paths)
    backend = build_skill_backend(backend, skill_source_specs)
    skill_sources = build_skill_source_paths(skill_source_specs)

    checkpointer = None
    if config.checkpoint.enabled:
        checkpointer = PlainRedisCheckpointSaver.from_config(config.checkpoint)

    short_term_queue = None
    if config.memory.short_term.enabled:
        short_term_queue = ShortTermMemoryQueue.from_config(
            config.checkpoint.redis,
            config.memory.short_term,
        )

    tools = _build_tools(config, memory_store=memory_store, short_term_queue=short_term_queue)
    middleware = _build_middleware(config, tools, workspace_manager=workspace_manager)
    subagents = build_subagents(
        config,
        tools,
        skill_source_specs,
        tool_name_resolver=_tool_name,
    )
    async_subagents = build_async_subagents(config)
    _log_registered_tools(tools)

    deepagents_runtime = deepagents.create_deep_agent(
        model=chat_model,
        tools=tools,
        system_prompt=_system_prompt(config),
        middleware=middleware,
        subagents=[*subagents, *async_subagents],
        skills=skill_sources or None,
        store=memory_store,
        backend=backend,
        memory=None,
        checkpointer=checkpointer,
    )
    runtime = build_orange_graph_runtime(
        deepagents_runtime=deepagents_runtime,
        graph_config=graph_config,
        memory_store=memory_store,
        memory_namespace_prefix=config.memory.namespace_prefix,
        checkpointer=checkpointer,
        short_term_queue=short_term_queue,
        short_term_config=config.memory.short_term,
        agent_config=config,
    )
    handle = AgentHandle(
        config=config,
        runtime=runtime,
        graph_config=graph_config,
        deepagents_runtime=deepagents_runtime,
        memory_store=memory_store,
        checkpointer=checkpointer,
        short_term_queue=short_term_queue,
    )
    memory_conflict_resolver = MemoryConflictResolver.from_agent(handle)
    handle = AgentHandle(
        config=config,
        runtime=runtime,
        graph_config=graph_config,
        deepagents_runtime=deepagents_runtime,
        memory_store=memory_store,
        checkpointer=checkpointer,
        short_term_queue=short_term_queue,
        memory_conflict_resolver=memory_conflict_resolver,
    )
    memory_compressor = None
    if config.memory.short_term.enabled:
        memory_compressor = MemoryCompressor.from_agent(handle)
    handle = AgentHandle(
        config=config,
        runtime=runtime,
        graph_config=graph_config,
        deepagents_runtime=deepagents_runtime,
        memory_store=memory_store,
        checkpointer=checkpointer,
        short_term_queue=short_term_queue,
        memory_compressor=memory_compressor,
        memory_conflict_resolver=memory_conflict_resolver,
    )
    long_term_memory_updater = LongTermMemoryUpdater.from_agent(handle)
    recent_profile_memory_updater = RecentProfileMemoryUpdater.from_agent(handle)
    experience_lesson_memory = ExperienceLessonMemory.from_agent(handle)
    reflection_memory = ReflectionMemory.from_agent(handle)
    return AgentHandle(
        config=config,
        runtime=runtime,
        graph_config=graph_config,
        deepagents_runtime=deepagents_runtime,
        memory_store=memory_store,
        checkpointer=checkpointer,
        short_term_queue=short_term_queue,
        memory_compressor=memory_compressor,
        memory_conflict_resolver=memory_conflict_resolver,
        long_term_memory_updater=long_term_memory_updater,
        recent_profile_memory_updater=recent_profile_memory_updater,
        experience_lesson_memory=experience_lesson_memory,
        reflection_memory=reflection_memory,
    )


def _convert_bailian_tool(tool: Any, *, strict: bool | None = None) -> dict[str, Any]:
    """Convert local tools while preserving Bailian built-in tool dictionaries."""

    if isinstance(tool, dict) and tool.get("type") in BAILIAN_BUILTIN_TOOL_TYPES:
        return tool
    return convert_to_openai_tool(tool, strict=strict)


def _normalize_tool_choice(tool_choice: dict | str | bool, tools: list[dict[str, Any]]) -> Any:
    """Return an OpenAI-compatible tool_choice for converted and built-in tools."""

    if isinstance(tool_choice, bool):
        return "required"
    if isinstance(tool_choice, dict):
        return tool_choice
    tool_names = {_tool_name(tool) for tool in tools}
    if tool_choice in tool_names:
        if tool_choice in BAILIAN_BUILTIN_TOOL_TYPES:
            return {"type": tool_choice}
        return {"type": "function", "function": {"name": tool_choice}}
    if tool_choice == "any":
        return "required"
    return tool_choice


def _user_sandbox_backend_factory(
    config: AgentConfig,
    workspace_manager: UserWorkspaceManager,
) -> Any:
    """Return a DeepAgents sandbox backend factory scoped to the runtime user_id."""

    backend_cache: dict[str, OrangeSandboxBackend] = {}

    def backend_for_runtime(runtime: Any) -> OrangeSandboxBackend:
        """Build or reuse the sandbox backend for the runtime user workspace."""

        try:
            safe_user_id = workspace_manager.validate_user_id(_runtime_user_id(runtime))
            user_workspace = workspace_manager.workspace_for(safe_user_id)
        except UserWorkspaceError as exc:
            raise RuntimeError(f"Invalid user_id for sandbox workspace: {exc}") from exc
        cached = backend_cache.get(safe_user_id)
        if cached is not None and cached.workspace_dir == user_workspace:
            return cached
        sandbox_config = config.sandbox.model_copy(update={"workspace_dir": user_workspace})
        backend = OrangeSandboxBackend.from_config(sandbox_config)
        backend_cache[safe_user_id] = backend
        return backend

    return backend_for_runtime


def _append_web_image_tools(tools: list[Any], image_reader: Any) -> None:
    """Register the web image tools (extract_page_images + read_image) when enabled.

    ``extract_page_images`` only fetches HTML and is registered whenever image reading is
    enabled. ``read_image`` needs the multimodal model endpoint, so it is registered only
    when ``image_reader`` is fully configured; otherwise a warning notes it is unavailable.
    """

    if not getattr(image_reader, "enabled", False):
        return
    from orange_agent.tools.web_image_extractor import PageImageExtractorTool
    from orange_agent.tools.web_image_reader import WebImageReaderTool

    tools.append(
        PageImageExtractorTool(
            max_images_per_page=image_reader.max_images_per_page,
            fetch_timeout_seconds=image_reader.fetch_timeout_seconds,
        ).as_tool()
    )
    if not image_reader.is_configured():
        logger.warning("agent.web.image_reader.read_image_unavailable_unconfigured")
        return
    tools.append(
        WebImageReaderTool(
            model=image_reader.model,
            url=image_reader.url,
            api_key=image_reader.api_key.get_secret_value() if image_reader.api_key else "",
            timeout_seconds=image_reader.fetch_timeout_seconds,
            max_image_bytes=image_reader.max_image_bytes,
            prefer_url_passthrough=image_reader.prefer_url_passthrough,
        ).as_tool()
    )


def _build_tools(
    config: AgentConfig,
    *,
    memory_store: Any | None = None,
    short_term_queue: Any | None = None,
) -> list[Any]:
    """Return the DeepAgents tool list with provider-scoped model-side web tools."""

    tools: list[Any] = [ask_user]
    if config.expose_thinking:
        tools.append(report_progress)
    if config.documents.enabled:
        tools.extend(build_document_tools(config))
    if config.scheduled_tasks.enabled:
        tools.extend(build_scheduled_task_tools(config))
    if config.memory.enabled and config.memory.search.enabled and memory_store is not None:
        tools.append(
            MemorySearchTool(
                config=config,
                memory_store=memory_store,
                short_term_queue=short_term_queue,
                lazy_dependencies=True,
            ).as_tool()
        )
    if (
        config.memory.enabled
        and config.memory.short_term.enabled
        and memory_store is not None
    ):
        short_term_memory_tool = ShortTermMemoryReaderTool(config=config, memory_store=memory_store)
        tools.append(short_term_memory_tool.as_tool())
        tools.append(short_term_memory_tool.as_recall_tool())
    if config.memory.enabled and config.memory.inspect.enabled and memory_store is not None:
        tools.append(
            LongTermMemoryManagerTool(
                config=config,
                memory_store=memory_store,
                lazy_dependencies=True,
            ).as_tool()
        )
    if config.memory.enabled and config.heartbeat.enabled and memory_store is not None:
        tools.append(HeartbeatManagerTool(config=config, memory_store=memory_store).as_tool())
    tools.append({"type": "code_interpreter"})
    mailbox_tool = SessionMailboxMessageTool(config=config).as_tool()
    if not config.web.enabled:
        tools.append(mailbox_tool)
        return tools
    _append_web_image_tools(tools, config.web.image_reader)
    if config.web.provider == "bailian":
        tools.append({"type": "web_search"})
        tools.append({"type": "web_extractor"})
        tools.append(mailbox_tool)
        return tools

    try:
        from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap, TavilySearch
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "agent.web.disabled_missing_dependency dependency=langchain-tavily error=%s",
            exc,
        )
        tools.append(mailbox_tool)
        return tools

    tavily_api_key = config.web.tavily_api_key
    if tavily_api_key is None:
        logger.warning("agent.web.disabled_missing_key")
        tools.append(mailbox_tool)
        return tools

    tools.append(
        TavilySearch(
            name="tavily_search",
            description=(
                "Use when you do not know the URL and need to find web pages, news, "
                "or reference material by keyword query."
            ),
            tavily_api_key=tavily_api_key.get_secret_value(),
            max_results=config.web.search_max_results,
            topic=config.web.search_topic,
        )
    )
    tools.append(
        TavilyExtract(
            name="tavily_extract",
            description=(
                "Use when you already have one or more specific URLs and need to "
                "extract the page content."
            ),
            tavily_api_key=tavily_api_key.get_secret_value(),
            extract_depth=config.web.extract_depth,
        )
    )
    if config.web.tavily_map_enabled:
        tools.append(
            TavilyMap(
                name="tavily_map_site",
                description=(
                    "Use when you already have a site root URL and need to discover "
                    "the site's URL structure, directories, or documentation pages."
                ),
                tavily_api_key=tavily_api_key.get_secret_value(),
                max_depth=config.web.tavily_map_max_depth,
                max_breadth=config.web.tavily_map_max_breadth,
                limit=config.web.tavily_map_limit,
            )
        )
    if config.web.tavily_crawl_enabled:
        tools.append(
            TavilyCrawl(
                name="tavily_crawl_site",
                description=(
                    "Use when you already have a site root URL and need to read "
                    "content from multiple linked pages on that site."
                ),
                tavily_api_key=tavily_api_key.get_secret_value(),
                max_depth=config.web.tavily_crawl_max_depth,
                max_breadth=config.web.tavily_crawl_max_breadth,
                limit=config.web.tavily_crawl_limit,
                extract_depth=config.web.extract_depth,
            )
        )
    if not config.web.exa_enabled:
        tools.append(mailbox_tool)
        return tools

    exa_api_key = config.web.exa_api_key
    if exa_api_key is None:
        logger.warning("agent.web.exa.disabled_missing_key")
        tools.append(mailbox_tool)
        return tools

    try:
        from langchain_exa import ExaSearchResults
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "agent.web.exa.disabled_missing_dependency dependency=langchain-exa error=%s",
            exc,
        )
        tools.append(mailbox_tool)
        return tools

    configured_exa_max_results = config.web.exa_max_results

    class OrangeExaSearchResults(ExaSearchResults):  # type: ignore[misc, valid-type]
        """Exa search tool with Orange Agent's configured default result limit."""

        def _run(
            self,
            query: str,
            num_results: int | None = None,
            text_contents_options: Any = None,
            highlights: Any = None,
            include_domains: list[str] | None = None,
            exclude_domains: list[str] | None = None,
            start_crawl_date: str | None = None,
            end_crawl_date: str | None = None,
            start_published_date: str | None = None,
            end_published_date: str | None = None,
            use_autoprompt: bool | None = None,
            livecrawl: Literal["always", "fallback", "never"] | None = None,
            summary: bool | dict[str, str] | None = None,
            type: Literal["auto", "deep", "fast"] | None = None,  # noqa: A002
            run_manager: Any = None,
        ) -> Any:
            """Run Exa search using the configured default result count when omitted."""

            return super()._run(
                query=query,
                num_results=num_results or configured_exa_max_results,
                text_contents_options=text_contents_options,
                highlights=highlights,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                start_crawl_date=start_crawl_date,
                end_crawl_date=end_crawl_date,
                start_published_date=start_published_date,
                end_published_date=end_published_date,
                use_autoprompt=use_autoprompt,
                livecrawl=livecrawl,
                summary=summary,
                type=type,
                run_manager=run_manager,
            )

    tools.append(
        OrangeExaSearchResults(
            name="exa_semantic_search",
            description=(
                "Use for semantic search, deep research, or finding highly relevant "
                "articles and references when keyword search is not enough."
            ),
            exa_api_key=exa_api_key.get_secret_value(),
        )
    )
    tools.append(mailbox_tool)
    return tools


def _log_registered_tools(tools: list[Any]) -> None:
    """Log the actual DeepAgents-visible tool names grouped by coarse category."""

    categories: dict[str, list[str]] = {
        "core": [],
        "documents": [],
        "memory": [],
        "web": [],
        "other": [],
    }
    document_names = {"read_document", "write_document", "edit_document"}
    scheduled_task_names = {
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
    }
    mailbox_names = {SESSION_MAILBOX_MESSAGE_TOOL_NAME}
    web_names = {
        "web_search",
        "web_extractor",
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
    }
    for tool in tools:
        name = _tool_name(tool)
        if name in {"ask_user", "report_progress", "code_interpreter"}:
            categories["core"].append(name)
        elif name in document_names:
            categories["documents"].append(name)
        elif name in scheduled_task_names:
            categories["other"].append(name)
        elif name in mailbox_names:
            categories["other"].append(name)
        elif name in {
            MEMORY_SEARCH_TOOL_NAME,
            LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
            HEARTBEAT_MANAGER_TOOL_NAME,
        }:
            categories["memory"].append(name)
        elif name in web_names:
            categories["web"].append(name)
        else:
            categories["other"].append(name)
    logger.info(
        "agent.tools.registered total=%s core=%s documents=%s memory=%s web=%s other=%s",
        len(tools),
        ",".join(categories["core"]) or "none",
        ",".join(categories["documents"]) or "none",
        ",".join(categories["memory"]) or "none",
        ",".join(categories["web"]) or "none",
        ",".join(categories["other"]) or "none",
    )


def _build_middleware(
    config: AgentConfig,
    tools: list[Any],
    *,
    workspace_manager: UserWorkspaceManager | None = None,
) -> list[Any]:
    """Return DeepAgents middleware scoped to the configured user workspace manager."""

    if workspace_manager is None:
        workspace_manager = UserWorkspaceManager(config.sandbox.workspace_dir)
    middleware: list[Any] = [
        ExecutionLoggingMiddleware(
            secret_values=_config_secret_values(config),
            deepagents_event_debug=config.runtime.deepagents_event_debug,
        ),
        RouteToolPolicyMiddleware(),
        SubAgentTaskGuardMiddleware(
            timeout_seconds=config.subagents.task_timeout_seconds,
            retry_attempts=config.subagents.task_retry_attempts,
        ),
        HookLifecycleMiddleware(build_default_hook_runner(config.hooks)),
        WorkspaceWriteGuardMiddleware(),
        ToolArgumentValidationMiddleware(),
        ToolLoopGuardMiddleware(
            enabled=config.runtime.web_tool_loop_guard_enabled,
            final_answer_after_rounds=config.runtime.web_tool_final_answer_after_rounds,
        ),
        DangerousExecuteApprovalMiddleware(
            workspace_manager=workspace_manager,
            shell_audit=config.shell_audit,
            sandbox_config=config.sandbox,
        ),
    ]
    if config.interpreter.enabled:
        middleware.append(_build_code_interpreter_middleware(config.interpreter, tools))
    experience_retry_middleware = _build_experience_retry_middleware(config)
    if experience_retry_middleware is not None:
        middleware.append(experience_retry_middleware)
    return middleware


def _build_experience_retry_middleware(
    config: AgentConfig,
) -> ToolFailureExperienceMiddleware | None:
    """Build the tool-failure experience middleware when the feature is fully enabled.

    Returns ``None`` (so nothing is appended) unless experience memory, Milvus, and the
    ``tool_failure_injection_enabled`` opt-in are all on. The experience memory is built
    lazily from config alone — it shares ``ExperienceLessonMemory.from_agent`` semantics
    without needing the not-yet-built agent handle.
    """

    experience_config = config.memory.experience
    if not experience_config.tool_failure_injection_enabled:
        return None
    if not experience_config.enabled or not config.milvus.enabled:
        return None
    experience_memory = ExperienceLessonMemory(config=config, lazy_dependencies=True)
    return ToolFailureExperienceMiddleware(
        enabled=True,
        experience_memory=experience_memory,
        max_lessons=experience_config.retry_max_lessons,
    )


def _config_secret_values(config: AgentConfig) -> list[str]:
    """Return configured literal secret values that must be redacted from logs."""

    secrets = [
        config.api_key,
        config.embedding.api_key,
        config.milvus.token,
        config.web.tavily_api_key,
        config.web.exa_api_key,
        config.shell_audit.api_key,
        config.heartbeat.api_key,
        config.memory.mongodb.password,
        config.checkpoint.redis.password,
    ]
    values: list[str] = []
    for secret in secrets:
        if secret is None:
            continue
        value = secret.get_secret_value()
        if value:
            values.append(value)
    return values


def _build_code_interpreter_middleware(
    config: AgentInterpreterConfig,
    tools: list[Any],
) -> Any:
    """Create QuickJS interpreter middleware with only business tools exposed via PTC."""

    try:
        from langchain_quickjs import CodeInterpreterMiddleware
    except ImportError as exc:
        raise RuntimeError(
            "agent.interpreter.enabled is true but langchain-quickjs is not installed. "
            "Install langchain-quickjs>=0.1.0 or set agent.interpreter.enabled: false."
        ) from exc

    middleware_class = _model_builtin_safe_quickjs_class(CodeInterpreterMiddleware)
    return middleware_class(
        tool_name=config.tool_name,
        timeout=config.timeout_seconds,
        memory_limit=config.memory_limit_bytes,
        max_result_chars=config.max_result_chars,
        max_ptc_calls=config.max_ptc_calls,
        capture_console=config.capture_console,
        mode="thread" if config.snapshot_between_turns else "turn",
        ptc=_interpreter_ptc_tools(tools),
    )


def _model_builtin_safe_quickjs_class(base_class: type[Any]) -> type[Any]:
    """Return a QuickJS middleware subclass that ignores model-side dict tools for PTC."""

    class ModelBuiltinSafeCodeInterpreterMiddleware(base_class):  # type: ignore[misc, valid-type]
        """QuickJS middleware that filters model built-ins only during PTC preparation."""

        def _prepare_for_call(self, request: Any) -> str:
            """Prepare QuickJS PTC with local tools while preserving downstream model tools."""

            return super()._prepare_for_call(_request_without_model_side_dict_tools(request))

    return ModelBuiltinSafeCodeInterpreterMiddleware


def _request_without_model_side_dict_tools(request: Any) -> Any:
    """Return a request view without dict tools that QuickJS cannot expose through PTC."""

    tools = list(getattr(request, "tools", []) or [])
    if not tools:
        return request
    filtered_tools = [tool for tool in tools if not isinstance(tool, dict)]
    if len(filtered_tools) == len(tools):
        return request
    override = getattr(request, "override", None)
    if callable(override):
        return override(tools=filtered_tools)
    copied_request = _copy_request_with_tools(request, filtered_tools)
    return copied_request if copied_request is not None else request


def _copy_request_with_tools(request: Any, tools: list[Any]) -> Any | None:
    """Best-effort fallback for request objects that do not expose an override helper."""

    try:
        from copy import copy

        copied_request = copy(request)
        copied_request.tools = tools
        return copied_request
    except (AttributeError, TypeError, ValueError):
        return None


def _interpreter_ptc_tools(tools: list[Any]) -> list[str | BaseTool]:
    """Return QuickJS PTC tools as names for functions and objects for BaseTool instances."""

    allowed_names = {
        "read_document",
        "write_document",
        "edit_document",
        "web_search",
        "web_extractor",
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
        SESSION_MAILBOX_MESSAGE_TOOL_NAME,
        "TavilySearch",
        "TavilyExtract",
        "TavilyMap",
        "TavilyCrawl",
        "ExaSearchResults",
        MEMORY_SEARCH_TOOL_NAME,
        LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
        HEARTBEAT_MANAGER_TOOL_NAME,
        "report_progress",
        "create_scheduled_task",
        "list_scheduled_tasks",
        "update_scheduled_task",
        "cancel_scheduled_task",
    }
    ptc_tools: list[str | BaseTool] = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") in BAILIAN_BUILTIN_TOOL_TYPES:
            continue
        tool_name = _tool_name(tool)
        if tool_name not in allowed_names:
            continue
        ptc_tools.append(tool if isinstance(tool, BaseTool) else tool_name)
    return ptc_tools


def _tool_name(tool: Any) -> str:
    """Return the best stable name for function and object tools."""

    if isinstance(tool, dict):
        name = tool.get("name")
        if isinstance(name, str) and name:
            return name
        tool_type = tool.get("type")
        if isinstance(tool_type, str) and tool_type:
            return tool_type
        function_schema = tool.get("function")
        if isinstance(function_schema, dict):
            function_name = function_schema.get("name")
            if isinstance(function_name, str) and function_name:
                return function_name
    name = getattr(tool, "name", None)
    if isinstance(name, str) and name:
        return name
    function_name = getattr(tool, "__name__", None)
    if isinstance(function_name, str) and function_name:
        return function_name
    return type(tool).__name__


def _system_prompt(config: AgentConfig) -> str:
    """Return centralized main Agent system prompt text for legacy callers."""

    return render_agent_system_prompt(config).text


def _register_openai_harness_profile(deepagents: Any, config: AgentConfig) -> None:
    """Register an OpenAI harness profile with configured general-purpose behavior."""

    global _OPENAI_HARNESS_PROFILE_REGISTERED  # noqa: PLW0603
    if _OPENAI_HARNESS_PROFILE_REGISTERED:
        return

    deepagents.register_harness_profile(
        "openai",
        deepagents.HarnessProfile(
            general_purpose_subagent=deepagents.GeneralPurposeSubagentProfile(
                enabled=config.subagents.general_purpose_enabled
            ),
        ),
    )
    _OPENAI_HARNESS_PROFILE_REGISTERED = True
