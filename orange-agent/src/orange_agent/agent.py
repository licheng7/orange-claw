"""Agent construction entry points."""

import logging
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from orange_agent.config import AgentConfig, AgentInterpreterConfig, GraphConfig, load_graph_config
from orange_agent.document_tools import build_document_tools
from orange_agent.experience_memory import ExperienceLessonMemory
from orange_agent.graph.runtime import build_orange_graph_runtime
from orange_agent.long_term_memory import LongTermMemoryUpdater
from orange_agent.memory_compression import MemoryCompressor
from orange_agent.memory_inspect import (
    LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
    LongTermMemoryManagerTool,
)
from orange_agent.memory_search import MEMORY_SEARCH_TOOL_NAME, MemorySearchTool
from orange_agent.memory_store import MongoMemoryStore, user_memory_namespace
from orange_agent.middleware import (
    DangerousExecuteApprovalMiddleware,
    ExecutionLoggingMiddleware,
    ToolLoopGuardMiddleware,
)
from orange_agent.recent_profile_memory import RecentProfileMemoryUpdater
from orange_agent.redis_checkpoint import PlainRedisCheckpointSaver
from orange_agent.sandbox import OrangeSandboxBackend
from orange_agent.short_term_memory import ShortTermMemoryQueue
from orange_agent.workspace import UserWorkspaceError, UserWorkspaceManager

logger = logging.getLogger("orange_agent")

_OPENAI_HARNESS_PROFILE_REGISTERED = False


def ask_user(
    question: str,
    kind: Literal["question", "choice"] = "question",
    options: list[str] | None = None,
) -> str:
    """Interrupt agent execution to ask the user for structured input."""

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
    long_term_memory_updater: Any | None = None
    recent_profile_memory_updater: Any | None = None
    experience_lesson_memory: Any | None = None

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
    """Build the Orange LangGraph runtime with DeepAgents as its core node."""

    if config is None:
        raise RuntimeError("AgentConfig is required to build the agent runtime.")
    if graph_config is None:
        graph_config = load_graph_config()

    try:
        import deepagents
        from deepagents.backends.store import StoreBackend
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "deepagents and langchain-openai are required to build the agent. "
            "Install the project dependencies first."
        ) from exc

    _register_openai_harness_profile(deepagents)

    chat_model = ChatOpenAI(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        streaming=True,
        reasoning_effort=config.reasoning_effort,
        use_responses_api=False,
    )

    skill_sources = _skill_sources(config)
    memory_store = None
    backend = None
    sandbox_backend = None
    workspace_manager = UserWorkspaceManager(config.sandbox.workspace_dir)
    memory = None
    if config.memory.enabled:
        memory_store = MongoMemoryStore.from_config(config.memory.mongodb)

        def namespace(runtime: Any) -> tuple[str, str, str]:
            context = getattr(runtime, "context", None)
            user_id = context.get("user_id") if isinstance(context, dict) else None
            if not isinstance(user_id, str) or not user_id.strip():
                user_id = config.default_user_id
            return user_memory_namespace(config.memory.namespace_prefix, user_id.strip())

        backend = StoreBackend(store=memory_store, namespace=namespace)
        memory = [config.memory.source_path]

    if config.sandbox.enabled:
        from deepagents.backends import CompositeBackend

        sandbox_backend = _user_sandbox_backend_factory(config, workspace_manager)
        if backend is not None:
            memory_backend = backend

            def backend(runtime: Any) -> Any:
                """Return a composite backend with user files and shared memory routes."""

                return CompositeBackend(
                    default=sandbox_backend(runtime),
                    routes={"/memories/": memory_backend},
                )
        else:
            backend = sandbox_backend

    if skill_sources:
        backend = _backend_with_skills(backend, config, skill_sources)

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
    middleware = _build_middleware(config, tools)
    _log_registered_tools(tools)

    deepagents_runtime = deepagents.create_deep_agent(
        model=chat_model,
        tools=tools,
        system_prompt=_system_prompt(config),
        middleware=middleware,
        subagents=[],
        skills=skill_sources or None,
        store=memory_store,
        backend=backend,
        memory=memory,
        checkpointer=None,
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
    memory_compressor = None
    if config.memory.short_term.enabled:
        memory_compressor = MemoryCompressor.from_agent(handle)
    long_term_memory_updater = LongTermMemoryUpdater.from_agent(handle)
    recent_profile_memory_updater = RecentProfileMemoryUpdater.from_agent(handle)
    experience_lesson_memory = ExperienceLessonMemory.from_agent(handle)
    return AgentHandle(
        config=config,
        runtime=runtime,
        graph_config=graph_config,
        deepagents_runtime=deepagents_runtime,
        memory_store=memory_store,
        checkpointer=checkpointer,
        short_term_queue=short_term_queue,
        memory_compressor=memory_compressor,
        long_term_memory_updater=long_term_memory_updater,
        recent_profile_memory_updater=recent_profile_memory_updater,
        experience_lesson_memory=experience_lesson_memory,
    )


def _skill_sources(config: AgentConfig) -> list[str]:
    """Return virtual DeepAgents skill source paths for configured skill directories."""

    return [f"/skills/source-{index}/" for index, _path in enumerate(config.skills.paths, start=1)]


def _user_sandbox_backend_factory(
    config: AgentConfig,
    workspace_manager: UserWorkspaceManager,
) -> Any:
    """Return a DeepAgents backend factory scoped to the runtime user_id."""

    backend_cache: dict[str, OrangeSandboxBackend] = {}

    def backend_for_runtime(runtime: Any) -> OrangeSandboxBackend:
        """Build or reuse the sandbox backend for the runtime user workspace."""

        context = getattr(runtime, "context", None)
        user_id = context.get("user_id") if isinstance(context, dict) else None
        try:
            safe_user_id = workspace_manager.validate_user_id(user_id)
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


def _backend_with_skills(
    backend: Any | None,
    config: AgentConfig,
    skill_sources: list[str],
) -> Any:
    """Wrap the configured backend with virtual skill source routes."""

    from deepagents.backends import CompositeBackend
    from deepagents.backends.filesystem import FilesystemBackend

    if callable(backend):

        def backend_with_skills(runtime: Any) -> Any:
            """Return a runtime backend with static skill routes attached."""

            runtime_backend = backend(runtime)
            return _backend_with_skills(runtime_backend, config, skill_sources)

        return backend_with_skills

    if backend is None:
        from deepagents.backends import StateBackend

        default_backend = StateBackend()
    else:
        default_backend = backend
    routes = {
        source: FilesystemBackend(root_dir=path, virtual_mode=True)
        for source, path in zip(skill_sources, config.skills.paths, strict=True)
    }
    existing_routes = getattr(backend, "routes", None)
    if isinstance(existing_routes, dict):
        routes = {**existing_routes, **routes}
        default_backend = getattr(backend, "default", default_backend)
    return CompositeBackend(default=default_backend, routes=routes)


def _build_tools(
    config: AgentConfig,
    *,
    memory_store: Any | None = None,
    short_term_queue: Any | None = None,
) -> list[Any]:
    """Return the DeepAgents tool list, including optional official web research tools."""

    tools: list[Any] = [ask_user]
    if config.expose_thinking:
        tools.append(report_progress)
    if config.documents.enabled:
        tools.extend(build_document_tools(config))
    if config.memory.enabled and config.memory.search.enabled and memory_store is not None:
        tools.append(
            MemorySearchTool(
                config=config,
                memory_store=memory_store,
                short_term_queue=short_term_queue,
                lazy_dependencies=True,
            ).as_tool()
        )
    if config.memory.enabled and config.memory.inspect.enabled and memory_store is not None:
        tools.append(
            LongTermMemoryManagerTool(
                config=config,
                memory_store=memory_store,
                lazy_dependencies=True,
            ).as_tool()
        )
    if not config.web.enabled:
        return tools

    try:
        from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap, TavilySearch
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "agent.web.disabled_missing_dependency dependency=langchain-tavily error=%s",
            exc,
        )
        return tools

    tavily_api_key = config.web.tavily_api_key
    if tavily_api_key is None:
        logger.warning("agent.web.disabled_missing_key")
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
        return tools

    exa_api_key = config.web.exa_api_key
    if exa_api_key is None:
        logger.warning("agent.web.exa.disabled_missing_key")
        return tools

    try:
        from langchain_exa import ExaSearchResults
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "agent.web.exa.disabled_missing_dependency dependency=langchain-exa error=%s",
            exc,
        )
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
    web_names = {
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
    }
    for tool in tools:
        name = _tool_name(tool)
        if name in {"ask_user", "report_progress"}:
            categories["core"].append(name)
        elif name in document_names:
            categories["documents"].append(name)
        elif name in {MEMORY_SEARCH_TOOL_NAME, LONG_TERM_MEMORY_MANAGER_TOOL_NAME}:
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


def _build_middleware(config: AgentConfig, tools: list[Any]) -> list[Any]:
    """Return DeepAgents middleware, including the optional QuickJS interpreter."""

    middleware: list[Any] = [
        ExecutionLoggingMiddleware(
            secret_values=_config_secret_values(config),
            deepagents_event_debug=config.runtime.deepagents_event_debug,
        ),
        ToolLoopGuardMiddleware(
            enabled=config.runtime.web_tool_loop_guard_enabled,
            final_answer_after_rounds=config.runtime.web_tool_final_answer_after_rounds,
        ),
        DangerousExecuteApprovalMiddleware(),
    ]
    if config.interpreter.enabled:
        middleware.append(_build_code_interpreter_middleware(config.interpreter, tools))
    return middleware


def _config_secret_values(config: AgentConfig) -> list[str]:
    """Return configured literal secret values that must be redacted from logs."""

    secrets = [
        config.api_key,
        config.embedding.api_key,
        config.milvus.token,
        config.web.tavily_api_key,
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

    return CodeInterpreterMiddleware(
        tool_name=config.tool_name,
        timeout=config.timeout_seconds,
        memory_limit=config.memory_limit_bytes,
        max_result_chars=config.max_result_chars,
        max_ptc_calls=config.max_ptc_calls,
        capture_console=config.capture_console,
        mode="thread" if config.snapshot_between_turns else "turn",
        ptc=_interpreter_ptc_tools(tools),
    )


def _interpreter_ptc_tools(tools: list[Any]) -> list[str | BaseTool]:
    """Return QuickJS PTC tools as names for functions and objects for BaseTool instances."""

    allowed_names = {
        "read_document",
        "write_document",
        "edit_document",
        "tavily_search",
        "tavily_extract",
        "tavily_map_site",
        "tavily_crawl_site",
        "exa_semantic_search",
        "TavilySearch",
        "TavilyExtract",
        "TavilyMap",
        "TavilyCrawl",
        "ExaSearchResults",
        MEMORY_SEARCH_TOOL_NAME,
        LONG_TERM_MEMORY_MANAGER_TOOL_NAME,
        "report_progress",
    }
    ptc_tools: list[str | BaseTool] = []
    for tool in tools:
        tool_name = _tool_name(tool)
        if tool_name not in allowed_names:
            continue
        ptc_tools.append(tool if isinstance(tool, BaseTool) else tool_name)
    return ptc_tools


def _tool_name(tool: Any) -> str:
    """Return the best stable name for function and object tools."""

    name = getattr(tool, "name", None)
    if isinstance(name, str) and name:
        return name
    function_name = getattr(tool, "__name__", None)
    if isinstance(function_name, str) and function_name:
        return function_name
    return type(tool).__name__


def _system_prompt(config: AgentConfig) -> str:
    """Return the configured system prompt with namespace, routing, and progress rules."""

    base_prompt = config.system_prompt.strip()
    namespace_rules = (
        "\n\nPath namespace rules:\n"
        "- Treat orange_workspace and the sandbox workspace as the real local project "
        "workspace for code, documents, scripts, generated files, and user project files.\n"
        "- Treat /memories/... only as a MongoDB-backed DeepAgents virtual persistent "
        "memory path. It is not a local directory and must not be used as a local "
        "filesystem path.\n"
        "- When the user says current project, local directory, workspace, file, script, "
        "or document, default to orange_workspace or the sandbox workspace.\n"
        "- Use the memory backend or memory tools only when the user explicitly asks for "
        "long-term memory, persistent memory, MongoDB memory, or /memories."
    )
    memory_rules = ""
    if config.memory.enabled and config.memory.search.enabled:
        memory_rules = (
            "\n\nMemory search routing:\n"
            "- When the user's request depends on prior conversation context, ambiguous "
            "references, follow-up wording, preferences, decisions, unfinished tasks, "
            "or cross-session facts, call memory_search before answering.\n"
            "- Use memory_search as a read-only historical context lookup. Do not expose "
            "tool JSON, query rewrites, candidate IDs, selected IDs, selection rationale, "
            "source scores, subqueries, or other internal search metadata in the final "
            "answer.\n"
            "- Use memory_search results only as background context and restate relevant "
            "memory content in natural language when it helps answer the user.\n"
            "- If memory_search returns no relevant results, answer from the available "
            "current context and say when historical context was not found."
        )
    inspect_rules = ""
    if config.memory.enabled and config.memory.inspect.enabled:
        inspect_rules = (
            "\n\nLong-term memory inspection routing:\n"
            "- When the user asks to view, list, inspect, audit, check, or enumerate "
            "long-term memories, call long_term_memory_manager instead of memory_search.\n"
            "- Use long_term_memory_manager only for read-only inspection of the current "
            "runtime user's memory. Do not claim it can edit, delete, repair, or write "
            "memories.\n"
            "- For ordinary answers that merely need historical context, prefer "
            "memory_search when it is available."
        )
    web_rules = ""
    if config.web.enabled or config.web.exa_enabled:
        web_rules = (
            "\n\nWeb tool routing:\n"
            "- For ordinary web questions without a URL, use tavily_search first.\n"
            "- Use tavily_extract only after you already have specific page URL(s).\n"
            "- If available, use tavily_map_site only when you have a site root URL "
            "and specifically need its URL structure.\n"
            "- If available, use tavily_crawl_site only when you have a site root URL "
            "and specifically need multi-page content from that site.\n"
            "- tavily_map_site and tavily_crawl_site are optional deep site tools and "
            "may be disabled; do not ask for them unless the active tool list exposes them.\n"
            "- Use exa_semantic_search only when Tavily keyword search is insufficient "
            "or semantic retrieval is specifically useful.\n"
            "- Do not call multiple search tools in parallel unless initial results are "
            "insufficient "
            "or the user asks for cross-checking.\n"
            "- Once search or extraction returns usable evidence, summarize and answer "
            "from that evidence instead of repeatedly searching to confirm.\n"
            "- Do not loop over search/extract calls for reassurance. Usually use at "
            "most one search followed by one extract unless the user explicitly asks "
            "for deep research."
        )
    if not config.expose_thinking:
        return f"{base_prompt}{namespace_rules}{memory_rules}{inspect_rules}{web_rules}"
    return (
        f"{base_prompt}{namespace_rules}{memory_rules}{inspect_rules}{web_rules}\n\n"
        "Public planning/progress reporting:\n"
        "- For complex tasks, call report_progress once before starting work with "
        "kind=\"planning\" and a message containing 1-3 brief user-facing plan items.\n"
        "- During execution, call report_progress with kind=\"progress\" only when a "
        "meaningful phase changes or a concise status update would help the user.\n"
        "- Match the user's language by default. Keep messages short, factual, and "
        "sanitized for display.\n"
        "- Do not include hidden reasoning, sensitive information, tool arguments, API "
        "keys, tokens, credentials, or raw tracebacks in progress messages."
    )


def _register_openai_harness_profile(deepagents: Any) -> None:
    """Register an OpenAI harness profile that disables the default subagent."""

    global _OPENAI_HARNESS_PROFILE_REGISTERED  # noqa: PLW0603
    if _OPENAI_HARNESS_PROFILE_REGISTERED:
        return

    deepagents.register_harness_profile(
        "openai",
        deepagents.HarnessProfile(
            general_purpose_subagent=deepagents.GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    _OPENAI_HARNESS_PROFILE_REGISTERED = True
