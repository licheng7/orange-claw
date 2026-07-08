"""Shared tool-name registries used by configuration and runtime builders."""

SUBAGENT_TOOL_GROUPS: dict[str, frozenset[str]] = {
    "core": frozenset({"ask_user", "report_progress"}),
    "documents": frozenset({"read_document", "write_document", "edit_document"}),
    "mailbox": frozenset({"send_session_mailbox_message"}),
    "web": frozenset(
        {
            "web_search",
            "web_extractor",
            "tavily_search",
            "tavily_extract",
            "tavily_map_site",
            "tavily_crawl_site",
            "exa_semantic_search",
        }
    ),
    "memory": frozenset(
        {"memory_search", "long_term_memory_manager", "heartbeat_manager"}
    ),
    "scheduled_tasks": frozenset(
        {
            "create_scheduled_task",
            "list_scheduled_tasks",
            "update_scheduled_task",
            "cancel_scheduled_task",
        }
    ),
}
SUBAGENT_TOOL_GROUP_NAMES = frozenset(SUBAGENT_TOOL_GROUPS)
SUBAGENT_TOOL_NAMES = frozenset().union(*SUBAGENT_TOOL_GROUPS.values()) | frozenset(
    {"code_interpreter"}
)
