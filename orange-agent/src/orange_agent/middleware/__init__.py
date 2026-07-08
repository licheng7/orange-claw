"""Agent middleware public API."""

from orange_agent.middleware.hook_lifecycle import HookLifecycleMiddleware
from orange_agent.middleware.legacy import (
    DANGEROUS_EXECUTE_REJECTION,
    DANGEROUS_EXECUTE_WORKSPACE_ESCAPE,
    DangerousExecuteApprovalMiddleware,
    ExecuteReviewResult,
    ExecutionLoggingMiddleware,
    ShellAuditClient,
    ShellAuditResult,
    ToolLoopGuardMiddleware,
    classify_dangerous_shell_command,
    review_execute_command,
)
from orange_agent.middleware.route_tool_policy import RouteToolPolicyMiddleware
from orange_agent.middleware.subagent_task_guard import SubAgentTaskGuardMiddleware
from orange_agent.middleware.workspace_write_guard import WorkspaceWriteGuardMiddleware

__all__ = [
    "DANGEROUS_EXECUTE_REJECTION",
    "DANGEROUS_EXECUTE_WORKSPACE_ESCAPE",
    "DangerousExecuteApprovalMiddleware",
    "ExecuteReviewResult",
    "ExecutionLoggingMiddleware",
    "HookLifecycleMiddleware",
    "RouteToolPolicyMiddleware",
    "ShellAuditClient",
    "ShellAuditResult",
    "SubAgentTaskGuardMiddleware",
    "ToolLoopGuardMiddleware",
    "WorkspaceWriteGuardMiddleware",
    "classify_dangerous_shell_command",
    "review_execute_command",
]
