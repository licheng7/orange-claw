"""Agent middleware public API."""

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

__all__ = [
    "DANGEROUS_EXECUTE_REJECTION",
    "DANGEROUS_EXECUTE_WORKSPACE_ESCAPE",
    "DangerousExecuteApprovalMiddleware",
    "ExecuteReviewResult",
    "ExecutionLoggingMiddleware",
    "ShellAuditClient",
    "ShellAuditResult",
    "ToolLoopGuardMiddleware",
    "classify_dangerous_shell_command",
    "review_execute_command",
]
