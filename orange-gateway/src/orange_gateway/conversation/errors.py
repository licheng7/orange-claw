"""Errors raised by server-side conversation orchestration."""


class ConversationOrchestrationError(RuntimeError):
    """Base error for conversation orchestration failures."""


class InterruptReplyRejectedError(ConversationOrchestrationError):
    """Raised when a waiting interrupt reply cannot resume the active conversation."""


class ConversationStateConflictError(ConversationOrchestrationError):
    """Raised when persisted conversation state is inconsistent."""
