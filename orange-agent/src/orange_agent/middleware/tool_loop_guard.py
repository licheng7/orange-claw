"""Middleware that prevents repeated web-research tool loops in one user turn."""

from orange_agent.middleware.legacy import ToolLoopGuardMiddleware

__all__ = ["ToolLoopGuardMiddleware"]
