"""Compatibility entry point for experience lesson memory.

New code should import from :mod:`orange_agent.experience`.
"""

from orange_agent.experience import legacy as _legacy

globals().update(
    {
        name: getattr(_legacy, name)
        for name in dir(_legacy)
        if not name.startswith("__")
    }
)

__all__ = [name for name in globals() if not name.startswith("__")]
