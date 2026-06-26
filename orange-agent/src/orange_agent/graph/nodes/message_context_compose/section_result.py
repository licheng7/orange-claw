"""Structured section result shared by message-context renderers.

Each renderer turns one memory source into a ``SectionResult`` describing both
the rendered natural-language text and where it should be placed (system
background vs. merged into the current user message) plus a trim priority. The
compose node orchestrates these results instead of building one large JSON blob.
"""

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any


class SectionPlacement(StrEnum):
    """Where a rendered section is placed in the outgoing message list."""

    SYSTEM = "system"  # Joined into the single background system message.
    USER = "user"  # Appended onto the current (last) user message.


class SectionPriority(IntEnum):
    """Trim priority; lower values are dropped first when over budget."""

    EXTRA = 10  # extra_context
    INTENT_RECALL = 20  # experience recall (advisory only)
    SHORT_TERM = 30  # short-term turn summaries
    INTENT_SPLIT = 40  # intent split result
    QUERY_REWRITE = 50  # rewritten query
    LONG_TERM = 60  # non-stable relevant long-term memory
    STABLE_PROFILE = 80  # durable identity/preferences (protected)
    ATTACHMENT = 100  # this-turn attachment data (protected)


@dataclass(frozen=True)
class SectionResult:
    """One rendered context section produced by a renderer.

    ``key`` intentionally reuses the legacy context names (e.g.
    ``user_long_term_memory``) so token-estimate partitions, the trim log line
    (``移除段=<key>``) and the ``MESSAGE_CONTEXT_STATE_KEY`` back-fill keep their
    existing contracts.
    """

    key: str
    title: str
    body: str
    placement: SectionPlacement
    priority: SectionPriority
    trimmable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def rendered(self) -> str:
        """Return the section as ``title`` + ``body`` natural-language text."""

        return f"{self.title}\n{self.body}".strip()
