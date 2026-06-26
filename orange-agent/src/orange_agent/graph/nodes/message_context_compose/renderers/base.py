"""Base renderer contract and shared compose context.

A ``SectionRenderer`` owns exactly one memory source: it decides whether the
source contributes this turn and renders it to natural-language text. Filtering
and truncation logic continues to live on ``MessageContextComposeNode`` and is
reached through ``ComposeContext.node`` so existing strategies are reused rather
than duplicated.
"""

from dataclasses import dataclass
from typing import Any

from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionResult,
)


@dataclass(frozen=True)
class ComposeContext:
    """Read-only carrier built once per turn and passed to every renderer."""

    state: dict[str, Any]
    current_user_input: str
    relevance_query: str
    node: Any  # MessageContextComposeNode; typed Any to avoid an import cycle.


class SectionRenderer:
    """One renderer per memory source: decide inclusion and render NL text."""

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return rendered sections (empty list when nothing to contribute)."""

        raise NotImplementedError
