"""Query-rewrite section renderer."""

from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionPriority,
    SectionResult,
)
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY


class QueryRewriteRenderer(SectionRenderer):
    """Render the rewritten/expanded query as background context."""

    key = "query_rewrite"

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return the query-rewrite section, or empty when absent."""

        value = ctx.state.get(QUERY_REWRITE_STATE_KEY)
        if not isinstance(value, str) or not value.strip():
            return []
        return [
            SectionResult(
                key=self.key,
                title="## 改写后的用户问题",
                body=value.strip(),
                placement=SectionPlacement.SYSTEM,
                priority=SectionPriority.QUERY_REWRITE,
                trimmable=True,
                metadata={"raw": value.strip()},
            )
        ]
