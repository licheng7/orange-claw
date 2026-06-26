"""Extra-context section renderer."""

from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionPriority,
    SectionResult,
)


class ExtraContextRenderer(SectionRenderer):
    """Render caller-supplied extra context as low-priority background."""

    key = "extra_context"

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return the extra-context section, or empty when absent."""

        value = ctx.state.get("extra_context")
        if not isinstance(value, str) or not value.strip():
            return []
        return [
            SectionResult(
                key=self.key,
                title="## 附加上下文",
                body=value.strip(),
                placement=SectionPlacement.SYSTEM,
                priority=SectionPriority.EXTRA,
                trimmable=True,
                metadata={"raw": value.strip()},
            )
        ]
