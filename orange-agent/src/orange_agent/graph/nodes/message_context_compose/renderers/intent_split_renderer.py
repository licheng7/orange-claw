"""Intent-split section renderer."""

from typing import Any

from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionPriority,
    SectionResult,
)


class IntentSplitRenderer(SectionRenderer):
    """Render the split sub-intents of the current request as background."""

    key = "intent_split"

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return the intent-split section, or empty when absent."""

        intents = ctx.state.get(INTENT_SPLIT_STATE_KEY)
        if not isinstance(intents, list) or not intents:
            return []
        body = _render_intents(intents)
        if not body.strip():
            return []
        return [
            SectionResult(
                key=self.key,
                title="## 当前请求的意图拆分",
                body=body,
                placement=SectionPlacement.SYSTEM,
                priority=SectionPriority.INTENT_SPLIT,
                trimmable=True,
                metadata={"raw": intents},
            )
        ]


def _render_intents(intents: list[Any]) -> str:
    """Render sub-intent entries into bullet lines."""

    lines: list[str] = []
    for intent in intents:
        if isinstance(intent, dict):
            text = str(intent.get("sub_intent") or intent.get("intent") or "").strip()
        else:
            text = str(intent).strip()
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines)
