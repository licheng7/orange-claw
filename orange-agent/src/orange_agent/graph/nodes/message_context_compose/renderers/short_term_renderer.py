"""Short-term turn-history section renderer."""

from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionPriority,
    SectionResult,
)
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY


class ShortTermHistoryRenderer(SectionRenderer):
    """Render recent/pending turn summaries as background, gated by config + social input."""

    key = "short_term_memory_summary"

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return a short-term history section, or empty when suppressed/empty."""

        node = ctx.node
        if not node._should_include_short_term_history(ctx.current_user_input):
            return []
        summary = node._short_term_history_summary(ctx.state.get(SHORT_TERM_MEMORY_STATE_KEY))
        if node._is_empty(summary):
            return []
        body = _render_turns(summary)
        if not body.strip():
            return []
        return [
            SectionResult(
                key=self.key,
                title="## 近期对话摘要",
                body=body,
                placement=SectionPlacement.SYSTEM,
                priority=SectionPriority.SHORT_TERM,
                trimmable=True,
                metadata={"raw": summary},
            )
        ]


def _render_turns(summary: dict) -> str:
    """Render pending/recent turn summaries into compact natural-language lines."""

    lines: list[str] = []
    labels = (("pending_turns", "待压缩"), ("recent_turns", "最近"))
    for state_key, label in labels:
        turns = summary.get(state_key)
        if not isinstance(turns, list) or not turns:
            continue
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            user_text = str(turn.get("user_message", "")).strip()
            agent_text = str(turn.get("agent_message", "")).strip()
            if not user_text and not agent_text:
                continue
            lines.append(f"- [{label}] 用户：{user_text}")
            if agent_text:
                lines.append(f"  助手：{agent_text}")
    return "\n".join(lines)
