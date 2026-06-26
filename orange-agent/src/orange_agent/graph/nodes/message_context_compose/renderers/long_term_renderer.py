"""Long-term profile/memory section renderer.

Splits filtered long-term memory into two sections so durable identity and
preferences survive budget trimming while non-stable relevant items can be
dropped first.
"""

from typing import Any

from orange_agent.graph.nodes.long_term_memory_load import USER_LONG_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionPriority,
    SectionResult,
)

# Durable sections that must not be trimmed and stay in the stable block.
_STABLE_SECTIONS = (
    "user_identity",
    "user_preferences",
    "explicit_memories",
    "long_term_rules",
)

_SECTION_TITLES = {
    "user_identity": "用户身份",
    "user_preferences": "用户偏好",
    "explicit_memories": "明确记忆",
    "long_term_rules": "长期规则",
    "recent_interested_topics": "近期关注话题",
    "experience_lessons": "经验教训",
    "compressed_memories": "压缩记忆",
}


class LongTermProfileRenderer(SectionRenderer):
    """Render filtered long-term memory as stable + relevant background blocks."""

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return up to two long-term sections (stable, relevant)."""

        node = ctx.node
        memory = node._filtered_long_term_memory(
            ctx.state.get(USER_LONG_TERM_MEMORY_STATE_KEY),
            ctx.current_user_input,
            ctx.relevance_query,
        )
        if node._is_empty(memory):
            return []
        stable = {k: v for k, v in memory.items() if k in _STABLE_SECTIONS}
        relevant = {k: v for k, v in memory.items() if k not in _STABLE_SECTIONS}
        results: list[SectionResult] = []
        if not node._is_empty(stable):
            results.append(
                SectionResult(
                    key="user_long_term_memory_stable",
                    title="## 用户长期画像（稳定事实）",
                    body=_render_sections(stable),
                    placement=SectionPlacement.SYSTEM,
                    priority=SectionPriority.STABLE_PROFILE,
                    trimmable=False,
                    metadata={"raw": stable},
                )
            )
        if not node._is_empty(relevant):
            results.append(
                SectionResult(
                    key="user_long_term_memory_relevant",
                    title="## 与当前问题相关的长期记忆",
                    body=_render_sections(relevant),
                    placement=SectionPlacement.SYSTEM,
                    priority=SectionPriority.LONG_TERM,
                    trimmable=True,
                    metadata={"raw": relevant},
                )
            )
        return results


def _render_sections(memory: dict[str, Any]) -> str:
    """Render long-term memory sections into labelled natural-language lines."""

    lines: list[str] = []
    for section, value in memory.items():
        label = _SECTION_TITLES.get(section, section)
        lines.append(f"### {label}")
        lines.extend(_render_value(value))
    return "\n".join(lines)


def _render_value(value: Any) -> list[str]:
    """Render one memory value (list/dict/scalar) into bullet lines."""

    if isinstance(value, list):
        rendered = [f"- {_item_text(item)}" for item in value if _item_text(item)]
        return rendered or ["- （无）"]
    if isinstance(value, dict):
        return [f"- {k}：{_item_text(v)}" for k, v in value.items() if _item_text(v)]
    text = _item_text(value)
    return [f"- {text}"] if text else []


def _item_text(item: Any) -> str:
    """Return a compact text rendering of a single memory item."""

    if item is None:
        return ""
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        # Prefer the most descriptive common fields, else join key/values.
        for field_name in ("label", "details", "text", "summary", "value"):
            field_value = item.get(field_name)
            if isinstance(field_value, str) and field_value.strip():
                return field_value.strip()
        return "，".join(
            f"{k}={v}"
            for k, v in item.items()
            if isinstance(v, str | int | float) and str(v).strip()
        )
    return str(item).strip()
