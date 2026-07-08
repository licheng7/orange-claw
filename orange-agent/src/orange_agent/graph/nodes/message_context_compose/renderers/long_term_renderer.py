"""Long-term profile/memory section renderer.

Splits filtered long-term memory into two sections so durable identity,
preferences, and long-term rules survive budget trimming while non-stable
relevant items can be dropped first.
"""

from datetime import UTC, datetime
from typing import Any

from orange_agent.graph.nodes.long_term_memory_load.long_term_memory_load_node import (
    EXPERIENCE_LESSON_TEMPORAL_GUIDANCE,
)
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
_RECENT_INTERESTS_PREFIX = "用户近期围绕以下问题进行过对话讨论："


class LongTermProfileRenderer(SectionRenderer):
    """Render filtered long-term memory as stable + relevant background blocks."""

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return up to two long-term sections (stable, relevant)."""

        node = ctx.node
        memory = node._filtered_long_term_memory(
            node._merged_long_term_memory(ctx.state),
            ctx.current_user_input,
            ctx.relevance_query,
            suppress_attachment_failure_noise=node._should_suppress_attachment_failure_noise(
                ctx.state,
                ctx.current_user_input,
                ctx.relevance_query,
            ),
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
    """Render long-term memory sections into labelled natural-language lines.

    The recent-interest section gets an explicit explanatory prefix so the model treats
    those entries as prior discussion topics rather than stable user preferences.
    """

    lines: list[str] = []
    for section, value in memory.items():
        label = _SECTION_TITLES.get(section, section)
        lines.append(f"### {label}")
        if section == "experience_lessons":
            lines.append(f"- {EXPERIENCE_LESSON_TEMPORAL_GUIDANCE}")
            lines.extend(_render_experience_lessons(value))
        elif section == "recent_interested_topics":
            lines.append(_RECENT_INTERESTS_PREFIX)
            lines.extend(_render_value(value))
        else:
            lines.extend(_render_value(value))
    return "\n".join(lines)


def _render_experience_lessons(value: Any) -> list[str]:
    """Render experience lessons from older to newer with creation timestamps."""

    if not isinstance(value, list):
        return _render_value(value)
    rendered = [
        f"- {_experience_lesson_text(item)}"
        for item in sorted(value, key=_experience_lesson_sort_key)
        if _experience_lesson_text(item)
    ]
    return rendered or ["- （无）"]


def _experience_lesson_sort_key(item: Any) -> tuple[int, datetime, str]:
    """Return a stable sort key from older to newer experience lesson creation time."""

    created_at = _parse_timestamp(item.get("created_at")) if isinstance(item, dict) else None
    if created_at is None:
        return (1, datetime.max.replace(tzinfo=UTC), _experience_lesson_text(item))
    return (0, created_at, _experience_lesson_text(item))


def _experience_lesson_text(item: Any) -> str:
    """Return compact experience lesson text, always including creation time when present."""

    if not isinstance(item, dict):
        return _item_text(item)
    created_at = _created_at_text(item)
    prefix = f"创建时间={created_at}；" if created_at else ""
    text = _dict_item_body_text(
        item,
        body_fields=("lesson", "guidance", "scenario", "text", "summary", "value"),
        excluded_fallback_fields={"created_at"},
    )
    if not text:
        return prefix.rstrip("；")
    return f"{prefix}{text}{_confidence_suffix(item)}"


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
        text = _dict_item_body_text(item)
        return f"{text}{_confidence_suffix(item)}" if text else ""
    return str(item).strip()


def _dict_item_body_text(
    item: dict[str, Any],
    *,
    body_fields: tuple[str, ...] = ("label", "details", "text", "summary", "value"),
    excluded_fallback_fields: set[str] | None = None,
) -> str:
    """Extract the human-facing memory text from a structured memory entry.

    Preferred body fields stay as the primary wording. The fallback keeps legacy
    field-style rendering for entries without a body field, but strips confidence
    metadata so the model sees a natural-language suffix instead of raw lifecycle fields.
    """

    for field_name in body_fields:
        field_value = item.get(field_name)
        if isinstance(field_value, str) and field_value.strip():
            return field_value.strip()
    excluded = {"status", "support_count"}
    if excluded_fallback_fields is not None:
        excluded.update(excluded_fallback_fields)
    return "，".join(
        f"{k}={v}"
        for k, v in item.items()
        if k not in excluded
        and isinstance(v, str | int | float)
        and str(v).strip()
    )


def _confidence_suffix(item: dict[str, Any]) -> str:
    """Return a natural-language confidence marker for structured memory metadata."""

    status = str(item.get("status") or "").strip()
    normalized_status = status.lower()
    support_count = _support_count(item.get("support_count"))
    if normalized_status == "candidate" or (
        support_count is not None and support_count <= 1
    ):
        return "（候选，低置信）"
    if normalized_status == "stable" or (
        support_count is not None and support_count >= 2
    ):
        return ""
    if status:
        return f"（{status}）"
    return ""


def _support_count(value: Any) -> int | None:
    """Parse a stored support count, returning None when the field is absent or invalid."""

    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _created_at_text(item: dict[str, Any]) -> str:
    """Return normalized creation time text for a long-term memory item."""

    timestamp = _parse_timestamp(item.get("created_at"))
    if timestamp is not None:
        return timestamp.isoformat()
    return str(item.get("created_at", "")).strip()


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse ISO timestamps used for experience lesson ordering."""

    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        try:
            timestamp = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=UTC)
    return timestamp.astimezone(UTC)
