"""Internal routing helpers for post-turn memory writes."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.long_term_memory import USER_PREFERENCES_KEY, load_long_term_memory_documents
from orange_agent.memory_intents import detect_memory_intent
from orange_agent.recent_profile_memory import load_recent_profile_items

_PREFERENCE_MARKERS = (
    r"(?i)\bprefer(?:s|red|ring)?\b",
    r"(?i)\bdefault(?:s)?\b",
    r"(?i)\bwant(?:s)?\b.*\b(?:always|every time|future|next time)\b",
    r"(?i)\buse(?:s|d)?\b.*\b(?:from now on|going forward|always)\b",
    r"喜欢",
    r"更喜欢",
    r"偏好",
    r"默认",
    r"记住",
    r"请记住",
    r"以后.*(?:用|使用|回答|保持)",
    r"从现在起",
    r"改成",
)
_RECENT_PROFILE_MARKERS = (
    r"(?i)\blearning\b",
    r"(?i)\bworking on\b",
    r"(?i)\bbuilding\b",
    r"(?i)\bfinishing\b",
    r"(?i)\bproject\b",
    r"(?i)\bgoal\b",
    r"(?i)\bhobby\b",
    r"(?i)\binterest\b",
    r"学习",
    r"正在",
    r"最近",
    r"目标",
    r"计划",
    r"想完成",
    r"练习",
    r"兴趣",
    r"爱好",
)
_EXPERIENCE_MARKERS = (
    "纠正",
    "更正",
    "不对",
    "错了",
    "修复",
    "修正",
    "重试",
    "恢复",
    "失败",
    "exception",
    "error",
    "retry",
    "调整",
    "改用",
    "终于",
    "可复用",
    "成功",
)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "be",
    "for",
    "from",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "the",
    "to",
    "we",
    "with",
    "我",
    "你",
    "他",
    "她",
    "它",
    "我们",
    "你们",
    "他们",
    "喜欢",
    "更喜欢",
    "偏好",
    "默认",
    "记住",
    "请",
    "以后",
    "从现在起",
    "最近",
    "正在",
    "学习",
    "目标",
    "计划",
    "想",
    "要",
    "这个",
    "那个",
    "项目",
    "任务",
    "做",
    "工作",
}


@dataclass(frozen=True, slots=True)
class MemoryWritePlan:
    """Describe which memory systems should process one successful turn."""

    write_user_preferences: bool = False
    write_recent_profile: bool = False
    write_experience: bool = False
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def enabled_job_types(self) -> list[str]:
        """Return durable job types that should be created for this plan."""

        job_types: list[str] = []
        if self.write_user_preferences:
            job_types.append("long_term_memory")
        if self.write_recent_profile:
            job_types.append("recent_profile")
        if self.write_experience:
            job_types.append("experience_lesson")
        return job_types


@dataclass(frozen=True, slots=True)
class MemoryRoutingContext:
    """Input signals used to classify a completed turn for memory writes."""

    user_message: str
    agent_output: str
    runtime_events: list[dict[str, Any]]
    recent_history: list[dict[str, Any]]
    user_preferences: list[dict[str, Any]]
    recent_profile_items: list[dict[str, Any]]


async def build_memory_write_plan(
    *,
    config: AgentConfig,
    memory_store: Any | None,
    user_id: str,
    session_id: str,
    user_message: str,
    agent_output: str,
    runtime_events: list[dict[str, Any]],
    recent_history: list[dict[str, Any]],
) -> MemoryWritePlan:
    """Load current memory snapshots and classify the write targets for one turn."""

    if memory_store is None or not config.memory.enabled:
        return _build_memory_write_plan(
            MemoryRoutingContext(
                user_message=user_message,
                agent_output=agent_output,
                runtime_events=runtime_events,
                recent_history=recent_history,
                user_preferences=[],
                recent_profile_items=[],
            )
        )
    long_term_task = load_long_term_memory_documents(
        config=config,
        memory_store=memory_store,
        user_id=user_id,
    )
    recent_profile_task = load_recent_profile_items(
        config=config,
        memory_store=memory_store,
        user_id=user_id,
        session_id=session_id,
    )
    documents, profile_items = await asyncio.gather(long_term_task, recent_profile_task)
    return _build_memory_write_plan(
        MemoryRoutingContext(
            user_message=user_message,
            agent_output=agent_output,
            runtime_events=runtime_events,
            recent_history=recent_history,
            user_preferences=_memory_entries(documents.get(USER_PREFERENCES_KEY)),
            recent_profile_items=[item for item in profile_items if isinstance(item, dict)],
        )
    )


def _build_memory_write_plan(context: MemoryRoutingContext) -> MemoryWritePlan:
    """Classify one turn into the memory systems that should receive it."""

    memory_intent = detect_memory_intent(context.user_message)
    combined_text = " ".join(
        part.strip()
        for part in (context.user_message, context.agent_output)
        if part.strip()
    )
    preference_key = _preference_topic_key(combined_text)
    profile_key = _recent_profile_topic_key(combined_text)
    preference_signal = bool(preference_key or _contains_marker(combined_text, _PREFERENCE_MARKERS))
    profile_signal = bool(profile_key or _contains_marker(combined_text, _RECENT_PROFILE_MARKERS))
    experience_signal = _experience_signal(context)
    stable_preference = (
        memory_intent.matched
        or _is_stable_preference(context, preference_key, combined_text)
    )
    preference_targets_profile = bool(
        preference_signal
        and profile_signal
        and preference_key
        and profile_key
        and preference_key == profile_key
    )
    write_user_preferences = (preference_signal or memory_intent.matched) and stable_preference
    write_recent_profile = profile_signal and (
        not preference_targets_profile or not stable_preference
    )
    if preference_signal and not stable_preference:
        write_recent_profile = True
    if preference_targets_profile and stable_preference:
        write_recent_profile = False
    reasons: list[str] = []
    if write_user_preferences:
        reasons.append(
            memory_intent.intent_type
            if memory_intent.matched
            else "user_preferences"
        )
    if write_recent_profile:
        reasons.append("recent_profile")
    if experience_signal:
        reasons.append("experience")
    return MemoryWritePlan(
        write_user_preferences=write_user_preferences,
        write_recent_profile=write_recent_profile,
        write_experience=experience_signal and not preference_signal,
        reasons=tuple(reasons),
    )


def _experience_signal(context: MemoryRoutingContext) -> bool:
    """Return whether a turn contains reusable execution or recovery signals."""

    text = " ".join(
        part.strip()
        for part in (
            context.user_message,
            context.agent_output,
            " ".join(
                str(event.get("event", "")) + " " + str(event.get("name", ""))
                for event in context.runtime_events
                if isinstance(event, dict)
            ),
            " ".join(
                str(item.get("user_message", ""))
                for item in context.recent_history
                if isinstance(item, dict)
            ),
        )
        if part.strip()
    )
    lower_text = text.lower()
    if any(marker in lower_text for marker in ("error", "exception", "retry", "failed", "failure")):
        return True
    if any(marker in text for marker in _EXPERIENCE_MARKERS):
        return True
    return _has_reusable_success_pattern(context)


def _contains_marker(text: str, markers: tuple[str, ...]) -> bool:
    """Return whether any configured marker matches the provided text."""

    for marker in markers:
        if re.search(marker, text):
            return True
    return False


def _preference_topic_key(text: str) -> str:
    """Return a stable topic key when a preference-like phrase is present."""

    return _topic_key_from_pattern(
        text,
        patterns=(
            r"(?i)\bprefer(?:s|red|ring)?\b\s*(.*)",
            r"(?i)\bdefault(?:s)?\b\s*(.*)",
            r"(?i)\buse(?:s|d)?\b\s*(.*)",
            r"(?i)\bcall\s+me\s+(.*)",
            r"(?i)\bcall\s+(?:yourself|you)\s+(.*)",
            r"喜欢\s*(.*)",
            r"更喜欢\s*(.*)",
            r"偏好\s*(.*)",
            r"以后(?:你|助手)?(?:就)?叫\s*(.*)",
            r"(?:以后|从现在起|今后)?(?:叫|称呼)我\s*(.*)",
            r"以后(?:用|使用|回答|保持)\s*(.*)",
            r"从现在起\s*(.*)",
            r"改成\s*(.*)",
            r"请记住\s*(.*)",
            r"记住\s*(.*)",
        ),
    )


def _recent_profile_topic_key(text: str) -> str:
    """Return a stable topic key when a profile-like phrase is present."""

    return _topic_key_from_pattern(
        text,
        patterns=(
            r"(?i)\blearning\b\s*(.*)",
            r"(?i)\bworking on\b\s*(.*)",
            r"(?i)\bbuilding\b\s*(.*)",
            r"(?i)\bfinishing\b\s*(.*)",
            r"(?i)\bproject\b\s*(.*)",
            r"(?i)\bgoal\b\s*(.*)",
            r"学习\s*(.*)",
            r"正在\s*(.*)",
            r"最近\s*(.*)",
            r"目标\s*(.*)",
            r"计划\s*(.*)",
            r"想完成\s*(.*)",
            r"练习\s*(.*)",
            r"兴趣\s*(.*)",
            r"爱好\s*(.*)",
        ),
    )


def _topic_key_from_pattern(text: str, *, patterns: tuple[str, ...]) -> str:
    """Return a normalized topic key from the first matching capture group."""

    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        captured = match.group(1) if match.groups() else text
        key = _normalize_topic_key(captured)
        if key:
            return key
    return ""


def _normalize_topic_key(text: str) -> str:
    """Return a compact semantic key for overlap checks across memory buckets."""

    tokens = [
        token
        for token in re.findall(r"[\w\u4e00-\u9fff]+", text.casefold())
        if token not in _STOPWORDS
    ]
    if not tokens:
        return ""
    return " ".join(tokens[:4]).strip()


def _memory_entries(document: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return stored long-term entries for the active preference bucket."""

    if not isinstance(document, dict):
        return []
    entries = document.get("entries")
    if not isinstance(entries, list):
        return []
    return [item for item in entries if isinstance(item, dict)]


def _is_stable_preference(
    context: MemoryRoutingContext,
    preference_key: str,
    text: str,
) -> bool:
    """Return whether the current turn should be treated as a durable preference."""

    if not preference_key:
        return False
    if _contains_marker(
        text,
        (
            r"(?i)\balways\b",
            r"(?i)\bfrom now on\b",
            r"(?i)\bgoing forward\b",
            r"(?i)\bdefault\b",
            r"(?i)\bremember\b",
            r"(?i)\bkeep\b",
            r"(?i)\buse\b.*\balways\b",
            r"以后",
            r"从现在起",
            r"一直",
            r"默认",
            r"记住",
        ),
    ):
        return True
    existing_keys = {
        _entry_topic_key(entry)
        for entry in context.user_preferences
        if _entry_topic_key(entry)
    }
    if preference_key in existing_keys:
        return True
    recent_support = 0
    for item in context.recent_profile_items:
        if _entry_topic_key(item) != preference_key:
            continue
        recent_support = max(
            recent_support,
            int(item.get("support_count") or 1),
        )
    return recent_support >= 2


def _entry_topic_key(entry: dict[str, Any]) -> str:
    """Return a normalized semantic key for one stored or proposed memory item."""

    semantic_key = str(entry.get("semantic_key", "")).strip()
    if semantic_key:
        return semantic_key
    label = str(entry.get("label", "")).strip()
    text = str(entry.get("text", "")).strip()
    return _normalize_topic_key(label or text)


def _has_reusable_success_pattern(context: MemoryRoutingContext) -> bool:
    """Return whether the turn describes a concrete successful execution pattern."""

    combined = " ".join(
        part.strip()
        for part in (
            context.user_message,
            context.agent_output,
            " ".join(
                str(event.get("event", "")) + " " + str(event.get("name", ""))
                for event in context.runtime_events
                if isinstance(event, dict)
            ),
            " ".join(
                str(item.get("user_message", ""))
                for item in context.recent_history
                if isinstance(item, dict)
            ),
        )
        if part.strip()
    )
    lower = combined.lower()
    if not combined:
        return False
    if any(marker in lower for marker in ("error", "exception", "failed", "failure", "retry")):
        return False
    success_markers = (
        "passed",
        "worked",
        "repeatable",
        "reusable",
        "stable",
        "成功",
        "可复用",
        "稳定",
        "验证",
        "focused",
        "focused test",
        "focused run",
        "ran the",
    )
    workflow_markers = (
        "switched",
        "changed",
        "ran",
        "tested",
        "verified",
        "first",
        "then",
        "finally",
        "先",
        "再",
        "最后",
        "切换",
        "验证",
    )
    return any(marker in lower for marker in success_markers) and any(
        marker in lower for marker in workflow_markers
    )
