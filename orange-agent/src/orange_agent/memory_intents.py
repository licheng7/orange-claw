"""Turn-level detection for deterministic post-turn memory routing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

MemoryIntentType = Literal[
    "assistant_alias",
    "user_call_name",
    "user_preference",
    "unknown",
]

_ASSISTANT_ALIAS_PATTERNS = (
    re.compile(
        r"^\s*(?:以后|从现在起|今后)?\s*(?:你|助手|orange\s*claw)\s*(?:就)?\s*"
        r"叫\s*(?P<value>.+?)\s*[。.!！]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:你|助手|orange\s*claw)\s*(?:以后|今后)\s*(?:就)?\s*叫\s*"
        r"(?P<value>.+?)\s*[。.!！]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:以后|从现在起|今后)\s*(?:你|助手|orange\s*claw)\s*(?:就)?\s*"
        r"(?:用|使用|改用)\s*(?P<value>.+?)\s*(?:这个名字|这个称呼|称呼)?\s*"
        r"[。.!！]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:please\s+)?(?:call|name)\s+(?:yourself|you)\s+(?P<value>.+?)\s*"
        r"(?:from now on|going forward)?\s*[.!。！]?\s*$",
        re.I,
    ),
)
_USER_CALL_NAME_PATTERNS = (
    re.compile(
        r"^\s*(?:以后|从现在起|今后)?\s*(?:叫|称呼)\s*我\s*(?P<value>.+?)\s*"
        r"[。.!！]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:以后|从现在起|今后)\s*(?:你)?\s*(?:就)?\s*(?:叫|称呼)\s*我\s*"
        r"(?P<value>.+?)\s*[。.!！]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:你)?\s*(?:以后|今后)\s*(?:就)?\s*(?:叫|称呼)\s*我\s*"
        r"(?P<value>.+?)\s*[。.!！]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:please\s+)?call\s+me\s+(?P<value>.+?)\s*"
        r"(?:from now on|going forward)?\s*[.!。！]?\s*$",
        re.I,
    ),
)
_USER_PREFERENCE_PATTERNS = (
    re.compile(r"^\s*(?:请)?\s*记住\s*(?:我)?\s*(?P<value>.+?)\s*[。.!！]?\s*$", re.I),
    re.compile(
        r"^\s*(?:以后|从现在起|今后)\s*(?P<value>(?:用|使用|回答|保持|默认).+?)\s*"
        r"[。.!！]?\s*$",
        re.I,
    ),
    re.compile(r"^\s*(?:remember|please remember)\s+(?P<value>.+?)\s*[.!。！]?\s*$", re.I),
    re.compile(r"^\s*(?:from now on|going forward)\s+(?P<value>.+?)\s*[.!。！]?\s*$", re.I),
)
_FILE_TASK_MARKERS = (
    r"\breadme(?:\.md)?\b",
    r"\bagents\.md\b",
    r"\bagent_config\.md\b",
    r"\b\w+\.(?:md|txt|py|js|ts|json|yaml|yml|toml|html|css)\b",
    r"/[\w./-]+",
    r"文件",
    r"文档",
    r"脚本",
    r"代码",
    r"写到",
    r"生成",
    r"创建",
    r"修改",
)
_VALUE_STOP_PREFIXES = ("叫", "称呼", "用", "使用", "为", "成", "默认")
_TRAILING_VALUE_MARKERS = (
    "这个名字",
    "这个称呼",
    "这个昵称",
    "为止",
    "吧",
    "好吗",
)
_QUESTION_TEXT_MARKERS = ("?", "？")
_QUESTION_VALUE_MARKERS = (
    "什么",
    "啥",
    "谁",
    "哪",
    "几",
    "多少",
    "如何",
    "怎么",
    "吗",
    "呢",
)


@dataclass(frozen=True, slots=True)
class MemoryIntent:
    """Classified preference signal for post-turn memory routing only.

    A matched intent never implies a local user-facing acknowledgement. Chat
    responses still have to come from the normal model/runtime path.
    """

    matched: bool
    intent_type: MemoryIntentType = "unknown"
    value: str = ""
    text: str = ""


def detect_memory_intent(message: str) -> MemoryIntent:
    """Classify a user message that asks Orange Claw to remember a preference."""

    text = _normalize_message(message)
    if not text or _looks_like_explicit_file_task(text):
        return MemoryIntent(matched=False)
    for intent_type, patterns in (
        ("assistant_alias", _ASSISTANT_ALIAS_PATTERNS),
        ("user_call_name", _USER_CALL_NAME_PATTERNS),
        ("user_preference", _USER_PREFERENCE_PATTERNS),
    ):
        value = _first_match_value(text, patterns)
        if value:
            return MemoryIntent(
                matched=True,
                intent_type=intent_type,
                value=value,
                text=_candidate_text(intent_type, value),
            )
    return MemoryIntent(matched=False)


def memory_intent_to_preference_entry(
    intent: MemoryIntent,
    *,
    mentioned_at: str,
    source_turn_id: str = "",
) -> dict[str, Any] | None:
    """Convert a detected preference intent into a long-term memory entry."""

    if not intent.matched or intent.intent_type == "unknown":
        return None
    semantic_key = _semantic_key_for_intent(intent)
    text = intent.text or _candidate_text(intent.intent_type, intent.value)
    if not semantic_key or not text:
        return None
    return {
        "text": text,
        "category": "interaction",
        "semantic_key": semantic_key,
        "mentioned_at": mentioned_at,
        "text_dates": [],
        "evidence": intent.value,
        "source_turn_id": source_turn_id,
        "source_turn_ids": [source_turn_id] if source_turn_id else [],
        "status": "stable",
        "support_count": 2,
    }


def rule_fallback_memory_update(
    message: str,
    *,
    mentioned_at: str,
    source_turn_id: str = "",
) -> dict[str, dict[str, Any]]:
    """Return a deterministic long-term memory update when LLM extraction fails."""

    intent = detect_memory_intent(message)
    entry = memory_intent_to_preference_entry(
        intent,
        mentioned_at=mentioned_at,
        source_turn_id=source_turn_id,
    )
    if entry is None:
        return {
            "user_identity": {"action": "no_op", "fields": {}},
            "user_preferences": {"action": "no_op", "entries": []},
            "recent_interests": {"action": "no_op", "entries": []},
            "explicit_memories": {"action": "no_op", "entries": []},
        }
    return {
        "user_identity": {"action": "no_op", "fields": {}},
        "user_preferences": {"action": "append", "entries": [entry]},
        "recent_interests": {"action": "no_op", "entries": []},
        "explicit_memories": {"action": "no_op", "entries": []},
    }


def _normalize_message(message: str) -> str:
    """Return compact text for single-turn intent matching."""

    return re.sub(r"\s+", " ", message or "").strip()


def _looks_like_explicit_file_task(text: str) -> bool:
    """Return whether the user explicitly asked for a concrete project file task."""

    lowered = text.casefold()
    if any(re.search(marker, lowered, re.I) for marker in _FILE_TASK_MARKERS):
        memory_markers = ("记住", "remember", "以后", "from now on", "going forward")
        if any(marker in lowered for marker in memory_markers):
            return False
        return True
    return False


def _first_match_value(text: str, patterns: tuple[re.Pattern[str], ...]) -> str:
    """Return the first cleaned non-question capture from matching patterns."""

    for pattern in patterns:
        match = pattern.search(text)
        if match is None:
            continue
        value = _clean_value(match.group("value"))
        if value and not _looks_like_question_match(text, value):
            return value
    return ""


def _looks_like_question_match(text: str, value: str) -> bool:
    """Return whether a regex match is a question accidentally shaped like a command."""

    if any(marker in text for marker in _QUESTION_TEXT_MARKERS):
        return True
    compact_value = re.sub(r"\s+", "", value).casefold()
    return any(marker in compact_value for marker in _QUESTION_VALUE_MARKERS)


def _clean_value(value: str) -> str:
    """Trim boilerplate words around a captured memory value."""

    cleaned = value.strip(" \t\r\n'\"“”‘’`，,。.!！")
    changed = True
    while changed:
        changed = False
        for prefix in _VALUE_STOP_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip(" ，,。.!！")
                changed = True
        for marker in _TRAILING_VALUE_MARKERS:
            if cleaned.endswith(marker):
                cleaned = cleaned[: -len(marker)].strip(" ，,。.!！")
                changed = True
    return cleaned.strip()


def _candidate_text(intent_type: str, value: str) -> str:
    """Render the canonical Chinese memory text for a detected intent."""

    if intent_type == "assistant_alias":
        return f"用户希望助手称为“{value}”。"
    if intent_type == "user_call_name":
        return f"用户希望被称呼为“{value}”。"
    if intent_type == "user_preference":
        return f"用户偏好：{value}。"
    return ""


def _semantic_key_for_intent(intent: MemoryIntent) -> str:
    """Return the stable semantic key for a detected memory intent."""

    if intent.intent_type == "assistant_alias":
        return "assistant_alias"
    if intent.intent_type == "user_call_name":
        return "user_call_name"
    if intent.intent_type == "user_preference":
        normalized = re.sub(r"\W+", "_", intent.value.casefold()).strip("_")
        return f"user_preference:{normalized[:48]}" if normalized else "user_preference"
    return ""
