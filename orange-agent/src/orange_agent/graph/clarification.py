"""Shared clarification request helpers for outer graph nodes."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

CLARIFICATION_REQUEST_STATE_KEY = "clarification_request"
CLARIFICATION_INTERRUPT_ID_PREFIX = "orange-graph-clarify-"
DEFAULT_CLARIFICATION_QUESTION = "你希望我具体帮你做什么？"
DEFAULT_CLARIFICATION_OPTIONS = [
    "按当前输入做一般回应",
    "解释这句话可能表达的含义",
    "结合上下文继续处理",
]
FREEFORM_CLARIFICATION_OPTION = "其他，我自己输入"
PREDICTIVE_CLARIFICATION_SOURCES = {
    "memory_route_gate",
    "query_analysis",
    "query_rewrite",
}
LEGACY_DEFAULT_CLARIFICATION_OPTIONS = {
    "说明要完成的任务",
    "补充对象或目标",
    "提供更多上下文",
}
USER_SUPPLEMENT_OPTION_MARKERS = (
    "补充",
    "提供更多",
    "更多上下文",
    "提供上下文",
    "说明要完成",
    "说明任务",
    "说明目标",
    "明确任务",
    "明确目标",
    "明确对象",
    "指定对象",
    "请输入",
    "重新输入",
    "自己输入",
    "填写",
)


def normalize_clarification_request(
    *,
    question: Any,
    options: Any,
    source: str,
    reason: str,
) -> dict[str, Any]:
    """Return a graph-state clarification request with executable choice defaults."""

    normalized_question = str(question).strip() if question is not None else ""
    source_name = str(source or "").strip()
    predictive = source_name in PREDICTIVE_CLARIFICATION_SOURCES
    normalized_options = _normalized_options(options, predictive=predictive)
    return {
        "interrupt_id": _clarification_interrupt_id(""),
        "question": normalized_question or DEFAULT_CLARIFICATION_QUESTION,
        "options": normalized_options,
        "source": source_name,
        "reason": reason,
    }


def clarification_interrupt_payload(request: dict[str, Any]) -> dict[str, Any]:
    """Convert graph-state clarification data into the public ask interrupt shape."""

    question = str(request.get("question") or DEFAULT_CLARIFICATION_QUESTION).strip()
    options = request.get("options")
    source = str(request.get("source") or "graph")
    normalized_options = _normalized_options(
        options,
        predictive=_is_predictive_clarification_source(source)
        or _has_freeform_clarification_option(options),
    )
    interrupt_id = _clarification_interrupt_id(request.get("interrupt_id"))
    return {
        "interrupt_id": interrupt_id,
        "kind": "choice",
        "message": question or DEFAULT_CLARIFICATION_QUESTION,
        "question": question or DEFAULT_CLARIFICATION_QUESTION,
        "options": normalized_options,
        "source": source,
        "reason": str(request.get("reason") or "clarify"),
    }


def is_clarification_interrupt_id(value: Any) -> bool:
    """Return whether an interrupt id belongs to an Orange outer-graph clarification."""

    return str(value or "").strip().startswith(CLARIFICATION_INTERRUPT_ID_PREFIX)


def is_default_clarification_option(value: Any) -> bool:
    """Return whether a reply matches current or legacy built-in clarification choices."""

    text = str(value or "").strip()
    return bool(text) and (
        text in DEFAULT_CLARIFICATION_OPTIONS
        or text == FREEFORM_CLARIFICATION_OPTION
        or text in LEGACY_DEFAULT_CLARIFICATION_OPTIONS
    )


def _clarification_interrupt_id(value: Any) -> str:
    """Return a stable id that marks clarification interrupts as outer-graph events."""

    raw = str(value or "").strip()
    if raw.startswith(CLARIFICATION_INTERRUPT_ID_PREFIX):
        return raw
    suffix = raw or uuid4().hex
    return f"{CLARIFICATION_INTERRUPT_ID_PREFIX}{suffix}"


def _is_predictive_clarification_source(source: str) -> bool:
    """Return whether a clarification source should expose prediction choices."""

    return source.strip() in PREDICTIVE_CLARIFICATION_SOURCES


def _has_freeform_clarification_option(options: Any) -> bool:
    """Return whether normalized state already carries the custom-input entry."""

    if not isinstance(options, list):
        return False
    return any(str(option).strip() == FREEFORM_CLARIFICATION_OPTION for option in options)


def _normalized_options(options: Any, *, predictive: bool = False) -> list[str]:
    """Return normalized option labels, adding free-form entry for predictive asks."""

    if not isinstance(options, list):
        return _with_freeform_option(DEFAULT_CLARIFICATION_OPTIONS, predictive=predictive)
    normalized = []
    for option in options:
        label = str(option).strip()
        if predictive and _requires_user_supplement(label):
            continue
        if label and label not in normalized:
            normalized.append(label)
        if len(normalized) == 3:
            break
    if len(normalized) < 2:
        return _with_freeform_option(DEFAULT_CLARIFICATION_OPTIONS, predictive=predictive)
    return _with_freeform_option(normalized, predictive=predictive)


def _with_freeform_option(options: list[str], *, predictive: bool) -> list[str]:
    """Append the free-form option only for predictive clarification prompts."""

    normalized = list(options)
    if predictive and FREEFORM_CLARIFICATION_OPTION not in normalized:
        normalized.append(FREEFORM_CLARIFICATION_OPTION)
    return normalized


def _requires_user_supplement(label: str) -> bool:
    """Return whether an option asks the user for more text instead of predicting intent."""

    if not label:
        return True
    return any(marker in label for marker in USER_SUPPLEMENT_OPTION_MARKERS)
