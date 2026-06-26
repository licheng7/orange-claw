"""Shared clarification request helpers for outer graph nodes."""

from __future__ import annotations

from typing import Any

CLARIFICATION_REQUEST_STATE_KEY = "clarification_request"
DEFAULT_CLARIFICATION_QUESTION = "你希望我具体帮你做什么？"
DEFAULT_CLARIFICATION_OPTIONS = [
    "说明要完成的任务",
    "补充对象或目标",
    "提供更多上下文",
]


def normalize_clarification_request(
    *,
    question: Any,
    options: Any,
    source: str,
    reason: str,
) -> dict[str, Any]:
    """Return a valid graph-state clarification request with safe defaults."""

    normalized_question = str(question).strip() if question is not None else ""
    normalized_options = _normalized_options(options)
    return {
        "question": normalized_question or DEFAULT_CLARIFICATION_QUESTION,
        "options": normalized_options,
        "source": source,
        "reason": reason,
    }


def clarification_interrupt_payload(request: dict[str, Any]) -> dict[str, Any]:
    """Convert graph-state clarification data into the existing ask interrupt shape."""

    question = str(request.get("question") or DEFAULT_CLARIFICATION_QUESTION).strip()
    options = request.get("options")
    normalized_options = _normalized_options(options)
    return {
        "kind": "choice",
        "message": question or DEFAULT_CLARIFICATION_QUESTION,
        "question": question or DEFAULT_CLARIFICATION_QUESTION,
        "options": normalized_options,
        "source": str(request.get("source") or "graph"),
        "reason": str(request.get("reason") or "clarify"),
    }


def _normalized_options(options: Any) -> list[str]:
    """Return two or three non-empty option labels, falling back when invalid."""

    if not isinstance(options, list):
        return list(DEFAULT_CLARIFICATION_OPTIONS)
    normalized = []
    for option in options:
        label = str(option).strip()
        if label and label not in normalized:
            normalized.append(label)
        if len(normalized) == 3:
            break
    if len(normalized) < 2:
        return list(DEFAULT_CLARIFICATION_OPTIONS)
    return normalized
