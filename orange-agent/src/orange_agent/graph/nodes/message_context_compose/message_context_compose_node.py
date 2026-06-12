"""Compose graph context into one structured system message."""

import json
import logging
import re
from typing import Any

from orange_agent.config import MessageContextComposeNodeConfig
from orange_agent.graph.nodes.intent_memory_recall import INTENT_MEMORY_RECALL_STATE_KEY
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.long_term_memory_load import USER_LONG_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
)
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY
from orange_agent.memory_compression import estimate_tokens

MESSAGE_CONTEXT_STATE_KEY = "message_context_result"

logger = logging.getLogger("orange_agent")

_TEXT_SUMMARY_CHAR_LIMIT = 240
_QUERY_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_SOCIAL_OR_META_INPUTS = {
    "你好",
    "您好",
    "嗨",
    "hi",
    "hello",
    "hey",
    "谢谢",
    "感谢",
    "多谢",
    "辛苦了",
    "好的",
    "好",
    "ok",
    "嗯",
    "是的",
    "对",
    "你讲的很棒啊",
    "讲得很棒",
    "说得很好",
    "不错",
    "很棒",
}
_SOCIAL_OR_META_MARKERS = (
    "讲的很棒",
    "讲得很棒",
    "说得很好",
    "回答得很好",
    "回答的很好",
    "谢谢",
    "感谢",
    "辛苦了",
)
_CORRECTION_MARKERS = (
    "不是",
    "不对",
    "错了",
    "纠正",
    "更正",
    "应该是",
    "不是这个",
    "我说的是",
)
_STABLE_LONG_TERM_SECTIONS = {
    "user_preferences",
    "explicit_memories",
    "long_term_rules",
}

_CONSUMED_CONTEXT_KEYS = (
    SHORT_TERM_MEMORY_STATE_KEY,
    USER_LONG_TERM_MEMORY_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    INTENT_SPLIT_STATE_KEY,
    INTENT_MEMORY_RECALL_STATE_KEY,
    "extra_context",
)


class MessageContextComposeNode:
    """Inject graph-produced context as one JSON system message before user messages."""

    def __init__(self, config: MessageContextComposeNodeConfig) -> None:
        """Store node configuration for deterministic context composition."""

        self._config = config

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return messages with composed context while logging the input used for assembly."""

        if not self._config.enabled:
            return {}

        context = self._compose_context(state)
        if self._debug_enabled(state):
            token_estimates = _context_token_estimates(context)
            logger.info(
                "agent.graph.message_context_compose.组装前token粗估 "
                "session_id=%s user_id=%s 短期摘要=%s 用户长期记忆=%s 问题改写=%s "
                "意图拆分=%s 经验召回=%s 额外上下文=%s 总计=%s",
                state.get("session_id"),
                state.get("user_id"),
                token_estimates["short_term_memory_summary"],
                token_estimates["user_long_term_memory"],
                token_estimates["query_rewrite"],
                token_estimates["intent_split"],
                token_estimates["intent_memory_recall"],
                token_estimates["extra_context"],
                sum(token_estimates.values()),
            )
            logger.info(
                "agent.graph.message_context_compose.用户input撰写后内容 "
                "session_id=%s user_id=%s 内容=%s",
                state.get("session_id"),
                state.get("user_id"),
                self._user_input_after_rewrite_for_log(state),
            )
        messages = self._messages_with_context(state.get("messages"), context)
        if self._debug_enabled(state):
            message_text = "\n".join(_message_text(message) for message in messages)
            logger.info(
                "agent.graph.message_context_compose.组装后message粗估 "
                "session_id=%s user_id=%s 消息数=%s 字符数=%s token粗估=%s 注入系统上下文=%s",
                state.get("session_id"),
                state.get("user_id"),
                len(messages),
                len(message_text),
                _estimate_messages_tokens(messages),
                bool(context),
            )
        return {
            "messages": messages,
            MESSAGE_CONTEXT_STATE_KEY: context,
            **self._cleared_context_update(),
        }

    def _debug_enabled(self, state: dict[str, Any]) -> bool:
        """Return whether verbose context composition diagnostics should be logged."""

        return bool(state.get("deepagents_event_debug"))

    def _compose_context(self, state: dict[str, Any]) -> dict[str, Any]:
        """Build a bounded JSON context that cannot override the current user message."""

        context: dict[str, Any] = {}
        current_user_input = self._latest_user_input(state)
        if self._should_include_short_term_history(current_user_input):
            short_term_memory = self._short_term_history_summary(
                state.get(SHORT_TERM_MEMORY_STATE_KEY)
            )
            self._add_if_non_empty(context, "short_term_memory_summary", short_term_memory)
        long_term_memory = self._filtered_long_term_memory(
            state.get(USER_LONG_TERM_MEMORY_STATE_KEY),
            current_user_input,
        )
        self._add_if_non_empty(context, "user_long_term_memory", long_term_memory)
        if not self._is_empty(long_term_memory):
            context["user_long_term_memory_metadata"] = self._long_term_memory_metadata()
        self._add_if_non_empty(context, "query_rewrite", state.get(QUERY_REWRITE_STATE_KEY))
        self._add_if_non_empty(context, "intent_split", state.get(INTENT_SPLIT_STATE_KEY))
        self._add_if_non_empty(
            context,
            "intent_memory_recall",
            self._filtered_intent_memory_recall(
                state.get(INTENT_MEMORY_RECALL_STATE_KEY),
                current_user_input,
            ),
        )
        self._add_if_non_empty(context, "extra_context", state.get("extra_context"))
        if not context:
            return {}
        return self._bounded_context(
            {
                "current_user_message_has_priority": True,
                "background_context_must_not_override_current_request": True,
                **context,
            }
        )

    def _messages_with_context(self, raw_messages: Any, context: dict[str, Any]) -> list[Any]:
        """Prepend one JSON system message when context exists, preserving message objects."""

        messages = list(raw_messages) if isinstance(raw_messages, list) else []
        if not context:
            return messages
        return [
            {
                "role": "system",
                "content": json.dumps(context, ensure_ascii=False),
            },
            *messages,
        ]

    def _add_if_non_empty(self, context: dict[str, Any], key: str, value: Any) -> None:
        """Add one context section only when it contains meaningful content."""

        if self._is_empty(value):
            return
        context[key] = value

    def _is_empty(self, value: Any) -> bool:
        """Return whether a state value should be omitted from the composed JSON context."""

        if value is None:
            return True
        if isinstance(value, str):
            return not value.strip()
        if isinstance(value, dict):
            return not value or all(self._is_empty(item) for item in value.values())
        if isinstance(value, list | tuple | set):
            return len(value) == 0
        return False

    def _long_term_memory_metadata(self) -> dict[str, str]:
        """Return storage-scope labels that distinguish virtual memory from workspace files."""

        return {
            "storage_scope": "mongo_virtual_memory",
            "backend": "MongoDB/Milvus",
            "path_namespace": "/memories/",
            "workspace_access": "none",
            "description": (
                "MongoDB-backed virtual memory context, not local orange_workspace file content."
            ),
        }

    def _should_include_short_term_history(self, current_user_input: str) -> bool:
        """Return whether short history summaries may be injected for this turn."""

        if not bool(getattr(self._config, "include_short_term_history", False)):
            return False
        return not self._is_social_or_correction_input(current_user_input)

    def _is_social_or_correction_input(self, current_user_input: str) -> bool:
        """Return whether the current input should avoid historical topic carryover."""

        compact = re.sub(r"\s+", "", current_user_input.strip().lower())
        if not compact:
            return True
        if compact in _SOCIAL_OR_META_INPUTS:
            return True
        if len(compact) <= 24 and any(marker in compact for marker in _SOCIAL_OR_META_MARKERS):
            return True
        return len(compact) <= 40 and any(marker in compact for marker in _CORRECTION_MARKERS)

    def _short_term_history_summary(self, memory: Any) -> dict[str, list[dict[str, str]]]:
        """Return at most configured lightweight turn summaries without tool outputs."""

        if not isinstance(memory, dict):
            return {}
        limit = int(getattr(self._config, "short_term_summary_limit", 3))
        if limit <= 0:
            return {}
        pending_turns = self._summarized_turns(memory.get("pending_turns"), limit)
        remaining = max(0, limit - len(pending_turns))
        recent_turns = self._summarized_turns(memory.get("recent_turns"), remaining)
        summary: dict[str, list[dict[str, str]]] = {}
        if pending_turns:
            summary["pending_turns"] = pending_turns
        if recent_turns:
            summary["recent_turns"] = recent_turns
        return summary

    def _summarized_turns(self, raw_turns: Any, limit: int) -> list[dict[str, str]]:
        """Return trimmed turn summaries, preserving only user and assistant text."""

        if limit <= 0 or not isinstance(raw_turns, list):
            return []
        summaries: list[dict[str, str]] = []
        for turn in raw_turns[:limit]:
            if not isinstance(turn, dict):
                continue
            summary: dict[str, str] = {}
            for key in ("turn_id", "user_message", "agent_message"):
                text = self._content_to_text(turn.get(key)).strip()
                if text:
                    summary[key] = self._truncate_text(text, _TEXT_SUMMARY_CHAR_LIMIT)
            if summary:
                summaries.append(summary)
        return summaries

    def _filtered_long_term_memory(self, memory: Any, current_user_input: str) -> dict[str, Any]:
        """Return stable long-term memory sections relevant enough for background context."""

        if not isinstance(memory, dict):
            return {}
        if self._is_social_or_correction_input(current_user_input):
            return self._stable_long_term_preferences(memory)
        query_tokens = self._query_tokens(current_user_input)
        filtered: dict[str, Any] = {}
        for section, value in memory.items():
            if section in _STABLE_LONG_TERM_SECTIONS:
                self._add_if_non_empty(filtered, str(section), value)
                continue
            relevant_items = self._relevant_memory_items(value, query_tokens)
            self._add_if_non_empty(filtered, str(section), relevant_items)
        return filtered

    def _stable_long_term_preferences(self, memory: dict[str, Any]) -> dict[str, Any]:
        """Return only durable preference-style memory for social or correction inputs."""

        filtered: dict[str, Any] = {}
        for section in ("user_preferences", "explicit_memories"):
            self._add_if_non_empty(filtered, section, memory.get(section))
        return filtered

    def _relevant_memory_items(self, value: Any, query_tokens: set[str]) -> Any:
        """Return memory items with lexical overlap, falling back to omission."""

        if not isinstance(value, list):
            return value if self._value_has_token_overlap(value, query_tokens) else []
        if not query_tokens:
            return []
        return [item for item in value if self._value_has_token_overlap(item, query_tokens)]

    def _filtered_intent_memory_recall(self, recalls: Any, current_user_input: str) -> list[Any]:
        """Return recall results only when they overlap the current user request."""

        if not isinstance(recalls, list) or self._is_social_or_correction_input(current_user_input):
            return []
        query_tokens = self._query_tokens(current_user_input)
        if not query_tokens:
            return []
        filtered: list[Any] = []
        for recall in recalls:
            if not isinstance(recall, dict):
                continue
            if self._value_has_token_overlap(recall.get("sub_intent"), query_tokens):
                filtered.append(recall)
                continue
            results = recall.get("results")
            relevant_results = [
                result
                for result in results
                if self._value_has_token_overlap(result, query_tokens)
            ] if isinstance(results, list) else []
            if relevant_results:
                item = dict(recall)
                item["results"] = relevant_results
                filtered.append(item)
        return filtered

    def _value_has_token_overlap(self, value: Any, query_tokens: set[str]) -> bool:
        """Return whether a nested value contains any current-query token."""

        if not query_tokens:
            return False
        value_tokens = self._query_tokens(self._context_value_text(value))
        return bool(query_tokens.intersection(value_tokens))

    def _query_tokens(self, text: str) -> set[str]:
        """Extract coarse Chinese, English, and numeric tokens for relevance checks."""

        tokens: set[str] = set()
        for token in _QUERY_TOKEN_PATTERN.findall(text):
            normalized = token.lower()
            if re.fullmatch(r"[\u4e00-\u9fff]+", normalized):
                tokens.update(self._chinese_overlap_tokens(normalized))
            else:
                tokens.add(normalized)
        return tokens

    def _chinese_overlap_tokens(self, text: str) -> set[str]:
        """Return Chinese bigrams so common single characters do not dominate matching."""

        if len(text) <= 2:
            return {text}
        return {text[index : index + 2] for index in range(len(text) - 1)}

    def _context_value_text(self, value: Any) -> str:
        """Render nested context values into text for deterministic relevance checks."""

        if value is None:
            return ""
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return str(value)

    def _bounded_context(self, context: dict[str, Any]) -> dict[str, Any]:
        """Trim optional bulky sections until the system context fits the configured cap."""

        context_char_limit = int(getattr(self._config, "context_char_limit", 12_000))
        if self._context_char_count(context) <= context_char_limit:
            return context
        bounded = dict(context)
        for key in ("extra_context", "intent_memory_recall", "short_term_memory_summary"):
            if key in bounded and self._context_char_count(bounded) > context_char_limit:
                bounded.pop(key, None)
        if self._context_char_count(bounded) > context_char_limit:
            bounded.pop("user_long_term_memory", None)
            bounded.pop("user_long_term_memory_metadata", None)
        return bounded

    def _context_char_count(self, context: dict[str, Any]) -> int:
        """Return the rendered JSON character count used for context size limiting."""

        return len(json.dumps(context, ensure_ascii=False, sort_keys=True, default=str))

    def _truncate_text(self, text: str, limit: int) -> str:
        """Return text clipped to a stable maximum with a readable marker."""

        if len(text) <= limit:
            return text
        return f"{text[: max(0, limit - 3)]}..."

    def _cleared_context_update(self) -> dict[str, Any]:
        """Return merge-friendly empty values because LangGraph state cannot delete keys."""

        return {
            SHORT_TERM_MEMORY_STATE_KEY: None,
            USER_LONG_TERM_MEMORY_STATE_KEY: None,
            QUERY_REWRITE_STATE_KEY: None,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
            INTENT_SPLIT_STATE_KEY: [],
            INTENT_MEMORY_RECALL_STATE_KEY: [],
            "extra_context": "",
        }

    def _user_input_after_rewrite_for_log(self, state: dict[str, Any]) -> str:
        """Return rewritten user input for logs, falling back to the latest raw user message."""

        rewritten_query = state.get(QUERY_REWRITE_STATE_KEY)
        if isinstance(rewritten_query, str) and rewritten_query.strip():
            return rewritten_query.strip()
        return self._latest_user_input(state)

    def _latest_user_input(self, state: dict[str, Any]) -> str:
        """Return the latest user message text from state for diagnostic logging."""

        messages = state.get("messages")
        if not isinstance(messages, list):
            return ""
        for message in reversed(messages):
            role = ""
            content: Any = ""
            if isinstance(message, dict):
                role = str(message.get("role", "")).strip().lower()
                content = message.get("content", "")
            else:
                role = str(getattr(message, "role", getattr(message, "type", ""))).lower()
                content = getattr(message, "content", "")
            if role in {"user", "human"}:
                return self._content_to_text(content).strip()
        return ""

    def _content_to_text(self, content: Any) -> str:
        """Render message content into plain text for user input logging."""

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(parts)
        if content is None:
            return ""
        return str(content)


def consumed_message_context_keys() -> tuple[str, ...]:
    """Return state keys consumed by message context composition for manual cleanup paths."""

    return _CONSUMED_CONTEXT_KEYS


def _context_token_estimates(context: dict[str, Any]) -> dict[str, int]:
    """Return token estimates for every context partition, using zero for omitted sections."""

    section_names = (
        "short_term_memory_summary",
        "user_long_term_memory",
        "query_rewrite",
        "intent_split",
        "intent_memory_recall",
        "extra_context",
    )
    return {
        section_name: _estimate_context_value_tokens(context.get(section_name))
        for section_name in section_names
    }


def _estimate_context_value_tokens(value: Any) -> int:
    """Estimate tokens for one context value after stable JSON rendering."""

    if value is None:
        return 0
    rendered = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return estimate_tokens(rendered)


def _estimate_messages_tokens(messages: list[Any]) -> int:
    """Estimate tokens for the final message list using role/content-only rendering."""

    return estimate_tokens("\n".join(_message_text(message) for message in messages))


def _message_text(message: Any) -> str:
    """Render one message as stable role/content text with fallbacks for custom objects."""

    if isinstance(message, dict):
        role = message.get("role", message.get("type"))
        content = message.get("content")
        if role is not None or content is not None:
            return json.dumps(
                {
                    "role": role,
                    "content": content,
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        return json.dumps(message, ensure_ascii=False, sort_keys=True, default=str)
    role = getattr(message, "role", None) or getattr(message, "type", None)
    content = getattr(message, "content", None)
    if role is not None or content is not None:
        return json.dumps(
            {
                "role": role,
                "content": content,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    try:
        return json.dumps(message, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(message)
