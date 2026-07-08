"""LLM-backed combined query rewrite and intent splitting graph node."""

from __future__ import annotations

import ast
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.attachments import ATTACHMENT_CONTEXT_STATE_KEY
from orange_agent.config import QueryAnalysisNodeConfig
from orange_agent.graph.clarification import (
    CLARIFICATION_REQUEST_STATE_KEY,
    normalize_clarification_request,
)
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.long_term_memory_load import USER_LONG_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.long_term_memory_load.long_term_memory_load_node import (
    render_user_long_term_memory_context,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
)
from orange_agent.graph.nodes.short_term_memory_load import (
    SHORT_TERM_MEMORY_STATE_KEY,
    SHORT_TERM_MEMORY_SYSTEM_PREFIX,
)
from orange_agent.graph.nodes.short_term_memory_load.short_term_memory_load_node import (
    _turn_context_lines,
)
from orange_agent.graph.nodes.user_resident_memory import (
    merge_resident_long_term_memory,
)
from orange_agent.prompts.graph_nodes import (
    render_query_analysis_prompt,
    render_query_analysis_system_prompt,
)

logger = logging.getLogger("orange_agent")

QUERY_ANALYSIS_ROUTE_MODES = {"fast_path", "rewrite_only", "full_recall", "clarify"}
QUERY_ANALYSIS_CLARIFY_ACTION = "clarify"
QUERY_ANALYSIS_REWRITE_ACTION = "rewrite"
_CURRENT_TURN_ATTACHMENTS_START = "<<<CURRENT_TURN_ATTACHMENTS>>>"
_CURRENT_TURN_ATTACHMENTS_END = "<<<END_CURRENT_TURN_ATTACHMENTS>>>"
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_REFERENCE_ONLY_INPUTS = {
    "它",
    "它呢",
    "他",
    "他呢",
    "她",
    "她呢",
    "这个",
    "这个呢",
    "那个",
    "那个呢",
    "这些",
    "那些",
    "继续",
    "上一轮",
    "上一轮呢",
    "上一个",
    "上一个呢",
    "刚才的",
    "刚才那个",
}
_ATTACHMENT_TASK_MARKERS = (
    "附件",
    "文档",
    "文件",
    "材料",
    "内容",
    "里面",
    "这个",
    "这份",
    "它",
)
_ATTACHMENT_ACTION_MARKERS = (
    "总结",
    "概括",
    "提炼",
    "分析",
    "解析",
    "解释",
    "翻译",
    "提取",
    "看看",
    "读一下",
    "阅读",
)
_ATTACHMENT_IMPLICIT_ACTION_MARKERS = (
    "总结",
    "概括",
    "提炼",
    "分析",
    "解析",
    "解释",
    "翻译",
    "提取",
    "读一下",
    "阅读",
)
_FAILURE_TOPIC_MARKERS = (
    "失败",
    "报错",
    "错误",
    "异常",
    "超时",
    "timeout",
    "timedout",
    "requesttimedout",
)


@dataclass(frozen=True)
class _ShortTermMemoryParts:
    """Hold rendered short-term turns split by prompt priority."""

    old_turn_contexts: list[str]
    last_turn_context: str
    turn_count: int


class QueryAnalysisNode:
    """Analyze the latest user query into a rewrite and structured intents."""

    def __init__(
        self,
        config: QueryAnalysisNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store node configuration and defer model construction."""

        self._config = config
        self._model = model
        self._prompt_overhead_input: str | None = None
        self._prompt_overhead_has_attachment_context: bool | None = None
        self._prompt_overhead_chars = 0

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return state updates for rewrite and intent split with safe fallbacks."""

        user_input = self._latest_user_input(state)
        if self._memory_route_mode(state) != "full_recall":
            return {
                QUERY_REWRITE_STATE_KEY: user_input,
                QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "memory_route_not_full_recall",
                INTENT_SPLIT_STATE_KEY: [],
            }
        if not user_input:
            return {
                QUERY_REWRITE_STATE_KEY: "",
                QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
                INTENT_SPLIT_STATE_KEY: [],
            }
        fallback = self._fallback_update(user_input, "disabled")
        if not self._config.enabled:
            return fallback
        if not self._config.is_model_configured():
            logger.warning(
                "agent.graph.query_analysis.skipped_unconfigured address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
            )
            return self._fallback_update(user_input, "unconfigured")
        try:
            content = await self._analyze_user_input(state, user_input)
            return self._state_update_from_content(state, user_input, content)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.query_analysis.failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._fallback_update(user_input, "model_error")

    async def _analyze_user_input(self, state: dict[str, Any], user_input: str) -> str:
        """Ask the configured model for one-shot rewrite and intent split JSON."""

        model = self._get_model()
        response = await model.ainvoke(
            [
                SystemMessage(content=self._system_prompt()),
                HumanMessage(content=self._human_prompt(state, user_input)),
            ]
        )
        return self._message_content(response)

    def _get_model(self) -> Any:
        """Return the analysis model, creating the OpenAI-compatible client once."""

        if self._model is not None:
            return self._model
        self._model = ChatOpenAI(
            model=self._config.model,
            api_key=self._config.api_key,
            base_url=self._config.url,
            streaming=False,
            use_responses_api=False,
            timeout=self._config.timeout_seconds,
            max_retries=0,
        )
        return self._model

    def _human_prompt(self, state: dict[str, Any], user_input: str) -> str:
        """Render the bounded analysis prompt without extra LLM compression."""

        memory_context = self._bounded_memory_context(state, user_input)
        return render_query_analysis_prompt(user_input, memory_context).text

    def _bounded_memory_context(self, state: dict[str, Any], user_input: str) -> str:
        """Return memory and attachment context using priority-based trimming."""

        short_memory = self._short_term_memory_parts(state)
        attachment_context = self._attachment_reference_context(state)
        last_turn_context = self._bounded_last_turn_context(
            user_input,
            short_memory.last_turn_context,
            attachment_context,
        )
        long_term_context = self._bounded_long_term_context(
            user_input,
            last_turn_context,
            self._long_term_memory_context(state),
            attachment_context,
        )
        kept_old_turns = self._kept_old_short_turns(
            user_input,
            short_memory.old_turn_contexts,
            last_turn_context,
            long_term_context,
            attachment_context,
        )
        short_term_context = self._short_term_context([*kept_old_turns, last_turn_context])
        memory_context = self._memory_context(
            short_term_context,
            long_term_context,
            attachment_context,
        )
        return memory_context if memory_context.strip() else ""

    def _bounded_last_turn_context(
        self,
        user_input: str,
        last_turn_context: str,
        attachment_context: str = "",
    ) -> str:
        """Return the latest short-term turn, trimming it only when unavoidable."""

        if not last_turn_context.strip():
            return ""
        memory_context = self._memory_context(
            self._short_term_context([last_turn_context]),
            "",
            attachment_context,
        )
        if self._fits_prompt(user_input, memory_context):
            return last_turn_context
        return self._bounded_text_for_prompt(
            user_input,
            last_turn_context,
            lambda text: self._memory_context(
                self._short_term_context([text]),
                "",
                attachment_context,
            ),
        )

    def _bounded_long_term_context(
        self,
        user_input: str,
        last_turn_context: str,
        long_term_context: str,
        attachment_context: str = "",
    ) -> str:
        """Return long-term memory trimmed to the remaining analysis prompt budget."""

        if not long_term_context.strip():
            return ""
        short_context = self._short_term_context([last_turn_context])
        if self._fits_prompt(
            user_input,
            self._memory_context(short_context, long_term_context, attachment_context),
        ):
            return long_term_context
        return self._bounded_text_for_prompt(
            user_input,
            long_term_context,
            lambda text: self._memory_context(short_context, text, attachment_context),
        )

    def _bounded_text_for_prompt(
        self,
        user_input: str,
        text: str,
        memory_builder: Any,
    ) -> str:
        """Return the longest prefix of text that fits the rendered prompt."""

        if not text:
            return ""
        low = 0
        high = len(text)
        while low < high:
            middle = (low + high + 1) // 2
            candidate = text[:middle]
            if self._fits_prompt(user_input, memory_builder(candidate)):
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def _kept_old_short_turns(
        self,
        user_input: str,
        old_turn_contexts: list[str],
        last_turn_context: str,
        long_term_context: str,
        attachment_context: str = "",
    ) -> list[str]:
        """Keep older short turns from newest to oldest within the remaining budget."""

        kept_reversed: list[str] = []
        for turn_context in reversed(old_turn_contexts):
            candidate = [turn_context, *reversed(kept_reversed), last_turn_context]
            memory_context = self._memory_context(
                self._short_term_context(candidate),
                long_term_context,
                attachment_context,
            )
            if self._fits_prompt(user_input, memory_context):
                kept_reversed.append(turn_context)
        return list(reversed(kept_reversed))

    def _fits_prompt(self, user_input: str, memory_context: str) -> bool:
        """Return whether the prompt fits the configured character window."""

        return self._prompt_length(user_input, memory_context) <= self._config.context_window

    def _prompt_length(self, user_input: str, memory_context: str) -> int:
        """Return the rendered analysis prompt length using cached scaffold overhead.

        Attachment context adds an extra final instruction in the prompt renderer, so
        the cached overhead is keyed by both the current input and whether attachment
        markers are present in the memory section.
        """

        memory_section = memory_context or "无"
        has_attachment_context = _CURRENT_TURN_ATTACHMENTS_START in memory_section
        if (
            self._prompt_overhead_input != user_input
            or self._prompt_overhead_has_attachment_context != has_attachment_context
        ):
            placeholder = (
                f"\x00{_CURRENT_TURN_ATTACHMENTS_START}"
                if has_attachment_context
                else "\x00"
            )
            rendered = render_query_analysis_prompt(user_input, placeholder).text
            self._prompt_overhead_input = user_input
            self._prompt_overhead_has_attachment_context = has_attachment_context
            self._prompt_overhead_chars = len(rendered) - len(placeholder)
        return self._prompt_overhead_chars + len(memory_section)

    def _short_term_memory_parts(self, state: dict[str, Any]) -> _ShortTermMemoryParts:
        """Return short-term turns split into old turns and the latest turn."""

        memory = state.get(SHORT_TERM_MEMORY_STATE_KEY)
        if not isinstance(memory, dict):
            return _ShortTermMemoryParts([], "", 0)
        turns = [
            *self._memory_turns(memory, "pending_turns"),
            *self._memory_turns(memory, "recent_turns"),
        ]
        if not turns:
            return _ShortTermMemoryParts([], "", 0)
        old_turn_contexts = [self._single_short_turn_context(turn) for turn in turns[:-1]]
        last_turn_context = self._single_short_turn_context(turns[-1])
        return _ShortTermMemoryParts(old_turn_contexts, last_turn_context, len(turns))

    def _memory_turns(self, memory: dict[str, Any], key: str) -> list[dict[str, Any]]:
        """Return one short-term memory turn list with invalid values removed."""

        value = memory.get(key)
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)]

    def _single_short_turn_context(self, turn: dict[str, Any]) -> str:
        """Render one short-term turn by reusing the shared short-memory formatter."""

        return "\n".join(_turn_context_lines(turn))

    def _long_term_memory_context(self, state: dict[str, Any]) -> str:
        """Return rendered long-term memory context from graph state.

        Resident long-term documents are merged in so analysis sees the same durable
        user identity, preferences, recent interests, explicit memories, and rules
        that message composition already uses.
        """

        memory = merge_resident_long_term_memory(
            state.get(USER_LONG_TERM_MEMORY_STATE_KEY),
            state,
        )
        if not memory:
            return ""
        return render_user_long_term_memory_context(memory)

    def _short_term_context(self, turn_contexts: list[str]) -> str:
        """Render already formatted short-term turn snippets into one section."""

        contexts = [context for context in turn_contexts if context.strip()]
        if not contexts:
            return ""
        return "\n\n".join([SHORT_TERM_MEMORY_SYSTEM_PREFIX, *contexts])

    def _attachment_reference_context(self, state: dict[str, Any]) -> str:
        """Return attachment-aware reference guidance for this-turn query analysis."""

        attachment = state.get(ATTACHMENT_CONTEXT_STATE_KEY)
        if not isinstance(attachment, dict) or not attachment:
            return ""
        filename = str(attachment.get("filename", "")).strip() or "未命名附件"
        mime_type = str(attachment.get("mime_type", "")).strip()
        size = attachment.get("size_bytes")
        meta_bits = [f"文件名：{filename}"]
        if mime_type:
            meta_bits.append(f"MIME：{mime_type}")
        if size is not None:
            meta_bits.append(f"大小：{size} bytes")
        return "\n".join(
            [
                "当前用户输入随本轮附件一起提交。",
                "用户输入中的“这个文档”“这个附件”“这个文件”“它”“这个”等指代，优先理解为本轮附件，而不是历史对话中的对象。",
                "若当前输入是在总结、分析、提取或解释内容，任务对象就是本轮附件本身。",
                "仅在当前输入明确指向历史内容时，才使用短期或长期记忆消解指代。",
                "；".join(meta_bits),
            ]
        )

    def _memory_context(
        self,
        short_term_context: str,
        long_term_context: str,
        attachment_context: str = "",
    ) -> str:
        """Return read-only memory and attachment hints used only for query analysis."""

        sections = [
            "短期记忆上下文：",
            short_term_context or "无",
            "长期记忆上下文：",
            long_term_context or "无",
        ]
        if attachment_context.strip():
            sections.extend(
                [
                    "附件上下文：",
                    _CURRENT_TURN_ATTACHMENTS_START,
                    attachment_context,
                    _CURRENT_TURN_ATTACHMENTS_END,
                ]
            )
        return "\n\n".join(sections)

    def _state_update_from_content(
        self,
        state: dict[str, Any],
        user_input: str,
        content: str,
    ) -> dict[str, Any]:
        """Parse model content and return normalized graph-state updates."""

        if not content.strip():
            return self._fallback_update(user_input, "empty_output")
        try:
            parsed = self._load_analysis_payload(content)
        except (ValueError, SyntaxError, json.JSONDecodeError) as exc:
            self._log_parse_failure(exc, content)
            return self._fallback_update(user_input, "parse_error")
        if not isinstance(parsed, dict):
            return self._fallback_update(user_input, "parse_error")
        action = str(parsed.get("action", QUERY_ANALYSIS_REWRITE_ACTION)).strip().lower()
        if action == QUERY_ANALYSIS_CLARIFY_ACTION:
            return self._clarification_state_update(user_input, parsed)
        return self._rewrite_state_update(state, user_input, parsed)

    def _rewrite_state_update(
        self,
        state: dict[str, Any],
        user_input: str,
        parsed: dict[str, Any],
    ) -> dict[str, Any]:
        """Return normalized rewrite and intent split output from a parsed payload."""

        rewritten_query = self._first_text(
            parsed.get("rewritten_query"),
            parsed.get("query_rewrite_result"),
            parsed.get("query"),
        )
        if not rewritten_query:
            return self._fallback_update(user_input, "empty_rewrite")
        if self._should_fallback_for_attachment_failure_drift(
            state,
            user_input,
            rewritten_query,
        ):
            logger.warning(
                "agent.graph.query_analysis.fallback_attachment_failure_drift "
                "original_input=%s rewritten_query=%s",
                user_input,
                rewritten_query,
            )
            return self._fallback_update(user_input, "attachment_failure_drift")
        if self._should_fallback_for_low_overlap(user_input, rewritten_query):
            logger.warning(
                "agent.graph.query_analysis.fallback_low_overlap "
                "original_input=%s rewritten_query=%s",
                user_input,
                rewritten_query,
            )
            return self._fallback_update(user_input, "low_overlap")
        intents = self._normalize_items(
            parsed.get("intents", parsed.get(INTENT_SPLIT_STATE_KEY, []))
        )
        if not intents:
            intents = self._fallback_intents(rewritten_query)
        return {
            QUERY_REWRITE_STATE_KEY: rewritten_query,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
            INTENT_SPLIT_STATE_KEY: intents,
        }

    def _should_fallback_for_attachment_failure_drift(
        self,
        state: dict[str, Any],
        user_input: str,
        rewritten_query: str,
    ) -> bool:
        """Return whether an attachment task drifted into stale failure analysis."""

        if not self._has_current_attachment(state):
            return False
        if not self._is_attachment_task_input(user_input):
            return False
        if self._contains_failure_topic(user_input):
            return False
        return self._contains_failure_topic(rewritten_query)

    def _has_current_attachment(self, state: dict[str, Any]) -> bool:
        """Return whether graph state carries a this-turn attachment target."""

        attachment = state.get(ATTACHMENT_CONTEXT_STATE_KEY)
        return isinstance(attachment, dict) and bool(attachment)

    def _is_attachment_task_input(self, user_input: str) -> bool:
        """Return whether the input is asking to process the current attachment."""

        compact = self._normalized_compact_text(user_input)
        if not compact:
            return False
        has_action = any(marker in compact for marker in _ATTACHMENT_ACTION_MARKERS)
        if not has_action:
            return False
        has_target = any(marker in compact for marker in _ATTACHMENT_TASK_MARKERS)
        if has_target:
            return True
        return any(marker in compact for marker in _ATTACHMENT_IMPLICIT_ACTION_MARKERS)

    def _contains_failure_topic(self, text: str) -> bool:
        """Return whether text explicitly discusses failures, errors, or timeouts."""

        compact = self._normalized_compact_text(text)
        return any(marker in compact for marker in _FAILURE_TOPIC_MARKERS)

    def _normalized_compact_text(self, text: str) -> str:
        """Return lowercase text without whitespace for marker checks."""

        return re.sub(r"\s+", "", text.strip().lower())

    def _fallback_update(self, user_input: str, reason: str) -> dict[str, Any]:
        """Return original input and a single-intent fallback with an explicit reason."""

        return {
            QUERY_REWRITE_STATE_KEY: user_input,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: reason,
            INTENT_SPLIT_STATE_KEY: self._fallback_intents(user_input) if user_input else [],
        }

    def _fallback_intents(self, query: str) -> list[dict[str, Any]]:
        """Return the stable single-intent fallback for a query string."""

        return [self._structured_item(query, [], "read")] if query.strip() else []

    def _clarification_state_update(
        self,
        user_input: str,
        parsed: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a clarification update instead of forcing unsafe analysis."""

        clarification = normalize_clarification_request(
            question=parsed.get("question"),
            options=parsed.get("options"),
            source="query_analysis",
            reason=str(parsed.get("reason", "clarify")).strip() or "clarify",
        )
        return {
            QUERY_REWRITE_STATE_KEY: user_input,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "clarify",
            INTENT_SPLIT_STATE_KEY: [],
            CLARIFICATION_REQUEST_STATE_KEY: clarification,
        }

    def _load_analysis_payload(self, content: str) -> Any:
        """Parse a model response using strict JSON and conservative fallbacks."""

        last_error: Exception | None = None
        for candidate in self._response_candidates(content):
            for parser in (json.loads, ast.literal_eval):
                try:
                    return parser(candidate)
                except (json.JSONDecodeError, SyntaxError, ValueError) as exc:
                    last_error = exc
            repaired = self._quote_known_object_keys(candidate)
            if repaired != candidate:
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError as exc:
                    last_error = exc
        raise ValueError("Unable to parse query analysis response.") from last_error

    def _response_candidates(self, content: str) -> list[str]:
        """Return distinct response fragments that may contain the JSON payload."""

        candidates: list[str] = []
        for candidate in (
            content,
            self._strip_code_fences(content),
            self._extract_json_fragment(content),
            self._extract_json_fragment(self._strip_code_fences(content)),
        ):
            cleaned = candidate.strip()
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        return candidates

    def _strip_code_fences(self, content: str) -> str:
        """Remove a surrounding Markdown code fence from model output."""

        stripped = content.strip()
        if not stripped.startswith("```"):
            return stripped
        stripped = stripped[3:].lstrip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].lstrip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
        return stripped

    def _extract_json_fragment(self, content: str) -> str:
        """Extract the first balanced JSON object or array from surrounding text."""

        start = self._find_json_start(content)
        if start < 0:
            return ""
        opening = content[start]
        closing = "]" if opening == "[" else "}"
        depth = 0
        quote_char = ""
        escaped = False
        for index in range(start, len(content)):
            char = content[index]
            if quote_char:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote_char:
                    quote_char = ""
                continue
            if char in {'"', "'"}:
                quote_char = char
                continue
            if char == opening:
                depth += 1
                continue
            if char == closing:
                depth -= 1
                if depth == 0:
                    return content[start : index + 1].strip()
        return content[start:].strip()

    def _find_json_start(self, content: str) -> int:
        """Return the first JSON object or array delimiter index."""

        object_start = content.find("{")
        array_start = content.find("[")
        if object_start < 0:
            return array_start
        if array_start < 0:
            return object_start
        return min(object_start, array_start)

    def _quote_known_object_keys(self, content: str) -> str:
        """Quote known bare keys so common non-strict JSON can be parsed safely."""

        pattern = re.compile(
            r'([{\[,]\s*)'
            r'(action|rewritten_query|query_rewrite_result|query|intents|'
            r'sub_intent|keywords|intent_type|intent|text|sentence|'
            r'question|options|reason|intent_split_result)'
            r'\s*:',
        )
        return pattern.sub(r'\1"\2":', content)

    def _normalize_items(self, raw_items: Any) -> list[dict[str, Any]]:
        """Normalize raw model intents into structured sub-intent dictionaries."""

        if not isinstance(raw_items, list):
            return []
        items: list[dict[str, Any]] = []
        for raw_item in raw_items:
            item = self._normalize_item(raw_item)
            if item:
                items.append(item)
            if len(items) >= self._config.max_sub_intents:
                break
        return items

    def _normalize_item(self, raw_item: Any) -> dict[str, Any]:
        """Normalize one model-produced intent item."""

        if isinstance(raw_item, str):
            sub_intent = raw_item.strip()
            return self._structured_item(sub_intent, [], "read") if sub_intent else {}
        if not isinstance(raw_item, dict):
            return {}
        if "sub_intent" in raw_item or "keywords" in raw_item:
            sub_intent = self._first_text(
                raw_item.get("sub_intent"),
                raw_item.get("intent"),
                raw_item.get("text"),
                raw_item.get("sentence"),
            )
            keywords = self._normalize_keywords(raw_item.get("keywords", []))
            intent_type = self._normalize_intent_type(raw_item.get("intent_type"))
            return self._structured_item(sub_intent, keywords, intent_type) if sub_intent else {}
        for key, value in raw_item.items():
            sub_intent = str(key).strip()
            if sub_intent:
                return self._structured_item(
                    sub_intent,
                    self._normalize_keywords(value),
                    "read",
                )
        return {}

    def _structured_item(
        self,
        sub_intent: str,
        keywords: list[str],
        intent_type: str,
    ) -> dict[str, Any]:
        """Return the public structured intent split item."""

        return {
            "sub_intent": sub_intent,
            "keywords": keywords,
            "intent_type": intent_type,
        }

    def _normalize_keywords(self, raw_keywords: Any) -> list[str]:
        """Normalize keyword output, filtering empty values and duplicates."""

        candidates = raw_keywords if isinstance(raw_keywords, list) else [raw_keywords]
        keywords: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            keyword = str(candidate or "").strip()
            if not keyword or keyword in seen:
                continue
            seen.add(keyword)
            keywords.append(keyword)
        return keywords

    def _normalize_intent_type(self, raw_intent_type: Any) -> str:
        """Normalize intent_type to read or write, defaulting unknown values to read."""

        intent_type = str(raw_intent_type or "").strip().lower()
        return intent_type if intent_type in {"read", "write"} else "read"

    def _first_text(self, *values: Any) -> str:
        """Return the first non-empty text value from candidate fields."""

        for value in values:
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    def _should_fallback_for_low_overlap(self, user_input: str, rewritten_query: str) -> bool:
        """Return whether a rewrite appears unrelated to a non-pronominal input."""

        if self._is_reference_only_input(user_input):
            return False
        original_tokens = self._query_tokens(user_input)
        if len(original_tokens) < 2:
            return False
        rewritten_tokens = self._query_tokens(rewritten_query)
        return not original_tokens.intersection(rewritten_tokens)

    def _query_tokens(self, text: str) -> set[str]:
        """Extract simple Chinese, English, and numeric tokens for drift checks."""

        tokens: set[str] = set()
        for token in _TOKEN_PATTERN.findall(text):
            normalized = token.lower()
            if re.fullmatch(r"[\u4e00-\u9fff]+", normalized):
                tokens.update(self._chinese_overlap_tokens(normalized))
            else:
                tokens.add(normalized)
        return tokens

    def _chinese_overlap_tokens(self, text: str) -> set[str]:
        """Return Chinese overlap tokens using bigrams to avoid common single-char matches."""

        if len(text) <= 2:
            return {text}
        return {text[index : index + 2] for index in range(len(text) - 1)}

    def _is_reference_only_input(self, user_input: str) -> bool:
        """Return whether short input is allowed to depend heavily on memory context."""

        compact = re.sub(r"\s+", "", user_input.strip())
        if compact in _REFERENCE_ONLY_INPUTS:
            return True
        tokens = self._query_tokens(compact)
        return 0 < len(tokens) <= 2 and any(
            marker in compact for marker in ("它", "他", "她", "这", "那", "上", "刚才", "继续")
        )

    def _memory_route_mode(self, state: dict[str, Any]) -> str:
        """Return full_recall by default so legacy states keep existing behavior."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return "full_recall"
        mode = str(route.get("mode", "")).strip()
        if mode in QUERY_ANALYSIS_ROUTE_MODES:
            return mode
        return "full_recall"

    def _message_content(self, message: Any) -> str:
        """Extract only text content from a chat model response object."""

        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts).strip()
        return ""

    def _latest_user_input(self, state: dict[str, Any]) -> str:
        """Return the latest user message text from a LangGraph messages state."""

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
        """Render message content into plain text for query analysis."""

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

    def _system_prompt(self) -> str:
        """Return centralized query analysis system prompt text for legacy callers."""

        return render_query_analysis_system_prompt(self._config.max_sub_intents).text

    def _log_parse_failure(self, error: Exception, content: str) -> None:
        """Record a compact parsing warning without a traceback for recoverable failures."""

        logger.warning(
            (
                "agent.graph.query_analysis.parse_failed address=%s model=%s "
                "error_type=%s response=%s"
            ),
            self._config.address or "",
            self._config.model or "",
            type(error).__name__,
            self._preview_response(content),
        )

    def _preview_response(self, content: str) -> str:
        """Return a short single-line preview for parse failure logs."""

        preview = re.sub(r"\s+", " ", content).strip()
        if len(preview) <= 200:
            return preview
        return f"{preview[:197]}..."
