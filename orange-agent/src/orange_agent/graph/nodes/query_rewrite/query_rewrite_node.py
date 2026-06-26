"""LLM-backed user query rewrite graph node."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import QueryRewriteNodeConfig
from orange_agent.graph.clarification import (
    CLARIFICATION_REQUEST_STATE_KEY,
    normalize_clarification_request,
)
from orange_agent.graph.nodes.long_term_memory_load import (
    USER_LONG_TERM_MEMORY_STATE_KEY,
)
from orange_agent.graph.nodes.long_term_memory_load.long_term_memory_load_node import (
    render_user_long_term_memory_context,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.short_term_memory_load import (
    SHORT_TERM_MEMORY_STATE_KEY,
    SHORT_TERM_MEMORY_SYSTEM_PREFIX,
)
from orange_agent.graph.nodes.short_term_memory_load.short_term_memory_load_node import (
    _turn_context_lines,
)
from orange_agent.prompts.graph_nodes import (
    render_query_rewrite_memory_compression_human_prompt,
    render_query_rewrite_memory_compression_system_prompt,
    render_query_rewrite_prompt,
    render_query_rewrite_system_prompt,
)

logger = logging.getLogger("orange_agent")

QUERY_REWRITE_STATE_KEY = "query_rewrite_result"
QUERY_REWRITE_FALLBACK_REASON_STATE_KEY = "query_rewrite_fallback_reason"
QUERY_REWRITE_CLARIFY_ACTION = "clarify"

_CURRENT_INPUT_START = "<<<CURRENT_USER_INPUT>>>"
_CURRENT_INPUT_END = "<<<END_CURRENT_USER_INPUT>>>"
_MEMORY_START = "<<<MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>"
_MEMORY_END = "<<<END_MEMORY_CONTEXT_FOR_REFERENCE_ONLY>>>"
_FINAL_INSTRUCTION = "请只输出针对上述当前用户输入的改写后 query 文本。"
_COMPRESSION_MEMORY_START = "<<<MEMORY_TO_COMPRESS>>>"
_COMPRESSION_MEMORY_END = "<<<END_MEMORY_TO_COMPRESS>>>"
_COMPRESSED_MEMORY_PREFIX = "压缩后的长期记忆和旧短期记忆：\n"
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


class _MemoryCompressionFailedError(Exception):
    """Signal that query rewrite memory compression could not produce usable context."""


@dataclass(frozen=True)
class _ShortTermMemoryParts:
    """Hold rendered short-term turns split by priority for prompt budgeting."""

    old_turn_contexts: list[str]
    last_turn_context: str
    turn_count: int


@dataclass(frozen=True)
class _PromptMemoryBudget:
    """Describe the memory text and counters used by query rewrite prompt logging."""

    memory_context: str
    memory_chars_before: int
    short_turns_before: int
    short_turns_after: int
    last_short_turn_chars: int
    long_memory_chars_before: int
    long_memory_chars_after: int
    compression_used: bool


class QueryRewriteNode:
    """Rewrite the latest user query using memory context without changing messages."""

    def __init__(
        self,
        config: QueryRewriteNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store node configuration and defer model construction."""

        self._config = config
        self._model = model
        self._prompt_overhead_input: str | None = None
        self._prompt_overhead_chars = 0

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a state update with the rewritten query or the original input."""

        user_input = self._latest_user_input(state)
        if not user_input:
            return {
                QUERY_REWRITE_STATE_KEY: "",
                QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
            }
        if self._memory_route_mode(state) == "fast_path":
            return self._state_update(user_input, "memory_route_fast_path")
        if not self._config.enabled:
            return self._state_update(user_input, "disabled")
        if not self._config.is_model_configured():
            logger.warning(
                "agent.graph.query_rewrite.skipped_unconfigured address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
            )
            return self._state_update(user_input, "unconfigured")
        try:
            rewritten_query = await self._rewrite_user_input(state, user_input)
        except _MemoryCompressionFailedError:
            logger.warning(
                "agent.graph.query_rewrite.memory_compression_failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._state_update(user_input, "memory_compression_failed")
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.query_rewrite.failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._state_update(user_input, "model_error")
        clarification = self._parse_clarification_request(rewritten_query)
        if clarification is not None:
            return self._clarification_state_update(user_input, clarification)
        return self._validated_state_update(user_input, rewritten_query)

    async def _rewrite_user_input(self, state: dict[str, Any], user_input: str) -> str:
        """Ask the configured model to rewrite the user query using state memory."""

        model = self._get_model()
        human_prompt = await self._human_prompt(state, user_input, model)
        response = await model.ainvoke(
            [
                SystemMessage(content=self._system_prompt()),
                HumanMessage(content=human_prompt),
            ]
        )
        return self._message_content(response)

    def _get_model(self) -> Any:
        """Return the rewrite model, creating the OpenAI-compatible client once."""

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

    async def _human_prompt(self, state: dict[str, Any], user_input: str, model: Any) -> str:
        """Render a priority-bounded prompt that keeps protected context intact."""

        short_memory = self._short_term_memory_parts(state)
        long_term_context = self._long_term_memory_context(state)
        budget = await self._prompt_memory_budget(
            user_input,
            short_memory,
            long_term_context,
            model,
        )
        logger.info(
            "agent.graph.query_rewrite.prompt_budget current_input_chars=%s "
            "memory_chars_before=%s memory_chars_after=%s context_window=%s "
            "short_turns_before=%s short_turns_after=%s last_short_turn_chars=%s "
            "long_memory_chars_before=%s long_memory_chars_after=%s compression_used=%s",
            len(user_input),
            budget.memory_chars_before,
            len(budget.memory_context),
            self._config.context_window,
            budget.short_turns_before,
            budget.short_turns_after,
            budget.last_short_turn_chars,
            budget.long_memory_chars_before,
            budget.long_memory_chars_after,
            budget.compression_used,
        )
        return self._prompt_scaffold(user_input, budget.memory_context)

    def _short_term_memory_parts(self, state: dict[str, Any]) -> _ShortTermMemoryParts:
        """Return short-term turns split into old turns and the protected last turn."""

        memory = state.get(SHORT_TERM_MEMORY_STATE_KEY)
        if not isinstance(memory, dict):
            return _ShortTermMemoryParts([], "", 0)
        pending_turns = self._memory_turns(memory, "pending_turns")
        recent_turns = self._memory_turns(memory, "recent_turns")
        turns = [*pending_turns, *recent_turns]
        if not turns:
            return _ShortTermMemoryParts([], "", 0)
        old_turn_contexts = [self._single_short_turn_context(turn) for turn in turns[:-1]]
        last_turn_context = self._single_short_turn_context(turns[-1])
        return _ShortTermMemoryParts(old_turn_contexts, last_turn_context, len(turns))

    def _memory_turns(self, memory: dict[str, Any], key: str) -> list[dict[str, Any]]:
        """Return one graph-state short-term memory turn list with invalid values removed."""

        value = memory.get(key)
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)]

    def _single_short_turn_context(self, turn: dict[str, Any]) -> str:
        """Render one short-term turn by reusing the shared short-memory formatter."""

        return "\n".join(_turn_context_lines(turn))

    def _long_term_memory_context(self, state: dict[str, Any]) -> str:
        """Return rendered long-term memory context from graph state."""

        memory = state.get(USER_LONG_TERM_MEMORY_STATE_KEY)
        if not isinstance(memory, dict):
            return ""
        return render_user_long_term_memory_context(memory)

    def _memory_context(self, short_term_context: str, long_term_context: str) -> str:
        """Return read-only memory text used only for reference resolution."""

        return "\n\n".join(
            [
                "短期记忆上下文：",
                short_term_context or "无",
                "长期记忆上下文：",
                long_term_context or "无",
            ]
        )

    async def _prompt_memory_budget(
        self,
        user_input: str,
        short_memory: _ShortTermMemoryParts,
        long_term_context: str,
        model: Any,
    ) -> _PromptMemoryBudget:
        """Build memory context by priority, compressing lower-priority memory if required."""

        old_short_context = self._old_short_term_context(short_memory.old_turn_contexts)
        full_short_context = self._short_term_context(
            [*short_memory.old_turn_contexts, short_memory.last_turn_context]
        )
        memory_chars_before = len(self._memory_context(full_short_context, long_term_context))
        required_memory = self._memory_context(short_memory.last_turn_context, long_term_context)
        if self._fits_prompt(user_input, required_memory):
            kept_old_turns = self._kept_old_short_turns(
                user_input,
                short_memory.old_turn_contexts,
                short_memory.last_turn_context,
                long_term_context,
            )
            short_term_context = self._short_term_context(
                [*kept_old_turns, short_memory.last_turn_context]
            )
            memory_context = self._memory_context(short_term_context, long_term_context)
            return _PromptMemoryBudget(
                memory_context=memory_context if memory_context.strip() else "",
                memory_chars_before=memory_chars_before,
                short_turns_before=short_memory.turn_count,
                short_turns_after=len(kept_old_turns) + int(bool(short_memory.last_turn_context)),
                last_short_turn_chars=len(short_memory.last_turn_context),
                long_memory_chars_before=len(long_term_context),
                long_memory_chars_after=len(long_term_context),
                compression_used=False,
            )

        compressed_memory = await self._compress_memory_context(
            old_short_context,
            long_term_context,
            model,
        )
        compressed_memory = self._bounded_compressed_memory(
            user_input,
            short_memory.last_turn_context,
            compressed_memory,
        )
        short_term_context = self._short_term_context([short_memory.last_turn_context])
        memory_context = self._memory_context(
            short_term_context,
            self._compressed_memory_context(compressed_memory),
        )
        return _PromptMemoryBudget(
            memory_context=memory_context if memory_context.strip() else "",
            memory_chars_before=memory_chars_before,
            short_turns_before=short_memory.turn_count,
            short_turns_after=int(bool(short_memory.last_turn_context)),
            last_short_turn_chars=len(short_memory.last_turn_context),
            long_memory_chars_before=len(long_term_context),
            long_memory_chars_after=len(compressed_memory),
            compression_used=True,
        )

    def _kept_old_short_turns(
        self,
        user_input: str,
        old_turn_contexts: list[str],
        last_turn_context: str,
        long_term_context: str,
    ) -> list[str]:
        """Keep old short-term turns from newest to oldest within the remaining budget."""

        kept_reversed: list[str] = []
        for turn_context in reversed(old_turn_contexts):
            candidate = [turn_context, *reversed(kept_reversed), last_turn_context]
            memory_context = self._memory_context(
                self._short_term_context(candidate),
                long_term_context,
            )
            if self._fits_prompt(user_input, memory_context):
                kept_reversed.append(turn_context)
        return list(reversed(kept_reversed))

    async def _compress_memory_context(
        self,
        old_short_context: str,
        long_term_context: str,
        model: Any,
    ) -> str:
        """Compress full long memory plus old short memory using the rewrite model."""

        source = self._memory_context(old_short_context, long_term_context)
        if not source.strip():
            return ""
        try:
            response = await model.ainvoke(
                [
                    SystemMessage(content=self._compression_system_prompt()),
                    HumanMessage(content=self._compression_human_prompt(source)),
                ]
            )
        except Exception as exc:  # noqa: BLE001
            raise _MemoryCompressionFailedError from exc
        compressed = self._message_content(response)
        if not compressed.strip():
            raise _MemoryCompressionFailedError
        return compressed

    def _bounded_compressed_memory(
        self,
        user_input: str,
        last_turn_context: str,
        compressed_memory: str,
    ) -> str:
        """Trim only compressed memory when protected input and last turn need the budget."""

        short_context = self._short_term_context([last_turn_context])
        compressed_header = _COMPRESSED_MEMORY_PREFIX
        baseline = self._memory_context(short_context, compressed_header)
        remaining = self._config.context_window - self._prompt_length(user_input, baseline)
        if remaining <= 0 or len(compressed_memory) <= remaining:
            return compressed_memory if remaining > 0 else ""
        return compressed_memory[:remaining]

    def _fits_prompt(self, user_input: str, memory_context: str) -> bool:
        """Return whether the prompt fits the configured character window.

        Uses :meth:`_prompt_length` so the greedy budgeting loop can measure many
        candidate memory contexts without re-rendering the full prompt scaffold each
        time, while preserving the exact length the rendered scaffold would have.
        """

        return self._prompt_length(user_input, memory_context) <= self._config.context_window

    def _prompt_length(self, user_input: str, memory_context: str) -> int:
        """Return the rendered scaffold length without re-rendering the template.

        The scaffold embeds ``memory_context`` (or ``"无"`` when empty) verbatim, so the
        total length equals a fixed per-input overhead plus the embedded section length.
        The overhead is computed once per ``user_input`` and cached, which removes the
        O(n) full-template renders previously incurred while trimming old short turns.
        """

        memory_section = memory_context or "无"
        if self._prompt_overhead_input != user_input:
            placeholder = "\x00"
            rendered = self._prompt_scaffold(user_input, placeholder)
            self._prompt_overhead_input = user_input
            self._prompt_overhead_chars = len(rendered) - len(placeholder)
        return self._prompt_overhead_chars + len(memory_section)

    def _old_short_term_context(self, old_turn_contexts: list[str]) -> str:
        """Render old short-term turns as the compression input short-memory section."""

        return self._short_term_context(old_turn_contexts)

    def _short_term_context(self, turn_contexts: list[str]) -> str:
        """Render already formatted short-term turn snippets into one section."""

        contexts = [context for context in turn_contexts if context.strip()]
        if not contexts:
            return ""
        return "\n\n".join([SHORT_TERM_MEMORY_SYSTEM_PREFIX, *contexts])

    def _compressed_memory_context(self, compressed_memory: str) -> str:
        """Label compressed memory so rewrite can treat it as read-only reference text."""

        if not compressed_memory.strip():
            return ""
        return _COMPRESSED_MEMORY_PREFIX + compressed_memory

    def _prompt_scaffold(self, user_input: str, memory_context: str) -> str:
        """Return centralized query rewrite human prompt text for legacy callers."""

        return render_query_rewrite_prompt(user_input, memory_context).text

    def _compression_system_prompt(self) -> str:
        """Return centralized query rewrite compression system prompt text."""

        return render_query_rewrite_memory_compression_system_prompt().text

    def _compression_human_prompt(self, memory_context: str) -> str:
        """Return centralized query rewrite compression human prompt text."""

        return render_query_rewrite_memory_compression_human_prompt(memory_context).text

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
        """Render message content into plain text for query rewriting."""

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

    def _validated_state_update(self, user_input: str, rewritten_query: str) -> dict[str, Any]:
        """Return the model rewrite unless conservative drift checks require fallback."""

        if not rewritten_query.strip():
            return self._state_update(user_input, "empty_output")
        if self._should_fallback_for_low_overlap(user_input, rewritten_query):
            logger.warning(
                "agent.graph.query_rewrite.fallback_low_overlap "
                "original_input=%s rewritten_query=%s",
                user_input,
                rewritten_query,
            )
            return self._state_update(user_input, "low_overlap")
        return self._state_update(rewritten_query, "")

    def _state_update(self, query: str, fallback_reason: str) -> dict[str, Any]:
        """Return the query rewrite state payload with an explicit fallback reason."""

        return {
            QUERY_REWRITE_STATE_KEY: query,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: fallback_reason,
        }

    def _memory_route_mode(self, state: dict[str, Any]) -> str:
        """Return the upstream memory route mode when the gate has produced one."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return ""
        return str(route.get("mode", "")).strip()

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
        """Return Chinese overlap tokens, using bigrams to avoid common single-char matches."""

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

    def _system_prompt(self) -> str:
        """Return centralized rewrite system prompt text for legacy callers."""

        return render_query_rewrite_system_prompt().text

    def _parse_clarification_request(self, rewritten_query: str) -> dict[str, Any] | None:
        """Return a clarification request encoded as JSON, or None for normal rewrites."""

        try:
            parsed = json.loads(rewritten_query)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(parsed, dict):
            return None
        action = str(parsed.get("action", "")).strip().lower()
        if action != QUERY_REWRITE_CLARIFY_ACTION:
            return None
        return normalize_clarification_request(
            question=parsed.get("question"),
            options=parsed.get("options"),
            source="query_rewrite",
            reason=str(parsed.get("reason", "clarify")).strip() or "clarify",
        )

    def _clarification_state_update(
        self,
        user_input: str,
        clarification: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a clarification update instead of forcing an unsafe rewrite."""

        return {
            QUERY_REWRITE_STATE_KEY: user_input,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "clarify",
            CLARIFICATION_REQUEST_STATE_KEY: clarification,
        }
