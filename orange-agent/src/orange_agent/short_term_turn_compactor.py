"""Pre-queue compaction for individual short-term memory turns."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.llm_tasks import LlmTaskContext, LlmTaskOptions, LlmTaskRunner
from orange_agent.memory_compression import _build_chat_model, estimate_tokens
from orange_agent.prompts.memory import render_short_term_turn_compaction_prompt
from orange_agent.short_term_memory import ShortTermTurn, ToolCallSummary, truncate_tool_output

logger = logging.getLogger("orange_agent")

SHORT_TERM_TRUNCATION_MARKER = "[short-term memory truncated]"


@dataclass(frozen=True)
class TurnCompactionResult:
    """A bounded turn plus diagnostics for structured memory enqueue logs."""

    turn: ShortTermTurn
    original_tokens: int
    tool_compacted_tokens: int
    final_tokens: int
    stage: str
    used_llm: bool
    used_fallback: bool


class ShortTermTurnCompactor:
    """Prepare one completed turn so it fits the short-term Redis queue budget."""

    def __init__(self, *, config: AgentConfig, chat_model: Any | None = None) -> None:
        """Store compaction settings and an optional injected chat model for tests."""

        self._config = config
        self._chat_model = chat_model

    async def compact_for_queue(self, turn: ShortTermTurn) -> TurnCompactionResult:
        """Return a schema-compatible turn that never exceeds the configured token budget."""

        original_tokens = self.estimate_turn_tokens(turn)
        tool_compacted_turn = self._compact_tool_outputs(turn)
        tool_tokens = self.estimate_turn_tokens(tool_compacted_turn)
        limit = self._token_limit
        if tool_tokens <= limit:
            return TurnCompactionResult(
                turn=tool_compacted_turn,
                original_tokens=original_tokens,
                tool_compacted_tokens=tool_tokens,
                final_tokens=tool_tokens,
                stage="tool_outputs" if tool_tokens != original_tokens else "none",
                used_llm=False,
                used_fallback=False,
            )

        llm_turn = await self._llm_compacted_turn(tool_compacted_turn)
        if llm_turn is not None:
            llm_tokens = self.estimate_turn_tokens(llm_turn)
            if llm_tokens <= limit:
                return TurnCompactionResult(
                    turn=llm_turn,
                    original_tokens=original_tokens,
                    tool_compacted_tokens=tool_tokens,
                    final_tokens=llm_tokens,
                    stage="llm",
                    used_llm=True,
                    used_fallback=False,
                )
            fallback_turn = self._truncate_turn(llm_turn)
            return TurnCompactionResult(
                turn=fallback_turn,
                original_tokens=original_tokens,
                tool_compacted_tokens=tool_tokens,
                final_tokens=self.estimate_turn_tokens(fallback_turn),
                stage="fallback_after_llm",
                used_llm=True,
                used_fallback=True,
            )

        fallback_turn = self._truncate_turn(tool_compacted_turn)
        return TurnCompactionResult(
            turn=fallback_turn,
            original_tokens=original_tokens,
            tool_compacted_tokens=tool_tokens,
            final_tokens=self.estimate_turn_tokens(fallback_turn),
            stage="fallback",
            used_llm=False,
            used_fallback=True,
        )

    def estimate_turn_tokens(self, turn: ShortTermTurn) -> int:
        """Estimate tokens across user text, assistant text, and tool call summaries."""

        return estimate_tokens(_turn_token_text(turn))

    def _compact_tool_outputs(self, turn: ShortTermTurn) -> ShortTermTurn:
        """Reapply configured tool output bounds before the turn enters Redis."""

        short_term = self._config.memory.short_term
        tool_calls = [
            {
                "name": str(tool_call.get("name", "")),
                "input": str(tool_call.get("input", "")),
                "output": truncate_tool_output(
                    tool_call.get("output", ""),
                    short_term.tool_output_line_limit,
                    short_term.tool_output_char_limit,
                ),
            }
            for tool_call in turn.tool_calls
        ]
        return _replace_turn(turn, tool_calls=tool_calls)

    async def _llm_compacted_turn(self, turn: ShortTermTurn) -> ShortTermTurn | None:
        """Ask the memory chat model to summarize one oversized turn into the same schema."""

        result = await LlmTaskRunner(self._chat_model_for_compaction()).ainvoke_json(
            prompt=_turn_compaction_prompt(turn),
            options=LlmTaskOptions(
                name="short_term_compaction",
                timeout_seconds=15,
                retry_attempts=1,
                repair_json=True,
            ),
            context=LlmTaskContext(user_id=turn.user_id, session_id=turn.session_id),
            validator=lambda parsed: _turn_from_llm_payload(turn, parsed),
            fallback=lambda exc: None,
        )
        compacted = result.value
        if compacted is not None:
            if self.estimate_turn_tokens(compacted) <= 0:
                logger.warning(
                    "agent.memory.short_term.turn_compaction.llm_failed "
                    "session_id=%s user_id=%s turn_id=%s error_type=%s error=%s",
                    turn.session_id,
                    turn.user_id,
                    turn.turn_id,
                    "ValueError",
                    "Compacted turn must contain estimable content.",
                )
                return None
            return compacted
        logger.warning(
            "agent.memory.short_term.turn_compaction.llm_failed "
            "session_id=%s user_id=%s turn_id=%s error_type=%s",
            turn.session_id,
            turn.user_id,
            turn.turn_id,
            result.error_type or "",
        )
        return None

    def _chat_model_for_compaction(self) -> Any:
        """Return the cached OpenAI-compatible memory chat model."""

        if self._chat_model is None:
            self._chat_model = _build_chat_model(self._config)
        return self._chat_model

    def _truncate_turn(self, turn: ShortTermTurn) -> ShortTermTurn:
        """Deterministically shrink turn fields to fit the configured token budget."""

        candidate = _replace_turn(turn)
        while self.estimate_turn_tokens(candidate) > self._token_limit:
            next_candidate = self._truncate_largest_field(candidate)
            if next_candidate == candidate:
                break
            candidate = next_candidate
        return candidate

    def _truncate_largest_field(self, turn: ShortTermTurn) -> ShortTermTurn:
        """Trim the largest textual field by half while preserving schema and identifiers."""

        fields: list[tuple[int, str, int | None]] = [
            (len(turn.user_message), "user_message", None),
            (len(turn.agent_message), "agent_message", None),
        ]
        for index, tool_call in enumerate(turn.tool_calls):
            fields.append((len(str(tool_call.get("output", ""))), "tool_output", index))
        length, field_name, index = max(fields, key=lambda item: item[0])
        if length <= len(SHORT_TERM_TRUNCATION_MARKER) + 8:
            return turn
        target_chars = max(len(SHORT_TERM_TRUNCATION_MARKER) + 8, length // 2)
        if field_name == "user_message":
            return _replace_turn(
                turn,
                user_message=_truncate_text_with_marker(turn.user_message, target_chars),
            )
        if field_name == "agent_message":
            return _replace_turn(
                turn,
                agent_message=_truncate_text_with_marker(turn.agent_message, target_chars),
            )
        tool_calls = [dict(tool_call) for tool_call in turn.tool_calls]
        if index is not None:
            tool_calls[index]["output"] = _truncate_text_with_marker(
                str(tool_calls[index].get("output", "")),
                target_chars,
            )
        return _replace_turn(turn, tool_calls=tool_calls)

    @property
    def _token_limit(self) -> int:
        """Return the configured approximate per-turn token limit."""

        return self._config.memory.short_term.single_turn_token_limit


def _turn_token_text(turn: ShortTermTurn) -> str:
    """Render the token-estimated fields without volatile identifiers."""

    parts = [
        "User:",
        turn.user_message,
        "Assistant:",
        turn.agent_message,
    ]
    for tool_call in turn.tool_calls:
        parts.extend(
            [
                "Tool:",
                str(tool_call.get("name", "")),
                "Input:",
                str(tool_call.get("input", "")),
                "Output:",
                str(tool_call.get("output", "")),
            ]
        )
    return "\n".join(parts)


def _turn_compaction_prompt(turn: ShortTermTurn) -> str:
    """Return centralized short-term turn compaction prompt text for legacy callers."""

    payload = {
        "user_message": turn.user_message,
        "agent_message": turn.agent_message,
        "tool_calls": [dict(tool_call) for tool_call in turn.tool_calls],
    }
    return render_short_term_turn_compaction_prompt(payload).text


def _turn_from_llm_payload(original: ShortTermTurn, payload: dict[str, Any]) -> ShortTermTurn:
    """Normalize an LLM compaction payload back into the short-term turn schema."""

    user_message = _non_empty(payload.get("user_message"), original.user_message)
    agent_message = _non_empty(payload.get("agent_message"), original.agent_message)
    tool_calls = _normalize_llm_tool_calls(payload.get("tool_calls"), original.tool_calls)
    return _replace_turn(
        original,
        user_message=user_message,
        agent_message=agent_message,
        tool_calls=tool_calls,
    )


def _normalize_llm_tool_calls(value: Any, fallback: list[ToolCallSummary]) -> list[ToolCallSummary]:
    """Normalize model-produced tool calls and fall back when the shape is invalid."""

    if not isinstance(value, list):
        return [dict(tool_call) for tool_call in fallback]
    normalized: list[ToolCallSummary] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "name": str(item.get("name", "")),
                "input": str(item.get("input", "")),
                "output": str(item.get("output", "")),
            }
        )
    return normalized


def _non_empty(value: Any, fallback: str) -> str:
    """Return stripped model text, falling back when the value is empty or non-text."""

    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback


def _replace_turn(
    turn: ShortTermTurn,
    *,
    user_message: str | None = None,
    agent_message: str | None = None,
    tool_calls: list[ToolCallSummary] | None = None,
) -> ShortTermTurn:
    """Return a copy of a turn with selected text fields replaced."""

    return ShortTermTurn(
        turn_id=turn.turn_id,
        session_id=turn.session_id,
        user_id=turn.user_id,
        user_message=turn.user_message if user_message is None else user_message,
        agent_message=turn.agent_message if agent_message is None else agent_message,
        tool_calls=list(turn.tool_calls if tool_calls is None else tool_calls),
        source=turn.source,
        created_at=turn.created_at,
    )


def _truncate_text_with_marker(value: str, max_chars: int) -> str:
    """Keep head and tail text around a visible short-term truncation marker."""

    if max_chars <= len(SHORT_TERM_TRUNCATION_MARKER):
        return SHORT_TERM_TRUNCATION_MARKER[:max_chars]
    marker = f"\n{SHORT_TERM_TRUNCATION_MARKER}\n"
    if max_chars <= len(marker):
        return SHORT_TERM_TRUNCATION_MARKER[:max_chars]
    remaining = max_chars - len(marker)
    head = remaining // 2
    tail = remaining - head
    return value[:head] + marker + (value[-tail:] if tail else "")
