"""Compose graph context into one structured system message."""

import copy
import json
import logging
import re
from typing import Any

from orange_agent.attachments import ATTACHMENT_CONTEXT_STATE_KEY
from orange_agent.config import MessageContextComposeNodeConfig
from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
)
from orange_agent.graph.nodes.current_task_contract import CURRENT_TASK_CONTRACT_STATE_KEY
from orange_agent.graph.nodes.intent_memory_recall import INTENT_MEMORY_RECALL_STATE_KEY
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.long_term_memory_load import (
    USER_LONG_TERM_MEMORY_STATE_KEY,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.message_context_compose.renderers import (
    ALL_RENDERERS,
    ComposeContext,
)
from orange_agent.graph.nodes.message_context_compose.renderers.intent_recall_renderer import (
    render_recall_section_body,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionResult,
)
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
)
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.user_resident_memory import (
    RESIDENT_EXPLICIT_MEMORIES_STATE_KEY,
    RESIDENT_LONG_TERM_RULES_STATE_KEY,
    RESIDENT_RECENT_INTERESTS_STATE_KEY,
    RESIDENT_USER_IDENTITY_STATE_KEY,
    RESIDENT_USER_PREFERENCES_STATE_KEY,
    SYSTEM_CONSTRAINTS_STATE_KEY,
    merge_resident_long_term_memory,
    render_system_constraint_message,
)
from orange_agent.memory_compression import estimate_tokens
from orange_agent.pseudo_tool_text import strip_pseudo_tool_calls_from_text

MESSAGE_CONTEXT_STATE_KEY = "message_context_result"

logger = logging.getLogger("orange_agent")

_TEXT_SUMMARY_CHAR_LIMIT = 240
_DEDUP_MIN_FINGERPRINT_CHARS = 4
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
_FAILURE_QUERY_MARKERS = (
    "失败",
    "报错",
    "错误",
    "异常",
    "超时",
    "timeout",
    "timedout",
)
_ATTACHMENT_FAILURE_NOISE_MARKERS = (
    "附件解析失败",
    "附件解析超时",
    "解析失败",
    "解析超时",
    "模型调用超时",
    "requesttimedout",
    "timedout",
)
_ATTACHMENT_NOISE_TARGET_MARKERS = (
    "附件",
    "文档",
    "文件",
    "attachment",
    "upload",
)
_STABLE_LONG_TERM_SECTIONS = {
    "user_identity",
    "user_preferences",
    "explicit_memories",
    "long_term_rules",
}
_ROUTE_MODE_FULL_RECALL = "full_recall"
_ROUTE_CONTEXT_SECTION_KEYS: dict[str, frozenset[str]] = {
    "fast_path": frozenset(
        {"user_long_term_memory_stable", "attachment_parse_result"}
    ),
    "rewrite_only": frozenset(
        {
            "short_term_memory_summary",
            "user_long_term_memory_stable",
            "query_rewrite",
            "attachment_parse_result",
        }
    ),
    "clarify": frozenset(),
}
_ROUTE_CONTEXT_JSON_KEYS: dict[str, frozenset[str]] = {
    "fast_path": frozenset(
        {
            "user_long_term_memory",
            "user_long_term_memory_metadata",
            "attachment_parse_result",
            "attachment_parse_complete",
        }
    ),
    "rewrite_only": frozenset(
        {
            "short_term_memory_summary",
            "user_long_term_memory",
            "user_long_term_memory_metadata",
            "query_rewrite",
            "attachment_parse_result",
            "attachment_parse_complete",
        }
    ),
    "clarify": frozenset(),
}
_ROUTE_CONTEXT_MODES = {
    _ROUTE_MODE_FULL_RECALL,
    *_ROUTE_CONTEXT_SECTION_KEYS,
}

_CONSUMED_CONTEXT_KEYS = (
    SHORT_TERM_MEMORY_STATE_KEY,
    USER_LONG_TERM_MEMORY_STATE_KEY,
    RESIDENT_USER_IDENTITY_STATE_KEY,
    RESIDENT_USER_PREFERENCES_STATE_KEY,
    RESIDENT_RECENT_INTERESTS_STATE_KEY,
    RESIDENT_EXPLICIT_MEMORIES_STATE_KEY,
    RESIDENT_LONG_TERM_RULES_STATE_KEY,
    SYSTEM_CONSTRAINTS_STATE_KEY,
    MEMORY_ROUTE_RESULT_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    ATTACHMENT_CONTEXT_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    INTENT_SPLIT_STATE_KEY,
    INTENT_MEMORY_RECALL_STATE_KEY,
    "extra_context",
)


class MessageContextComposeNode:
    """Inject graph-produced context as one JSON system message before user messages."""

    def __init__(self, config: MessageContextComposeNodeConfig) -> None:
        """Store node configuration for deterministic context composition.

        The mandatory system constraints are read per turn from graph state
        (``SYSTEM_CONSTRAINTS_STATE_KEY``, populated by the user resident memory node)
        and prepended as a highest-priority system message, independent of route mode,
        memory toggles, or context budget trimming.
        """

        self._config = config

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return messages with composed context while logging the input used for assembly."""

        self._log_input_state_if_enabled(state)
        if self._render_mode(state) == "json":
            return await self._call_json(state)
        return await self._call_sections(state)

    def _render_mode(self, state: dict[str, Any]) -> str:
        """Return the active render mode, defaulting to natural language."""

        mode = getattr(self._config, "render_mode", "natural_language")
        return "json" if mode == "json" else "natural_language"

    async def _call_sections(self, state: dict[str, Any]) -> dict[str, Any]:
        """Compose context as layered natural-language sections (default path)."""

        sections = self._collect_sections(state)
        sections = self._filter_sections_by_route(state, sections)
        sections = self._apply_budget(sections)
        sections = self._dedupe_recall_after_budget(sections)
        context_view = self._context_view(sections)
        if self._debug_enabled(state):
            self._log_section_estimates(state, context_view)
            logger.info(
                "agent.graph.message_context_compose.用户input撰写后内容 "
                "session_id=%s user_id=%s 内容=%s",
                state.get("session_id"),
                state.get("user_id"),
                self._user_input_after_rewrite_for_log(state),
            )
        messages = self._assemble_messages(
            state.get("messages"),
            sections,
            self._state_constraints(state),
            self._state_task_contract(state),
        )
        self._log_full_context_if_enabled(state, context_view, messages)
        self._log_final_size_if_over_budget(messages)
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
                bool(context_view),
            )
        return {
            "messages": messages,
            MESSAGE_CONTEXT_STATE_KEY: context_view,
            **self._cleared_context_update(),
        }

    async def _call_json(self, state: dict[str, Any]) -> dict[str, Any]:
        """Compose context as one legacy JSON system message (fallback path)."""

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
        messages = self._messages_with_context(
            state.get("messages"),
            context,
            self._state_constraints(state),
            self._state_task_contract(state),
        )
        self._log_full_context_if_enabled(state, context, messages)
        self._log_final_size_if_over_budget(messages)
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

    def _collect_sections(self, state: dict[str, Any]) -> list[SectionResult]:
        """Run every renderer and gather the sections they contribute this turn."""

        current_user_input = self._latest_user_input(state)
        ctx = ComposeContext(
            state=state,
            current_user_input=current_user_input,
            relevance_query=self._relevance_query(state, current_user_input),
            node=self,
        )
        results: list[SectionResult] = []
        for renderer in ALL_RENDERERS:
            results.extend(renderer.render(ctx))
        return results

    def _filter_sections_by_route(
        self,
        state: dict[str, Any],
        sections: list[SectionResult],
    ) -> list[SectionResult]:
        """Drop renderer sections that are not allowed by the selected route mode.

        ``fast_path`` keeps only stable long-term profile facts plus parsed
        attachment text (when present), so ordinary replies can still respect durable
        user identity/preferences without being steered by stale history or recall.
        ``rewrite_only`` also keeps the rewrite and short-term summary needed to
        resolve local references, while ``full_recall`` keeps all sections.
        """

        allowed = self._route_allowed_section_keys(state)
        if allowed is None:
            return sections
        kept = [section for section in sections if section.key in allowed]
        self._log_route_context_gate(state, [section.key for section in sections], allowed)
        return kept

    def _route_allowed_section_keys(
        self,
        state: dict[str, Any],
    ) -> frozenset[str] | None:
        """Return allowed natural-language section keys for the route, or None for all."""

        route_mode = self._route_mode(state)
        if route_mode == _ROUTE_MODE_FULL_RECALL:
            return None
        return _ROUTE_CONTEXT_SECTION_KEYS.get(route_mode, frozenset())

    def _route_mode(self, state: dict[str, Any]) -> str:
        """Return a validated route mode, falling back to full recall for safety."""

        explicit = state.get("_graph_route_mode")
        if isinstance(explicit, str) and explicit.strip():
            mode = explicit.strip()
            return mode if mode in _ROUTE_CONTEXT_MODES else _ROUTE_MODE_FULL_RECALL
        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if isinstance(route, dict):
            mode = str(route.get("mode") or "").strip()
            if mode:
                return mode if mode in _ROUTE_CONTEXT_MODES else _ROUTE_MODE_FULL_RECALL
        return _ROUTE_MODE_FULL_RECALL

    def _log_route_context_gate(
        self,
        state: dict[str, Any],
        section_keys: list[str],
        allowed: frozenset[str],
    ) -> None:
        """Log which sections were removed by route-based context isolation."""

        removed = [key for key in section_keys if key not in allowed]
        if not removed:
            return
        logger.info(
            "agent.graph.message_context_compose.route_context_gate "
            "session_id=%s user_id=%s route_mode=%s removed_sections=%s",
            state.get("session_id"),
            state.get("user_id"),
            self._route_mode(state),
            removed,
        )

    def _apply_budget(self, sections: list[SectionResult]) -> list[SectionResult]:
        """Drop trimmable sections by ascending priority until within budget."""

        limit, measure, unit = self._section_budget()
        if self._sections_size(sections, measure) <= limit:
            return sections
        kept = list(sections)
        droppable = sorted(
            (s for s in sections if s.trimmable),
            key=lambda s: s.priority.value,
        )
        for section in droppable:
            if self._sections_size(kept, measure) <= limit:
                break
            kept = [s for s in kept if s is not section]
            self._log_section_trim(section, measure, unit, limit)
        return kept

    def _dedupe_recall_after_budget(self, sections: list[SectionResult]) -> list[SectionResult]:
        """Remove recall duplicates against sections that survived budget trimming."""

        recall_sections = [
            section for section in sections if section.key == "intent_memory_recall"
        ]
        if not recall_sections:
            return sections
        seen = self._seen_texts_from_kept_context(sections)
        if not seen:
            return sections
        deduped: list[SectionResult] = []
        for section in sections:
            if section.key != "intent_memory_recall":
                deduped.append(section)
                continue
            recalls = self._dedupe_recall_against_seen(section.metadata.get("raw"), seen)
            if self._is_empty(recalls):
                self._log_recall_dedupe(section)
                continue
            if recalls is section.metadata.get("raw"):
                deduped.append(section)
                continue
            deduped.append(
                SectionResult(
                    key=section.key,
                    title=section.title,
                    body=self._render_recall_section_body(section, recalls),
                    placement=section.placement,
                    priority=section.priority,
                    trimmable=section.trimmable,
                    metadata={**section.metadata, "raw": recalls},
                )
            )
        return deduped

    def _seen_texts_from_kept_context(self, sections: list[SectionResult]) -> set[str]:
        """Return normalized text fingerprints from non-recall sections kept in context."""

        seen: set[str] = set()
        for section in sections:
            if section.key == "intent_memory_recall":
                continue
            seen |= self._normalized_context_texts(section.metadata.get("raw", section.body))
        return seen

    def _dedupe_recall_against_seen(self, recalls: Any, seen: set[str]) -> list[Any]:
        """Drop recall results already present in the surviving context sections."""

        if not isinstance(recalls, list) or not seen:
            return recalls if isinstance(recalls, list) else []
        deduped: list[Any] = []
        for recall in recalls:
            if not isinstance(recall, dict):
                deduped.append(recall)
                continue
            results = recall.get("results")
            if not isinstance(results, list):
                deduped.append(recall)
                continue
            kept = [
                result
                for result in results
                if not self._result_text_seen(result, seen)
            ]
            if len(kept) == len(results):
                deduped.append(recall)
                continue
            if not kept:
                continue
            item = dict(recall)
            item["results"] = kept
            deduped.append(item)
        return deduped

    def _render_recall_section_body(self, section: SectionResult, recalls: list[Any]) -> str:
        """Render a recall section after post-budget duplicate removal."""

        advisory = section.body.startswith("（以下经验仅供参考")
        return render_recall_section_body(recalls, advisory=advisory)

    def _log_recall_dedupe(self, section: SectionResult) -> None:
        """Log when post-budget dedupe removes an entire recall section."""

        logger.info(
            "agent.graph.message_context_compose.召回去重 移除段=%s 原始条目数=%s",
            section.key,
            len(section.metadata.get("raw") or []),
        )

    def _section_budget(self) -> tuple[int, Any, str]:
        """Return the size limit, a text measure function, and a unit label."""

        token_limit = getattr(self._config, "context_token_limit", None)
        if isinstance(token_limit, int) and token_limit > 0:
            return token_limit, estimate_tokens, "tokens"
        char_limit = int(getattr(self._config, "context_char_limit", 12_000))
        return char_limit, len, "chars"

    def _sections_size(self, sections: list[SectionResult], measure: Any) -> int:
        """Return the measured size of all sections' rendered text combined."""

        return measure("\n\n".join(section.rendered() for section in sections))

    def _log_section_trim(
        self,
        section: SectionResult,
        measure: Any,
        unit: str,
        limit: int,
    ) -> None:
        """Record a trimmed section so dropped context stays observable."""

        logger.info(
            "agent.graph.message_context_compose.上下文裁剪 移除段=%s 估算%s=%s 上限=%s",
            section.key,
            unit,
            measure(section.rendered()),
            limit,
        )

    def _assemble_messages(
        self,
        raw_messages: Any,
        sections: list[SectionResult],
        constraints: str = "",
        task_contract: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Place system sections, task contract, and user sections into messages."""

        messages = list(raw_messages) if isinstance(raw_messages, list) else []
        system_sections = [s for s in sections if s.placement is SectionPlacement.SYSTEM]
        user_sections = [s for s in sections if s.placement is SectionPlacement.USER]
        if user_sections:
            user_index = self._last_user_message_index(messages)
            if user_index is None:
                # No user message to attach to: fall back to system to avoid loss.
                system_sections = [*system_sections, *user_sections]
            else:
                appended = "\n\n".join(section.rendered() for section in user_sections)
                messages[user_index] = self._message_with_appended_text(
                    messages[user_index], appended
                )
        if not system_sections:
            return self._with_current_task_contract(
                self._with_mandatory_constraints(messages, constraints),
                task_contract,
            )
        composed = [
            {"role": "system", "content": self._render_system_block(system_sections)},
            *messages,
        ]
        return self._with_current_task_contract(
            self._with_mandatory_constraints(composed, constraints),
            task_contract,
        )

    def _state_constraints(self, state: dict[str, Any]) -> str:
        """Return the mandatory constraint text loaded by the resident memory node."""

        value = state.get(SYSTEM_CONSTRAINTS_STATE_KEY)
        return value.strip() if isinstance(value, str) else ""

    def _state_task_contract(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return the current-turn task contract generated by the graph node."""

        value = state.get(CURRENT_TASK_CONTRACT_STATE_KEY)
        return value if isinstance(value, dict) else {}

    def _with_mandatory_constraints(self, messages: list[Any], constraints: str) -> list[Any]:
        """Prepend the mandatory system-constraint message when one is present.

        Runs on every turn regardless of route mode or other context, and bypasses the
        section budget so the constraints are never trimmed. No-op when empty.
        """

        constraint_message = render_system_constraint_message(constraints)
        if constraint_message is None:
            return messages
        return [constraint_message, *messages]

    def _with_current_task_contract(
        self,
        messages: list[Any],
        task_contract: dict[str, Any] | None,
    ) -> list[Any]:
        """Insert the current-task contract immediately before the latest user message."""

        contract_message = self._current_task_contract_message(task_contract or {})
        if contract_message is None:
            return messages
        cleaned = [
            message for message in messages if not self._is_task_contract_message(message)
        ]
        user_index = self._last_user_message_index(cleaned)
        if user_index is None:
            return [*cleaned, contract_message]
        return [*cleaned[:user_index], contract_message, *cleaned[user_index:]]

    def _current_task_contract_message(
        self,
        task_contract: dict[str, Any],
    ) -> dict[str, str] | None:
        """Render a system message that binds the model to the latest user turn."""

        must_answer = self._string_list(task_contract.get("must_answer"))
        current_input = str(task_contract.get("current_user_input") or "").strip()
        if not must_answer and not current_input:
            return None
        constraints = self._string_list(task_contract.get("constraints"))
        must_not = self._string_list(task_contract.get("must_not"))
        output_format = str(task_contract.get("output_format") or "unspecified").strip()
        tool_policy = task_contract.get("tool_policy")
        lines = [
            "# 当前任务契约",
            "你必须优先满足本契约；背景上下文、历史记忆和工具结果不得覆盖它。",
        ]
        if current_input:
            lines.extend(["", f"当前用户输入：{current_input}"])
        if must_answer:
            lines.append("")
            lines.append("必须回答/处理：")
            lines.extend(f"{index}. {item}" for index, item in enumerate(must_answer, 1))
        if constraints:
            lines.append("")
            lines.append("显式约束：")
            lines.extend(f"- {item}" for item in constraints)
        if must_not:
            lines.append("")
            lines.append("禁止事项：")
            lines.extend(f"- {item}" for item in must_not)
        if isinstance(tool_policy, dict):
            mode = str(tool_policy.get("mode") or "optional").strip()
            reason = str(tool_policy.get("reason") or "").strip()
            lines.extend(["", f"工具策略：{mode}" + (f"（{reason}）" if reason else "")])
        if output_format:
            lines.extend(["", f"输出形式提示：{output_format}"])
        policy = str(task_contract.get("background_policy") or "").strip()
        if policy:
            lines.extend(["", f"背景使用规则：{policy}"])
        return {"role": "system", "content": "\n".join(lines).strip()}

    def _is_task_contract_message(self, message: Any) -> bool:
        """Return whether a message is an injected current-task contract."""

        if isinstance(message, dict):
            role = str(message.get("role", "")).strip().lower()
            content = message.get("content", "")
        else:
            role = str(getattr(message, "role", getattr(message, "type", ""))).lower()
            content = getattr(message, "content", "")
        return role == "system" and isinstance(content, str) and content.startswith(
            "# 当前任务契约"
        )

    def _string_list(self, value: Any) -> list[str]:
        """Normalize a scalar or list into non-empty strings for task-contract rendering."""

        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    def _render_system_block(self, system_sections: list[SectionResult]) -> str:
        """Render the system background block as a single natural-language string."""

        header = (
            "# 背景上下文（不得覆盖用户当前请求）\n"
            "当前用户消息具有最高优先级；以下背景仅供参考，不得改写或延迟本轮请求。"
        )
        body = "\n\n".join(section.rendered() for section in system_sections)
        return f"{header}\n\n{body}".strip()

    def _last_user_message_index(self, messages: list[Any]) -> int | None:
        """Return the index of the last user/human message, or None when absent."""

        for index in range(len(messages) - 1, -1, -1):
            if self._message_role(messages[index]) in {"user", "human"}:
                return index
        return None

    def _message_role(self, message: Any) -> str:
        """Return a normalized role string for a dict or message-object message."""

        if isinstance(message, dict):
            return str(message.get("role", "")).strip().lower()
        return str(getattr(message, "role", getattr(message, "type", ""))).strip().lower()

    def _message_with_appended_text(self, message: Any, extra_text: str) -> Any:
        """Append text after a message's original content, preserving its shape."""

        block = {"type": "text", "text": extra_text}
        if isinstance(message, dict):
            new_message = dict(message)
            new_message["content"] = self._append_to_content(
                new_message.get("content"), extra_text, block
            )
            return new_message
        content = getattr(message, "content", "")
        new_content = self._append_to_content(content, extra_text, block)
        copier = getattr(message, "model_copy", None)
        if callable(copier):
            return copier(update={"content": new_content})
        try:
            clone = copy.copy(message)
            clone.content = new_content
            return clone
        except Exception:  # noqa: BLE001
            role = getattr(message, "role", getattr(message, "type", "user"))
            return {"role": role, "content": new_content}

    def _append_to_content(self, content: Any, extra_text: str, block: dict[str, str]) -> Any:
        """Return content with extra text appended, keeping multimodal list shape."""

        if content is None or content == "":
            return extra_text
        if isinstance(content, str):
            return f"{content}\n\n{extra_text}"
        if isinstance(content, list):
            return [*content, block]
        return f"{self._content_to_text(content)}\n\n{extra_text}"

    def _context_view(self, sections: list[SectionResult]) -> dict[str, Any]:
        """Return a key->value view for MESSAGE_CONTEXT_STATE_KEY back-fill/logging."""

        return {
            section.key: section.metadata.get("raw", section.body) for section in sections
        }

    def _log_section_estimates(self, state: dict[str, Any], context_view: dict[str, Any]) -> None:
        """Log per-section token estimates, mapping section keys to legacy buckets."""

        token_estimates = _section_token_estimates(context_view)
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

    def _debug_enabled(self, state: dict[str, Any]) -> bool:
        """Return whether verbose context composition diagnostics should be logged."""

        return bool(state.get("deepagents_event_debug"))

    def _full_context_log_enabled(self) -> bool:
        """Return whether this node should log the full composed memory payload."""

        return bool(getattr(self._config, "context_log_enabled", False))

    def _input_state_log_enabled(self) -> bool:
        """Return whether this node should log the complete input graph state."""

        return bool(getattr(self._config, "state_log_enabled", False))

    def _log_input_state_if_enabled(self, state: dict[str, Any]) -> None:
        """Log the complete state received by the context composition node."""

        if not self._input_state_log_enabled():
            return
        try:
            state_json = json.dumps(state, ensure_ascii=False, sort_keys=True, default=str)
            logger.info(
                "agent.graph.message_context_compose.入口完整State "
                "session_id=%s user_id=%s state_chars=%s state_json=%s",
                state.get("session_id"),
                state.get("user_id"),
                len(state_json),
                state_json,
            )
        except Exception:
            logger.exception("agent.graph.message_context_compose.入口State日志失败")

    def _log_full_context_if_enabled(
        self,
        state: dict[str, Any],
        context: dict[str, Any],
        messages: list[Any],
    ) -> None:
        """Log the full composed memory/context and final messages when configured."""

        if not self._full_context_log_enabled():
            return
        logger.info(
            "agent.graph.message_context_compose.完整记忆上下文 "
            "session_id=%s user_id=%s message_count=%s context_chars=%s "
            "context_json=%s messages_json=%s",
            state.get("session_id"),
            state.get("user_id"),
            len(messages),
            len(json.dumps(context, ensure_ascii=False, sort_keys=True, default=str)),
            json.dumps(context, ensure_ascii=False, sort_keys=True, default=str),
            json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str),
        )

    def _compose_context(self, state: dict[str, Any]) -> dict[str, Any]:
        """Build a bounded JSON context that cannot override the current user message."""

        context: dict[str, Any] = {}
        current_user_input = self._latest_user_input(state)
        relevance_query = self._relevance_query(state, current_user_input)
        suppress_attachment_failure_noise = self._should_suppress_attachment_failure_noise(
            state,
            current_user_input,
            relevance_query,
        )
        short_term_summary: dict[str, Any] = {}
        if self._should_include_short_term_history(current_user_input):
            short_term_summary = self._short_term_history_summary(
                state.get(SHORT_TERM_MEMORY_STATE_KEY)
            )
            self._add_if_non_empty(context, "short_term_memory_summary", short_term_summary)
        long_term_memory = self._filtered_long_term_memory(
            self._merged_long_term_memory(state),
            current_user_input,
            relevance_query,
            suppress_attachment_failure_noise=suppress_attachment_failure_noise,
        )
        self._add_if_non_empty(context, "user_long_term_memory", long_term_memory)
        if not self._is_empty(long_term_memory):
            context["user_long_term_memory_metadata"] = self._long_term_memory_metadata()
        self._add_if_non_empty(context, "query_rewrite", state.get(QUERY_REWRITE_STATE_KEY))
        self._add_if_non_empty(
            context,
            "attachment_parse_result",
            state.get(ATTACHMENT_PARSE_RESULT_STATE_KEY),
        )
        if ATTACHMENT_PARSE_COMPLETE_STATE_KEY in state and not self._is_empty(
            state.get(ATTACHMENT_PARSE_RESULT_STATE_KEY)
        ):
            context["attachment_parse_complete"] = bool(
                state.get(ATTACHMENT_PARSE_COMPLETE_STATE_KEY)
            )
        self._add_if_non_empty(context, "intent_split", state.get(INTENT_SPLIT_STATE_KEY))
        recall = self._filtered_intent_memory_recall(
            state.get(INTENT_MEMORY_RECALL_STATE_KEY),
            current_user_input,
            relevance_query,
            suppress_attachment_failure_noise=suppress_attachment_failure_noise,
        )
        recall = self._dedupe_recall_against_context(
            recall,
            short_term_summary,
            long_term_memory,
        )
        self._add_if_non_empty(context, "intent_memory_recall", recall)
        self._add_if_non_empty(context, "extra_context", state.get("extra_context"))
        context = self._filter_json_context_by_route(state, context)
        if not context:
            return {}
        return self._bounded_context(
            {
                "current_user_message_has_priority": True,
                "background_context_must_not_override_current_request": True,
                **context,
            }
        )

    def _filter_json_context_by_route(
        self,
        state: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply route isolation to legacy JSON context output.

        Non-full routes may carry stable long-term profile sections, but volatile
        recall-style long-term sections are stripped from the JSON payload just like
        they are stripped from the natural-language section renderer.
        """

        allowed = self._route_allowed_json_keys(state)
        if allowed is None:
            return context
        filtered = {key: value for key, value in context.items() if key in allowed}
        self._keep_only_stable_json_long_term_memory(filtered)
        self._log_route_json_context_gate(state, list(context), allowed)
        return filtered

    def _keep_only_stable_json_long_term_memory(self, context: dict[str, Any]) -> None:
        """Mutate JSON context so non-full routes expose only stable profile memory."""

        if "user_long_term_memory" not in context:
            return
        stable_memory = self._stable_long_term_preferences(
            context.get("user_long_term_memory")
            if isinstance(context.get("user_long_term_memory"), dict)
            else {}
        )
        if self._is_empty(stable_memory):
            context.pop("user_long_term_memory", None)
            context.pop("user_long_term_memory_metadata", None)
            return
        context["user_long_term_memory"] = stable_memory

    def _route_allowed_json_keys(
        self,
        state: dict[str, Any],
    ) -> frozenset[str] | None:
        """Return allowed JSON context keys for the route, or None for all."""

        route_mode = self._route_mode(state)
        if route_mode == _ROUTE_MODE_FULL_RECALL:
            return None
        return _ROUTE_CONTEXT_JSON_KEYS.get(route_mode, frozenset())

    def _log_route_json_context_gate(
        self,
        state: dict[str, Any],
        context_keys: list[str],
        allowed: frozenset[str],
    ) -> None:
        """Log JSON context keys removed by route-based context isolation."""

        removed = [key for key in context_keys if key not in allowed]
        if not removed:
            return
        logger.info(
            "agent.graph.message_context_compose.route_json_context_gate "
            "session_id=%s user_id=%s route_mode=%s removed_keys=%s",
            state.get("session_id"),
            state.get("user_id"),
            self._route_mode(state),
            removed,
        )

    def _relevance_query(self, state: dict[str, Any], current_user_input: str) -> str:
        """Return the query text used for relevance filtering.

        Prefers the rewritten query (``query_rewrite_result``) so long-term memory
        and recall filtering use the same expanded wording the rewrite node produced;
        falls back to the latest raw user input when no usable rewrite exists.
        """

        rewritten_query = state.get(QUERY_REWRITE_STATE_KEY)
        if isinstance(rewritten_query, str) and rewritten_query.strip():
            return rewritten_query.strip()
        return current_user_input

    def _messages_with_context(
        self,
        raw_messages: Any,
        context: dict[str, Any],
        constraints: str = "",
        task_contract: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Prepend JSON context and insert the current-task contract when available."""

        messages = list(raw_messages) if isinstance(raw_messages, list) else []
        if not context:
            return self._with_current_task_contract(
                self._with_mandatory_constraints(messages, constraints),
                task_contract,
            )
        composed = [
            {
                "role": "system",
                "content": json.dumps(context, ensure_ascii=False),
            },
            *messages,
        ]
        return self._with_current_task_contract(
            self._with_mandatory_constraints(composed, constraints),
            task_contract,
        )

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
            "internal_key_namespace": "/memories/",
            "workspace_access": "none",
            "description": (
                "MongoDB-backed memory context keyed under /memories/, not local "
                "orange_workspace file content."
            ),
        }

    def _should_include_short_term_history(self, current_user_input: str) -> bool:
        """Return whether short history summaries may be injected for this turn.

        Short-term history is suppressed only for social/meta input (greetings,
        thanks) that carries no topic. Correction input ("不对，应该是X") deliberately
        keeps short history, because the user is referring back to the previous turns.
        """

        if not bool(getattr(self._config, "include_short_term_history", False)):
            return False
        return not self._is_social_input(current_user_input)

    def _is_social_input(self, current_user_input: str) -> bool:
        """Return whether the input is social/meta chatter with no topic to carry.

        Empty input, an exact greeting/ack word, or a short praise/thanks phrase.
        Used to suppress short-term history and experience recall (but not to gate
        correction input, which is handled separately).
        """

        compact = re.sub(r"\s+", "", current_user_input.strip().lower())
        if not compact:
            return True
        if compact in _SOCIAL_OR_META_INPUTS:
            return True
        return len(compact) <= 24 and any(marker in compact for marker in _SOCIAL_OR_META_MARKERS)

    def _is_correction_input(self, current_user_input: str) -> bool:
        """Return whether the input is a short explicit correction ("不对，应该是X").

        Correction keeps short-term history and recall (it references prior turns)
        but still downgrades non-stable long-term memory to avoid stale topic carryover.
        """

        compact = re.sub(r"\s+", "", current_user_input.strip().lower())
        return len(compact) <= 40 and any(marker in compact for marker in _CORRECTION_MARKERS)

    def _is_social_or_correction_input(self, current_user_input: str) -> bool:
        """Return whether the input is social or correction.

        Used to gate non-stable long-term memory downgrade, where both social and
        correction inputs should avoid pulling in stale background topics.
        """

        return self._is_social_input(current_user_input) or self._is_correction_input(
            current_user_input
        )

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
                if key == "agent_message":
                    text = strip_pseudo_tool_calls_from_text(text).strip()
                if text:
                    summary[key] = self._truncate_text(text, _TEXT_SUMMARY_CHAR_LIMIT)
            if summary:
                summaries.append(summary)
        return summaries

    def _merged_long_term_memory(self, state: dict[str, Any]) -> dict[str, Any]:
        """Fuse always-resident document fields with route-gated recall memory.

        The resident documents (loaded every turn into distinct state fields) and the
        recall memory produced by ``long_term_memory_load`` are kept separate in state and
        merged here, at assembly time. Same-named sections concatenate with the resident
        entries first, so durable identity/preferences/explicit/rules appear even on fast_path
        turns that skip recall, while recall adds profile topics,
        compressed memories, and experience lessons when present.
        """

        return merge_resident_long_term_memory(
            state.get(USER_LONG_TERM_MEMORY_STATE_KEY),
            state,
        )

    def _filtered_long_term_memory(
        self,
        memory: Any,
        current_user_input: str,
        relevance_query: str,
        *,
        suppress_attachment_failure_noise: bool = False,
    ) -> dict[str, Any]:
        """Return stable long-term memory sections relevant enough for background context.

        Social/correction inputs still gate on the raw user input, while lexical
        relevance for non-stable sections is computed against ``relevance_query``
        (the rewritten query when available) and keeps a configurable fallback of
        the most recent items so semantically-related entries are not silently dropped.
        Current attachment turns can suppress stale attachment-failure memories so they
        do not override a fresh summarize/analyze request.
        """

        if not isinstance(memory, dict):
            return {}
        if self._is_social_or_correction_input(current_user_input):
            return self._filter_attachment_failure_memory(
                self._stable_long_term_preferences(memory),
                suppress=suppress_attachment_failure_noise,
            )
        query_tokens = self._query_tokens(relevance_query)
        filtered: dict[str, Any] = {}
        for section, value in memory.items():
            if section in _STABLE_LONG_TERM_SECTIONS:
                stable_value = self._filter_attachment_failure_memory(
                    value,
                    suppress=suppress_attachment_failure_noise,
                )
                self._add_if_non_empty(filtered, str(section), stable_value)
                continue
            relevant_items = self._relevant_memory_items(value, query_tokens)
            relevant_items = self._filter_attachment_failure_memory(
                relevant_items,
                suppress=suppress_attachment_failure_noise,
            )
            self._add_if_non_empty(filtered, str(section), relevant_items)
        return filtered

    def _stable_long_term_preferences(self, memory: dict[str, Any]) -> dict[str, Any]:
        """Return only durable preference-style memory for social or correction inputs."""

        filtered: dict[str, Any] = {}
        for section in _STABLE_LONG_TERM_SECTIONS:
            self._add_if_non_empty(filtered, section, memory.get(section))
        return filtered

    def _relevant_memory_items(self, value: Any, query_tokens: set[str]) -> Any:
        """Return memory items with lexical overlap, with a recent-items fallback.

        When no item lexically overlaps the query, keep up to
        ``long_term_relevance_fallback_count`` most recent items so semantically
        relevant but differently-worded entries are not lost to literal matching.
        """

        if not isinstance(value, list):
            return value if self._value_has_token_overlap(value, query_tokens) else []
        if not query_tokens:
            return self._recent_fallback_items(value)
        overlapping = [item for item in value if self._value_has_token_overlap(item, query_tokens)]
        if overlapping:
            return overlapping
        return self._recent_fallback_items(value)

    def _recent_fallback_items(self, value: list[Any]) -> list[Any]:
        """Return the most recent items as a relevance fallback, bounded by config."""

        fallback_count = max(0, int(getattr(self._config, "long_term_relevance_fallback_count", 0)))
        if fallback_count <= 0 or not value:
            return []
        return list(value[-fallback_count:])

    def _filtered_intent_memory_recall(
        self,
        recalls: Any,
        current_user_input: str,
        relevance_query: str,
        *,
        suppress_attachment_failure_noise: bool = False,
    ) -> list[Any]:
        """Return recall results only when they overlap the current user request.

        Gates social input (which carries no topic) on the raw user input; correction
        input keeps recall since it references prior turns. Overlap is measured against
        ``relevance_query`` (the rewritten query when available). Current attachment
        turns can drop stale generic attachment-failure results unless the user asks
        about failure/error causes.
        """

        if not isinstance(recalls, list) or self._is_social_input(current_user_input):
            return []
        query_tokens = self._query_tokens(relevance_query)
        if not query_tokens:
            return []
        filtered: list[Any] = []
        for recall in recalls:
            if not isinstance(recall, dict):
                continue
            if self._value_has_token_overlap(recall.get("sub_intent"), query_tokens):
                item = self._recall_without_attachment_failure_noise(
                    recall,
                    suppress=suppress_attachment_failure_noise,
                )
                if item:
                    filtered.append(item)
                continue
            results = recall.get("results")
            relevant_results = [
                result
                for result in results
                if self._value_has_token_overlap(result, query_tokens)
            ] if isinstance(results, list) else []
            relevant_results = self._filter_attachment_failure_memory(
                relevant_results,
                suppress=suppress_attachment_failure_noise,
            )
            if relevant_results:
                item = dict(recall)
                item["results"] = relevant_results
                filtered.append(item)
        return filtered

    def _should_suppress_attachment_failure_noise(
        self,
        state: dict[str, Any],
        current_user_input: str,
        relevance_query: str,
    ) -> bool:
        """Return whether stale attachment-failure memory should be hidden this turn."""

        if not self._has_current_attachment(state):
            return False
        return not self._asks_failure_reason(current_user_input, relevance_query)

    def _has_current_attachment(self, state: dict[str, Any]) -> bool:
        """Return whether this graph turn carries attachment metadata or parse output."""

        attachment = state.get(ATTACHMENT_CONTEXT_STATE_KEY)
        if isinstance(attachment, dict) and bool(attachment):
            return True
        parse_result = state.get(ATTACHMENT_PARSE_RESULT_STATE_KEY)
        return isinstance(parse_result, list) and bool(parse_result)

    def _asks_failure_reason(self, current_user_input: str, relevance_query: str) -> bool:
        """Return whether the user explicitly asks about failures, errors, or timeouts."""

        combined = self._normalized_text(f"{current_user_input} {relevance_query}")
        return any(marker in combined for marker in _FAILURE_QUERY_MARKERS)

    def _filter_attachment_failure_memory(self, value: Any, *, suppress: bool) -> Any:
        """Remove stale attachment-failure items from lists when suppression is active."""

        if not suppress:
            return value
        if isinstance(value, list):
            return [
                item
                for item in value
                if not self._is_attachment_failure_noise(item)
            ]
        if self._is_attachment_failure_noise(value):
            return [] if not isinstance(value, dict) else {}
        return value

    def _recall_without_attachment_failure_noise(
        self,
        recall: dict[str, Any],
        *,
        suppress: bool,
    ) -> dict[str, Any] | None:
        """Return a recall payload with stale attachment-failure results removed."""

        if not suppress:
            return recall
        results = recall.get("results")
        if isinstance(results, list):
            kept = self._filter_attachment_failure_memory(results, suppress=True)
            if kept:
                item = dict(recall)
                item["results"] = kept
                return item
            return None
        if self._is_attachment_failure_noise(recall.get("sub_intent")):
            return None
        return recall

    def _is_attachment_failure_noise(self, value: Any) -> bool:
        """Return whether a memory item is generic stale attachment-failure context."""

        compact = self._normalized_text(self._context_value_text(value))
        if not compact:
            return False
        has_failure_noise = any(
            marker in compact for marker in _ATTACHMENT_FAILURE_NOISE_MARKERS
        )
        has_attachment_target = any(
            marker in compact for marker in _ATTACHMENT_NOISE_TARGET_MARKERS
        )
        return has_failure_noise and has_attachment_target

    def _dedupe_recall_against_context(
        self,
        recalls: list[Any],
        short_term_summary: dict[str, Any],
        long_term_memory: dict[str, Any],
    ) -> list[Any]:
        """Drop recall results whose text already appears in higher-priority context.

        The same fact may surface in the short-term summary or long-term memory and
        again in intent recall with a different source label. To avoid presenting it
        twice, this removes recall results whose normalized text is already present in
        those two authoritative blocks. Recalls that lose all results are dropped, while
        recalls matched only by ``sub_intent`` (no per-result text) are kept untouched.
        """

        if not recalls:
            return recalls
        seen = self._normalized_context_texts(short_term_summary)
        seen |= self._normalized_context_texts(long_term_memory)
        if not seen:
            return recalls
        deduped: list[Any] = []
        for recall in recalls:
            if not isinstance(recall, dict):
                deduped.append(recall)
                continue
            results = recall.get("results")
            if not isinstance(results, list):
                deduped.append(recall)
                continue
            kept = [
                result
                for result in results
                if not self._result_text_seen(result, seen)
            ]
            if len(kept) == len(results):
                deduped.append(recall)
                continue
            if not kept:
                continue
            item = dict(recall)
            item["results"] = kept
            deduped.append(item)
        return deduped

    def _normalized_context_texts(self, block: Any) -> set[str]:
        """Return normalized leaf-text fingerprints for every item in a context block."""

        fingerprints: set[str] = set()
        self._collect_normalized_texts(block, fingerprints)
        return fingerprints

    def _result_text_seen(self, result: Any, seen: set[str]) -> bool:
        """Return whether a recall result shares any leaf-text fingerprint already seen.

        A recall result is treated as a duplicate when any of its non-empty leaf
        strings (e.g. the ``text`` field) matches text already present in the
        short-term summary or long-term memory blocks.
        """

        result_texts = self._normalized_context_texts(result)
        if not result_texts:
            return False
        return bool(result_texts & seen)

    def _collect_normalized_texts(self, value: Any, fingerprints: set[str]) -> None:
        """Recursively gather normalized non-empty string fingerprints from nested values.

        Only fingerprints of at least ``_DEDUP_MIN_FINGERPRINT_CHARS`` characters are
        kept so short enum-like labels (e.g. ``"fact"``) do not cause false-positive
        deduplication of substantive recall text.
        """

        if isinstance(value, str):
            normalized = self._normalized_text(value)
            if len(normalized) >= _DEDUP_MIN_FINGERPRINT_CHARS:
                fingerprints.add(normalized)
            return
        if isinstance(value, dict):
            for item in value.values():
                self._collect_normalized_texts(item, fingerprints)
            return
        if isinstance(value, list | tuple | set):
            for item in value:
                self._collect_normalized_texts(item, fingerprints)

    def _normalized_text(self, text: str) -> str:
        """Return a whitespace- and case-normalized fingerprint for text comparison."""

        return re.sub(r"\s+", "", text).strip().lower()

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
        """Trim optional bulky sections until the system context fits the configured cap.

        Uses a token budget (``context_token_limit``) when configured, otherwise falls
        back to the character cap (``context_char_limit``). Each removed section is logged
        so silent truncation is not mistaken for full coverage. Returns the trimmed context.
        """

        limit, measure, unit = self._context_budget()
        if measure(context) <= limit:
            return context
        bounded = dict(context)
        for key in ("extra_context", "intent_memory_recall", "short_term_memory_summary"):
            if key in bounded and measure(bounded) > limit:
                removed = bounded.pop(key, None)
                self._log_context_trim(key, removed, measure, unit, limit)
        if measure(bounded) > limit:
            removed = bounded.pop("user_long_term_memory", None)
            bounded.pop("user_long_term_memory_metadata", None)
            self._log_context_trim("user_long_term_memory", removed, measure, unit, limit)
        return bounded

    def _context_budget(self) -> tuple[int, Any, str]:
        """Return the active size limit, its measure function, and a unit label.

        Prefers ``context_token_limit`` with ``estimate_tokens`` when set; otherwise
        uses the character cap so existing deployments keep deterministic behavior.
        """

        token_limit = getattr(self._config, "context_token_limit", None)
        if isinstance(token_limit, int) and token_limit > 0:
            return token_limit, self._context_token_count, "tokens"
        char_limit = int(getattr(self._config, "context_char_limit", 12_000))
        return char_limit, self._context_char_count, "chars"

    def _log_final_size_if_over_budget(self, messages: list[Any]) -> None:
        """Warn when protected context still leaves the final message payload over budget."""

        limit, measure, unit = self._message_budget()
        size = measure(messages)
        if size <= limit:
            return
        logger.warning(
            "agent.graph.message_context_compose.最终消息超出预算 估算%s=%s 上限=%s "
            "消息数=%s",
            unit,
            size,
            limit,
            len(messages),
        )

    def _message_budget(self) -> tuple[int, Any, str]:
        """Return the configured final-message size budget and measure function."""

        token_limit = getattr(self._config, "context_token_limit", None)
        if isinstance(token_limit, int) and token_limit > 0:
            return token_limit, _estimate_messages_tokens, "tokens"
        char_limit = int(getattr(self._config, "context_char_limit", 12_000))
        return char_limit, _messages_char_count, "chars"

    def _log_context_trim(
        self,
        section: str,
        removed: Any,
        measure: Any,
        unit: str,
        limit: int,
    ) -> None:
        """Record a context-size trim so dropped sections are observable in logs."""

        if removed is None:
            return
        logger.info(
            "agent.graph.message_context_compose.上下文裁剪 移除段=%s 估算%s=%s 上限=%s",
            section,
            unit,
            measure({section: removed}),
            limit,
        )

    def _context_char_count(self, context: dict[str, Any]) -> int:
        """Return the rendered JSON character count used for context size limiting."""

        return len(json.dumps(context, ensure_ascii=False, sort_keys=True, default=str))

    def _context_token_count(self, context: dict[str, Any]) -> int:
        """Return the estimated token count of the rendered JSON context."""

        return estimate_tokens(
            json.dumps(context, ensure_ascii=False, sort_keys=True, default=str)
        )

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
            RESIDENT_USER_IDENTITY_STATE_KEY: [],
            RESIDENT_USER_PREFERENCES_STATE_KEY: [],
            RESIDENT_RECENT_INTERESTS_STATE_KEY: [],
            RESIDENT_EXPLICIT_MEMORIES_STATE_KEY: [],
            RESIDENT_LONG_TERM_RULES_STATE_KEY: [],
            SYSTEM_CONSTRAINTS_STATE_KEY: "",
            QUERY_REWRITE_STATE_KEY: None,
            QUERY_REWRITE_FALLBACK_REASON_STATE_KEY: "",
            ATTACHMENT_CONTEXT_STATE_KEY: None,
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
            MEMORY_ROUTE_RESULT_STATE_KEY: None,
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
        "attachment_parse_result",
        "attachment_parse_complete",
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


# Maps section-view keys (including split long-term keys) into the legacy debug
# log buckets so the pre-assembly token log keeps its field names.
_SECTION_LOG_BUCKETS = {
    "short_term_memory_summary": "short_term_memory_summary",
    "user_long_term_memory": "user_long_term_memory",
    "user_long_term_memory_stable": "user_long_term_memory",
    "user_long_term_memory_relevant": "user_long_term_memory",
    "query_rewrite": "query_rewrite",
    "intent_split": "intent_split",
    "intent_memory_recall": "intent_memory_recall",
    "extra_context": "extra_context",
}


def _section_token_estimates(context_view: dict[str, Any]) -> dict[str, int]:
    """Aggregate section-view token estimates into the legacy debug buckets."""

    buckets = {
        "short_term_memory_summary": 0,
        "user_long_term_memory": 0,
        "query_rewrite": 0,
        "intent_split": 0,
        "intent_memory_recall": 0,
        "extra_context": 0,
    }
    for key, value in context_view.items():
        bucket = _SECTION_LOG_BUCKETS.get(key)
        if bucket is None:
            continue
        buckets[bucket] += _estimate_context_value_tokens(value)
    return buckets


def _estimate_messages_tokens(messages: list[Any]) -> int:
    """Estimate tokens for the final message list using role/content-only rendering."""

    return estimate_tokens("\n".join(_message_text(message) for message in messages))


def _messages_char_count(messages: list[Any]) -> int:
    """Return final message character count using the same stable rendering as tokens."""

    return len("\n".join(_message_text(message) for message in messages))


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
