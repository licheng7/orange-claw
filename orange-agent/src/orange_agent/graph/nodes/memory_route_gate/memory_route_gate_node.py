"""Classify whether the current turn needs memory recall flow work."""

import json
import logging
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import MemoryRouteGateNodeConfig
from orange_agent.graph.clarification import (
    CLARIFICATION_REQUEST_STATE_KEY,
    normalize_clarification_request,
)
from orange_agent.prompts.graph_nodes import render_memory_route_gate_system_prompt
from orange_agent.workspace import is_explicit_workspace_write_request

logger = logging.getLogger("orange_agent")

MemoryRouteMode = Literal["fast_path", "rewrite_only", "full_recall", "clarify"]

MEMORY_ROUTE_RESULT_STATE_KEY = "memory_route_result"
MEMORY_ROUTE_MODES: set[str] = {"fast_path", "rewrite_only", "full_recall", "clarify"}

_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_FULL_RECALL_MARKERS = (
    "之前",
    "上次",
    "刚才",
    "历史",
    "记得",
    "记忆",
    "经验",
    "教训",
    "复盘",
    "为什么又",
    "为什么总是",
    "很多次",
    "按以前",
    "我的偏好",
    "偏好",
    "查历史",
    "读取记忆",
    "以前",
)
_REWRITE_ONLY_INPUTS = {
    "继续",
    "它呢",
    "这个呢",
    "那个呢",
    "上一轮",
    "上一个呢",
    "刚才那个",
    "之前的",
    "刚才的",
}
_REWRITE_ONLY_MARKERS = (
    "继续",
    "它呢",
    "这个呢",
    "那个呢",
    "上一轮那个",
    "上一个",
    "刚才那个",
)
_SOCIAL_INPUTS = {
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
}
_SOCIAL_MARKERS = (
    "你好",
    "您好",
    "嗨",
    "hello",
    "hi",
    "hey",
    "谢谢",
    "感谢",
    "多谢",
    "辛苦了",
    "夸",
    "厉害",
    "棒",
    "不错",
    "太好了",
    "好耶",
    "哈哈",
    "hhh",
    "emmm",
    "啊",
    "吧",
)
_SELF_CONTAINED_MARKERS = (
    "翻译",
    "计算",
    "格式化",
    "转换",
    "生成",
    "写一段",
    "写个",
    "解释这段",
)
_SCHEDULER_MARKERS = (
    "提醒我",
    "定时",
    "日程",
    "闹钟",
    "明天",
    "今晚",
    "下周",
)
_IDENTITY_MARKERS = (
    "你叫什么名字",
    "你是谁",
    "你以后就叫",
    "你就叫",
    "你不是叫",
    "你的名字",
)
_USER_ADDRESS_MARKERS = (
    "你该叫我什么",
    "你应该叫我什么",
    "你要叫我什么",
    "怎么称呼我",
    "该怎么称呼我",
    "应该怎么称呼我",
    "你叫我什么",
    "我的称呼",
    "我的名字",
    "我的昵称",
    "我叫什么",
    "我是谁",
)
_TASK_MARKERS = (
    "帮我",
    "请帮",
    "分析",
    "处理",
    "翻译",
    "总结",
    "写",
    "生成",
    "计算",
    "解释",
    "看看",
    "帮忙",
)


class MemoryRouteGateNode:
    """Choose fast, rewrite-only, full recall, or clarification for memory flow."""

    def __init__(
        self,
        config: MemoryRouteGateNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store route gate configuration and optional injected classifier model."""

        self._config = config
        self._model = model

    async def __call__(self, state: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Return the configured route decision for the latest user input."""

        user_input = self._latest_user_input(state)
        if not user_input:
            return self._state_update("fast_path", "empty_input", 1.0)
        forced_route = self._forced_route()
        if forced_route is not None:
            return forced_route

        if not self._config.is_model_configured():
            logger.warning(
                "agent.graph.memory_route_gate.skipped_unconfigured address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
            )
            return self._fallback_route(user_input)
        try:
            model_route = self._normalize_model_route(
                state,
                await self._classify_with_model(user_input),
                user_input,
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.memory_route_gate.failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._fallback_route(user_input)
        if model_route is not None:
            return model_route
        return self._fallback_route(user_input)

    def _forced_route(self) -> dict[str, dict[str, Any]] | None:
        """Return a configured forced route, or None when auto routing should decide."""

        if self._config.deep_reasoning_mode is True:
            return self._state_update("full_recall", "forced_deep_reasoning", 1.0)
        if self._config.deep_reasoning_mode is False:
            return self._state_update("fast_path", "forced_fast_path", 1.0)
        return None

    def _fallback_route(self, user_input: str) -> dict[str, dict[str, Any]]:
        """Return the deterministic fallback route after model routing is unavailable."""

        deterministic = self._deterministic_route(user_input)
        if deterministic is not None:
            mode, reason, confidence = deterministic
            return self._state_update(mode, f"fallback_{reason}", confidence)
        return self._state_update("fast_path", "fallback_default_fast_path", 0.0)

    def _deterministic_route(
        self,
        user_input: str,
    ) -> tuple[MemoryRouteMode, str, float] | None:
        """Return a rule-based route when the input has an obvious memory need."""

        compact = re.sub(r"\s+", "", user_input.strip().lower())
        if not compact:
            return ("fast_path", "empty_input", 1.0)
        if is_explicit_workspace_write_request(user_input):
            return ("fast_path", "orange_workspace_write_request", 0.95)
        if self._is_identity_reference_input(compact):
            return ("full_recall", "identity_reference", 0.95)
        if compact in _REWRITE_ONLY_INPUTS or (
            len(compact) <= 24 and any(marker in compact for marker in _REWRITE_ONLY_MARKERS)
        ):
            return ("rewrite_only", "reference_marker", 0.9)
        if any(marker in compact for marker in _FULL_RECALL_MARKERS):
            return ("full_recall", "history_marker", 0.95)
        if self._is_social_or_chitchat_input(compact):
            return ("fast_path", "social_short_input", 0.95)
        if self._is_self_contained_fast_path(compact):
            return ("fast_path", "self_contained_simple_request", 0.75)
        if self._is_scheduler_fast_path(compact):
            return ("fast_path", "scheduler_without_history", 0.75)
        return ("fast_path", "default_fast_path", 0.0)

    def _is_identity_reference_input(self, compact_input: str) -> bool:
        """Return whether the turn is about assistant identity or user address."""

        return any(marker in compact_input for marker in _IDENTITY_MARKERS) or any(
            marker in compact_input for marker in _USER_ADDRESS_MARKERS
        )

    def _is_social_or_chitchat_input(self, compact_input: str) -> bool:
        """Return whether the turn is a greeting, praise, or lightweight chat."""

        if compact_input in _SOCIAL_INPUTS:
            return True
        if len(compact_input) > 32:
            return False
        if any(marker in compact_input for marker in _TASK_MARKERS):
            return False
        if any(marker in compact_input for marker in _SOCIAL_MARKERS):
            return True
        return compact_input.endswith(("呢", "呀", "啊", "吧"))

    def _is_self_contained_fast_path(self, compact_input: str) -> bool:
        """Return whether a simple request can skip rewrite, split, and recall."""

        if len(compact_input) > 80:
            return False
        return any(marker in compact_input for marker in _SELF_CONTAINED_MARKERS)

    def _is_scheduler_fast_path(self, compact_input: str) -> bool:
        """Return whether scheduler wording lacks explicit history or memory markers."""

        if not any(marker in compact_input for marker in _SCHEDULER_MARKERS):
            return False
        return not any(marker in compact_input for marker in _FULL_RECALL_MARKERS)

    async def _classify_with_model(self, user_input: str) -> str:
        """Ask the configured model for a strict JSON route classification."""

        response = await self._get_model().ainvoke(
            [
                SystemMessage(content=self._system_prompt()),
                HumanMessage(content=self._truncate_user_input(user_input)),
            ]
        )
        return self._message_content(response)

    def _get_model(self) -> Any:
        """Return the classifier model, constructing the OpenAI-compatible client lazily."""

        if self._model is not None:
            return self._model
        self._model = ChatOpenAI(
            model=self._config.model,
            api_key=self._config.api_key,
            base_url=self._config.url,
            streaming=False,
            use_responses_api=False,
            timeout=self._config.model_timeout_seconds,
            max_retries=self._config.model_max_retries,
        )
        return self._model

    def _truncate_user_input(self, user_input: str) -> str:
        """Limit classifier input by the configured character context window."""

        if len(user_input) <= self._config.context_window:
            return user_input
        return user_input[: self._config.context_window]

    def _normalize_model_route(
        self,
        state: dict[str, Any],
        content: str,
        user_input: str,
    ) -> dict[str, dict[str, Any]] | None:
        """Parse and validate model JSON, returning None when fallback should decide.

        A valid non-clarify mode whose confidence is below ``min_route_confidence`` can
        be downgraded to ``fast_path`` when ``low_confidence_fast_path`` is enabled. Low
        route confidence only means the classifier is unsure about memory flow, not that
        the user's request is ambiguous enough to interrupt.
    """

        try:
            parsed = json.loads(self._extract_json_payload(content))
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        mode = str(parsed.get("mode", "")).strip()
        if mode not in MEMORY_ROUTE_MODES:
            return None
        reason = str(parsed.get("reason", "model_classified")).strip() or "model_classified"
        confidence = self._normalized_confidence(parsed.get("confidence"))
        guarded_route = self._route_guard_for_input(user_input)
        if guarded_route is not None:
            guarded_mode, guarded_reason = guarded_route
            if guarded_mode == "full_recall" and mode in {"fast_path", "rewrite_only", "clarify"}:
                return self._state_update(guarded_mode, guarded_reason, confidence)
            if guarded_mode == "rewrite_only" and mode in {"fast_path", "clarify"}:
                return self._state_update(guarded_mode, guarded_reason, confidence)
            if guarded_mode == "fast_path" and mode == "clarify":
                return self._state_update(guarded_mode, guarded_reason, confidence)
        if mode == "clarify":
            if self._has_attachment_context(state):
                logger.info(
                    (
                        "agent.graph.memory_route_gate.attachment_clarify_suppressed "
                        "trace_id=%s session_id=%s user_id=%s reason=%s attachment_present=%s"
                    ),
                    state.get("trace_id", ""),
                    state.get("session_id", ""),
                    state.get("user_id", ""),
                    reason,
                    True,
                )
                return self._state_update(
                    "fast_path",
                    "attachment_present_clarify_guard",
                    confidence,
                )
            if self._is_social_or_chitchat_input(user_input):
                return self._state_update("fast_path", "social_short_input", confidence)
            if self._is_self_contained_fast_path(re.sub(r"\s+", "", user_input.strip().lower())):
                return self._state_update("fast_path", "self_contained_simple_request", confidence)
            if self._is_scheduler_fast_path(re.sub(r"\s+", "", user_input.strip().lower())):
                return self._state_update("fast_path", "scheduler_without_history", confidence)
            return self._state_update(
                mode,
                reason,
                confidence,
                question=parsed.get("question"),
                options=parsed.get("options"),
            )
        if self._should_use_low_confidence_fast_path(mode, confidence):
            return self._state_update(
                "fast_path",
                f"low_confidence_fast_path_from_{mode}",
                confidence,
            )
        return self._state_update(mode, reason, confidence)

    def _has_attachment_context(self, state: dict[str, Any]) -> bool:
        """Return whether the current turn carries non-empty attachment context."""

        attachment_context = state.get("attachment_context")
        return isinstance(attachment_context, dict) and bool(attachment_context)

    def _should_use_low_confidence_fast_path(self, mode: str, confidence: float) -> bool:
        """Return whether low-confidence model routing should take the fast path."""

        if not self._config.low_confidence_fast_path:
            return False
        return confidence < self._config.min_route_confidence

    def _extract_json_payload(self, content: str) -> str:
        """Return the JSON substring from a raw model response, stripping code fences."""

        text = content.strip()
        fenced = _JSON_FENCE_PATTERN.search(text)
        if fenced:
            return fenced.group(1).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return text

    def _normalized_confidence(self, value: Any) -> float:
        """Return a confidence float in the inclusive 0 to 1 range."""

        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0
        return min(1.0, max(0.0, confidence))

    def _route_guard_for_input(self, user_input: str) -> tuple[MemoryRouteMode, str] | None:
        """Return a deterministic guard route for the current user input, if any."""

        compact = re.sub(r"\s+", "", user_input.strip().lower())
        if not compact:
            return None
        if is_explicit_workspace_write_request(user_input):
            return ("fast_path", "orange_workspace_write_request_guard")
        if self._is_identity_reference_input(compact):
            return ("full_recall", "identity_reference_guard")
        if compact in _REWRITE_ONLY_INPUTS or (
            len(compact) <= 24 and any(marker in compact for marker in _REWRITE_ONLY_MARKERS)
        ):
            return ("rewrite_only", "reference_marker_guard")
        if any(marker in compact for marker in _FULL_RECALL_MARKERS):
            return ("full_recall", "history_marker_guard")
        if self._is_social_or_chitchat_input(compact):
            return ("fast_path", "social_short_input")
        if self._is_self_contained_fast_path(compact):
            return ("fast_path", "self_contained_simple_request")
        if self._is_scheduler_fast_path(compact):
            return ("fast_path", "scheduler_without_history")
        return None

    def _state_update(
        self,
        mode: MemoryRouteMode,
        reason: str,
        confidence: float,
        *,
        question: Any = None,
        options: Any = None,
    ) -> dict[str, dict[str, Any]]:
        """Return the graph state update for one route decision and optional ask."""

        update = {
            MEMORY_ROUTE_RESULT_STATE_KEY: {
                "mode": mode,
                "reason": reason,
                "confidence": confidence,
            }
        }
        if mode == "clarify":
            clarification = normalize_clarification_request(
                question=question,
                options=options,
                source="memory_route_gate",
                reason=reason,
            )
            update[MEMORY_ROUTE_RESULT_STATE_KEY].update(
                {
                    "question": clarification["question"],
                    "options": clarification["options"],
                }
            )
            update[CLARIFICATION_REQUEST_STATE_KEY] = clarification
        return update

    def _message_content(self, message: Any) -> str:
        """Extract text content from a chat model response object."""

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
        return str(content).strip()

    def _latest_user_input(self, state: dict[str, Any]) -> str:
        """Return the latest user message text from LangGraph messages state."""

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
        """Render message content into plain text for routing rules."""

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
        """Return centralized memory route gate system prompt text for legacy callers."""

        return render_memory_route_gate_system_prompt().text
