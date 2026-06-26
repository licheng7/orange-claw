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
            model_route = self._normalize_model_route(await self._classify_with_model(user_input))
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
        return self._state_update("full_recall", "fallback_default_full_recall", 0.0)

    def _deterministic_route(
        self,
        user_input: str,
    ) -> tuple[MemoryRouteMode, str, float] | None:
        """Return a rule-based route when the input has an obvious memory need."""

        compact = re.sub(r"\s+", "", user_input.strip().lower())
        if not compact:
            return ("fast_path", "empty_input", 1.0)
        if compact in _REWRITE_ONLY_INPUTS or (
            len(compact) <= 24 and any(marker in compact for marker in _REWRITE_ONLY_MARKERS)
        ):
            return ("rewrite_only", "reference_marker", 0.9)
        if any(marker in compact for marker in _FULL_RECALL_MARKERS):
            return ("full_recall", "history_marker", 0.95)
        if compact in _SOCIAL_INPUTS:
            return ("fast_path", "social_short_input", 0.95)
        if self._is_self_contained_fast_path(compact):
            return ("fast_path", "self_contained_simple_request", 0.75)
        if self._is_scheduler_fast_path(compact):
            return ("fast_path", "scheduler_without_history", 0.75)
        return None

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
            max_retries=0,
        )
        return self._model

    def _truncate_user_input(self, user_input: str) -> str:
        """Limit classifier input by the configured character context window."""

        if len(user_input) <= self._config.context_window:
            return user_input
        return user_input[: self._config.context_window]

    def _normalize_model_route(self, content: str) -> dict[str, dict[str, Any]] | None:
        """Parse and validate model JSON, returning None when fallback should decide.

        A valid non-clarify mode whose confidence is below ``min_route_confidence`` is
        upgraded to ``clarify`` (when ``clarify_on_low_confidence`` is enabled) so an
        uncertain route asks the user instead of silently committing to a guess.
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
        if mode == "clarify":
            return self._state_update(
                mode,
                reason,
                confidence,
                question=parsed.get("question"),
                options=parsed.get("options"),
            )
        if self._should_clarify_low_confidence(mode, confidence):
            return self._state_update(
                "clarify",
                f"low_confidence_{mode}",
                confidence,
            )
        return self._state_update(mode, reason, confidence)

    def _should_clarify_low_confidence(self, mode: str, confidence: float) -> bool:
        """Return whether a confident-enough mode should be downgraded to clarify."""

        if not self._config.clarify_on_low_confidence:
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
