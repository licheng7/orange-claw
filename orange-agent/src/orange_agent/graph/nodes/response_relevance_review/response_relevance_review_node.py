"""LLM-backed DeepAgents response relevance review node."""

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import ResponseRelevanceReviewNodeConfig
from orange_agent.graph.nodes.current_task_contract import CURRENT_TASK_CONTRACT_STATE_KEY
from orange_agent.prompts.graph_nodes import (
    render_response_relevance_review_system_prompt,
    render_response_relevance_review_user_prompt,
)

logger = logging.getLogger("orange_agent")

RESPONSE_RELEVANCE_REVIEW_STATE_KEY = "response_relevance_review_result"

_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ResponseRelevanceReviewResult:
    """Structured response relevance review decision."""

    relevance_score: float
    passed: bool
    reason: str
    suggestions: list[str]
    covered_requirements: list[str] | None = None
    missing_requirements: list[str] | None = None
    fail_open: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable state payload for graph runtime decisions."""

        return {
            "relevance_score": self.relevance_score,
            "passed": self.passed,
            "reason": self.reason,
            "suggestions": list(self.suggestions),
            "covered_requirements": list(self.covered_requirements or []),
            "missing_requirements": list(self.missing_requirements or []),
            "fail_open": self.fail_open,
        }


class ResponseRelevanceReviewNode:
    """Review whether a candidate DeepAgents answer directly addresses the user."""

    def __init__(
        self,
        config: ResponseRelevanceReviewNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store node configuration and defer review model construction."""

        self._config = config
        self._model = model

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Review graph-state candidate text and return a state update.

        This entry point is used by the non-streaming graph. Missing candidate text,
        disabled configuration, model failures, timeouts, and malformed model JSON all
        fail open so the user receives the latest DeepAgents response instead of being
        blocked behind the review node.
        """

        result = await self.review(
            user_input=self._latest_user_input(state),
            response_text=str(state.get("_last_deepagents_response") or ""),
            task_contract=self._task_contract(state),
        )
        return {RESPONSE_RELEVANCE_REVIEW_STATE_KEY: result.to_dict()}

    async def review(
        self,
        *,
        user_input: str,
        response_text: str,
        task_contract: dict[str, Any] | None = None,
    ) -> ResponseRelevanceReviewResult:
        """Return a structured relevance decision for one candidate answer."""

        if not self.should_review() or not user_input.strip() or not response_text.strip():
            return self._passed_result(reason="review disabled or empty input")
        try:
            return await self._review_with_retry(user_input, response_text, task_contract or {})
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.response_relevance_review.fail_open address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._passed_result(reason="review failed open", fail_open=True)

    def should_review(self) -> bool:
        """Return whether the node is enabled and fully configured for LLM review."""

        return self._config.enabled and self._config.is_model_configured()

    async def _review_with_retry(
        self,
        user_input: str,
        response_text: str,
        task_contract: dict[str, Any],
    ) -> ResponseRelevanceReviewResult:
        """Run the review model with per-attempt timeout and parse the decision."""

        attempts = max(1, int(self._config.review_retry_attempts) + 1)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return await asyncio.wait_for(
                    self._review_response(user_input, response_text, task_contract),
                    timeout=self._config.review_timeout_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(
                    "agent.graph.response_relevance_review.attempt_failed attempt=%s/%s "
                    "address=%s model=%s",
                    attempt,
                    attempts,
                    self._config.address or "",
                    self._config.model or "",
                    exc_info=exc,
                )
        if last_error is not None:
            raise last_error
        raise RuntimeError("response relevance review did not execute")

    async def _review_response(
        self,
        user_input: str,
        response_text: str,
        task_contract: dict[str, Any],
    ) -> ResponseRelevanceReviewResult:
        """Ask the configured review model to score one candidate response."""

        model = self._get_model()
        response = await model.ainvoke(
            [
                SystemMessage(content=render_response_relevance_review_system_prompt().text),
                HumanMessage(
                    content=render_response_relevance_review_user_prompt(
                        user_input=self._truncate_text(user_input),
                        response_text=self._truncate_text(response_text),
                        task_contract=self._truncate_contract(task_contract),
                    ).text
                ),
            ]
        )
        result = self._parse_review_response(self._message_content(response))
        return self._thresholded_result(result)

    def _get_model(self) -> Any:
        """Return the review model, creating the OpenAI-compatible client once."""

        if self._model is not None:
            return self._model
        self._model = ChatOpenAI(
            model=self._config.model,
            api_key=self._config.api_key,
            base_url=self._config.url,
            streaming=False,
            use_responses_api=False,
            timeout=self._config.review_timeout_seconds,
            max_retries=0,
        )
        return self._model

    def _truncate_text(self, value: str) -> str:
        """Limit prompt sections by the configured character-based context window."""

        if len(value) <= self._config.context_window:
            return value
        return value[: self._config.context_window]

    def _truncate_contract(self, value: dict[str, Any]) -> dict[str, Any]:
        """Limit task-contract text fields before sending them to the review model."""

        if not value:
            return {}
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        if len(encoded) <= self._config.context_window:
            return value
        truncated = dict(value)
        for key in ("current_user_input", "primary_goal", "background_policy"):
            if isinstance(truncated.get(key), str):
                truncated[key] = self._truncate_text(str(truncated[key]))
        for key in ("must_answer", "constraints"):
            if isinstance(truncated.get(key), list):
                truncated[key] = [
                    self._truncate_text(str(item)) for item in truncated[key][:8]
                ]
        return truncated

    def _parse_review_response(self, content: str) -> ResponseRelevanceReviewResult:
        """Parse raw review JSON, tolerating fences and surrounding prose."""

        parsed = json.loads(self._extract_json_payload(content))
        if not isinstance(parsed, dict):
            raise ValueError("Response relevance review JSON must be an object.")
        score = parsed.get("relevance_score")
        if not isinstance(score, int | float):
            raise ValueError("Response relevance review requires numeric relevance_score.")
        passed = parsed.get("passed")
        if not isinstance(passed, bool):
            raise ValueError("Response relevance review requires boolean passed.")
        reason = str(parsed.get("reason") or "").strip()
        raw_suggestions = parsed.get("suggestions")
        suggestions = (
            [str(item).strip() for item in raw_suggestions if str(item).strip()]
            if isinstance(raw_suggestions, list)
            else []
        )
        covered_requirements = self._optional_string_list(parsed.get("covered_requirements"))
        missing_requirements = self._optional_string_list(parsed.get("missing_requirements"))
        normalized_score = min(1.0, max(0.0, float(score)))
        return ResponseRelevanceReviewResult(
            relevance_score=normalized_score,
            passed=passed,
            reason=reason,
            suggestions=suggestions[:3],
            covered_requirements=covered_requirements,
            missing_requirements=missing_requirements,
        )

    def _thresholded_result(
        self,
        result: ResponseRelevanceReviewResult,
    ) -> ResponseRelevanceReviewResult:
        """Apply the local relevance threshold to the model-provided pass flag."""

        passed = (
            result.passed
            and result.relevance_score >= self._config.min_relevance_score
            and not result.missing_requirements
        )
        return ResponseRelevanceReviewResult(
            relevance_score=result.relevance_score,
            passed=passed,
            reason=result.reason,
            suggestions=result.suggestions,
            covered_requirements=result.covered_requirements,
            missing_requirements=result.missing_requirements,
            fail_open=result.fail_open,
        )

    def _optional_string_list(self, value: Any) -> list[str]:
        """Return a clean string list for optional review coverage fields."""

        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _extract_json_payload(self, content: str) -> str:
        """Return the JSON object substring from a raw model response."""

        text = content.strip()
        fenced = _JSON_FENCE_PATTERN.search(text)
        if fenced:
            return fenced.group(1).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        return text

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
        """Return the latest user message text from a graph state."""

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
                return self._content_to_text(content)
        return ""

    def _content_to_text(self, content: Any) -> str:
        """Render message content into plain text for relevance review."""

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

    def _task_contract(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return the current task contract from graph state when available."""

        value = state.get(CURRENT_TASK_CONTRACT_STATE_KEY)
        return value if isinstance(value, dict) else {}

    def _passed_result(
        self,
        *,
        reason: str,
        fail_open: bool = False,
    ) -> ResponseRelevanceReviewResult:
        """Return a pass decision used for disabled or fail-open review paths."""

        return ResponseRelevanceReviewResult(
            relevance_score=1.0,
            passed=True,
            reason=reason,
            suggestions=[],
            covered_requirements=[],
            missing_requirements=[],
            fail_open=fail_open,
        )
