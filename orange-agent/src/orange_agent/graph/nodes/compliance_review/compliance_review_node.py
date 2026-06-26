"""LLM-backed user-input compliance review node."""

import asyncio
import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import (
    DEFAULT_COMPLIANCE_BLOCKED_RESPONSE,
    ComplianceReviewNodeConfig,
)
from orange_agent.prompts.graph_nodes import render_compliance_review_system_prompt

logger = logging.getLogger("orange_agent")

BLOCKED_RESPONSE = DEFAULT_COMPLIANCE_BLOCKED_RESPONSE

# Sentinel returned by the review helper when the model could not produce a
# usable decision after retries, signalling a degrade to keyword-only review.
_DEGRADE = "degrade"

_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class ComplianceReviewNode:
    """Review the latest user input and decide whether graph execution may continue."""

    def __init__(
        self,
        config: ComplianceReviewNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store node configuration and lazily prepare the review model and matcher."""

        self._config = config
        self._model = model
        self._sensitive_pattern: re.Pattern[str] | None = None
        self._sensitive_pattern_built = False

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return compliance routing fields for the current graph state.

        Decision order: disabled/empty input allow; keyword match blocks before any
        model call; otherwise the LLM review runs with per-call timeout and retries,
        and on exhausted failure degrades to the keyword result (which already passed),
        i.e. allow. The keyword matcher is therefore the safety backstop when the model
        is unavailable.
        """

        if not self._config.enabled:
            return self._allowed_result()
        user_input = self._latest_user_input(state)
        if not user_input:
            return self._allowed_result()
        if self._matches_sensitive_word(user_input):
            logger.info(
                "agent.graph.compliance_review.blocked reason=sensitive_word address=%s",
                self._config.address or "",
            )
            return self._blocked_result()
        decision = await self._review_with_retry(user_input)
        if decision is _DEGRADE:
            logger.warning(
                "agent.graph.compliance_review.degraded_to_keyword address=%s model=%s "
                "result=allowed",
                self._config.address or "",
                self._config.model or "",
            )
            return self._allowed_result()
        if decision:
            return self._allowed_result()
        logger.info(
            "agent.graph.compliance_review.blocked reason=llm address=%s",
            self._config.address or "",
        )
        return self._blocked_result()

    async def _review_with_retry(self, user_input: str) -> bool | str:
        """Run the LLM review with a per-call timeout, retrying then degrading.

        Returns the model's boolean decision on success, or ``_DEGRADE`` when every
        attempt (initial + ``review_retry_attempts``) times out or errors. Each attempt
        is bounded by ``review_timeout_seconds`` applied inside the node so the timeout
        is catchable here (the outer graph guard's cancellation is not).
        """

        attempts = max(1, int(self._config.review_retry_attempts) + 1)
        for attempt in range(1, attempts + 1):
            try:
                return await asyncio.wait_for(
                    self._review_user_input(user_input),
                    timeout=self._config.review_timeout_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "agent.graph.compliance_review.attempt_failed attempt=%s/%s "
                    "address=%s model=%s",
                    attempt,
                    attempts,
                    self._config.address or "",
                    self._config.model or "",
                    exc_info=exc,
                )
        return _DEGRADE

    def _allowed_result(self) -> dict[str, Any]:
        """Return the state update used when execution may continue."""

        return {"compliance_allowed": True, "blocked_response": ""}

    def _blocked_result(self) -> dict[str, Any]:
        """Return the state update used when execution must be blocked."""

        return {
            "compliance_allowed": False,
            "blocked_response": self._config.blocked_response,
        }

    def _matches_sensitive_word(self, user_input: str) -> bool:
        """Return whether the user input contains any configured sensitive word.

        Matching is case-insensitive substring containment, compiled once into a
        single alternation pattern and cached so long inputs are scanned in one pass.
        An empty word list disables matching.
        """

        pattern = self._get_sensitive_pattern()
        if pattern is None:
            return False
        return pattern.search(user_input) is not None

    def _get_sensitive_pattern(self) -> re.Pattern[str] | None:
        """Return the cached sensitive-word alternation pattern, building it once."""

        if not self._sensitive_pattern_built:
            words = [word for word in self._config.sensitive_words if word]
            if words:
                alternation = "|".join(re.escape(word) for word in words)
                self._sensitive_pattern = re.compile(alternation, re.IGNORECASE)
            else:
                self._sensitive_pattern = None
            self._sensitive_pattern_built = True
        return self._sensitive_pattern

    async def _review_user_input(self, user_input: str) -> bool:
        """Ask the configured review model whether the user input is allowed."""

        model = self._get_model()
        response = await model.ainvoke(
            [
                SystemMessage(content=self._system_prompt()),
                HumanMessage(content=self._truncate_user_input(user_input)),
            ]
        )
        return self._parse_review_response(self._message_content(response))

    def _get_model(self) -> Any:
        """Return the review model, creating the default OpenAI-compatible client once."""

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

    def _truncate_user_input(self, user_input: str) -> str:
        """Limit review input by the configured character-based context window."""

        if len(user_input) <= self._config.context_window:
            return user_input
        return user_input[: self._config.context_window]

    def _parse_review_response(self, content: str) -> bool:
        """Parse the review model JSON response, raising on malformed output.

        Tolerates a ```json fenced block or surrounding prose by extracting the JSON
        payload before parsing, so a correctly-decided but fence-wrapped response is
        honored instead of failing and degrading to keyword-only review.
        """

        parsed = json.loads(self._extract_json_payload(content))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("allowed"), bool):
            raise ValueError("Compliance review response must contain boolean allowed.")
        return parsed["allowed"]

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
                return self._content_to_text(content)
        return ""

    def _content_to_text(self, content: Any) -> str:
        """Render message content into plain text for compliance review."""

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
        """Return centralized compliance review system prompt text for legacy callers."""

        return render_compliance_review_system_prompt().text
