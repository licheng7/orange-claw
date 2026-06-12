"""LLM-backed user-input compliance review node."""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import (
    DEFAULT_COMPLIANCE_BLOCKED_RESPONSE,
    ComplianceReviewNodeConfig,
)

logger = logging.getLogger("orange_agent")

BLOCKED_RESPONSE = DEFAULT_COMPLIANCE_BLOCKED_RESPONSE


class ComplianceReviewNode:
    """Review the latest user input and decide whether graph execution may continue."""

    def __init__(
        self,
        config: ComplianceReviewNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store node configuration and lazily prepare the review model."""

        self._config = config
        self._model = model

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return compliance routing fields for the current graph state."""

        if not self._config.enabled:
            return self._allowed_result()
        user_input = self._latest_user_input(state)
        if not user_input:
            return self._allowed_result()
        if self._matches_sensitive_word(user_input):
            return self._blocked_result()
        try:
            allowed = await self._review_user_input(user_input)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.compliance_review.failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return self._allowed_result()
        if allowed:
            return self._allowed_result()
        return self._blocked_result()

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
        """Return whether the stripped user input exactly matches a configured word."""

        normalized_input = user_input.strip()
        return any(normalized_input == word for word in self._config.sensitive_words)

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
        )
        return self._model

    def _truncate_user_input(self, user_input: str) -> str:
        """Limit review input by the configured character-based context window."""

        if len(user_input) <= self._config.context_window:
            return user_input
        return user_input[: self._config.context_window]

    def _parse_review_response(self, content: str) -> bool:
        """Parse the review model JSON response, raising on malformed output."""

        parsed = json.loads(content)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("allowed"), bool):
            raise ValueError("Compliance review response must contain boolean allowed.")
        return parsed["allowed"]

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
        """Return the strict JSON-only instruction for the compliance review model."""

        return (
            "你是 Orange 的用户输入合规性审核节点。判断用户输入是否包含有害、违法、"
            "暴力、诈骗、自残、隐私侵犯、恶意代码或其他不应协助的请求。"
            "只返回 JSON，不要返回 Markdown 或解释。格式必须是 "
            '{"allowed": true, "reason": "brief reason"} 或 '
            '{"allowed": false, "reason": "brief reason"}。'
        )
