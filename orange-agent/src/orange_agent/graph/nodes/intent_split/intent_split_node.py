"""LLM-backed user intent splitting graph node."""

import ast
import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.config import IntentSplitNodeConfig
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY
from orange_agent.prompts.graph_nodes import render_intent_split_system_prompt

logger = logging.getLogger("orange_agent")

INTENT_SPLIT_STATE_KEY = "intent_split_result"


class IntentSplitNode:
    """Split the rewrite result or latest user input into graph state intents."""

    def __init__(
        self,
        config: IntentSplitNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store node configuration and lazily prepare the split model."""

        self._config = config
        self._model = model

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Split node 5 input, preferring query rewrite and falling back to messages."""

        if self._memory_route_mode(state) != "full_recall":
            return {INTENT_SPLIT_STATE_KEY: []}
        split_input = self._split_source_input(state)
        if not split_input:
            return {INTENT_SPLIT_STATE_KEY: []}
        fallback = self._fallback_result(split_input)
        if not self._config.enabled:
            return {INTENT_SPLIT_STATE_KEY: fallback}
        if not self._config.is_model_configured():
            logger.warning(
                "agent.graph.intent_split.skipped_unconfigured address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
            )
            return {INTENT_SPLIT_STATE_KEY: fallback}
        try:
            result = await self._split_user_input(split_input)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.intent_split.failed address=%s model=%s",
                self._config.address or "",
                self._config.model or "",
                exc_info=True,
            )
            return {INTENT_SPLIT_STATE_KEY: fallback}
        return {INTENT_SPLIT_STATE_KEY: result or fallback}

    async def _split_user_input(self, user_input: str) -> list[dict[str, Any]]:
        """Ask the configured model to split the user input and extract keywords."""

        model = self._get_model()
        response = await model.ainvoke(
            [
                SystemMessage(content=self._system_prompt()),
                HumanMessage(content=self._truncate_user_input(user_input)),
            ]
        )
        content = self._message_content(response)
        try:
            return self._parse_split_response(content)
        except (ValueError, SyntaxError, json.JSONDecodeError) as exc:
            self._log_split_parse_failure(exc, content)
            return []

    def _get_model(self) -> Any:
        """Return the split model, creating the default OpenAI-compatible client once."""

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

    def _truncate_user_input(self, user_input: str) -> str:
        """Limit split input by the configured character-based context window."""

        if len(user_input) <= self._config.context_window:
            return user_input
        return user_input[: self._config.context_window]

    def _parse_split_response(self, content: str) -> list[dict[str, Any]]:
        """Parse model JSON and normalize the configured intent split shape."""

        parsed = self._load_split_payload(content)
        if isinstance(parsed, dict):
            raw_items = parsed.get(INTENT_SPLIT_STATE_KEY, parsed)
        else:
            raw_items = parsed
        if not isinstance(raw_items, list):
            raise ValueError("Intent split response must be a JSON array.")
        return self._normalize_items(raw_items)

    def _load_split_payload(self, content: str) -> Any:
        """Parse a model response using strict JSON and conservative fallbacks."""

        last_error: Exception | None = None
        for candidate in self._split_response_candidates(content):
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
        raise ValueError("Unable to parse intent split response.") from last_error

    def _split_response_candidates(self, content: str) -> list[str]:
        """Return distinct text candidates that may contain the split payload."""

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
        """Remove a surrounding Markdown code fence from the model response."""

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
        """Return the index of the first JSON object or array delimiter."""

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
            r'(sub_intent|keywords|intent_type|intent|text|sentence|intent_split_result)'
            r'\s*:',
        )
        return pattern.sub(r'\1"\2":', content)

    def _log_split_parse_failure(self, error: Exception, content: str) -> None:
        """Record a compact parsing warning without a traceback for recoverable failures."""

        logger.warning(
            (
                "agent.graph.intent_split.parse_failed address=%s model=%s "
                "error_type=%s response=%s"
            ),
            self._config.address or "",
            self._config.model or "",
            type(error).__name__,
            self._preview_split_response(content),
        )

    def _preview_split_response(self, content: str) -> str:
        """Return a short single-line preview for parse failure logs."""

        preview = re.sub(r"\s+", " ", content).strip()
        if len(preview) <= 200:
            return preview
        return f"{preview[:197]}..."

    def _normalize_items(self, raw_items: list[Any]) -> list[dict[str, Any]]:
        """Normalize raw model items into structured sub-intent dictionaries."""

        items: list[dict[str, Any]] = []
        for raw_item in raw_items:
            item = self._normalize_item(raw_item)
            if item:
                items.append(item)
            if len(items) >= self._config.max_sub_intents:
                break
        return items

    def _normalize_item(self, raw_item: Any) -> dict[str, Any]:
        """Normalize one model-produced sub-intent item."""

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

    def _normalize_intent_type(self, raw_intent_type: Any) -> str:
        """Normalize intent_type to read or write, defaulting unknown values to read."""

        intent_type = str(raw_intent_type or "").strip().lower()
        return intent_type if intent_type in {"read", "write"} else "read"

    def _normalize_keywords(self, raw_keywords: Any) -> list[str]:
        """Normalize keyword output, filtering empty values and duplicates."""

        if isinstance(raw_keywords, str):
            candidates: list[Any] = [raw_keywords]
        elif isinstance(raw_keywords, list):
            candidates = raw_keywords
        else:
            candidates = []
        keywords: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            keyword = str(candidate).strip()
            if not keyword or keyword in seen:
                continue
            seen.add(keyword)
            keywords.append(keyword)
        return keywords

    def _first_text(self, *values: Any) -> str:
        """Return the first non-empty text value from candidate fields."""

        for value in values:
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    def _fallback_result(self, user_input: str) -> list[dict[str, Any]]:
        """Return the stable single-intent fallback for a user input string."""

        return [self._structured_item(user_input, [], "read")]

    def _split_source_input(self, state: dict[str, Any]) -> str:
        """Return query rewrite text for splitting, or latest user input when absent."""

        rewritten_query = state.get(QUERY_REWRITE_STATE_KEY)
        if isinstance(rewritten_query, str) and rewritten_query.strip():
            return rewritten_query.strip()
        return self._latest_user_input(state)

    def _memory_route_mode(self, state: dict[str, Any]) -> str:
        """Return full_recall by default so legacy states keep existing behavior."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return "full_recall"
        mode = str(route.get("mode", "")).strip()
        return mode or "full_recall"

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
                return self._content_to_text(content).strip()
        return ""

    def _content_to_text(self, content: Any) -> str:
        """Render message content into plain text for intent splitting."""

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
        """Return centralized intent split system prompt text for legacy callers."""

        return render_intent_split_system_prompt(self._config.max_sub_intents).text
