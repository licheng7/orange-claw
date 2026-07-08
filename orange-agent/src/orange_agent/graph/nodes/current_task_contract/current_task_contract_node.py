"""Build a deterministic contract for the latest user turn."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from orange_agent.attachments import ATTACHMENT_CONTEXT_STATE_KEY
from orange_agent.config import CurrentTaskContractNodeConfig
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.prompts.graph_nodes import (
    render_current_task_contract_system_prompt,
    render_current_task_contract_user_prompt,
)

CURRENT_TASK_CONTRACT_STATE_KEY = "current_task_contract_result"

logger = logging.getLogger("orange_agent")

_CLAUSE_SPLIT_PATTERN = re.compile(r"(?:\n+|[；;]+)")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_./:-]+|[\u4e00-\u9fff]{2,}")
_CONSTRAINT_MARKERS = (
    "必须",
    "不要",
    "不能",
    "只",
    "直接",
    "详细",
    "简洁",
    "尽可能",
    "参考",
    "按照",
    "基于",
    "不要",
    "don't",
    "must",
    "only",
    "directly",
    "detail",
    "concise",
)
_TOOL_REQUIRED_MARKERS = (
    "附件",
    "文件",
    "文档",
    "图片",
    "日志",
    "代码",
    "工程",
    "项目",
    "仓库",
    "检查",
    "修改",
    "实现",
    "修复",
    "运行",
    "测试",
    "构建",
    "部署",
    "读取",
    "查看",
    "查一下",
    "总结",
    "概括",
    "分析",
    "grep",
    "pytest",
    "npm",
)
_FUTURE_ACTION_MARKERS = (
    "提醒",
    "叫我",
    "通知我",
    "闹钟",
    "定时",
    "计时",
    "倒计时",
    "remind",
    "reminder",
    "alarm",
    "timer",
    "schedule",
)
_FUTURE_TIME_MARKERS = (
    "秒",
    "分钟",
    "小时",
    "天后",
    "后",
    "明天",
    "后天",
    "下周",
    "下个月",
    "今晚",
    "早上",
    "上午",
    "中午",
    "下午",
    "晚上",
    "点",
    ":",
    "am",
    "pm",
)
_TOOL_FORBIDDEN_MARKERS = (
    "你好",
    "hi",
    "hello",
    "谢谢",
    "感谢",
    "早上好",
    "晚上好",
)


class CurrentTaskContractNode:
    """Summarize the latest user turn into explicit answer requirements."""

    def __init__(
        self,
        config: CurrentTaskContractNodeConfig,
        *,
        model: Any | None = None,
    ) -> None:
        """Store task-contract limits and defer optional model construction."""

        self._config = config
        self._model = model

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a contract that downstream nodes can enforce against the answer."""

        if not self._config.enabled:
            return {CURRENT_TASK_CONTRACT_STATE_KEY: {}}
        user_input = self._latest_user_input(state)
        contract = self._build_contract(user_input, source="deterministic")
        if self._should_extract_with_model(user_input):
            try:
                model_contract = await self._extract_contract_with_model(state, user_input)
                contract = self._merge_model_contract(contract, model_contract)
            except Exception:  # noqa: BLE001 - contract extraction must fall back safely.
                logger.warning(
                    "agent.graph.current_task_contract.llm_fallback address=%s model=%s",
                    self._config.address or "",
                    self._config.model or "",
                    exc_info=True,
                )
                contract["contract_source"] = "deterministic_llm_fallback"
        self._attach_route_metadata(contract, state)
        return {CURRENT_TASK_CONTRACT_STATE_KEY: contract}

    def _should_extract_with_model(self, user_input: str) -> bool:
        """Return whether optional LLM extraction should run for this turn."""

        return (
            self._config.llm_enabled
            and self._config.is_model_configured()
            and bool(user_input.strip())
        )

    async def _extract_contract_with_model(
        self,
        state: dict[str, Any],
        user_input: str,
    ) -> dict[str, Any]:
        """Ask the configured model to extract a structured contract from current input."""

        model = self._get_model()
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=render_current_task_contract_system_prompt(
                        self._config.max_requirements
                    ).text
                ),
                HumanMessage(
                    content=render_current_task_contract_user_prompt(
                        user_input=self._truncate(
                            user_input.strip(),
                            self._config.context_window,
                        ),
                        attachment_metadata=self._attachment_metadata(state),
                    ).text
                ),
            ]
        )
        return self._parse_model_contract(self._message_content(response))

    def _get_model(self) -> Any:
        """Return the contract model, creating the OpenAI-compatible client once."""

        if self._model is not None:
            return self._model
        self._model = ChatOpenAI(
            model=self._config.model,
            api_key=self._config.api_key,
            base_url=self._config.url,
            streaming=False,
            use_responses_api=False,
            timeout=self._config.extraction_timeout_seconds,
            max_retries=0,
        )
        return self._model

    def _build_contract(self, user_input: str, *, source: str) -> dict[str, Any]:
        """Create a bounded current-turn contract from raw user text."""

        bounded_input = self._truncate(user_input.strip(), self._config.context_window)
        must_answer = self._requirements_from_input(bounded_input)
        tool_policy = self._tool_policy(bounded_input)
        must_answer_items = self._requirement_items(
            must_answer,
            requires_current_turn_answer=tool_policy.get("mode") != "forbidden",
        )
        return {
            "contract_version": 2,
            "contract_source": source,
            "current_user_input": bounded_input,
            "primary_goal": must_answer[0] if must_answer else "",
            "must_answer": must_answer,
            "must_answer_items": must_answer_items,
            "constraints": self._constraints_from_requirements(must_answer),
            "must_not": [
                "不得用历史、记忆、模板或旧任务替代当前用户输入。",
                "不得回答与 must_answer 无关的历史话题。",
            ],
            "output_format": self._output_format_hint(bounded_input),
            "needs_clarification": not bool(bounded_input),
            "clarification_reason": "empty_input" if not bounded_input else "",
            "clarification_questions": [],
            "tool_policy": tool_policy,
            "missing_info_policy": "ask_or_state_gap_only",
            "background_policy": (
                "历史、记忆、工具结果和经验只能用于支撑 must_answer；"
                "不得替代、改写或延迟当前用户请求。"
            ),
        }

    def _merge_model_contract(
        self,
        fallback: dict[str, Any],
        model_contract: dict[str, Any],
    ) -> dict[str, Any]:
        """Normalize model JSON and merge it over the deterministic fallback contract."""

        merged = dict(fallback)
        model_requirements = self._model_requirement_items(model_contract.get("must_answer"))
        if model_requirements:
            merged["must_answer_items"] = model_requirements[: self._config.max_requirements]
            merged["must_answer"] = [item["text"] for item in merged["must_answer_items"]]
            merged["primary_goal"] = str(
                model_contract.get("primary_goal") or merged["must_answer"][0]
            ).strip()
        merged["constraints"] = self._bounded_string_list(
            model_contract.get("constraints"),
            fallback.get("constraints"),
        )
        merged["must_not"] = self._bounded_string_list(
            model_contract.get("must_not"),
            fallback.get("must_not"),
        )
        merged["output_format"] = str(
            model_contract.get("output_format") or fallback.get("output_format") or "unspecified"
        ).strip()
        merged["needs_clarification"] = bool(
            model_contract.get("needs_clarification", fallback.get("needs_clarification", False))
        )
        merged["clarification_questions"] = self._bounded_string_list(
            model_contract.get("clarification_questions"),
            fallback.get("clarification_questions"),
        )
        merged["tool_policy"] = self._normalized_tool_policy(
            model_contract.get("tool_policy"),
            fallback.get("tool_policy"),
        )
        merged["contract_source"] = "llm"
        return merged

    def _parse_model_contract(self, content: str) -> dict[str, Any]:
        """Parse strict JSON model output into a dictionary contract payload."""

        parsed = json.loads(self._extract_json_payload(content))
        if not isinstance(parsed, dict):
            raise ValueError("current task contract model output must be a JSON object")
        return parsed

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
        """Extract text content from a model response object."""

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

    def _attachment_metadata(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return safe attachment metadata without parsed body text."""

        attachment = state.get(ATTACHMENT_CONTEXT_STATE_KEY)
        if not isinstance(attachment, dict):
            return {}
        return {
            key: attachment.get(key)
            for key in ("filename", "mime_type", "size_bytes", "parse_mode")
            if attachment.get(key) is not None
        }

    def _requirements_from_input(self, user_input: str) -> list[str]:
        """Split the current input into bounded requirements without inventing intent."""

        if not user_input:
            return []
        clauses = [
            self._truncate(self._normalize_clause(clause), self._config.requirement_char_limit)
            for clause in _CLAUSE_SPLIT_PATTERN.split(user_input)
        ]
        requirements = [clause for clause in clauses if clause]
        if not requirements:
            requirements = [self._truncate(user_input, self._config.requirement_char_limit)]
        return requirements[: self._config.max_requirements]

    def _requirement_items(
        self,
        requirements: list[str],
        *,
        requires_current_turn_answer: bool,
    ) -> list[dict[str, Any]]:
        """Return structured requirement items for hard-gate coverage checks."""

        return [
            {
                "id": f"req_{index}",
                "text": requirement,
                "source_text": requirement,
                "keywords": self._keywords(requirement),
                "requires_current_turn_answer": requires_current_turn_answer,
            }
            for index, requirement in enumerate(requirements, 1)
        ]

    def _model_requirement_items(self, value: Any) -> list[dict[str, Any]]:
        """Normalize model must_answer entries into structured requirement items."""

        raw_items = value if isinstance(value, list) else []
        items: list[dict[str, Any]] = []
        for index, item in enumerate(raw_items, 1):
            if isinstance(item, dict):
                text = self._truncate(
                    self._normalize_clause(str(item.get("text") or "")),
                    self._config.requirement_char_limit,
                )
                keywords = self._bounded_string_list(item.get("keywords"), [])
            else:
                text = self._truncate(
                    self._normalize_clause(str(item)),
                    self._config.requirement_char_limit,
                )
                keywords = []
            if not text:
                continue
            items.append(
                {
                    "id": f"req_{index}",
                    "text": text,
                    "source_text": text,
                    "keywords": (keywords or self._keywords(text))[:6],
                    "requires_current_turn_answer": True,
                }
            )
        return items

    def _bounded_string_list(self, value: Any, fallback: Any) -> list[str]:
        """Return a bounded list of non-empty strings from model output or fallback."""

        source = value if isinstance(value, list) and value else fallback
        if isinstance(source, list):
            items = [self._normalize_clause(str(item)) for item in source]
        elif isinstance(source, str):
            items = [self._normalize_clause(source)]
        else:
            items = []
        return [
            self._truncate(item, self._config.requirement_char_limit)
            for item in items
            if item
        ][: self._config.max_requirements]

    def _keywords(self, text: str) -> list[str]:
        """Extract stable coverage keywords from one requirement string."""

        keywords: list[str] = []
        for token in _TOKEN_PATTERN.findall(text):
            token = token.strip(" .,，。:：;；")
            if len(token) >= 2 and token not in keywords:
                keywords.append(token)
        return keywords[:6]

    def _constraints_from_requirements(self, requirements: list[str]) -> list[str]:
        """Return clauses that contain explicit user constraints or style requests."""

        constraints: list[str] = []
        for requirement in requirements:
            normalized = requirement.lower()
            if any(marker in normalized for marker in _CONSTRAINT_MARKERS):
                constraints.append(requirement)
        return constraints[: self._config.max_requirements]

    def _output_format_hint(self, user_input: str) -> str:
        """Infer a simple output-format hint while preserving user wording priority."""

        compact = user_input.lower()
        if "json" in compact:
            return "json"
        if "表格" in compact or "table" in compact:
            return "table"
        if "代码" in compact or "code" in compact:
            return "code"
        if "列表" in compact or "清单" in compact or "bullet" in compact:
            return "list"
        if "详细" in compact or "detail" in compact:
            return "detailed_explanation"
        if "简洁" in compact or "concise" in compact:
            return "concise"
        return "unspecified"

    def _tool_policy(self, user_input: str) -> dict[str, str]:
        """Infer whether tools are forbidden, optional, or required for this turn."""

        compact = user_input.strip().lower()
        if not compact:
            return {"mode": "forbidden", "reason": "empty_input"}
        if self._requires_future_action_tool(compact):
            return {"mode": "required", "reason": "scheduled_task_requested"}
        if self._mentions_future_action(compact):
            return {
                "mode": "optional",
                "reason": "future_action_may_need_clarification",
            }
        if any(marker in compact for marker in _TOOL_REQUIRED_MARKERS):
            return {"mode": "required", "reason": "current_input_requests_external_action"}
        if any(marker in compact for marker in _TOOL_FORBIDDEN_MARKERS) and len(compact) <= 20:
            return {"mode": "forbidden", "reason": "simple_chat"}
        if len(compact) <= 12 and not any(char in compact for char in "/._-"):
            return {"mode": "forbidden", "reason": "short_self_contained_input"}
        return {"mode": "optional", "reason": "default"}

    def _mentions_future_action(self, user_input: str) -> bool:
        """Return whether the current input appears to ask for a future action."""

        return any(marker in user_input for marker in _FUTURE_ACTION_MARKERS)

    def _requires_future_action_tool(self, user_input: str) -> bool:
        """Return whether the input has enough timing intent to require scheduling."""

        if not self._mentions_future_action(user_input):
            return False
        return any(marker in user_input for marker in _FUTURE_TIME_MARKERS)

    def _normalized_tool_policy(self, value: Any, fallback: Any) -> dict[str, str]:
        """Normalize model tool policy while preserving deterministic fallback."""

        fallback_policy = fallback if isinstance(fallback, dict) else {"mode": "optional"}
        if not isinstance(value, dict):
            return {
                "mode": str(fallback_policy.get("mode") or "optional"),
                "reason": str(fallback_policy.get("reason") or "fallback"),
            }
        mode = str(value.get("mode") or fallback_policy.get("mode") or "optional").strip()
        if mode not in {"forbidden", "optional", "required"}:
            mode = str(fallback_policy.get("mode") or "optional")
        reason = str(value.get("reason") or fallback_policy.get("reason") or "").strip()
        return {"mode": mode, "reason": reason}

    def _attach_route_metadata(
        self,
        contract: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        """Copy memory-route metadata into the contract for diagnostics and review."""

        route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
        if not isinstance(route, dict):
            return
        mode = str(route.get("mode") or "").strip()
        reason = str(route.get("reason") or "").strip()
        if mode:
            contract["memory_route_mode"] = mode
        if reason:
            contract["memory_route_reason"] = reason

    def _latest_user_input(self, state: dict[str, Any]) -> str:
        """Return the latest user/human message text from graph state."""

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
        """Render message content into text for contract extraction."""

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

    def _normalize_clause(self, value: str) -> str:
        """Collapse whitespace in one user requirement clause."""

        return _WHITESPACE_PATTERN.sub(" ", value).strip(" \t\r\n，,。")

    def _truncate(self, value: str, limit: int) -> str:
        """Clip text to a stable character limit with an explicit omission marker."""

        if len(value) <= limit:
            return value
        return f"{value[: max(0, limit - 3)]}..."
