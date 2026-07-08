"""Hard gate that validates a candidate answer against the current task contract."""

from __future__ import annotations

import re
from typing import Any

from orange_agent.config import CurrentTaskContractGateNodeConfig
from orange_agent.graph.nodes.current_task_contract import CURRENT_TASK_CONTRACT_STATE_KEY

CURRENT_TASK_CONTRACT_GATE_STATE_KEY = "current_task_contract_gate_result"

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_./:-]+|[\u4e00-\u9fff]{2,}")
_QUESTION_OR_GAP_MARKERS = (
    "?",
    "？",
    "请补充",
    "需要补充",
    "缺少",
    "无法确认",
    "我需要",
    "还不能",
)


class CurrentTaskContractGateNode:
    """Validate final candidate text before it can be emitted to the user."""

    def __init__(self, config: CurrentTaskContractGateNodeConfig) -> None:
        """Store deterministic hard-gate thresholds and failure behavior."""

        self._config = config

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a pass/fail decision for the latest DeepAgents candidate response."""

        result = self.evaluate(
            contract=self._task_contract(state),
            response_text=str(state.get("_last_deepagents_response") or ""),
            revision_attempts=self._revision_attempts(state),
        )
        return {CURRENT_TASK_CONTRACT_GATE_STATE_KEY: result}

    def evaluate(
        self,
        *,
        contract: dict[str, Any],
        response_text: str,
        revision_attempts: int = 0,
    ) -> dict[str, Any]:
        """Check one response against contract requirements and choose next action."""

        if not self._config.enabled:
            return self._result(passed=True, action="emit", reason="gate_disabled")
        candidate = response_text.strip()
        if not candidate:
            return self._failed_result(
                reason="empty_response",
                missing_requirements=self._requirement_texts(contract),
                revision_attempts=revision_attempts,
            )
        if self._needs_clarification(contract) and not self._looks_like_gap_response(candidate):
            return self._failed_result(
                reason="clarification_required",
                violations=["missing_clarification_or_gap_response"],
                revision_attempts=revision_attempts,
                safe_response=self._safe_response(
                    ["当前输入缺少必要信息，不能用历史或记忆替代。"]
                ),
            )

        missing = [
            item["text"]
            for item in self._requirements(contract)
            if not self._requirement_covered(item, candidate)
        ]
        if missing:
            return self._failed_result(
                reason="missing_current_task_requirements",
                missing_requirements=missing,
                revision_attempts=revision_attempts,
            )
        return self._result(
            passed=True,
            action="emit",
            reason="all_current_task_requirements_covered",
            covered_requirements=self._requirement_texts(contract),
            revision_attempts=revision_attempts,
        )

    def _failed_result(
        self,
        *,
        reason: str,
        missing_requirements: list[str] | None = None,
        violations: list[str] | None = None,
        revision_attempts: int,
        safe_response: str | None = None,
    ) -> dict[str, Any]:
        """Return a failed coverage decision with revision, emit, or safe-response action."""

        missing = missing_requirements or []
        if revision_attempts < self._config.max_revision_attempts:
            action = "revise"
        else:
            action = "safe_response" if self._config.fail_closed else "emit"
        return self._result(
            passed=not self._config.fail_closed and action == "emit",
            action=action,
            reason=reason,
            missing_requirements=missing,
            violations=violations or [],
            revision_attempts=revision_attempts,
            safe_response=safe_response or self._safe_response(missing),
        )

    def _result(self, **values: Any) -> dict[str, Any]:
        """Build a normalized gate result dictionary for runtime routing."""

        return {
            "passed": bool(values.get("passed", False)),
            "action": str(values.get("action") or "revise"),
            "reason": str(values.get("reason") or ""),
            "covered_requirements": list(values.get("covered_requirements") or []),
            "missing_requirements": list(values.get("missing_requirements") or []),
            "violations": list(values.get("violations") or []),
            "revision_attempts": int(values.get("revision_attempts") or 0),
            "safe_response": str(values.get("safe_response") or ""),
            "fail_closed": self._config.fail_closed,
        }

    def _requirement_covered(self, requirement: dict[str, Any], response_text: str) -> bool:
        """Return whether response text appears to cover one requirement."""

        if requirement.get("requires_current_turn_answer") is False:
            return bool(response_text.strip())
        text = str(requirement.get("text") or "").strip()
        if not text:
            return True
        normalized_response = self._compact(response_text)
        if self._compact(text) and self._compact(text) in normalized_response:
            return True
        keywords = self._requirement_keywords(requirement)
        if not keywords:
            return bool(normalized_response)
        hits = [keyword for keyword in keywords if self._compact(keyword) in normalized_response]
        if len(hits) >= self._config.min_keyword_hits:
            return True
        if not keywords:
            return False
        return len(hits) / len(keywords) >= self._config.min_keyword_overlap

    def _requirement_keywords(self, requirement: dict[str, Any]) -> list[str]:
        """Return explicit or derived keywords used for deterministic coverage checks."""

        raw_keywords = requirement.get("keywords")
        keywords = [
            str(item).strip()
            for item in raw_keywords
            if str(item).strip()
        ] if isinstance(raw_keywords, list) else []
        if keywords:
            return keywords[:8]
        return self._tokens(str(requirement.get("text") or ""))[:8]

    def _requirements(self, contract: dict[str, Any]) -> list[dict[str, Any]]:
        """Return structured requirements from v2 or legacy contract payloads."""

        structured = contract.get("must_answer_items")
        if isinstance(structured, list) and structured:
            items: list[dict[str, Any]] = []
            for index, item in enumerate(structured, 1):
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                normalized = dict(item)
                normalized["id"] = str(normalized.get("id") or f"req_{index}")
                normalized["text"] = text
                items.append(normalized)
            if items:
                return items
        legacy = contract.get("must_answer")
        if not isinstance(legacy, list):
            return []
        return [
            {"id": f"req_{index}", "text": str(item).strip(), "keywords": self._tokens(str(item))}
            for index, item in enumerate(legacy, 1)
            if str(item).strip()
        ]

    def _requirement_texts(self, contract: dict[str, Any]) -> list[str]:
        """Return requirement text values for logging and safe responses."""

        return [item["text"] for item in self._requirements(contract)]

    def _task_contract(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return the current task contract from graph state."""

        value = state.get(CURRENT_TASK_CONTRACT_STATE_KEY)
        return value if isinstance(value, dict) else {}

    def _revision_attempts(self, state: dict[str, Any]) -> int:
        """Return how many contract-gate revision attempts have already run."""

        attempts = state.get("_current_task_contract_gate_revision_attempts", 0)
        return attempts if isinstance(attempts, int) else 0

    def _needs_clarification(self, contract: dict[str, Any]) -> bool:
        """Return whether the contract requires a clarification or explicit gap."""

        return bool(contract.get("needs_clarification"))

    def _looks_like_gap_response(self, response_text: str) -> bool:
        """Return whether response text asks for clarification or states a gap."""

        return any(marker in response_text for marker in _QUESTION_OR_GAP_MARKERS)

    def _safe_response(self, missing_requirements: list[str]) -> str:
        """Return a deterministic user-facing response when fail-closed gate blocks."""

        if not missing_requirements:
            return f"{self._config.safe_response_prefix}：当前输入缺少必要信息。"
        missing = "；".join(str(item).strip() for item in missing_requirements if str(item).strip())
        return (
            f"{self._config.safe_response_prefix}：我没能完整确认这项请求的结果："
            f"{missing}。请补充必要信息，或让我重新处理这一轮请求。"
        )

    def _tokens(self, text: str) -> list[str]:
        """Extract stable tokens from a requirement or answer."""

        tokens: list[str] = []
        for token in _TOKEN_PATTERN.findall(text):
            token = token.strip(" .,，。:：;；")
            if len(token) >= 2 and token not in tokens:
                tokens.append(token)
        return tokens

    def _compact(self, text: str) -> str:
        """Normalize text for deterministic substring matching."""

        return re.sub(r"\s+", "", str(text or "").strip().lower())
