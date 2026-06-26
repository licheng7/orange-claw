"""Post-turn reflection gating, candidate storage, and stable rule consolidation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from orange_agent.config import AgentConfig
from orange_agent.long_term_memory import _document_from_store_item, _memory_document, _store_value
from orange_agent.memory_store import MongoMemoryStore, user_memory_namespace

ReflectionIssueType = Literal[
    "user_correction",
    "user_dissatisfaction",
    "tool_failure",
    "contradiction",
    "low_confidence",
    "repeated_clarification",
    "fallback_loop",
    "unsafe_retry",
]

_LONG_TERM_RULES_KEY = "/memories/long_term_rules.json"


@dataclass(frozen=True, slots=True)
class ReflectionGateDecision:
    """Describe whether one completed turn should enter reflection."""

    should_reflect: bool
    issue_type: str = "none"
    confidence: float = 0.0
    reason: str = ""
    signals: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReflectionCandidate:
    """Describe one queued reflection candidate before stable consolidation."""

    issue_type: str
    evidence: str
    user_correction: str
    assistant_miss: str
    trace_id: str
    source_turn_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    memory_target: str = "experience_rules"
    expiry_at: str = ""
    user_id: str = ""
    session_id: str = ""


@dataclass(frozen=True, slots=True)
class ReflectionEvaluation:
    """Describe one post-turn reflection evaluation record."""

    trace_id: str
    user_id: str
    session_id: str
    turn_id: str
    issue_type: str
    score: float
    signals: list[str] = field(default_factory=list)
    should_reflect: bool = False
    created_at: str = ""


class ReflectionMemory:
    """Gate reflection turns, persist candidates, and stabilize repeated lessons."""

    def __init__(self, *, config: AgentConfig, memory_store: MongoMemoryStore) -> None:
        """Store runtime dependencies for reflection processing."""

        self._config = config
        self._memory_store = memory_store

    @classmethod
    def from_agent(cls, agent: Any) -> ReflectionMemory | None:
        """Build a reflection manager when memory storage is available."""

        if not agent.config.memory.enabled or agent.memory_store is None:
            return None
        if not isinstance(agent.memory_store, MongoMemoryStore):
            return None
        return cls(config=agent.config, memory_store=agent.memory_store)

    async def process_turn(self, turn: dict[str, Any]) -> dict[str, Any]:
        """Evaluate one completed turn, persist candidate diagnostics, and maybe stabilize."""

        evaluation = self.evaluate_turn(turn)
        evaluation_record = ReflectionEvaluation(
            trace_id=str(turn.get("trace_id", "")),
            user_id=str(turn.get("user_id", "")),
            session_id=str(turn.get("session_id", "")),
            turn_id=str(turn.get("turn_id", "")),
            issue_type=evaluation.issue_type,
            score=evaluation.confidence,
            signals=[part for part in evaluation.reason.split(";") if part],
            should_reflect=evaluation.should_reflect,
            created_at=_utc_now(),
        )
        await asyncio.to_thread(
            self._memory_store.record_reflection_evaluation,
            {
                "trace_id": evaluation_record.trace_id,
                "user_id": evaluation_record.user_id,
                "session_id": evaluation_record.session_id,
                "turn_id": evaluation_record.turn_id,
                "issue_type": evaluation_record.issue_type,
                "score": evaluation_record.score,
                "signals": list(evaluation_record.signals),
                "should_reflect": evaluation_record.should_reflect,
                "created_at": evaluation_record.created_at,
            },
        )
        candidate = self._candidate_for_turn(turn, evaluation)
        if candidate is not None:
            await asyncio.to_thread(
                self._memory_store.upsert_reflection_candidate,
                user_id=candidate.user_id,
                session_id=candidate.session_id,
                issue_type=candidate.issue_type,
                evidence=candidate.evidence,
                user_correction=candidate.user_correction,
                assistant_miss=candidate.assistant_miss,
                trace_id=candidate.trace_id,
                source_turn_ids=candidate.source_turn_ids,
                confidence=candidate.confidence,
                memory_target=candidate.memory_target,
                expiry_at=candidate.expiry_at,
                support_count=1,
            )
        if not evaluation.should_reflect:
            return {"should_reflect": False, "stored_candidate": candidate is not None}
        stabilized = await self._stabilize(candidate)
        return {
            "should_reflect": True,
            "stored_candidate": candidate is not None,
            "stabilized": stabilized,
        }

    def decide(self, turn: dict[str, Any]) -> ReflectionGateDecision:
        """Return a lightweight gate decision without writing any memory."""

        evaluation = self.evaluate_turn(turn)
        return ReflectionGateDecision(
            should_reflect=evaluation.should_reflect,
            issue_type=evaluation.issue_type,
            confidence=evaluation.confidence,
            reason=";".join(evaluation.signals),
            signals=list(evaluation.signals),
        )

    def evaluate_turn(self, turn: dict[str, Any]) -> ReflectionGateDecision:
        """Classify one turn into reflection signals and a numeric score."""

        user_message = str(turn.get("user_message", ""))
        agent_output = str(turn.get("agent_output", ""))
        runtime_events = turn.get("runtime_events", [])
        combined = " ".join(
            part.strip()
            for part in (
                user_message,
                agent_output,
                " ".join(
                    str(event.get("event", "")) + " " + str(event.get("name", ""))
                    for event in runtime_events
                    if isinstance(event, dict)
                ),
            )
            if part.strip()
        )
        signals: list[str] = []
        issue_type = "none"
        score = 0.0

        if _contains_any(user_message + " " + agent_output, ("不是", "不对", "错了", "纠正", "更正")):
            issue_type = "user_correction"
            score = 0.95
            signals.append("user_correction")
        elif _contains_any(user_message + " " + agent_output, ("不满意", "没用", "太差", "wrong", "bad")):
            issue_type = "user_dissatisfaction"
            score = 0.9
            signals.append("user_dissatisfaction")
        elif _contains_any(combined, ("error", "exception", "failed", "failure", "tool_call")):
            issue_type = "tool_failure"
            score = 0.85
            signals.append("tool_failure")
        elif _contains_any(combined, ("前后矛盾", "contradict", "自相矛盾")):
            issue_type = "contradiction"
            score = 0.8
            signals.append("contradiction")
        elif _contains_any(user_message, ("再解释一下", "再说一次", "什么意思", "请澄清")):
            issue_type = "repeated_clarification"
            score = 0.65
            signals.append("repeated_clarification")
        elif _contains_any(combined, ("fallback", "重试", "retry", "再次尝试")):
            issue_type = "fallback_loop"
            score = 0.6
            signals.append("fallback_loop")
        elif _contains_any(combined, ("low confidence", "不确定", "可能是")):
            issue_type = "low_confidence"
            score = 0.55
            signals.append("low_confidence")

        should_reflect = score >= 0.6
        return ReflectionGateDecision(
            should_reflect=should_reflect,
            issue_type=issue_type,
            confidence=score,
            reason=";".join(signals),
            signals=signals,
        )

    def _candidate_for_turn(
        self,
        turn: dict[str, Any],
        evaluation: ReflectionGateDecision,
    ) -> ReflectionCandidate | None:
        """Build a candidate payload only when reflection is meaningful."""

        if not evaluation.should_reflect:
            return None
        expiry_days = self._config.memory.reflection.candidate_expiry_days
        expiry_at = (datetime.now(UTC) + timedelta(days=expiry_days)).isoformat()
        return ReflectionCandidate(
            issue_type=evaluation.issue_type,
            evidence=_truncate_text(
                f"{turn.get('user_message', '')} | {turn.get('agent_output', '')}",
                1000,
            ),
            user_correction=_truncate_text(str(turn.get("user_message", "")), 400),
            assistant_miss=_truncate_text(str(turn.get("agent_output", "")), 400),
            trace_id=str(turn.get("trace_id", "")),
            source_turn_ids=[str(turn.get("turn_id", ""))] if turn.get("turn_id") else [],
            confidence=evaluation.confidence,
            memory_target=_memory_target_for_issue(evaluation.issue_type),
            expiry_at=expiry_at,
            user_id=str(turn.get("user_id", "")),
            session_id=str(turn.get("session_id", "")),
        )

    async def _stabilize(self, candidate: ReflectionCandidate | None) -> bool:
        """Promote a repeatedly supported candidate to a stable long-term rule."""

        if candidate is None:
            return False
        candidates = await asyncio.to_thread(
            self._memory_store.recent_reflection_candidates,
            user_id=candidate.user_id,
            issue_type=candidate.issue_type,
            limit=self._config.memory.reflection.max_rules_per_user,
        )
        support = sum(int(item.get("support_count") or 0) for item in candidates)
        if support < self._config.memory.reflection.candidate_support_threshold:
            return False
        namespace = user_memory_namespace(
            self._config.memory.namespace_prefix,
            candidate.user_id,
        )
        current = await asyncio.to_thread(
            self._memory_store.get,
            namespace,
            _LONG_TERM_RULES_KEY,
        )
        current_document = _document_from_store_item(current, "long_term_rules")
        entries = list(current_document.get("entries", []))
        entry = {
            "id": candidate.trace_id or candidate.issue_type,
            "text": _stable_rule_text(candidate),
            "category": "reflection_rule",
            "semantic_key": candidate.issue_type,
            "mentioned_at": _utc_now(),
            "text_dates": [],
            "evidence": candidate.evidence,
            "source_turn_id": candidate.source_turn_ids[0] if candidate.source_turn_ids else "",
            "source_turn_ids": candidate.source_turn_ids,
            "support_count": support,
            "status": "stable",
        }
        entries = _merge_stable_rule(
            entries,
            entry,
            self._config.memory.reflection.max_rules_per_user,
        )
        await asyncio.to_thread(
            self._memory_store.put,
            namespace,
            _LONG_TERM_RULES_KEY,
            _store_value(_memory_document("long_term_rules", entries)),
        )
        return True


def _stable_rule_text(candidate: ReflectionCandidate) -> str:
    """Render one durable rule sentence from a supported reflection candidate."""

    if candidate.issue_type == "user_correction":
        return "优先相信用户的纠正，不要保留被用户否定的旧说法。"
    if candidate.issue_type == "tool_failure":
        return "工具失败后先收窄重试范围，再记录失败原因和可复现条件。"
    if candidate.issue_type == "contradiction":
        return "发现前后矛盾时，先对齐当前最新明确表述。"
    if candidate.issue_type == "repeated_clarification":
        return "多轮澄清说明当前信息不足，应尽快收集最小必要补充信息。"
    if candidate.issue_type == "fallback_loop":
        return "重复 fallback 时应切换策略，不要继续原路重试。"
    return candidate.evidence[:200]


def _memory_target_for_issue(issue_type: str) -> str:
    """Map one reflection issue to the memory bucket that should hold it."""

    if issue_type in {"user_correction", "user_dissatisfaction", "contradiction"}:
        return "user_preferences"
    return "experience_rules"


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    """Return whether any configured marker appears in the text."""

    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _merge_stable_rule(
    entries: list[dict[str, Any]],
    entry: dict[str, Any],
    limit: int,
) -> list[dict[str, Any]]:
    """Merge one stable reflection rule by semantic key and keep recent rules bounded."""

    merged = [dict(item) for item in entries if isinstance(item, dict)]
    for index, item in enumerate(merged):
        if str(item.get("semantic_key", "")).strip() == entry["semantic_key"]:
            merged[index] = entry
            break
    else:
        merged.append(entry)
    return merged[-limit:]


def _truncate_text(value: str, limit: int) -> str:
    """Return bounded reflection text so noisy traces do not pollute records."""

    value = " ".join(value.split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _utc_now() -> str:
    """Return the current UTC timestamp as ISO text."""

    return datetime.now(UTC).isoformat()
