"""Outer LangGraph runtime that routes through compliance review before DeepAgents."""

import asyncio
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from orange_agent.config import (
    AgentConfig,
    AttachmentParseNodeConfig,
    ComplianceReviewNodeConfig,
    DeepAgentsNodeConfig,
    GraphConfig,
    GraphNodesConfig,
    IntentMemoryRecallNodeConfig,
    IntentSplitNodeConfig,
    LongTermMemoryLoadNodeConfig,
    MemoryRouteGateNodeConfig,
    MessageContextComposeNodeConfig,
    QueryRewriteNodeConfig,
    ShortTermMemoryConfig,
    ShortTermMemoryLoadNodeConfig,
)
from orange_agent.graph.clarification import (
    CLARIFICATION_REQUEST_STATE_KEY,
    clarification_interrupt_payload,
)
from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
    AttachmentParseNode,
)
from orange_agent.graph.nodes.compliance_review import (
    BLOCKED_RESPONSE,
    ComplianceReviewNode,
)
from orange_agent.graph.nodes.intent_memory_recall import IntentMemoryRecallNode
from orange_agent.graph.nodes.intent_split import IntentSplitNode
from orange_agent.graph.nodes.long_term_memory_load import (
    LongTermMemoryLoadNode,
)
from orange_agent.graph.nodes.memory_route_gate import (
    MEMORY_ROUTE_RESULT_STATE_KEY,
    MemoryRouteGateNode,
)
from orange_agent.graph.nodes.message_context_compose import (
    MessageContextComposeNode,
    consumed_message_context_keys,
)
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QueryRewriteNode,
)
from orange_agent.graph.nodes.short_term_memory_load import ShortTermMemoryLoadNode
from orange_agent.graph.nodes.user_resident_memory import (
    UserResidentMemoryNode,
)

logger = logging.getLogger("orange_agent")

GRAPH_NODE_START_EVENT_NAME = "orange_graph_node_start"
GRAPH_NODE_START_KIND = "graph_node_start"
GRAPH_NODE_START_MESSAGES = {
    "compliance_review": "正在进行输入合规性校验",
    "user_resident_memory": "正在加载用户常驻记忆",
    "attachment_parse": "正在解析附件内容",
    "short_term_memory_load": "正在提取短期记忆",
    "long_term_memory_load": "正在组装用户长期记忆",
    "memory_route_gate": "正在判断是否需要重召回",
    "query_rewrite": "正在改写用户问题",
    "intent_split": "正在进行意图分析和拆分",
    "intent_memory_recall": "正在执行经验和预测搜索",
    "message_context_compose": "正在组装请求上下文",
    "deepagents": "正在调用核心 Agent",
    "blocked_response": "正在生成合规拦截回复",
}
GRAPH_ROUTE_MODES = {"fast_path", "rewrite_only", "full_recall", "clarify"}
OPTIONAL_MEMORY_FLOW_NODES = (
    "attachment_parse",
    "short_term_memory_load",
    "long_term_memory_load",
    "query_rewrite",
    "intent_split",
    "intent_memory_recall",
)


class OrangeGraphState(TypedDict, total=False):
    """State shared by the Orange outer graph nodes."""

    messages: list[Any]
    trace_id: str
    user_id: str
    session_id: str
    compliance_allowed: bool
    blocked_response: str
    system_constraints: str
    attachment_parse_result: list[dict[str, Any]]
    attachment_parse_complete: bool
    short_term_memory: dict[str, Any]
    user_long_term_memory: dict[str, Any]
    memory_route_result: dict[str, Any]
    query_rewrite_result: str
    query_rewrite_fallback_reason: str
    clarification_request: dict[str, Any]
    intent_split_result: list[dict[str, Any]]
    intent_memory_recall_result: list[dict[str, Any]]
    message_context_result: dict[str, Any]
    extra_context: str
    deepagents_event_debug: bool
    _skipped_graph_nodes: list[str]
    _graph_route_mode: str
    _runtime_started_at: float
    _deepagents_started_at: float


class TextChunk:
    """Minimal stream chunk shape consumed by the existing SSE service."""

    def __init__(self, content: str) -> None:
        """Store assistant text content for service delta extraction."""

        self.content = content


class OrangeGraphRuntime:
    """Compiled outer LangGraph plus a streaming adapter for DeepAgents events."""

    def __init__(
        self,
        *,
        graph: Any,
        deepagents_runtime: Any,
        compliance_node: ComplianceReviewNode,
        user_resident_memory_node: UserResidentMemoryNode,
        attachment_parse_node: AttachmentParseNode,
        short_term_memory_load_node: ShortTermMemoryLoadNode,
        long_term_memory_load_node: LongTermMemoryLoadNode,
        memory_route_gate_node: MemoryRouteGateNode,
        query_rewrite_node: QueryRewriteNode,
        intent_split_node: IntentSplitNode,
        intent_memory_recall_node: IntentMemoryRecallNode,
        message_context_compose_node: MessageContextComposeNode,
        graph_config: GraphConfig,
        deepagents_context_log_enabled: bool,
        checkpointer: Any | None = None,
    ) -> None:
        """Store graph dependencies used by direct and streaming execution paths."""

        self.graph = graph
        self.deepagents_runtime = deepagents_runtime
        self.compliance_node = compliance_node
        self.user_resident_memory_node = user_resident_memory_node
        self.attachment_parse_node = attachment_parse_node
        self.short_term_memory_load_node = short_term_memory_load_node
        self.long_term_memory_load_node = long_term_memory_load_node
        self.memory_route_gate_node = memory_route_gate_node
        self.query_rewrite_node = query_rewrite_node
        self.intent_split_node = intent_split_node
        self.intent_memory_recall_node = intent_memory_recall_node
        self.message_context_compose_node = message_context_compose_node
        self.graph_config = graph_config
        self.deepagents_context_log_enabled = deepagents_context_log_enabled
        self.checkpointer = checkpointer

    def __getitem__(self, key: str) -> Any:
        """Delegate mapping-style test/debug access to the DeepAgents runtime."""

        return self.deepagents_runtime[key]

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown runtime attributes to the wrapped DeepAgents runtime."""

        return getattr(self.deepagents_runtime, name)

    async def astream_events(
        self,
        input: Any,  # noqa: A002
        config: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        version: str = "v2",
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream graph node progress plus DeepAgents or a fixed block response."""

        if not isinstance(input, dict):
            async for event in self.deepagents_runtime.astream_events(
                input,
                config=config,
                context=context,
                version=version,
            ):
                yield event
            return

        await self._reset_deepagents_thread(config)
        graph_state = _input_with_runtime_identity(input, config=config, context=context)
        graph_state["_runtime_started_at"] = time.perf_counter()
        async for event in self._stream_graph(
            graph_state,
            raw_input=input,
            config=config,
            context=context,
            version=version,
        ):
            yield event

    async def _reset_deepagents_thread(self, config: dict[str, Any] | None) -> None:
        """Clear the inner DeepAgents checkpoint before a new (non-resume) turn.

        The inner DeepAgents runtime shares this checkpointer and keys its run by
        ``thread_id = session_id`` with an append-style message channel. Without a
        reset it would replay the previous turn's messages and restate stale
        answers. New turns enter through the dict input path and reset here;
        interrupt resumes use the Command input path, which skips this so the
        interrupted checkpoint stays available for resume.
        """

        checkpointer = self.checkpointer
        if checkpointer is None:
            return
        thread_id = _runtime_identity_value("session_id", config=config, context=None) or (
            _runtime_identity_value("thread_id", config=config, context=None)
        )
        if not thread_id:
            return
        deleter = getattr(checkpointer, "adelete_thread", None)
        try:
            if deleter is not None:
                await deleter(thread_id)
            elif hasattr(checkpointer, "delete_thread"):
                checkpointer.delete_thread(thread_id)
        except Exception:  # noqa: BLE001
            logger.warning(
                "agent.graph.deepagents.thread_reset_failed thread_id=%s",
                thread_id,
                exc_info=True,
            )

    async def ainvoke(
        self,
        input: Any,  # noqa: A002
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke the compiled outer graph for non-streaming callers."""

        context = kwargs.get("context") if isinstance(kwargs.get("context"), dict) else None
        graph_input = (
            _input_with_runtime_identity(input, config=config, context=context)
            if isinstance(input, dict)
            else input
        )
        if isinstance(graph_input, dict):
            graph_input["_runtime_started_at"] = time.perf_counter()
        return await self.graph.ainvoke(graph_input, config=config, **kwargs)

    async def _stream_graph(
        self,
        graph_state: OrangeGraphState,
        *,
        raw_input: dict[str, Any],
        config: dict[str, Any] | None,
        context: dict[str, Any] | None,
        version: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run the outer graph manually so streamed and non-streamed routes match."""

        node_configs = self.graph_config.nodes
        yield _graph_node_start_event("compliance_review")
        review_update = await _execute_graph_node(
            "compliance_review",
            self.compliance_node,
            graph_state,
            node_configs.compliance_review,
        )
        graph_state.update(review_update)
        if not graph_state.get("compliance_allowed", True):
            blocked_response = str(graph_state.get("blocked_response") or BLOCKED_RESPONSE)
            run_id = f"compliance-block-{uuid.uuid4()}"
            yield _graph_node_start_event("blocked_response")
            async for event in _stream_deepagents_events(
                "blocked_response",
                _blocked_response_events,
                graph_state,
                _blocked_response_guard_config(),
                blocked_response,
                run_id=run_id,
                input=raw_input,
            ):
                yield event
            return

        yield _graph_node_start_event("user_resident_memory")
        resident_update = await _execute_graph_node(
            "user_resident_memory",
            self.user_resident_memory_node,
            graph_state,
            node_configs.user_resident_memory,
        )
        graph_state.update(resident_update)

        yield _graph_node_start_event("memory_route_gate")
        route_update = await _execute_graph_node(
            "memory_route_gate",
            self.memory_route_gate_node,
            graph_state,
            node_configs.memory_route_gate,
        )
        graph_state.update(route_update)
        clarification_event = _clarification_interrupt_event(graph_state)
        if clarification_event is not None:
            yield clarification_event
            return

        for node_name in _route_execution_nodes(graph_state):
            yield _graph_node_start_event(node_name)
            update = await _execute_graph_node(
                node_name,
                self._node_callable(node_name),
                graph_state,
                getattr(node_configs, node_name),
            )
            graph_state.update(update)
            clarification_event = _clarification_interrupt_event(graph_state)
            if clarification_event is not None:
                yield clarification_event
                return

        yield _graph_node_start_event("message_context_compose")
        message_context_update = await _execute_graph_node(
            "message_context_compose",
            self.message_context_compose_node,
            graph_state,
            node_configs.message_context_compose,
        )
        graph_state.update(message_context_update)
        _pop_consumed_message_context(graph_state)
        deepagents_input = _deepagents_input_from_state(graph_state)
        _log_deepagents_context(
            graph_state,
            deepagents_input,
            enabled=self.deepagents_context_log_enabled,
        )
        graph_state["_deepagents_started_at"] = time.perf_counter()
        _log_graph_route_summary(graph_state, phase="pre_deepagents")
        yield _graph_node_start_event("deepagents")
        async for event in _stream_deepagents_events(
            "deepagents",
            self.deepagents_runtime.astream_events,
            graph_state,
            node_configs.deepagents,
            deepagents_input,
            config=config,
            context=context,
            version=version,
        ):
            yield event

    def _node_callable(self, node_name: str) -> Any:
        """Return the runtime dependency matching a routable graph node name."""

        node_callables = {
            "attachment_parse": self.attachment_parse_node,
            "short_term_memory_load": self.short_term_memory_load_node,
            "long_term_memory_load": self.long_term_memory_load_node,
            "query_rewrite": self.query_rewrite_node,
            "intent_split": self.intent_split_node,
            "intent_memory_recall": self.intent_memory_recall_node,
        }
        return node_callables[node_name]


async def _blocked_response_events(
    blocked_response: str,
    *,
    run_id: str,
    input: Any,  # noqa: A002
) -> AsyncIterator[dict[str, Any]]:
    """Yield the fixed compliance block response using DeepAgents-like events."""

    yield {
        "event": "on_chat_model_start",
        "name": "compliance_review_blocked_response",
        "run_id": run_id,
        "data": {"input": input},
    }
    yield {
        "event": "on_chat_model_stream",
        "name": "compliance_review_blocked_response",
        "run_id": run_id,
        "data": {"chunk": TextChunk(blocked_response)},
    }


def _route_after_compliance(state: OrangeGraphState) -> str:
    """Select the next graph node after compliance review."""

    if state.get("compliance_allowed", True):
        return "user_resident_memory"
    return "blocked_response"


def _route_after_memory_gate(state: OrangeGraphState) -> str:
    """Select the first optional memory-flow node after route classification."""

    if isinstance(state.get(CLARIFICATION_REQUEST_STATE_KEY), dict):
        return "clarification_interrupt"
    _store_route_metadata(state)
    nodes = _route_execution_nodes(state)
    if nodes:
        return nodes[0]
    return "message_context_compose"


def _route_after_optional_node(node_name: str, state: OrangeGraphState) -> str:
    """Select the next optional node for the active route plan."""

    if isinstance(state.get(CLARIFICATION_REQUEST_STATE_KEY), dict):
        return "clarification_interrupt"
    nodes = _route_execution_nodes(state)
    try:
        index = nodes.index(node_name)
    except ValueError:
        return "message_context_compose"
    next_index = index + 1
    if next_index < len(nodes):
        return nodes[next_index]
    return "message_context_compose"


def _route_execution_nodes(state: OrangeGraphState) -> list[str]:
    """Return graph nodes that should execute for the selected route mode."""

    route_mode = _route_mode(state)
    has_attachments = _state_has_attachments(state)
    nodes: list[str] = []
    if has_attachments:
        nodes.append("attachment_parse")
    if route_mode == "rewrite_only":
        nodes.extend(["short_term_memory_load", "query_rewrite"])
    elif route_mode == "full_recall":
        if "attachment_parse" not in nodes:
            nodes.append("attachment_parse")
        nodes.extend(
            [
                "short_term_memory_load",
                "long_term_memory_load",
                "query_rewrite",
                "intent_split",
                "intent_memory_recall",
            ]
        )
    elif route_mode == "fast_path":
        # fast_path skips the expensive recall nodes (long_term, query_rewrite,
        # intent_split, intent_memory_recall) but still loads short-term memory: recent
        # turns are near-free (tens of ms) and indispensable for in-session context such
        # as a name the user just assigned, so dropping them silently breaks continuity.
        nodes.append("short_term_memory_load")
    elif route_mode == "clarify":
        nodes = []
    state["_skipped_graph_nodes"] = [
        node for node in OPTIONAL_MEMORY_FLOW_NODES if node not in nodes
    ]
    state["_graph_route_mode"] = route_mode
    return nodes


def _route_mode(state: OrangeGraphState) -> str:
    """Return a validated route mode from graph state, defaulting to full recall."""

    route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
    if not isinstance(route, dict):
        return "full_recall"
    mode = str(route.get("mode", "")).strip()
    return mode if mode in GRAPH_ROUTE_MODES else "full_recall"


def _clarification_interrupt_event(state: OrangeGraphState) -> dict[str, Any] | None:
    """Return an interrupt-shaped event when graph nodes need user clarification."""

    request = state.get(CLARIFICATION_REQUEST_STATE_KEY)
    if not isinstance(request, dict):
        return None
    return {
        "event": "on_chain_start",
        "data": {"__interrupt__": [clarification_interrupt_payload(request)]},
    }


def _state_has_attachments(state: OrangeGraphState) -> bool:
    """Return whether runtime input carries any attachment context to parse."""

    attachment = state.get("attachment_context")
    return isinstance(attachment, dict) and bool(attachment)


def _store_route_metadata(state: OrangeGraphState) -> None:
    """Refresh route and skipped-node metadata for aggregate diagnostics."""

    _route_execution_nodes(state)


def _blocked_response_node(state: OrangeGraphState) -> dict[str, str]:
    """Return the configured assistant response for disallowed user input."""

    return {"blocked_response": state.get("blocked_response") or BLOCKED_RESPONSE}


def _clarification_interrupt_node(state: OrangeGraphState) -> dict[str, Any]:
    """Raise a LangGraph interrupt carrying the pending clarification request."""

    request = state.get(CLARIFICATION_REQUEST_STATE_KEY)
    payload = clarification_interrupt_payload(request if isinstance(request, dict) else {})
    interrupt(payload)
    return {}


def _graph_node_start_event(node: str) -> dict[str, Any]:
    """Build a public-safe custom runtime event for one graph node start."""

    return {
        "event": "on_custom_event",
        "name": GRAPH_NODE_START_EVENT_NAME,
        "run_id": f"orange-node-{node}-{uuid.uuid4()}",
        "data": {
            "kind": GRAPH_NODE_START_KIND,
            "node": node,
            "message": GRAPH_NODE_START_MESSAGES[node],
        },
    }


def _input_with_runtime_identity(
    input: dict[str, Any],  # noqa: A002
    *,
    config: dict[str, Any] | None,
    context: dict[str, Any] | None,
) -> OrangeGraphState:
    """Copy runtime input and attach trace, user, and session identity metadata."""

    state: OrangeGraphState = dict(input)
    for key in ("trace_id", "user_id", "session_id"):
        value = _runtime_identity_value(key, config=config, context=context)
        if value or key not in state:
            state[key] = value  # type: ignore[literal-required]
    return state


def _runtime_identity_value(
    key: str,
    *,
    config: dict[str, Any] | None,
    context: dict[str, Any] | None,
) -> str:
    """Return a runtime identity value from context, configurable, or metadata."""

    for container in (
        context,
        (config or {}).get("configurable") if isinstance(config, dict) else None,
        (config or {}).get("metadata") if isinstance(config, dict) else None,
    ):
        if isinstance(container, dict):
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _deepagents_input_from_state(state: OrangeGraphState) -> dict[str, Any]:
    """Build DeepAgents input using messages already prepared by graph nodes."""

    return {"messages": list(state.get("messages", []))}


def _log_deepagents_context(
    state: OrangeGraphState,
    deepagents_input: dict[str, Any],
    *,
    enabled: bool,
) -> None:
    """Log the complete input that will be passed into the core DeepAgents node."""

    if not enabled:
        return
    try:
        context_json = json.dumps(
            deepagents_input,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        messages = deepagents_input.get("messages")
        message_count = len(messages) if isinstance(messages, list) else 0
        logger.info(
            (
                "agent.graph.deepagents.context trace_id=%s user_id=%s session_id=%s "
                "message_count=%s context_chars=%s context_json=%s"
            ),
            state.get("trace_id", ""),
            state.get("user_id", ""),
            state.get("session_id", ""),
            message_count,
            len(context_json),
            context_json,
        )
    except Exception:
        logger.exception("agent.graph.deepagents.context_log_failed")


def _utc_now_iso() -> str:
    """Return a UTC timestamp string for cross-service lifecycle correlation."""

    return datetime.now(UTC).isoformat()


def _elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start time."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


def _graph_node_state_delta_summary(
    node: str,
    state: OrangeGraphState,
    result: Any,
) -> str:
    """Return a compact JSON summary of the state update produced by a graph node."""

    update = result if isinstance(result, dict) else {}
    summary: dict[str, Any] = {"updated_keys": sorted(str(key) for key in update)}
    if node == "query_rewrite":
        summary.update(_query_rewrite_delta_summary(state, update))
    elif node == "memory_route_gate":
        summary.update(_memory_route_delta_summary(update))
    elif node == "attachment_parse":
        summary.update(_attachment_parse_delta_summary(update))
    elif node == "intent_split":
        summary.update(_intent_split_delta_summary(update))
    elif node == "short_term_memory_load":
        summary.update(_short_term_memory_delta_summary(update))
    elif node == "long_term_memory_load":
        summary.update(_long_term_memory_delta_summary(update))
    elif node == "intent_memory_recall":
        summary.update(_intent_memory_recall_delta_summary(update))
    elif node == "message_context_compose":
        summary.update(_message_context_delta_summary(update))
    elif node == "compliance_review":
        summary.update(_compliance_delta_summary(update))
    elif node == "blocked_response":
        summary.update(_blocked_response_delta_summary(update))
    elif node == "deepagents":
        summary.update(_deepagents_delta_summary(update))
    return json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str)


def _query_rewrite_delta_summary(
    state: OrangeGraphState,
    update: dict[str, Any],
) -> dict[str, Any]:
    """Summarize original, rewritten query, and fallback reason for rewrite logs."""

    rewritten = update.get("query_rewrite_result")
    fallback_reason = update.get(QUERY_REWRITE_FALLBACK_REASON_STATE_KEY)
    return {
        "original_input": _latest_user_input_for_log(state),
        "rewritten_query": rewritten if isinstance(rewritten, str) else "",
        "rewrite_fallback_reason": fallback_reason if isinstance(fallback_reason, str) else "",
    }


def _memory_route_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize the route mode chosen for downstream recall flow logs."""

    route = update.get(MEMORY_ROUTE_RESULT_STATE_KEY)
    if not isinstance(route, dict):
        return {"memory_route_mode": "", "memory_route_reason": "", "memory_route_confidence": 0}
    confidence = route.get("confidence", 0)
    return {
        "memory_route_mode": str(route.get("mode", "")),
        "memory_route_reason": str(route.get("reason", "")),
        "memory_route_confidence": confidence if isinstance(confidence, int | float) else 0,
    }


def _attachment_parse_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize attachment parse output without logging parsed attachment content."""

    results = update.get(ATTACHMENT_PARSE_RESULT_STATE_KEY)
    result_items = results if isinstance(results, list) else []
    return {
        "attachment_count": len(result_items),
        "attachment_parse_complete": bool(
            update.get(ATTACHMENT_PARSE_COMPLETE_STATE_KEY, True)
        ),
        "parse_modes": [
            str(item.get("parse_mode", ""))
            for item in result_items
            if isinstance(item, dict)
        ],
    }


def _intent_split_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize structured sub-intents produced by the intent split node."""

    intents = update.get("intent_split_result")
    normalized = intents if isinstance(intents, list) else []
    return {
        "sub_intent_count": len(normalized),
        "sub_intents": [
            {
                "sub_intent": str(item.get("sub_intent", "")),
                "keywords": item.get("keywords", []),
                "intent_type": str(item.get("intent_type", "")),
            }
            for item in normalized
            if isinstance(item, dict)
        ],
    }


def _short_term_memory_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize how many short-term memory turns were injected."""

    memory = update.get("short_term_memory")
    if not isinstance(memory, dict):
        return {"injected_memory_count": 0, "pending_turns": 0, "recent_turns": 0}
    pending_count = _list_count(memory.get("pending_turns"))
    recent_count = _list_count(memory.get("recent_turns"))
    return {
        "injected_memory_count": pending_count + recent_count,
        "pending_turns": pending_count,
        "recent_turns": recent_count,
    }


def _long_term_memory_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize how many long-term memory records were injected by section."""

    memory = update.get("user_long_term_memory")
    if not isinstance(memory, dict):
        return {"injected_memory_count": 0, "section_counts": {}}
    section_counts = {
        str(section): _list_count(items)
        for section, items in memory.items()
        if isinstance(items, list)
    }
    return {
        "injected_memory_count": sum(section_counts.values()),
        "section_counts": section_counts,
    }


def _intent_memory_recall_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize injected fact lessons and prediction results from intent recall."""

    recalls = update.get("intent_memory_recall_result")
    recall_items = recalls if isinstance(recalls, list) else []
    fact_count = 0
    prediction_count = 0
    per_intent: list[dict[str, Any]] = []
    for recall in recall_items:
        if not isinstance(recall, dict):
            continue
        results = recall.get("results")
        result_items = results if isinstance(results, list) else []
        intent_fact_count = sum(
            1
            for item in result_items
            if isinstance(item, dict) and item.get("kind") != "prediction"
        )
        intent_prediction_count = sum(
            1
            for item in result_items
            if isinstance(item, dict) and item.get("kind") == "prediction"
        )
        fact_count += intent_fact_count
        prediction_count += intent_prediction_count
        per_intent.append(
            {
                "sub_intent": str(recall.get("sub_intent", "")),
                "experience_lesson_count": intent_fact_count,
                "prediction_count": intent_prediction_count,
            }
        )
    return {
        "experience_lesson_count": fact_count,
        "prediction_count": prediction_count,
        "per_intent": per_intent,
    }


def _message_context_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize message context composition without logging the full composed context."""

    context = update.get("message_context_result")
    messages = update.get("messages")
    return {
        "context_keys": sorted(str(key) for key in context) if isinstance(context, dict) else [],
        "message_count": _list_count(messages),
    }


def _compliance_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize compliance review state changes."""

    return {
        "compliance_allowed": bool(update.get("compliance_allowed", True)),
        "blocked_response_set": bool(update.get("blocked_response")),
    }


def _blocked_response_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize blocked response node output."""

    response = update.get("blocked_response")
    return {"blocked_response_chars": len(response) if isinstance(response, str) else 0}


def _deepagents_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize DeepAgents graph update shape without dumping full messages."""

    messages = update.get("messages")
    return {"message_count": _list_count(messages)}


def _latest_user_input_for_log(state: OrangeGraphState) -> str:
    """Extract the latest user message text from graph state for node delta logs."""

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
            return _message_content_for_log(content)
    return ""


def _message_content_for_log(content: Any) -> str:
    """Render message content into log-safe plain text without raising."""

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


def _list_count(value: Any) -> int:
    """Return the item count for lists and zero for other values."""

    return len(value) if isinstance(value, list) else 0


def _log_graph_node_start(node: str, state: OrangeGraphState) -> tuple[str, float]:
    """Log one graph node request with role, identity, and timing metadata."""

    started_at = _utc_now_iso()
    logger.info(
        (
            "agent.graph.node.start trace_id=%s session_id=%s user_id=%s node=%s "
            "node_role=%s started_at=%s ended_at=%s elapsed_ms=%s status=%s "
            "attempt=%s timeout_seconds=%s retry_attempts=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        node,
        GRAPH_NODE_START_MESSAGES.get(node, ""),
        started_at,
        "",
        "",
        "started",
        state.get("_node_attempt", ""),
        state.get("_node_timeout_seconds", ""),
        state.get("_node_retry_attempts", ""),
    )
    return started_at, time.perf_counter()


def _log_graph_node_end(
    node: str,
    state: OrangeGraphState,
    lifecycle: tuple[str, float],
    *,
    status: str,
    result: Any = None,
) -> None:
    """Log one graph node response with elapsed time and state update summary."""

    started_at, perf_started_at = lifecycle
    log = logger.error if status == "error" else logger.info
    log(
        (
            "agent.graph.node.end trace_id=%s session_id=%s user_id=%s node=%s "
            "node_role=%s started_at=%s ended_at=%s elapsed_ms=%s status=%s "
            "attempt=%s timeout_seconds=%s retry_attempts=%s state_delta=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        node,
        GRAPH_NODE_START_MESSAGES.get(node, ""),
        started_at,
        _utc_now_iso(),
        _elapsed_ms(perf_started_at),
        status,
        state.get("_node_attempt", ""),
        state.get("_node_timeout_seconds", ""),
        state.get("_node_retry_attempts", ""),
        _graph_node_state_delta_summary(node, state, result),
    )


def _log_graph_route_summary(state: OrangeGraphState, *, phase: str) -> None:
    """Log aggregate route and pre-DeepAgents timing for one graph execution."""

    started_at = state.get("_runtime_started_at")
    deepagents_started_at = state.get("_deepagents_started_at")
    route_mode = str(state.get("_graph_route_mode") or _route_mode(state))
    skipped_nodes = state.get("_skipped_graph_nodes")
    skipped = skipped_nodes if isinstance(skipped_nodes, list) else []
    pre_deepagents_ms = (
        max(0, int((deepagents_started_at - started_at) * 1000))
        if isinstance(started_at, int | float)
        and isinstance(deepagents_started_at, int | float)
        else ""
    )
    logger.info(
        (
            "agent.graph.route.summary trace_id=%s session_id=%s user_id=%s "
            "phase=%s route_mode=%s skipped_nodes=%s pre_deepagents_ms=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        phase,
        route_mode,
        ",".join(str(node) for node in skipped) or "none",
        pre_deepagents_ms,
    )


async def _execute_graph_node(
    node: str,
    node_callable: Any,
    state: OrangeGraphState,
    node_config: Any,
) -> Any:
    """Execute one graph node with timeout, retry, and paired lifecycle logs."""

    timeout_seconds = _node_timeout_seconds(node_config)
    retry_attempts = _node_retry_attempts(node_config)
    attempts = retry_attempts + 1
    last_error: BaseException | None = None

    for attempt in range(1, attempts + 1):
        _set_node_guard_log_context(
            state,
            attempt=attempt,
            timeout_seconds=timeout_seconds,
            retry_attempts=retry_attempts,
        )
        lifecycle = _log_graph_node_start(node, state)
        try:
            result = await asyncio.wait_for(
                _call_graph_node(node_callable, state),
                timeout=timeout_seconds,
            )
        except Exception as exc:
            last_error = exc
            _log_graph_node_end(node, state, lifecycle, status="error")
            if attempt <= retry_attempts:
                _log_node_retry(
                    node,
                    state,
                    attempt=attempt,
                    timeout_seconds=timeout_seconds,
                    retry_attempts=retry_attempts,
                    exc=exc,
                )
                continue
            raise
        _log_graph_node_end(node, state, lifecycle, status="success", result=result)
        return result

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"graph node {node} did not execute")


async def _call_graph_node(node_callable: Any, state: OrangeGraphState) -> Any:
    """Invoke a graph node and await awaitable return values."""

    result = node_callable(state)
    if inspect.isawaitable(result):
        return await result
    return result


def _node_timeout_seconds(node_config: Any) -> float:
    """Return the validated execution timeout from a node config."""

    return float(getattr(node_config, "timeout_seconds", 60.0))


def _node_retry_attempts(node_config: Any) -> int:
    """Return the validated extra retry count from a node config."""

    return int(getattr(node_config, "retry_attempts", 1))


def _blocked_response_guard_config() -> ShortTermMemoryLoadNodeConfig:
    """Return default non-DeepAgents guard settings for blocked response streaming."""

    return ShortTermMemoryLoadNodeConfig()


def _set_node_guard_log_context(
    state: OrangeGraphState,
    *,
    attempt: int,
    timeout_seconds: float,
    retry_attempts: int,
) -> None:
    """Attach transient guard metadata used only by graph lifecycle logging."""

    state["_node_attempt"] = attempt  # type: ignore[literal-required]
    state["_node_timeout_seconds"] = timeout_seconds  # type: ignore[literal-required]
    state["_node_retry_attempts"] = retry_attempts  # type: ignore[literal-required]


def _log_node_retry(
    node: str,
    state: OrangeGraphState,
    *,
    attempt: int,
    timeout_seconds: float,
    retry_attempts: int,
    exc: BaseException,
) -> None:
    """Log a graph node retry decision after a failed attempt."""

    logger.warning(
        (
            "agent.graph.node.retry trace_id=%s session_id=%s user_id=%s node=%s "
            "attempt=%s timeout_seconds=%s retry_attempts=%s error_type=%s error=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        node,
        attempt,
        timeout_seconds,
        retry_attempts,
        type(exc).__name__,
        str(exc),
    )


async def _stream_deepagents_events(
    node: str,
    stream_callable: Any,
    state: OrangeGraphState,
    node_config: Any,
    *args: Any,
    **kwargs: Any,
) -> AsyncIterator[dict[str, Any]]:
    """Stream node events with per-event timeout and pre-output retry."""

    timeout_seconds = _node_timeout_seconds(node_config)
    retry_attempts = _node_retry_attempts(node_config)
    attempts = retry_attempts + 1

    for attempt in range(1, attempts + 1):
        yielded_event = False
        _set_node_guard_log_context(
            state,
            attempt=attempt,
            timeout_seconds=timeout_seconds,
            retry_attempts=retry_attempts,
        )
        lifecycle = _log_graph_node_start(node, state)
        stream = stream_callable(*args, **kwargs)
        iterator = stream.__aiter__()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(
                        iterator.__anext__(),
                        timeout=timeout_seconds,
                    )
                except StopAsyncIteration:
                    _log_graph_node_end(node, state, lifecycle, status="success", result={})
                    return
                yielded_event = True
                yield event
        except Exception as exc:
            _log_graph_node_end(node, state, lifecycle, status="error")
            if yielded_event or attempt > retry_attempts:
                raise
            _log_node_retry(
                node,
                state,
                attempt=attempt,
                timeout_seconds=timeout_seconds,
                retry_attempts=retry_attempts,
                exc=exc,
            )


def _wrap_graph_node(node: str, node_callable: Any, node_config: Any) -> Any:
    """Return a StateGraph node callable decorated with lifecycle logging."""

    async def wrapped(
        state: OrangeGraphState,
        config: RunnableConfig | None = None,
    ) -> Any:
        """Attach config identity and execute the wrapped StateGraph node."""

        graph_state = _input_with_runtime_identity(state, config=config, context=None)
        return await _execute_graph_node(node, node_callable, graph_state, node_config)

    return wrapped


def _pop_consumed_message_context(state: OrangeGraphState) -> None:
    """Remove consumed context payloads in the manual streaming path to shrink state."""

    for key in consumed_message_context_keys():
        state.pop(key, None)  # type: ignore[misc]


def _graph_runtime_debug_enabled(state: OrangeGraphState) -> bool:
    """Return whether detailed graph lifecycle logging is enabled for this run."""

    return bool(state.get("deepagents_event_debug"))


def _graph_config_with_defaults(graph_config: Any) -> GraphConfig:
    """Merge partial graph config objects with default node guard settings."""

    if isinstance(graph_config, GraphConfig):
        return graph_config
    nodes = getattr(graph_config, "nodes", graph_config)
    return GraphConfig(
        nodes=GraphNodesConfig(
            compliance_review=_node_config_from_partial(
                nodes,
                "compliance_review",
                ComplianceReviewNodeConfig,
            ),
            attachment_parse=_node_config_from_partial(
                nodes,
                "attachment_parse",
                AttachmentParseNodeConfig,
            ),
            short_term_memory_load=_node_config_from_partial(
                nodes,
                "short_term_memory_load",
                ShortTermMemoryLoadNodeConfig,
            ),
            long_term_memory_load=_node_config_from_partial(
                nodes,
                "long_term_memory_load",
                LongTermMemoryLoadNodeConfig,
                default_config=LongTermMemoryLoadNodeConfig(enabled=False),
            ),
            memory_route_gate=_node_config_from_partial(
                nodes,
                "memory_route_gate",
                MemoryRouteGateNodeConfig,
            ),
            query_rewrite=_node_config_from_partial(
                nodes,
                "query_rewrite",
                QueryRewriteNodeConfig,
                default_config=QueryRewriteNodeConfig(enabled=False),
            ),
            intent_split=_node_config_from_partial(
                nodes,
                "intent_split",
                IntentSplitNodeConfig,
                default_config=IntentSplitNodeConfig(enabled=False),
            ),
            intent_memory_recall=_node_config_from_partial(
                nodes,
                "intent_memory_recall",
                IntentMemoryRecallNodeConfig,
            ),
            message_context_compose=_node_config_from_partial(
                nodes,
                "message_context_compose",
                MessageContextComposeNodeConfig,
            ),
            deepagents=_node_config_from_partial(
                nodes,
                "deepagents",
                DeepAgentsNodeConfig,
            ),
        )
    )


def _node_config_from_partial(
    nodes: Any,
    name: str,
    config_type: type[Any],
    *,
    default_config: Any | None = None,
) -> Any:
    """Create a typed node config from a partial object while preserving defaults."""

    raw_config = getattr(nodes, name, None)
    if isinstance(raw_config, config_type):
        return raw_config
    if raw_config is None:
        return default_config or config_type()
    if isinstance(raw_config, dict):
        values = raw_config
    else:
        values = {
            key: value
            for key, value in vars(raw_config).items()
            if not key.startswith("_")
        }
    return config_type(**values)


def build_orange_graph_runtime(
    *,
    deepagents_runtime: Any,
    graph_config: GraphConfig,
    memory_store: Any | None = None,
    memory_namespace_prefix: str = "orange-agent",
    checkpointer: Any | None = None,
    short_term_queue: Any | None = None,
    short_term_config: ShortTermMemoryConfig | None = None,
    agent_config: AgentConfig | None = None,
) -> OrangeGraphRuntime:
    """Build the outer LangGraph runtime with DeepAgents as the core node."""

    graph_config = _graph_config_with_defaults(graph_config)
    compliance_node = ComplianceReviewNode(graph_config.nodes.compliance_review)
    attachment_parse_config = getattr(
        graph_config.nodes,
        "attachment_parse",
        AttachmentParseNodeConfig(enabled=True),
    )
    attachment_parse_node = AttachmentParseNode(
        attachment_parse_config,
        agent_config=agent_config,
    )
    short_term_memory_load_config = getattr(
        graph_config.nodes,
        "short_term_memory_load",
        ShortTermMemoryLoadNodeConfig(enabled=True),
    )
    short_term_memory_load_node = ShortTermMemoryLoadNode(
        short_term_memory_load_config,
        short_term_config=short_term_config or ShortTermMemoryConfig(enabled=False),
        short_term_queue=short_term_queue,
        memory_store=memory_store,
    )
    long_term_memory_load_config = getattr(
        graph_config.nodes,
        "long_term_memory_load",
        LongTermMemoryLoadNodeConfig(enabled=False),
    )
    long_term_memory_load_node = LongTermMemoryLoadNode(
        long_term_memory_load_config,
        memory_store=memory_store,
        namespace_prefix=memory_namespace_prefix,
        agent_config=agent_config,
    )
    memory_route_gate_config = getattr(
        graph_config.nodes,
        "memory_route_gate",
        MemoryRouteGateNodeConfig(),
    )
    memory_route_gate_node = MemoryRouteGateNode(memory_route_gate_config)
    query_rewrite_config = getattr(
        graph_config.nodes,
        "query_rewrite",
        QueryRewriteNodeConfig(enabled=False),
    )
    query_rewrite_node = QueryRewriteNode(query_rewrite_config)
    intent_split_config = getattr(
        graph_config.nodes,
        "intent_split",
        IntentSplitNodeConfig(enabled=False),
    )
    intent_split_node = IntentSplitNode(intent_split_config)
    intent_memory_recall_config = getattr(
        graph_config.nodes,
        "intent_memory_recall",
        IntentMemoryRecallNodeConfig(enabled=True),
    )
    intent_memory_recall_node = IntentMemoryRecallNode(
        intent_memory_recall_config,
        memory_store=memory_store,
        agent_config=agent_config,
    )
    message_context_compose_config = getattr(
        graph_config.nodes,
        "message_context_compose",
        MessageContextComposeNodeConfig(),
    )
    message_context_compose_node = MessageContextComposeNode(
        message_context_compose_config,
    )
    # User resident memory node loads the mandatory system constraints
    # (config/ORANGE-AGENT.md) every turn before the route gate, into graph state.
    user_resident_memory_node = UserResidentMemoryNode(
        agent_config.memory.source_path if agent_config is not None else ""
    )
    deepagents_config = getattr(
        graph_config.nodes,
        "deepagents",
        DeepAgentsNodeConfig(context_log_enabled=True),
    )

    async def deepagents_node(
        state: OrangeGraphState,
        config: RunnableConfig | None = None,
    ) -> Any:
        """Delegate allowed graph state to the compiled DeepAgents runtime."""

        state["_deepagents_started_at"] = time.perf_counter()
        _store_route_metadata(state)
        _log_graph_route_summary(state, phase="pre_deepagents")
        deepagents_input = _deepagents_input_from_state(state)
        _log_deepagents_context(
            state,
            deepagents_input,
            enabled=deepagents_config.context_log_enabled,
        )
        return await deepagents_runtime.ainvoke(deepagents_input, config=config)

    graph = StateGraph(OrangeGraphState)
    graph.add_node(
        "compliance_review",
        _wrap_graph_node(
            "compliance_review",
            compliance_node,
            graph_config.nodes.compliance_review,
        ),
    )
    graph.add_node(
        "user_resident_memory",
        _wrap_graph_node(
            "user_resident_memory",
            user_resident_memory_node,
            graph_config.nodes.user_resident_memory,
        ),
    )
    graph.add_node(
        "attachment_parse",
        _wrap_graph_node(
            "attachment_parse",
            attachment_parse_node,
            graph_config.nodes.attachment_parse,
        ),
    )
    graph.add_node(
        "short_term_memory_load",
        _wrap_graph_node(
            "short_term_memory_load",
            short_term_memory_load_node,
            graph_config.nodes.short_term_memory_load,
        ),
    )
    graph.add_node(
        "long_term_memory_load",
        _wrap_graph_node(
            "long_term_memory_load",
            long_term_memory_load_node,
            graph_config.nodes.long_term_memory_load,
        ),
    )
    graph.add_node(
        "memory_route_gate",
        _wrap_graph_node(
            "memory_route_gate",
            memory_route_gate_node,
            graph_config.nodes.memory_route_gate,
        ),
    )
    graph.add_node(
        "query_rewrite",
        _wrap_graph_node(
            "query_rewrite",
            query_rewrite_node,
            graph_config.nodes.query_rewrite,
        ),
    )
    graph.add_node(
        "intent_split",
        _wrap_graph_node("intent_split", intent_split_node, graph_config.nodes.intent_split),
    )
    graph.add_node(
        "intent_memory_recall",
        _wrap_graph_node(
            "intent_memory_recall",
            intent_memory_recall_node,
            graph_config.nodes.intent_memory_recall,
        ),
    )
    graph.add_node(
        "message_context_compose",
        _wrap_graph_node(
            "message_context_compose",
            message_context_compose_node,
            graph_config.nodes.message_context_compose,
        ),
    )
    graph.add_node(
        "deepagents",
        _wrap_graph_node("deepagents", deepagents_node, graph_config.nodes.deepagents),
    )
    graph.add_node(
        "blocked_response",
        _wrap_graph_node(
            "blocked_response",
            _blocked_response_node,
            graph_config.nodes.compliance_review,
        ),
    )
    graph.add_node(
        "clarification_interrupt",
        _wrap_graph_node(
            "clarification_interrupt",
            _clarification_interrupt_node,
            graph_config.nodes.message_context_compose,
        ),
    )
    graph.set_entry_point("compliance_review")
    graph.add_conditional_edges(
        "compliance_review",
        _route_after_compliance,
        {
            "user_resident_memory": "user_resident_memory",
            "blocked_response": "blocked_response",
        },
    )
    graph.add_edge("user_resident_memory", "memory_route_gate")
    graph.add_conditional_edges(
        "memory_route_gate",
        _route_after_memory_gate,
        {
            "attachment_parse": "attachment_parse",
            "short_term_memory_load": "short_term_memory_load",
            "long_term_memory_load": "long_term_memory_load",
            "query_rewrite": "query_rewrite",
            "intent_split": "intent_split",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "message_context_compose",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "attachment_parse",
        lambda state: _route_after_optional_node("attachment_parse", state),
        {
            "short_term_memory_load": "short_term_memory_load",
            "long_term_memory_load": "long_term_memory_load",
            "query_rewrite": "query_rewrite",
            "intent_split": "intent_split",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "message_context_compose",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "short_term_memory_load",
        lambda state: _route_after_optional_node("short_term_memory_load", state),
        {
            "long_term_memory_load": "long_term_memory_load",
            "query_rewrite": "query_rewrite",
            "intent_split": "intent_split",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "message_context_compose",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "long_term_memory_load",
        lambda state: _route_after_optional_node("long_term_memory_load", state),
        {
            "query_rewrite": "query_rewrite",
            "intent_split": "intent_split",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "message_context_compose",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "query_rewrite",
        lambda state: _route_after_optional_node("query_rewrite", state),
        {
            "intent_split": "intent_split",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "message_context_compose",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "intent_split",
        lambda state: _route_after_optional_node("intent_split", state),
        {
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "message_context_compose",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_edge("intent_memory_recall", "message_context_compose")
    graph.add_edge("message_context_compose", "deepagents")
    graph.add_edge("deepagents", END)
    graph.add_edge("blocked_response", END)
    graph.add_edge("clarification_interrupt", END)
    compiled_graph = graph.compile(checkpointer=checkpointer)
    return OrangeGraphRuntime(
        graph=compiled_graph,
        deepagents_runtime=deepagents_runtime,
        compliance_node=compliance_node,
        user_resident_memory_node=user_resident_memory_node,
        attachment_parse_node=attachment_parse_node,
        short_term_memory_load_node=short_term_memory_load_node,
        long_term_memory_load_node=long_term_memory_load_node,
        memory_route_gate_node=memory_route_gate_node,
        query_rewrite_node=query_rewrite_node,
        intent_split_node=intent_split_node,
        intent_memory_recall_node=intent_memory_recall_node,
        message_context_compose_node=message_context_compose_node,
        graph_config=graph_config,
        deepagents_context_log_enabled=deepagents_config.context_log_enabled,
        checkpointer=checkpointer,
    )
