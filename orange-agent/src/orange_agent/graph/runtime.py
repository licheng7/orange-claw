"""Outer LangGraph runtime that routes through compliance review before DeepAgents."""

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

from orange_agent.config import (
    AgentConfig,
    DeepAgentsNodeConfig,
    GraphConfig,
    IntentMemoryRecallNodeConfig,
    IntentSplitNodeConfig,
    LongTermMemoryLoadNodeConfig,
    MessageContextComposeNodeConfig,
    QueryRewriteNodeConfig,
    ShortTermMemoryConfig,
    ShortTermMemoryLoadNodeConfig,
)
from orange_agent.graph.nodes.compliance_review import (
    BLOCKED_RESPONSE,
    ComplianceReviewNode,
)
from orange_agent.graph.nodes.intent_memory_recall import IntentMemoryRecallNode
from orange_agent.graph.nodes.intent_split import IntentSplitNode
from orange_agent.graph.nodes.long_term_memory_load import LongTermMemoryLoadNode
from orange_agent.graph.nodes.message_context_compose import (
    MessageContextComposeNode,
    consumed_message_context_keys,
)
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QueryRewriteNode,
)
from orange_agent.graph.nodes.short_term_memory_load import ShortTermMemoryLoadNode

logger = logging.getLogger("orange_agent")

GRAPH_NODE_START_EVENT_NAME = "orange_graph_node_start"
GRAPH_NODE_START_KIND = "graph_node_start"
GRAPH_NODE_START_MESSAGES = {
    "compliance_review": "正在进行输入合规性校验",
    "short_term_memory_load": "正在提取短期记忆",
    "long_term_memory_load": "正在组装用户长期记忆",
    "query_rewrite": "正在改写用户问题",
    "intent_split": "正在进行意图分析和拆分",
    "intent_memory_recall": "正在执行经验和预测搜索",
    "message_context_compose": "正在组装请求上下文",
    "deepagents": "正在调用核心 Agent",
    "blocked_response": "正在生成合规拦截回复",
}


class OrangeGraphState(TypedDict, total=False):
    """State shared by the Orange outer graph nodes."""

    messages: list[Any]
    trace_id: str
    user_id: str
    session_id: str
    compliance_allowed: bool
    blocked_response: str
    short_term_memory: dict[str, Any]
    user_long_term_memory: dict[str, Any]
    query_rewrite_result: str
    query_rewrite_fallback_reason: str
    intent_split_result: list[dict[str, Any]]
    intent_memory_recall_result: list[dict[str, Any]]
    message_context_result: dict[str, Any]
    extra_context: str
    deepagents_event_debug: bool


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
        short_term_memory_load_node: ShortTermMemoryLoadNode,
        long_term_memory_load_node: LongTermMemoryLoadNode,
        query_rewrite_node: QueryRewriteNode,
        intent_split_node: IntentSplitNode,
        intent_memory_recall_node: IntentMemoryRecallNode,
        message_context_compose_node: MessageContextComposeNode,
        deepagents_context_log_enabled: bool,
    ) -> None:
        """Store graph dependencies used by direct and streaming execution paths."""

        self.graph = graph
        self.deepagents_runtime = deepagents_runtime
        self.compliance_node = compliance_node
        self.short_term_memory_load_node = short_term_memory_load_node
        self.long_term_memory_load_node = long_term_memory_load_node
        self.query_rewrite_node = query_rewrite_node
        self.intent_split_node = intent_split_node
        self.intent_memory_recall_node = intent_memory_recall_node
        self.message_context_compose_node = message_context_compose_node
        self.deepagents_context_log_enabled = deepagents_context_log_enabled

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

        graph_state = _input_with_runtime_identity(input, config=config, context=context)
        yield _graph_node_start_event("compliance_review")
        review_update = await _execute_graph_node(
            "compliance_review",
            self.compliance_node,
            graph_state,
        )
        if review_update.get("compliance_allowed", True):
            graph_state.update(review_update)
            yield _graph_node_start_event("short_term_memory_load")
            short_term_memory_update = await _execute_graph_node(
                "short_term_memory_load",
                self.short_term_memory_load_node,
                graph_state,
            )
            graph_state.update(short_term_memory_update)
            yield _graph_node_start_event("long_term_memory_load")
            memory_update = await _execute_graph_node(
                "long_term_memory_load",
                self.long_term_memory_load_node,
                graph_state,
            )
            graph_state.update(memory_update)
            yield _graph_node_start_event("query_rewrite")
            query_rewrite_update = await _execute_graph_node(
                "query_rewrite",
                self.query_rewrite_node,
                graph_state,
            )
            graph_state.update(query_rewrite_update)
            yield _graph_node_start_event("intent_split")
            intent_update = await _execute_graph_node(
                "intent_split",
                self.intent_split_node,
                graph_state,
            )
            graph_state.update(intent_update)
            yield _graph_node_start_event("intent_memory_recall")
            recall_update = await _execute_graph_node(
                "intent_memory_recall",
                self.intent_memory_recall_node,
                graph_state,
            )
            graph_state.update(recall_update)
            yield _graph_node_start_event("message_context_compose")
            message_context_update = await _execute_graph_node(
                "message_context_compose",
                self.message_context_compose_node,
                graph_state,
            )
            graph_state.update(message_context_update)
            _pop_consumed_message_context(graph_state)
            deepagents_input = _deepagents_input_from_state(graph_state)
            _log_deepagents_context(
                graph_state,
                deepagents_input,
                enabled=self.deepagents_context_log_enabled,
            )
            yield _graph_node_start_event("deepagents")
            lifecycle = _log_graph_node_start("deepagents", graph_state)
            try:
                async for event in self.deepagents_runtime.astream_events(
                    deepagents_input,
                    config=config,
                    context=context,
                    version=version,
                ):
                    yield event
            except Exception:
                _log_graph_node_end("deepagents", graph_state, lifecycle, status="error")
                raise
            else:
                _log_graph_node_end(
                    "deepagents",
                    graph_state,
                    lifecycle,
                    status="success",
                    result={},
                )
            return

        blocked_response = str(review_update.get("blocked_response") or BLOCKED_RESPONSE)
        run_id = f"compliance-block-{uuid.uuid4()}"
        yield _graph_node_start_event("blocked_response")
        lifecycle = _log_graph_node_start("blocked_response", graph_state)
        try:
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
        except Exception:
            _log_graph_node_end("blocked_response", graph_state, lifecycle, status="error")
            raise
        else:
            _log_graph_node_end(
                "blocked_response",
                graph_state,
                lifecycle,
                status="success",
                result={"blocked_response": blocked_response},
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
        return await self.graph.ainvoke(graph_input, config=config, **kwargs)


def _route_after_compliance(state: OrangeGraphState) -> str:
    """Select the next graph node after compliance review."""

    if state.get("compliance_allowed", True):
        return "short_term_memory_load"
    return "blocked_response"


def _blocked_response_node(state: OrangeGraphState) -> dict[str, str]:
    """Return the configured assistant response for disallowed user input."""

    return {"blocked_response": state.get("blocked_response") or BLOCKED_RESPONSE}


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
            "node_role=%s started_at=%s ended_at=%s elapsed_ms=%s status=%s"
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
            "state_delta=%s"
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
        _graph_node_state_delta_summary(node, state, result),
    )


async def _execute_graph_node(
    node: str,
    node_callable: Any,
    state: OrangeGraphState,
) -> Any:
    """Execute one graph node while always writing paired lifecycle logs."""

    lifecycle = _log_graph_node_start(node, state)
    try:
        result = node_callable(state)
        if inspect.isawaitable(result):
            result = await result
    except Exception:
        _log_graph_node_end(node, state, lifecycle, status="error")
        raise
    _log_graph_node_end(node, state, lifecycle, status="success", result=result)
    return result


def _wrap_graph_node(node: str, node_callable: Any) -> Any:
    """Return a StateGraph node callable decorated with lifecycle logging."""

    async def wrapped(
        state: OrangeGraphState,
        config: RunnableConfig | None = None,
    ) -> Any:
        """Attach config identity and execute the wrapped StateGraph node."""

        graph_state = _input_with_runtime_identity(state, config=config, context=None)
        return await _execute_graph_node(node, node_callable, graph_state)

    return wrapped


def _pop_consumed_message_context(state: OrangeGraphState) -> None:
    """Remove consumed context payloads in the manual streaming path to shrink state."""

    for key in consumed_message_context_keys():
        state.pop(key, None)  # type: ignore[misc]


def _graph_runtime_debug_enabled(state: OrangeGraphState) -> bool:
    """Return whether detailed graph lifecycle logging is enabled for this run."""

    return bool(state.get("deepagents_event_debug"))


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

    compliance_node = ComplianceReviewNode(graph_config.nodes.compliance_review)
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
        MessageContextComposeNodeConfig(enabled=True),
    )
    message_context_compose_node = MessageContextComposeNode(message_context_compose_config)
    deepagents_config = getattr(
        graph_config.nodes,
        "deepagents",
        DeepAgentsNodeConfig(context_log_enabled=True),
    )

    async def deepagents_node(state: OrangeGraphState) -> Any:
        """Delegate allowed graph state to the compiled DeepAgents runtime."""

        deepagents_input = _deepagents_input_from_state(state)
        _log_deepagents_context(
            state,
            deepagents_input,
            enabled=deepagents_config.context_log_enabled,
        )
        return await deepagents_runtime.ainvoke(deepagents_input)

    graph = StateGraph(OrangeGraphState)
    graph.add_node("compliance_review", _wrap_graph_node("compliance_review", compliance_node))
    graph.add_node(
        "short_term_memory_load",
        _wrap_graph_node("short_term_memory_load", short_term_memory_load_node),
    )
    graph.add_node(
        "long_term_memory_load",
        _wrap_graph_node("long_term_memory_load", long_term_memory_load_node),
    )
    graph.add_node("query_rewrite", _wrap_graph_node("query_rewrite", query_rewrite_node))
    graph.add_node("intent_split", _wrap_graph_node("intent_split", intent_split_node))
    graph.add_node(
        "intent_memory_recall",
        _wrap_graph_node("intent_memory_recall", intent_memory_recall_node),
    )
    graph.add_node(
        "message_context_compose",
        _wrap_graph_node("message_context_compose", message_context_compose_node),
    )
    graph.add_node("deepagents", _wrap_graph_node("deepagents", deepagents_node))
    graph.add_node("blocked_response", _wrap_graph_node("blocked_response", _blocked_response_node))
    graph.set_entry_point("compliance_review")
    graph.add_conditional_edges(
        "compliance_review",
        _route_after_compliance,
        {
            "short_term_memory_load": "short_term_memory_load",
            "blocked_response": "blocked_response",
        },
    )
    graph.add_edge("short_term_memory_load", "long_term_memory_load")
    graph.add_edge("long_term_memory_load", "query_rewrite")
    graph.add_edge("query_rewrite", "intent_split")
    graph.add_edge("intent_split", "intent_memory_recall")
    graph.add_edge("intent_memory_recall", "message_context_compose")
    graph.add_edge("message_context_compose", "deepagents")
    graph.add_edge("deepagents", END)
    graph.add_edge("blocked_response", END)
    compiled_graph = graph.compile(checkpointer=checkpointer)
    return OrangeGraphRuntime(
        graph=compiled_graph,
        deepagents_runtime=deepagents_runtime,
        compliance_node=compliance_node,
        short_term_memory_load_node=short_term_memory_load_node,
        long_term_memory_load_node=long_term_memory_load_node,
        query_rewrite_node=query_rewrite_node,
        intent_split_node=intent_split_node,
        intent_memory_recall_node=intent_memory_recall_node,
        message_context_compose_node=message_context_compose_node,
        deepagents_context_log_enabled=deepagents_config.context_log_enabled,
    )
