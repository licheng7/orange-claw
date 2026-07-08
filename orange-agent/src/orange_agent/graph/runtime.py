"""Outer LangGraph runtime that routes through compliance review before DeepAgents."""

import asyncio
import inspect
import json
import logging
import re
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
    CurrentTaskContractGateNodeConfig,
    CurrentTaskContractNodeConfig,
    DeepAgentsNodeConfig,
    GraphConfig,
    GraphNodesConfig,
    IntentMemoryRecallNodeConfig,
    IntentSplitNodeConfig,
    LongTermMemoryLoadNodeConfig,
    MemoryRouteGateNodeConfig,
    MessageContextComposeNodeConfig,
    QueryAnalysisNodeConfig,
    QueryRewriteNodeConfig,
    ResponseRelevanceReviewNodeConfig,
    ShortTermMemoryConfig,
    ShortTermMemoryLoadNodeConfig,
    UserResidentMemoryNodeConfig,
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
from orange_agent.graph.nodes.current_task_contract import CurrentTaskContractNode
from orange_agent.graph.nodes.current_task_contract_gate import (
    CURRENT_TASK_CONTRACT_GATE_STATE_KEY,
    CurrentTaskContractGateNode,
)
from orange_agent.graph.nodes.intent_memory_recall import IntentMemoryRecallNode
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY, IntentSplitNode
from orange_agent.graph.nodes.long_term_memory_load import (
    USER_LONG_TERM_MEMORY_STATE_KEY,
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
from orange_agent.graph.nodes.query_analysis import QueryAnalysisNode
from orange_agent.graph.nodes.query_rewrite import (
    QUERY_REWRITE_FALLBACK_REASON_STATE_KEY,
    QUERY_REWRITE_STATE_KEY,
    QueryRewriteNode,
)
from orange_agent.graph.nodes.query_understanding import QueryUnderstandingNode
from orange_agent.graph.nodes.response_relevance_review import (
    RESPONSE_RELEVANCE_REVIEW_STATE_KEY,
    ResponseRelevanceReviewNode,
)
from orange_agent.graph.nodes.short_term_memory_load import ShortTermMemoryLoadNode
from orange_agent.graph.nodes.user_resident_memory import (
    UserResidentMemoryNode,
)
from orange_agent.prompts.graph_nodes import render_response_relevance_revision_system_message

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
    "query_understanding": "正在理解和改写用户问题",
    "query_rewrite": "正在改写用户问题",
    "query_analysis": "正在分析和改写用户问题",
    "intent_memory_recall": "正在执行经验和预测搜索",
    "current_task_contract": "正在锁定当前任务要求",
    "current_task_contract_gate": "正在核对当前任务契约",
    "current_task_contract_gate_safe_response": "正在生成当前任务缺口回复",
    "message_context_compose": "正在组装请求上下文",
    "deepagents": "正在调用核心 Agent",
    "response_relevance_review": "正在整理最终回复",
    "blocked_response": "正在生成合规拦截回复",
}
GRAPH_ROUTE_MODES = {"fast_path", "rewrite_only", "full_recall", "clarify"}
OPTIONAL_MEMORY_FLOW_NODES = (
    "attachment_parse",
    "short_term_memory_load",
    "long_term_memory_load",
    "query_understanding",
    "intent_memory_recall",
)
RESPONSE_RELEVANCE_REVISION_GUIDANCE_PREFIX = "内部质量调整指令"
CURRENT_TASK_CONTRACT_GATE_REVISION_GUIDANCE_PREFIX = "内部当前任务契约修正指令"
DEEPAGENTS_STEP_COUNT_STATE_KEY = "deepagents_step_count"
REPORT_PROGRESS_TOOL_NAME = "report_progress"
ROUTE_UPGRADED_AFTER_QUERY_UNDERSTANDING_STATE_KEY = (
    "_route_upgraded_after_query_understanding"
)
ROUTE_UPGRADE_REASON_STATE_KEY = "_route_upgrade_reason"
_CONTEXT_REQUIREMENT_UPGRADE_REASON = "context_requirement_after_query_understanding"
_DURABLE_CONTEXT_DEPENDENCY_MARKERS = (
    "记忆",
    "记得",
    "记住",
    "用户画像",
    "用户身份",
    "用户偏好",
    "用户资料",
    "我的资料",
    "我的信息",
    "我的名字",
    "我的昵称",
    "我的称呼",
    "我是谁",
    "该叫我",
    "叫我什么",
    "怎么叫我",
    "怎么称呼我",
    "称呼我",
    "昵称",
    "根据记忆",
    "从记忆",
    "聊天记录",
    "历史对话",
    "你知道我",
    "你应该知道",
    "以前告诉过你",
    "之前告诉过你",
    "上次告诉过你",
    "我说过",
    "我提过",
    "rememberme",
    "myname",
    "callme",
    "whatshouldyoucallme",
    "userprofile",
    "mypreference",
    "long-termmemory",
)
_DURABLE_CONTEXT_DEPENDENCY_PATTERNS = (
    r"我.{0,8}(名字|昵称|称呼|身份|偏好|习惯)",
    r"(叫|称呼).{0,8}(我|用户|自己)",
    r"(记得|记住).{0,12}(我|用户|名字|昵称|偏好|身份)",
    r"(以前|之前|上次).{0,8}(告诉|说过|提过)",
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
    resident_user_identity: list[dict[str, Any]]
    resident_user_preferences: list[dict[str, Any]]
    resident_recent_interests: list[dict[str, Any]]
    resident_explicit_memories: list[dict[str, Any]]
    resident_long_term_rules: list[dict[str, Any]]
    memory_route_result: dict[str, Any]
    query_rewrite_result: str
    query_rewrite_fallback_reason: str
    clarification_request: dict[str, Any]
    intent_split_result: list[dict[str, Any]]
    intent_memory_recall_result: list[dict[str, Any]]
    current_task_contract_result: dict[str, Any]
    current_task_contract_gate_result: dict[str, Any]
    message_context_result: dict[str, Any]
    extra_context: str
    response_relevance_review_result: dict[str, Any]
    deepagents_step_count: int
    deepagents_event_debug: bool
    _skipped_graph_nodes: list[str]
    _graph_route_mode: str
    _runtime_started_at: float
    _deepagents_started_at: float
    _deepagents_base_messages: list[Any]
    _last_deepagents_response: str
    _response_relevance_revision_attempts: int
    _current_task_contract_gate_revision_attempts: int


class TextChunk:
    """Minimal stream chunk shape consumed by the existing SSE service."""

    def __init__(self, content: str) -> None:
        """Store assistant text content for service delta extraction."""

        self.content = content


class DeepAgentsStepCounter:
    """Count meaningful internal DeepAgents model and tool steps from stream events."""

    def __init__(self) -> None:
        """Initialize the per-round step count and de-duplication state."""

        self.count = 0
        self._seen_model_runs: set[str] = set()
        self._seen_model_stream_runs: set[str] = set()
        self._seen_tool_runs: set[str] = set()
        self._seen_model_stream_without_run = False

    def record_event(self, event: dict[str, Any]) -> None:
        """Increment for model starts and non-progress tool starts in one DeepAgents round."""

        event_name = str(event.get("event", "")).strip()
        if event_name == "on_chat_model_start":
            self._record_run(event, self._seen_model_runs)
            return
        if event_name == "on_chat_model_stream":
            self._record_model_stream(event)
            return
        if event_name in {"on_chat_model_end", "on_chain_end"}:
            self._record_final_output_without_model_start(event)
            return
        if event_name == "on_tool_start" and not _is_deepagents_progress_event(event):
            self._record_run(event, self._seen_tool_runs)

    def _record_run(self, event: dict[str, Any], seen: set[str]) -> None:
        """Count one lifecycle run once, using run_id when available."""

        run_id = str(event.get("run_id", "")).strip()
        if run_id:
            if run_id in seen:
                return
            seen.add(run_id)
        self.count += 1

    def _record_model_stream(self, event: dict[str, Any]) -> None:
        """Count one model stream when providers omit the matching start event."""

        run_id = str(event.get("run_id", "")).strip()
        if run_id:
            if run_id in self._seen_model_runs or run_id in self._seen_model_stream_runs:
                return
            self._seen_model_stream_runs.add(run_id)
            self.count += 1
            return
        if self._seen_model_runs or self._seen_model_stream_without_run:
            return
        self._seen_model_stream_without_run = True
        self.count += 1

    def _record_final_output_without_model_start(self, event: dict[str, Any]) -> None:
        """Count final-only DeepAgents streams that omit model lifecycle events."""

        if (
            self._seen_model_runs
            or self._seen_model_stream_runs
            or self._seen_model_stream_without_run
        ):
            return
        if _final_event_response_text(event):
            self._record_model_stream(event)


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
        query_understanding_node: QueryUnderstandingNode,
        query_rewrite_node: QueryRewriteNode,
        intent_split_node: IntentSplitNode,
        query_analysis_node: QueryAnalysisNode,
        intent_memory_recall_node: IntentMemoryRecallNode,
        current_task_contract_node: CurrentTaskContractNode,
        current_task_contract_gate_node: CurrentTaskContractGateNode,
        message_context_compose_node: MessageContextComposeNode,
        response_relevance_review_node: ResponseRelevanceReviewNode,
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
        self.query_understanding_node = query_understanding_node
        self.query_rewrite_node = query_rewrite_node
        self.intent_split_node = intent_split_node
        self.query_analysis_node = query_analysis_node
        self.intent_memory_recall_node = intent_memory_recall_node
        self.current_task_contract_node = current_task_contract_node
        self.current_task_contract_gate_node = current_task_contract_gate_node
        self.message_context_compose_node = message_context_compose_node
        self.response_relevance_review_node = response_relevance_review_node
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
        _suppress_attachment_clarification(graph_state)
        clarification_event = _clarification_interrupt_event(graph_state)
        if clarification_event is not None:
            yield clarification_event
            return

        next_node = _route_after_memory_gate(graph_state)
        while next_node in OPTIONAL_MEMORY_FLOW_NODES:
            node_name = next_node
            yield _graph_node_start_event(node_name)
            update = await _execute_graph_node(
                node_name,
                self._node_callable(node_name),
                graph_state,
                _optional_node_guard_config(node_configs, node_name, graph_state),
            )
            graph_state.update(update)
            clarification_event = _clarification_interrupt_event(graph_state)
            if clarification_event is not None:
                yield clarification_event
                return
            attachment_block_response = _attachment_parse_block_response(graph_state)
            if attachment_block_response is not None:
                run_id = f"attachment-parse-block-{uuid.uuid4()}"
                graph_state["blocked_response"] = attachment_block_response
                yield _graph_node_start_event("blocked_response")
                async for event in _stream_deepagents_events(
                    "blocked_response",
                    _blocked_response_events,
                    graph_state,
                    _blocked_response_guard_config(),
                    attachment_block_response,
                    run_id=run_id,
                    input=raw_input,
                ):
                    yield event
                return
            next_node = _route_after_optional_node(node_name, graph_state)

        if next_node == "clarification_interrupt":
            clarification_event = _clarification_interrupt_event(graph_state)
            if clarification_event is not None:
                yield clarification_event
                return
        if next_node == "blocked_response":
            blocked_response = str(graph_state.get("blocked_response") or BLOCKED_RESPONSE)
            run_id = f"optional-block-{uuid.uuid4()}"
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

        yield _graph_node_start_event("current_task_contract")
        current_task_contract_update = await _execute_graph_node(
            "current_task_contract",
            self.current_task_contract_node,
            graph_state,
            node_configs.current_task_contract,
        )
        graph_state.update(current_task_contract_update)

        yield _graph_node_start_event("message_context_compose")
        message_context_update = await _execute_graph_node(
            "message_context_compose",
            self.message_context_compose_node,
            graph_state,
            node_configs.message_context_compose,
        )
        graph_state.update(message_context_update)
        _pop_consumed_message_context(graph_state)
        _log_message_context_output_state(
            graph_state,
            enabled=node_configs.message_context_compose.output_state_log_enabled,
        )
        if _current_task_contract_gate_active(node_configs.current_task_contract_gate):
            async for event in self._stream_deepagents_with_contract_gate(
                graph_state,
                config=config,
                context=context,
                version=version,
            ):
                yield event
            return
        if _response_relevance_review_active(node_configs.response_relevance_review):
            async for event in self._stream_deepagents_with_response_review(
                graph_state,
                config=config,
                context=context,
                version=version,
            ):
                yield event
            return
        deepagents_input = _deepagents_input_from_state(graph_state)
        _log_deepagents_context(
            graph_state,
            deepagents_input,
            enabled=self.deepagents_context_log_enabled,
        )
        graph_state["_deepagents_started_at"] = time.perf_counter()
        _log_graph_route_summary(graph_state, phase="pre_deepagents")
        deepagents_config, deepagents_context = _deepagents_runtime_metadata(
            config,
            context,
            graph_state,
        )
        yield _graph_node_start_event("deepagents")
        async for event in _stream_deepagents_events(
            "deepagents",
            self.deepagents_runtime.astream_events,
            graph_state,
            node_configs.deepagents,
            deepagents_input,
            config=deepagents_config,
            context=deepagents_context,
            version=version,
        ):
            yield event

    async def _stream_deepagents_with_contract_gate(
        self,
        graph_state: OrangeGraphState,
        *,
        config: dict[str, Any] | None,
        context: dict[str, Any] | None,
        version: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Buffer DeepAgents output until the current-task contract hard gate passes."""

        node_configs = self.graph_config.nodes
        _store_deepagents_base_messages(graph_state)
        while True:
            deepagents_input = _deepagents_input_from_state(graph_state)
            _log_deepagents_context(
                graph_state,
                deepagents_input,
                enabled=self.deepagents_context_log_enabled,
            )
            graph_state["_deepagents_started_at"] = time.perf_counter()
            _log_graph_route_summary(graph_state, phase="pre_deepagents")
            deepagents_config, deepagents_context = _deepagents_runtime_metadata(
                config,
                context,
                graph_state,
            )
            yield _graph_node_start_event("deepagents")

            buffered_events: list[dict[str, Any]] = []
            stream_text_parts: list[str] = []
            final_text = ""
            step_counter = DeepAgentsStepCounter()
            async for event in _stream_deepagents_events(
                "deepagents",
                self.deepagents_runtime.astream_events,
                graph_state,
                node_configs.deepagents,
                deepagents_input,
                config=deepagents_config,
                context=deepagents_context,
                version=version,
            ):
                step_counter.record_event(event)
                buffered_events.append(event)
                stream_text = _stream_event_text_delta(event)
                if stream_text:
                    stream_text_parts.append(stream_text)
                event_final_text = _final_event_response_text(event)
                if event_final_text:
                    final_text = event_final_text

            graph_state[DEEPAGENTS_STEP_COUNT_STATE_KEY] = step_counter.count
            candidate_text = "".join(stream_text_parts) or final_text
            graph_state["_last_deepagents_response"] = candidate_text
            yield _graph_node_start_event("current_task_contract_gate")
            gate_update = await _execute_graph_node(
                "current_task_contract_gate",
                self.current_task_contract_gate_node,
                graph_state,
                node_configs.current_task_contract_gate,
            )
            graph_state.update(gate_update)
            if not _current_task_contract_gate_passed(graph_state):
                if _current_task_contract_gate_should_revise(graph_state):
                    _prepare_current_task_contract_gate_revision(
                        graph_state,
                        node_configs.current_task_contract_gate,
                    )
                    continue
                safe_response = _current_task_contract_gate_safe_response(graph_state)
                run_id = f"contract-gate-safe-{uuid.uuid4()}"
                yield _graph_node_start_event("current_task_contract_gate_safe_response")
                async for event in _stream_deepagents_events(
                    "current_task_contract_gate_safe_response",
                    _fixed_text_events,
                    graph_state,
                    _blocked_response_guard_config(),
                    safe_response,
                    run_id=run_id,
                    input=deepagents_input,
                ):
                    yield event
                return

            if _response_relevance_review_active(node_configs.response_relevance_review):
                if _response_relevance_review_steps_below_threshold(
                    graph_state,
                    node_configs.response_relevance_review,
                ):
                    for event in buffered_events:
                        yield _sanitize_response_relevance_event(event)
                    return
                if _response_relevance_review_should_bypass(
                    graph_state,
                    node_configs.response_relevance_review,
                ):
                    for event in buffered_events:
                        yield _sanitize_response_relevance_event(event)
                    return
                review_update = await _execute_graph_node(
                    "response_relevance_review",
                    self.response_relevance_review_node,
                    graph_state,
                    node_configs.response_relevance_review,
                )
                graph_state.update(review_update)
                if _response_relevance_review_passed(graph_state):
                    for event in buffered_events:
                        yield _sanitize_response_relevance_event(event)
                    return
                if _response_relevance_review_limit_reached(
                    graph_state,
                    node_configs.response_relevance_review,
                ):
                    for event in buffered_events:
                        yield _sanitize_response_relevance_event(event)
                    return
                _prepare_response_relevance_revision(
                    graph_state,
                    node_configs.response_relevance_review,
                )
                continue

            for event in buffered_events:
                yield _sanitize_response_relevance_event(event)
            return

    async def _stream_deepagents_with_response_review(
        self,
        graph_state: OrangeGraphState,
        *,
        config: dict[str, Any] | None,
        context: dict[str, Any] | None,
        version: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Buffer DeepAgents rounds and replay only the final public-visible one."""

        node_configs = self.graph_config.nodes
        _store_deepagents_base_messages(graph_state)
        while True:
            deepagents_input = _deepagents_input_from_state(graph_state)
            _log_deepagents_context(
                graph_state,
                deepagents_input,
                enabled=self.deepagents_context_log_enabled,
            )
            graph_state["_deepagents_started_at"] = time.perf_counter()
            _log_graph_route_summary(graph_state, phase="pre_deepagents")
            deepagents_config, deepagents_context = _deepagents_runtime_metadata(
                config,
                context,
                graph_state,
            )
            yield _graph_node_start_event("deepagents")

            buffered_events: list[dict[str, Any]] = []
            stream_text_parts: list[str] = []
            final_text = ""
            step_counter = DeepAgentsStepCounter()
            async for event in _stream_deepagents_events(
                "deepagents",
                self.deepagents_runtime.astream_events,
                graph_state,
                node_configs.deepagents,
                deepagents_input,
                config=deepagents_config,
                context=deepagents_context,
                version=version,
            ):
                step_counter.record_event(event)
                buffered_events.append(event)
                stream_text = _stream_event_text_delta(event)
                if stream_text:
                    stream_text_parts.append(stream_text)
                event_final_text = _final_event_response_text(event)
                if event_final_text:
                    final_text = event_final_text

            graph_state[DEEPAGENTS_STEP_COUNT_STATE_KEY] = step_counter.count
            candidate_text = "".join(stream_text_parts) or final_text
            graph_state["_last_deepagents_response"] = candidate_text
            if _response_relevance_review_steps_below_threshold(
                graph_state,
                node_configs.response_relevance_review,
            ):
                logger.info(
                    (
                        "agent.graph.response_relevance_review.skipped_by_step_threshold "
                        "trace_id=%s session_id=%s user_id=%s steps=%s threshold=%s"
                    ),
                    graph_state.get("trace_id", ""),
                    graph_state.get("session_id", ""),
                    graph_state.get("user_id", ""),
                    _deepagents_step_count(graph_state),
                    node_configs.response_relevance_review.min_deepagents_steps,
                )
                for event in buffered_events:
                    yield _sanitize_response_relevance_event(event)
                return
            if _response_relevance_review_should_bypass(
                graph_state,
                node_configs.response_relevance_review,
            ):
                for event in buffered_events:
                    yield _sanitize_response_relevance_event(event)
                return

            review_update = await _execute_graph_node(
                "response_relevance_review",
                self.response_relevance_review_node,
                graph_state,
                node_configs.response_relevance_review,
            )
            graph_state.update(review_update)
            if _response_relevance_review_passed(graph_state):
                for event in buffered_events:
                    yield _sanitize_response_relevance_event(event)
                return
            if _response_relevance_review_limit_reached(
                graph_state,
                node_configs.response_relevance_review,
            ):
                for event in buffered_events:
                    yield _sanitize_response_relevance_event(event)
                return
            _prepare_response_relevance_revision(
                graph_state,
                node_configs.response_relevance_review,
            )

    def _node_callable(self, node_name: str) -> Any:
        """Return the runtime dependency matching a routable graph node name."""

        node_callables = {
            "attachment_parse": self.attachment_parse_node,
            "short_term_memory_load": self.short_term_memory_load_node,
            "long_term_memory_load": self.long_term_memory_load_node,
            "query_understanding": QueryUnderstandingNode(
                rewrite_node=self.query_rewrite_node,
                analysis_node=self.query_analysis_node,
            ),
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


async def _fixed_text_events(
    response_text: str,
    *,
    run_id: str,
    input: Any,  # noqa: A002
) -> AsyncIterator[dict[str, Any]]:
    """Yield a fixed assistant response using DeepAgents-like stream events."""

    yield {
        "event": "on_chat_model_start",
        "name": "current_task_contract_gate_safe_response",
        "run_id": run_id,
        "data": {"input": input},
    }
    yield {
        "event": "on_chat_model_stream",
        "name": "current_task_contract_gate_safe_response",
        "run_id": run_id,
        "data": {"chunk": TextChunk(response_text)},
    }


def _route_after_compliance(state: OrangeGraphState) -> str:
    """Select the next graph node after compliance review."""

    if state.get("compliance_allowed", True):
        return "user_resident_memory"
    return "blocked_response"


def _route_after_memory_gate(state: OrangeGraphState) -> str:
    """Select the first optional memory-flow node after route classification."""

    _suppress_attachment_clarification(state)
    if isinstance(state.get(CLARIFICATION_REQUEST_STATE_KEY), dict):
        return "clarification_interrupt"
    _store_route_metadata(state)
    nodes = _route_execution_nodes(state)
    if nodes:
        return nodes[0]
    return "message_context_compose"


def _route_after_optional_node(node_name: str, state: OrangeGraphState) -> str:
    """Select the next optional node, blocking or upgrading when context requires it."""

    _suppress_attachment_clarification(state)
    if isinstance(state.get(CLARIFICATION_REQUEST_STATE_KEY), dict):
        return "clarification_interrupt"
    attachment_block_response = _attachment_parse_block_response(state)
    if attachment_block_response is not None:
        state["blocked_response"] = attachment_block_response
        return "blocked_response"
    if node_name == "query_understanding" and _maybe_upgrade_route_after_query_understanding(
        state
    ):
        if _long_term_memory_loaded(state):
            return "intent_memory_recall"
        return "long_term_memory_load"
    if (
        node_name == "long_term_memory_load"
        and state.get(ROUTE_UPGRADED_AFTER_QUERY_UNDERSTANDING_STATE_KEY)
    ):
        return "intent_memory_recall"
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
        nodes.extend(["short_term_memory_load", "query_understanding"])
    elif route_mode == "full_recall":
        if "attachment_parse" not in nodes:
            nodes.append("attachment_parse")
        nodes.extend(
            [
                "short_term_memory_load",
                "long_term_memory_load",
                "query_understanding",
                "intent_memory_recall",
            ]
        )
    elif route_mode == "fast_path":
        # fast_path skips the expensive recall nodes (long_term, query_understanding,
        # intent_memory_recall) but still refreshes short-term state for compatibility.
        # Message composition owns the final decision and suppresses this history for
        # fast_path replies so stale turns cannot steer simple chat.
        nodes.append("short_term_memory_load")
    elif route_mode == "clarify":
        nodes = []
    state["_skipped_graph_nodes"] = [
        node for node in OPTIONAL_MEMORY_FLOW_NODES if node not in nodes
    ]
    state["_graph_route_mode"] = route_mode
    return nodes


def _maybe_upgrade_route_after_query_understanding(state: OrangeGraphState) -> bool:
    """Upgrade rewrite-only turns when the rewrite reveals durable context dependency."""

    if _route_mode(state) != "rewrite_only":
        return False
    original_input = _latest_user_input_for_log(state)
    rewritten_query = str(state.get(QUERY_REWRITE_STATE_KEY) or "").strip()
    if not _requires_durable_context(original_input, rewritten_query):
        return False

    previous_route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
    previous_mode = (
        str(previous_route.get("mode", "")).strip()
        if isinstance(previous_route, dict)
        else "rewrite_only"
    )
    upgraded_route = dict(previous_route) if isinstance(previous_route, dict) else {}
    upgraded_route.update(
        {
            "mode": "full_recall",
            "reason": _CONTEXT_REQUIREMENT_UPGRADE_REASON,
            "upgraded_from": previous_mode or "rewrite_only",
        }
    )
    state[MEMORY_ROUTE_RESULT_STATE_KEY] = upgraded_route
    state["_graph_route_mode"] = "full_recall"
    state[ROUTE_UPGRADED_AFTER_QUERY_UNDERSTANDING_STATE_KEY] = True
    state[ROUTE_UPGRADE_REASON_STATE_KEY] = _CONTEXT_REQUIREMENT_UPGRADE_REASON
    _ensure_context_upgrade_recall_intent(state, rewritten_query or original_input)
    logger.info(
        "agent.graph.route_context_upgrade trace_id=%s session_id=%s user_id=%s "
        "from_mode=%s to_mode=full_recall reason=%s",
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        previous_mode or "rewrite_only",
        _CONTEXT_REQUIREMENT_UPGRADE_REASON,
    )
    return True


def _requires_durable_context(*texts: str) -> bool:
    """Return whether query text indicates a need for durable user context."""

    for raw_text in texts:
        text = _compact_context_dependency_text(raw_text)
        if not text:
            continue
        if any(marker in text for marker in _DURABLE_CONTEXT_DEPENDENCY_MARKERS):
            return True
        if any(re.search(pattern, text) for pattern in _DURABLE_CONTEXT_DEPENDENCY_PATTERNS):
            return True
    return False


def _compact_context_dependency_text(raw_text: Any) -> str:
    """Normalize free text for route-upgrade dependency checks."""

    return re.sub(r"\s+", "", str(raw_text or "").strip().lower())


def _ensure_context_upgrade_recall_intent(
    state: OrangeGraphState,
    query: str,
) -> None:
    """Seed a single recall intent when upgrade follows a rewrite-only strategy."""

    existing = state.get(INTENT_SPLIT_STATE_KEY)
    if isinstance(existing, list) and existing:
        return
    normalized_query = str(query or "").strip()
    if not normalized_query:
        return
    state[INTENT_SPLIT_STATE_KEY] = [
        {
            "sub_intent": normalized_query,
            "keywords": [],
            "intent_type": "read",
            "source": _CONTEXT_REQUIREMENT_UPGRADE_REASON,
        }
    ]


def _long_term_memory_loaded(state: OrangeGraphState) -> bool:
    """Return whether long-term memory load has already populated this turn's state."""

    return USER_LONG_TERM_MEMORY_STATE_KEY in state and state.get(
        USER_LONG_TERM_MEMORY_STATE_KEY
    ) is not None


def _optional_node_guard_config(
    node_configs: Any,
    node_name: str,
    state: OrangeGraphState,
) -> Any:
    """Return the execution guard config for a routed optional node.

    ``query_understanding`` is a dispatcher rather than an independently
    configured model call, so its guard follows the child strategy selected by
    memory routing.
    """

    if node_name == "query_understanding":
        route_mode = _route_mode(state)
        if route_mode == "rewrite_only":
            return node_configs.query_rewrite
        return node_configs.query_analysis
    return getattr(node_configs, node_name)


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
        "data": {
            "__interrupt__": [
                _normalize_interrupt_payload_id(
                    clarification_interrupt_payload(request),
                    prefix="agent",
                )
            ]
        },
    }


def _suppress_attachment_clarification(state: OrangeGraphState) -> None:
    """Downgrade clarify routing to fast_path when attachments need parsing first."""

    if not _state_has_attachments(state):
        return
    route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
    if not isinstance(route, dict):
        return
    if str(route.get("mode", "")).strip() != "clarify":
        return
    if not isinstance(state.get(CLARIFICATION_REQUEST_STATE_KEY), dict):
        return
    logger.info(
        (
            "agent.graph.runtime.attachment_clarify_suppressed "
            "trace_id=%s session_id=%s user_id=%s reason=%s attachment_present=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        route.get("reason", ""),
        True,
    )
    state.pop(CLARIFICATION_REQUEST_STATE_KEY, None)
    route["mode"] = "fast_path"
    route["reason"] = "attachment_present_clarify_guard"
    route.pop("question", None)
    route.pop("options", None)


def _normalize_interrupt_payload_id(payload: dict[str, Any], *, prefix: str) -> dict[str, Any]:
    """Return an interrupt payload with a non-empty interrupt_id."""

    normalized = dict(payload)
    interrupt_id = str(normalized.get("interrupt_id") or "").strip()
    if not interrupt_id:
        normalized["interrupt_id"] = f"{prefix}-{uuid.uuid4().hex}"
    return normalized


def _state_has_attachments(state: OrangeGraphState) -> bool:
    """Return whether runtime input carries any attachment context to parse."""

    attachment = state.get("attachment_context")
    return isinstance(attachment, dict) and bool(attachment)


def _attachment_parse_block_response(state: OrangeGraphState) -> str | None:
    """Return a fixed response when an uploaded attachment has no usable text.

    Incomplete but usable extraction, such as a truncated long PDF, must continue
    through normal composition. Only fully unsupported parse results are blocked so
    the core agent does not answer a document-summary request from an error string.
    """

    if not _state_has_attachments(state):
        return None
    if state.get(ATTACHMENT_PARSE_COMPLETE_STATE_KEY) is not False:
        return None
    result = state.get(ATTACHMENT_PARSE_RESULT_STATE_KEY)
    items = result if isinstance(result, list) else []
    if not items:
        return None
    unsupported_items = [
        item
        for item in items
        if isinstance(item, dict)
        and str(item.get("parse_mode", "")).strip() == "unsupported"
    ]
    if len(unsupported_items) != len(items):
        return None
    reason = _attachment_parse_failure_reason(unsupported_items)
    return (
        "附件已收到，但内容解析失败，当前无法基于附件生成总结。"
        f"原因：{reason} 请重新上传可解析的文件，或把文档正文粘贴到输入框后再发送。"
    )


def _attachment_parse_failure_reason(items: list[dict[str, Any]]) -> str:
    """Return a concise user-facing reason from unsupported attachment parse results."""

    reasons = [
        str(item.get("parsed_text", "")).strip()
        for item in items
        if str(item.get("parsed_text", "")).strip()
    ]
    if not reasons:
        return "附件没有产生可用解析文本。"
    return reasons[0]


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


def _response_relevance_cleanup_node(state: OrangeGraphState) -> dict[str, Any]:
    """Return a sanitized update that removes response-review details from final state."""

    messages = state.get("messages")
    filtered_messages = (
        [
            message
            for message in messages
            if not _is_internal_revision_guidance_message(message)
        ]
        if isinstance(messages, list)
        else []
    )
    return {
        "messages": filtered_messages,
        RESPONSE_RELEVANCE_REVIEW_STATE_KEY: {},
        "_last_deepagents_response": "",
        "_deepagents_base_messages": [],
    }


def _current_task_contract_gate_safe_response_node(
    state: OrangeGraphState,
) -> dict[str, Any]:
    """Append the fail-closed contract-gate safe response to graph messages."""

    response = _current_task_contract_gate_safe_response(state)
    messages = list(state.get("messages", [])) if isinstance(state.get("messages"), list) else []
    return {
        "messages": [*messages, {"role": "assistant", "content": response}],
        "_last_deepagents_response": response,
    }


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


def _deepagents_runtime_metadata(
    config: dict[str, Any] | None,
    context: dict[str, Any] | None,
    state: OrangeGraphState,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return config/context copies enriched with route metadata for middleware.

    The outer graph owns route selection, while DeepAgents middleware only sees
    request config/context. This copies the caller-provided dictionaries and adds
    the selected route mode plus attachment parse status so middleware can enforce
    direct-answer tool policy without reaching back into graph state.
    """

    metadata = _deepagents_route_metadata(state)
    next_context = dict(context or {})
    next_context.update(metadata)
    if config is None:
        return None, next_context
    next_config = dict(config)
    configurable = next_config.get("configurable")
    next_config["configurable"] = {
        **(configurable if isinstance(configurable, dict) else {}),
        **metadata,
    }
    existing_metadata = next_config.get("metadata")
    next_config["metadata"] = {
        **(existing_metadata if isinstance(existing_metadata, dict) else {}),
        **metadata,
    }
    return next_config, next_context


def _deepagents_route_metadata(state: OrangeGraphState) -> dict[str, Any]:
    """Build route metadata fields consumed by DeepAgents middleware."""

    route_mode = state.get("_graph_route_mode")
    if not isinstance(route_mode, str) or not route_mode.strip():
        route_mode = _route_mode(state)
    route = state.get(MEMORY_ROUTE_RESULT_STATE_KEY)
    route_reason = str(route.get("reason") or "") if isinstance(route, dict) else ""
    contract = state.get("current_task_contract_result")
    tool_policy = (
        contract.get("tool_policy")
        if isinstance(contract, dict) and isinstance(contract.get("tool_policy"), dict)
        else {}
    )
    return {
        "graph_route_mode": route_mode,
        "memory_route_mode": route_mode,
        "memory_route_reason": route_reason,
        "current_task_tool_policy_mode": str(tool_policy.get("mode") or "optional"),
        "current_task_tool_policy_reason": str(tool_policy.get("reason") or ""),
        "has_attachment": _state_has_attachments(state),
        "attachment_parse_complete": bool(
            state.get(ATTACHMENT_PARSE_COMPLETE_STATE_KEY, True)
        ),
    }


def _store_deepagents_base_messages(state: OrangeGraphState) -> None:
    """Capture the pre-DeepAgents messages used as the base for revision retries."""

    if "_deepagents_base_messages" in state:
        return
    state["_deepagents_base_messages"] = list(state.get("messages", []))


def _current_task_contract_gate_active(
    config: CurrentTaskContractGateNodeConfig,
) -> bool:
    """Return whether final responses must pass the current-task contract gate."""

    return bool(config.enabled)


def _current_task_contract_gate_result(state: OrangeGraphState) -> dict[str, Any]:
    """Return the latest current-task contract gate result."""

    result = state.get(CURRENT_TASK_CONTRACT_GATE_STATE_KEY)
    return result if isinstance(result, dict) else {}


def _current_task_contract_gate_passed(state: OrangeGraphState) -> bool:
    """Return whether the latest gate result allows candidate emission."""

    result = _current_task_contract_gate_result(state)
    if not result:
        return True
    return bool(result.get("passed", False))


def _current_task_contract_gate_should_revise(state: OrangeGraphState) -> bool:
    """Return whether the latest gate result asks for another DeepAgents round."""

    result = _current_task_contract_gate_result(state)
    return str(result.get("action") or "") == "revise"


def _current_task_contract_gate_safe_response(state: OrangeGraphState) -> str:
    """Return the safe response selected by the hard gate."""

    result = _current_task_contract_gate_result(state)
    response = str(result.get("safe_response") or "").strip()
    if response:
        return response
    return "我还不能给出稳定答复：当前输入缺少必要信息。"


def _prepare_current_task_contract_gate_revision(
    state: OrangeGraphState,
    config: CurrentTaskContractGateNodeConfig,
) -> None:
    """Rewrite DeepAgents messages with one internal hard-gate revision instruction."""

    result = _current_task_contract_gate_result(state)
    missing = result.get("missing_requirements")
    missing_items = [
        str(item).strip()
        for item in missing
        if str(item).strip()
    ] if isinstance(missing, list) else []
    reason = str(result.get("reason") or "current task contract gate failed")
    guidance = _current_task_contract_gate_revision_message(reason, missing_items)
    base_messages = state.get("_deepagents_base_messages")
    messages = list(base_messages) if isinstance(base_messages, list) else list(
        state.get("messages", [])
    )
    attempts = min(
        config.max_revision_attempts,
        _current_task_contract_gate_revision_attempts(state) + 1,
    )
    state["_current_task_contract_gate_revision_attempts"] = attempts
    state["messages"] = _messages_with_internal_revision_guidance(messages, guidance)
    state.pop(CURRENT_TASK_CONTRACT_GATE_STATE_KEY, None)  # type: ignore[misc]
    state.pop("_last_deepagents_response", None)  # type: ignore[misc]
    logger.info(
        (
            "agent.graph.current_task_contract_gate.revision_requested "
            "trace_id=%s session_id=%s user_id=%s attempt=%s/%s reason=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        attempts,
        config.max_revision_attempts,
        reason,
    )


def _current_task_contract_gate_revision_attempts(state: OrangeGraphState) -> int:
    """Return the number of hard-gate DeepAgents revision attempts already requested."""

    attempts = state.get("_current_task_contract_gate_revision_attempts", 0)
    return attempts if isinstance(attempts, int) else 0


def _current_task_contract_gate_revision_message(
    reason: str,
    missing_requirements: list[str],
) -> str:
    """Return hidden guidance for a retry after hard-gate failure."""

    missing_text = "；".join(missing_requirements) or "请逐项覆盖当前任务契约 must_answer。"
    return (
        f"{CURRENT_TASK_CONTRACT_GATE_REVISION_GUIDANCE_PREFIX}：上一版回复未通过当前任务契约。"
        f"原因：{reason}；必须补全：{missing_text}。"
        "请只围绕本轮用户输入作答；历史、记忆、工具结果只能支撑当前任务，不能替代当前问题。"
        "最终回复严禁提及契约检查、重试、内部修正或本条指导消息。"
    )


def _response_relevance_review_active(
    config: ResponseRelevanceReviewNodeConfig,
) -> bool:
    """Return whether response review can run for this runtime path."""

    return config.enabled and config.is_model_configured()


def _deepagents_step_count(state: OrangeGraphState) -> int:
    """Return the sanitized DeepAgents step count recorded for the latest round."""

    raw_count = state.get(DEEPAGENTS_STEP_COUNT_STATE_KEY, 0)
    if not isinstance(raw_count, int):
        return 0
    return max(raw_count, 0)


def _deepagents_step_count_from_result(result: Any) -> int:
    """Return a DeepAgents step count from invoke output, falling back to one step."""

    if isinstance(result, dict):
        raw_count = result.get(DEEPAGENTS_STEP_COUNT_STATE_KEY)
        if isinstance(raw_count, int) and not isinstance(raw_count, bool):
            return max(raw_count, 0)
    return 1


def _response_relevance_review_steps_below_threshold(
    state: OrangeGraphState,
    config: ResponseRelevanceReviewNodeConfig,
) -> bool:
    """Return whether a configured step threshold should skip response review."""

    threshold = config.min_deepagents_steps
    return _deepagents_step_count(state) <= threshold


def _is_deepagents_progress_event(event: dict[str, Any]) -> bool:
    """Return whether a DeepAgents tool event belongs to the progress reporter."""

    return str(event.get("name") or "").strip() == REPORT_PROGRESS_TOOL_NAME


def _response_relevance_review_should_bypass(
    state: OrangeGraphState,
    config: ResponseRelevanceReviewNodeConfig,
) -> bool:
    """Return whether a revised DeepAgents round should finish without review."""

    attempts = _response_relevance_revision_attempts(state)
    return attempts > 0 and attempts >= config.max_revision_attempts


def _response_relevance_review_limit_reached(
    state: OrangeGraphState,
    config: ResponseRelevanceReviewNodeConfig,
) -> bool:
    """Return whether no further DeepAgents revision may be requested."""

    attempts = _response_relevance_revision_attempts(state)
    return attempts >= config.max_revision_attempts


def _response_relevance_revision_attempts(state: OrangeGraphState) -> int:
    """Return the number of extra DeepAgents revision attempts already requested."""

    raw_attempts = state.get("_response_relevance_revision_attempts", 0)
    return raw_attempts if isinstance(raw_attempts, int) else 0


def _response_relevance_review_passed(state: OrangeGraphState) -> bool:
    """Return whether the latest relevance review result allows final output."""

    result = state.get(RESPONSE_RELEVANCE_REVIEW_STATE_KEY)
    if not isinstance(result, dict):
        return True
    return bool(result.get("passed", True))


def _prepare_response_relevance_revision(
    state: OrangeGraphState,
    config: ResponseRelevanceReviewNodeConfig,
) -> None:
    """Rewrite DeepAgents messages with one internal revision guidance system message."""

    result = state.get(RESPONSE_RELEVANCE_REVIEW_STATE_KEY)
    review = result if isinstance(result, dict) else {}
    score = review.get("relevance_score", 0.0)
    suggestions = review.get("suggestions", [])
    missing_requirements = review.get("missing_requirements", [])
    if isinstance(missing_requirements, list) and missing_requirements:
        missing_text = "；".join(
            str(item).strip() for item in missing_requirements if str(item).strip()
        )
        if missing_text:
            suggestions = [
                f"补全遗漏的当前任务要求：{missing_text}",
                *(suggestions if isinstance(suggestions, list) else []),
            ]
    guidance = render_response_relevance_revision_system_message(
        relevance_score=float(score) if isinstance(score, int | float) else 0.0,
        reason=str(review.get("reason") or ""),
        suggestions=suggestions if isinstance(suggestions, list) else [],
    )
    base_messages = state.get("_deepagents_base_messages")
    messages = list(base_messages) if isinstance(base_messages, list) else list(
        state.get("messages", [])
    )
    attempts = min(
        config.max_revision_attempts,
        _response_relevance_revision_attempts(state) + 1,
    )
    state["_response_relevance_revision_attempts"] = attempts
    state["messages"] = _messages_with_internal_revision_guidance(messages, guidance)
    state.pop(RESPONSE_RELEVANCE_REVIEW_STATE_KEY, None)  # type: ignore[misc]
    state.pop("_last_deepagents_response", None)  # type: ignore[misc]
    logger.info(
        (
            "agent.graph.response_relevance_review.revision_requested "
            "trace_id=%s session_id=%s user_id=%s attempt=%s/%s score=%s"
        ),
        state.get("trace_id", ""),
        state.get("session_id", ""),
        state.get("user_id", ""),
        attempts,
        config.max_revision_attempts,
        score if isinstance(score, int | float) else "",
    )


def _cleanup_response_relevance_internal_state(state: OrangeGraphState) -> None:
    """Remove review-only state and internal guidance before graph completion."""

    state.pop(RESPONSE_RELEVANCE_REVIEW_STATE_KEY, None)  # type: ignore[misc]
    state.pop("_last_deepagents_response", None)  # type: ignore[misc]
    state.pop("_deepagents_base_messages", None)  # type: ignore[misc]
    messages = state.get("messages")
    if isinstance(messages, list):
        state["messages"] = [
            message
            for message in messages
            if not _is_internal_revision_guidance_message(message)
        ]


def _is_internal_revision_guidance_message(message: Any) -> bool:
    """Return whether a message is the hidden revision guidance system message."""

    if isinstance(message, dict):
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content", "")
    else:
        role = str(getattr(message, "role", getattr(message, "type", ""))).lower()
        content = getattr(message, "content", "")
    return role in {"system"} and isinstance(content, str) and content.startswith(
        (
            RESPONSE_RELEVANCE_REVISION_GUIDANCE_PREFIX,
            CURRENT_TASK_CONTRACT_GATE_REVISION_GUIDANCE_PREFIX,
        )
    )


def _messages_with_internal_revision_guidance(
    messages: list[Any],
    guidance: str,
) -> list[Any]:
    """Insert the internal revision message before the latest user message."""

    guidance_message = {"role": "system", "content": guidance}
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        role = ""
        if isinstance(message, dict):
            role = str(message.get("role", "")).strip().lower()
        else:
            role = str(getattr(message, "role", getattr(message, "type", ""))).lower()
        if role in {"user", "human"}:
            return [*messages[:index], guidance_message, *messages[index:]]
    return [*messages, guidance_message]


def _stream_event_text_delta(event: dict[str, Any]) -> str:
    """Extract streamed assistant text from one DeepAgents stream event."""

    if str(event.get("event", "")).strip() != "on_chat_model_stream":
        return ""
    return _extract_text_from_value(_event_data(event).get("chunk"), assistant_only=False)


def _final_event_response_text(event: dict[str, Any]) -> str:
    """Extract final assistant text from non-stream DeepAgents completion events."""

    event_name = str(event.get("event", "")).strip()
    if event_name not in {"on_chat_model_end", "on_chain_end"}:
        return ""
    return _extract_final_response_text(_event_data(event).get("output"))

def _sanitize_response_relevance_event(event: dict[str, Any]) -> dict[str, Any]:
    """Return a replay-safe event with hidden revision guidance removed."""

    event_name = str(event.get("event", "")).strip()
    if event_name not in {
        "on_chat_model_start",
        "on_chat_model_end",
        "on_chain_start",
        "on_chain_end",
    }:
        return event
    data = _event_data(event)
    if "input" not in data and "output" not in data:
        return event
    sanitized = dict(event)
    sanitized_data = dict(data)
    for key in ("input", "output"):
        if key in data:
            sanitized_data[key] = _sanitize_response_relevance_payload(data.get(key))
    sanitized["data"] = sanitized_data
    return sanitized


def _sanitize_response_relevance_payload(value: Any) -> Any:
    """Remove internal revision guidance from nested event input/output payloads."""

    if _is_internal_revision_guidance_message(value):
        return None
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if _is_internal_revision_guidance_message(item):
                continue
            sanitized[key] = _sanitize_response_relevance_payload(item)
        messages = sanitized.get("messages")
        if isinstance(messages, list):
            sanitized["messages"] = [
                message
                for message in messages
                if not _is_internal_revision_guidance_message(message)
            ]
        return sanitized
    if isinstance(value, list):
        return [
            _sanitize_response_relevance_payload(item)
            for item in value
            if not _is_internal_revision_guidance_message(item)
        ]
    return value


def _event_data(event: dict[str, Any]) -> dict[str, Any]:
    """Return event data as a mapping, or an empty mapping for malformed events."""

    data = event.get("data")
    return data if isinstance(data, dict) else {}


def _extract_final_response_text(value: Any) -> str:
    """Extract assistant text from a completed DeepAgents output payload."""

    if _is_message_like(value):
        return _extract_assistant_message_text(value)
    text = _extract_text_from_value(value, assistant_only=False)
    if text:
        return text
    if isinstance(value, dict):
        messages = value.get("messages")
        if isinstance(messages, list):
            text = _extract_final_response_text(messages)
            if text:
                return text
        for key in ("output", "response", "generations"):
            text = _extract_final_response_text(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, list):
        for item in reversed(value):
            text = _extract_final_response_text(item)
            if text:
                return text
    return ""


def _is_message_like(value: Any) -> bool:
    """Return whether a value looks like a LangChain chat message."""

    if isinstance(value, dict):
        return "role" in value or "type" in value
    class_name = type(value).__name__.lower()
    return class_name.endswith("message") or class_name.endswith("messagechunk")


def _message_role(value: Any) -> str:
    """Return a normalized chat-message role from dict or object shapes."""

    if isinstance(value, dict):
        return str(value.get("role") or value.get("type") or "").strip().lower()
    return (
        str(getattr(value, "role", None) or getattr(value, "type", None) or type(value).__name__)
        .strip()
        .lower()
    )


def _extract_assistant_message_text(value: Any) -> str:
    """Extract text only from assistant/AI final messages, never user messages."""

    role = _message_role(value)
    if role not in {"assistant", "ai", "aimessage", "aimessagechunk"}:
        return ""
    return _extract_text_from_value(value, assistant_only=False)


def _extract_text_from_value(value: Any, *, assistant_only: bool) -> str:
    """Extract text from message, chunk, dict, or plain string payload shapes."""

    if assistant_only and _is_message_like(value):
        return _extract_assistant_message_text(value)
    content = value.get("content") if isinstance(value, dict) else getattr(value, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        return "".join(text_parts)
    text = value.get("text") if isinstance(value, dict) else getattr(value, "text", None)
    if isinstance(text, str):
        return text
    if isinstance(value, str):
        return value
    return ""


def _log_message_context_output_state(
    state: OrangeGraphState,
    *,
    enabled: bool,
) -> None:
    """Log the complete graph state after message context composition and cleanup."""

    if not enabled:
        return
    try:
        state_json = json.dumps(
            state,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        messages = state.get("messages")
        message_count = len(messages) if isinstance(messages, list) else 0
        logger.info(
            (
                "agent.graph.message_context_compose.出口完整State "
                "trace_id=%s user_id=%s session_id=%s message_count=%s "
                "state_chars=%s state_json=%s"
            ),
            state.get("trace_id", ""),
            state.get("user_id", ""),
            state.get("session_id", ""),
            message_count,
            len(state_json),
            state_json,
        )
    except Exception:
        logger.exception("agent.graph.message_context_compose.出口State日志失败")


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
    elif node == "query_analysis":
        summary.update(_query_rewrite_delta_summary(state, update))
        summary.update(_intent_split_delta_summary(update))
    elif node == "query_understanding":
        summary.update(_query_rewrite_delta_summary(state, update))
        if _route_mode(state) == "full_recall":
            summary.update(_intent_split_delta_summary(update))
    elif node == "memory_route_gate":
        summary.update(_memory_route_delta_summary(update))
    elif node == "attachment_parse":
        summary.update(_attachment_parse_delta_summary(update))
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
    elif node == "response_relevance_review":
        summary.update(_response_relevance_review_delta_summary(update))
    elif node == "current_task_contract_gate":
        summary.update(_current_task_contract_gate_delta_summary(update))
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


def _response_relevance_review_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize response relevance review without logging suggestions or full reason."""

    result = update.get(RESPONSE_RELEVANCE_REVIEW_STATE_KEY)
    if not isinstance(result, dict):
        return {"passed": True, "relevance_score": 1.0, "fail_open": False}
    score = result.get("relevance_score", 0)
    return {
        "passed": bool(result.get("passed", True)),
        "relevance_score": score if isinstance(score, int | float) else 0,
        "fail_open": bool(result.get("fail_open", False)),
    }


def _current_task_contract_gate_delta_summary(update: dict[str, Any]) -> dict[str, Any]:
    """Summarize hard-gate result without logging full requirements."""

    result = update.get(CURRENT_TASK_CONTRACT_GATE_STATE_KEY)
    if not isinstance(result, dict):
        return {"passed": True, "action": "emit", "missing_count": 0}
    missing = result.get("missing_requirements")
    violations = result.get("violations")
    return {
        "passed": bool(result.get("passed", False)),
        "action": str(result.get("action") or ""),
        "missing_count": len(missing) if isinstance(missing, list) else 0,
        "violation_count": len(violations) if isinstance(violations, list) else 0,
    }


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


def _wrap_query_understanding_node(node_callable: Any, node_configs: Any) -> Any:
    """Return the unified query-understanding node with mode-specific guards."""

    async def wrapped(
        state: OrangeGraphState,
        config: RunnableConfig | None = None,
    ) -> Any:
        """Attach runtime identity and execute with the selected mode guard."""

        graph_state = _input_with_runtime_identity(state, config=config, context=None)
        return await _execute_graph_node(
            "query_understanding",
            node_callable,
            graph_state,
            _optional_node_guard_config(node_configs, "query_understanding", graph_state),
        )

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
            user_resident_memory=_node_config_from_partial(
                nodes,
                "user_resident_memory",
                UserResidentMemoryNodeConfig,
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
            ),
            intent_split=_node_config_from_partial(
                nodes,
                "intent_split",
                IntentSplitNodeConfig,
                default_config=IntentSplitNodeConfig(enabled=False),
            ),
            query_analysis=_node_config_from_partial(
                nodes,
                "query_analysis",
                QueryAnalysisNodeConfig,
            ),
            intent_memory_recall=_node_config_from_partial(
                nodes,
                "intent_memory_recall",
                IntentMemoryRecallNodeConfig,
            ),
            current_task_contract=_node_config_from_partial(
                nodes,
                "current_task_contract",
                CurrentTaskContractNodeConfig,
            ),
            current_task_contract_gate=_node_config_from_partial(
                nodes,
                "current_task_contract_gate",
                CurrentTaskContractGateNodeConfig,
            ),
            message_context_compose=_node_config_from_partial(
                nodes,
                "message_context_compose",
                MessageContextComposeNodeConfig,
            ),
            response_relevance_review=_node_config_from_partial(
                nodes,
                "response_relevance_review",
                ResponseRelevanceReviewNodeConfig,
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
        LongTermMemoryLoadNodeConfig(),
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
        QueryRewriteNodeConfig(),
    )
    query_rewrite_node = QueryRewriteNode(query_rewrite_config)
    intent_split_config = getattr(
        graph_config.nodes,
        "intent_split",
        IntentSplitNodeConfig(enabled=False),
    )
    intent_split_node = IntentSplitNode(intent_split_config)
    query_analysis_config = getattr(
        graph_config.nodes,
        "query_analysis",
        QueryAnalysisNodeConfig(),
    )
    query_analysis_node = QueryAnalysisNode(query_analysis_config)
    query_understanding_node = QueryUnderstandingNode(
        rewrite_node=query_rewrite_node,
        analysis_node=query_analysis_node,
    )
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
    current_task_contract_config = getattr(
        graph_config.nodes,
        "current_task_contract",
        CurrentTaskContractNodeConfig(),
    )
    current_task_contract_node = CurrentTaskContractNode(current_task_contract_config)
    current_task_contract_gate_config = getattr(
        graph_config.nodes,
        "current_task_contract_gate",
        CurrentTaskContractGateNodeConfig(),
    )
    current_task_contract_gate_node = CurrentTaskContractGateNode(
        current_task_contract_gate_config
    )
    message_context_compose_config = getattr(
        graph_config.nodes,
        "message_context_compose",
        MessageContextComposeNodeConfig(),
    )
    message_context_compose_node = MessageContextComposeNode(
        message_context_compose_config,
    )
    response_relevance_review_config = getattr(
        graph_config.nodes,
        "response_relevance_review",
        ResponseRelevanceReviewNodeConfig(),
    )
    response_relevance_review_node = ResponseRelevanceReviewNode(
        response_relevance_review_config,
    )
    # User resident memory node loads the mandatory system constraints
    # (config/ORANGE-AGENT.md) plus the always-resident persistent documents every turn
    # before the route gate, into distinct graph-state fields.
    user_resident_memory_node = UserResidentMemoryNode(
        agent_config.memory.source_path if agent_config is not None else "",
        memory_store=memory_store,
        namespace_prefix=memory_namespace_prefix,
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
        """Delegate graph state to DeepAgents and capture candidate response text."""

        state["_deepagents_started_at"] = time.perf_counter()
        _store_deepagents_base_messages(state)
        _store_route_metadata(state)
        _log_graph_route_summary(state, phase="pre_deepagents")
        _log_message_context_output_state(
            state,
            enabled=message_context_compose_config.output_state_log_enabled,
        )
        deepagents_input = _deepagents_input_from_state(state)
        _log_deepagents_context(
            state,
            deepagents_input,
            enabled=deepagents_config.context_log_enabled,
        )
        route_config, _route_context = _deepagents_runtime_metadata(config, None, state)
        result = await deepagents_runtime.ainvoke(deepagents_input, config=route_config)
        update = dict(result) if isinstance(result, dict) else {"deepagents_output": result}
        update["_last_deepagents_response"] = _extract_final_response_text(result)
        update[DEEPAGENTS_STEP_COUNT_STATE_KEY] = _deepagents_step_count_from_result(result)
        return update

    def route_after_deepagents(state: OrangeGraphState) -> str:
        """Route DeepAgents output to hard gate or review before final output."""

        if _current_task_contract_gate_active(current_task_contract_gate_config):
            return "current_task_contract_gate"
        return route_after_contract_gate_pass(state)

    def route_after_contract_gate_pass(state: OrangeGraphState) -> str:
        """Route a gate-passed candidate through optional relevance review or finish."""

        if not _response_relevance_review_active(response_relevance_review_config):
            return END
        if _response_relevance_review_steps_below_threshold(
            state,
            response_relevance_review_config,
        ):
            _cleanup_response_relevance_internal_state(state)
            return "response_relevance_cleanup"
        if _response_relevance_review_should_bypass(
            state,
            response_relevance_review_config,
        ):
            _cleanup_response_relevance_internal_state(state)
            return "response_relevance_cleanup"
        return "response_relevance_review"

    def route_after_current_task_contract_gate(state: OrangeGraphState) -> str:
        """Route hard-gate failures to revision or safe response."""

        if _current_task_contract_gate_passed(state):
            return route_after_contract_gate_pass(state)
        if _current_task_contract_gate_should_revise(state):
            _prepare_current_task_contract_gate_revision(
                state,
                current_task_contract_gate_config,
            )
            return "deepagents"
        return "current_task_contract_gate_safe_response"

    def route_after_response_relevance_review(state: OrangeGraphState) -> str:
        """Route passed reviews to end and low-score reviews back to DeepAgents."""

        if _response_relevance_review_passed(state):
            _cleanup_response_relevance_internal_state(state)
            return "response_relevance_cleanup"
        if _response_relevance_review_limit_reached(
            state,
            response_relevance_review_config,
        ):
            _cleanup_response_relevance_internal_state(state)
            return "response_relevance_cleanup"
        _prepare_response_relevance_revision(state, response_relevance_review_config)
        return "deepagents"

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
        "query_understanding",
        _wrap_query_understanding_node(
            query_understanding_node,
            graph_config.nodes,
        ),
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
        "current_task_contract",
        _wrap_graph_node(
            "current_task_contract",
            current_task_contract_node,
            graph_config.nodes.current_task_contract,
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
        "current_task_contract_gate",
        _wrap_graph_node(
            "current_task_contract_gate",
            current_task_contract_gate_node,
            graph_config.nodes.current_task_contract_gate,
        ),
    )
    graph.add_node(
        "current_task_contract_gate_safe_response",
        _wrap_graph_node(
            "current_task_contract_gate_safe_response",
            _current_task_contract_gate_safe_response_node,
            graph_config.nodes.current_task_contract_gate,
        ),
    )
    graph.add_node(
        "response_relevance_review",
        _wrap_graph_node(
            "response_relevance_review",
            response_relevance_review_node,
            graph_config.nodes.response_relevance_review,
        ),
    )
    graph.add_node("response_relevance_cleanup", _response_relevance_cleanup_node)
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
            "query_understanding": "query_understanding",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "current_task_contract",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "attachment_parse",
        lambda state: _route_after_optional_node("attachment_parse", state),
        {
            "blocked_response": "blocked_response",
            "short_term_memory_load": "short_term_memory_load",
            "long_term_memory_load": "long_term_memory_load",
            "query_understanding": "query_understanding",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "current_task_contract",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "short_term_memory_load",
        lambda state: _route_after_optional_node("short_term_memory_load", state),
        {
            "long_term_memory_load": "long_term_memory_load",
            "query_understanding": "query_understanding",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "current_task_contract",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "long_term_memory_load",
        lambda state: _route_after_optional_node("long_term_memory_load", state),
        {
            "query_understanding": "query_understanding",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "current_task_contract",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_conditional_edges(
        "query_understanding",
        lambda state: _route_after_optional_node("query_understanding", state),
        {
            "long_term_memory_load": "long_term_memory_load",
            "intent_memory_recall": "intent_memory_recall",
            "message_context_compose": "current_task_contract",
            "clarification_interrupt": "clarification_interrupt",
        },
    )
    graph.add_edge("intent_memory_recall", "current_task_contract")
    graph.add_edge("current_task_contract", "message_context_compose")
    graph.add_edge("message_context_compose", "deepagents")
    graph.add_conditional_edges(
        "deepagents",
        route_after_deepagents,
        {
            "current_task_contract_gate": "current_task_contract_gate",
            "response_relevance_review": "response_relevance_review",
            "response_relevance_cleanup": "response_relevance_cleanup",
            END: END,
        },
    )
    graph.add_conditional_edges(
        "current_task_contract_gate",
        route_after_current_task_contract_gate,
        {
            "deepagents": "deepagents",
            "response_relevance_review": "response_relevance_review",
            "response_relevance_cleanup": "response_relevance_cleanup",
            "current_task_contract_gate_safe_response": (
                "current_task_contract_gate_safe_response"
            ),
            END: END,
        },
    )
    graph.add_conditional_edges(
        "response_relevance_review",
        route_after_response_relevance_review,
        {
            "deepagents": "deepagents",
            "response_relevance_cleanup": "response_relevance_cleanup",
            END: END,
        },
    )
    graph.add_edge("response_relevance_cleanup", END)
    graph.add_edge("current_task_contract_gate_safe_response", END)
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
        query_understanding_node=query_understanding_node,
        query_rewrite_node=query_rewrite_node,
        intent_split_node=intent_split_node,
        query_analysis_node=query_analysis_node,
        intent_memory_recall_node=intent_memory_recall_node,
        current_task_contract_node=current_task_contract_node,
        current_task_contract_gate_node=current_task_contract_gate_node,
        message_context_compose_node=message_context_compose_node,
        response_relevance_review_node=response_relevance_review_node,
        graph_config=graph_config,
        deepagents_context_log_enabled=deepagents_config.context_log_enabled,
        checkpointer=checkpointer,
    )
