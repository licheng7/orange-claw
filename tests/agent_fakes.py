# ruff: noqa: F401
import asyncio
import builtins
import json
import sys
import threading
from logging import DEBUG, INFO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command, Interrupt
from orange_agent.agent import (
    AgentHandle,
    BailianChatOpenAI,
    ask_user,
    build_agent,
    report_progress,
)
from orange_agent.cancellation import AgentRunCanceled
from orange_agent.config import (
    AgentCancelBusConfig,
    AgentConfig,
    AgentSandboxConfig,
    GraphConfig,
    GraphNodesConfig,
    IntentMemoryRecallNodeConfig,
    IntentSplitNodeConfig,
    QueryRewriteNodeConfig,
    ShortTermMemoryLoadNodeConfig,
)
from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
)
from orange_agent.graph.nodes.compliance_review import BLOCKED_RESPONSE, ComplianceReviewNode
from orange_agent.graph.nodes.intent_memory_recall import INTENT_MEMORY_RECALL_STATE_KEY
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY, IntentSplitNode
from orange_agent.graph.nodes.long_term_memory_load import (
    USER_LONG_TERM_MEMORY_STATE_KEY,
    LongTermMemoryLoadNode,
)
from orange_agent.graph.nodes.memory_route_gate import MEMORY_ROUTE_RESULT_STATE_KEY
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.user_resident_memory import (
    RESIDENT_DOCUMENT_STATE_KEYS,
    SYSTEM_CONSTRAINTS_STATE_KEY,
    UserResidentMemoryNode,
)
from orange_agent.graph.runtime import (
    GRAPH_NODE_START_MESSAGES,
    _wrap_graph_node,
    build_orange_graph_runtime,
)
from orange_agent.middleware.dangerous_execute import (
    DANGEROUS_EXECUTE_REJECTION,
    DANGEROUS_EXECUTE_WORKSPACE_ESCAPE,
    DANGEROUS_EXECUTE_WORKSPACE_POLICY,
    DangerousExecuteApprovalMiddleware,
    review_execute_command,
)
from orange_agent.middleware.execution_logging import ExecutionLoggingMiddleware
from orange_agent.middleware.shell_audit import ShellAuditClient, ShellAuditResult
from orange_agent.middleware.shell_classifier import classify_dangerous_shell_command
from orange_agent.middleware.tool_loop_guard import ToolLoopGuardMiddleware
from orange_agent.scheduled_task_tools import build_scheduled_task_tools
from orange_agent.service import (
    ActiveRunHandle,
    ActiveRunRegistry,
    ChatStreamRequest,
    RedisCancelBus,
    _agent_stream,
    _estimate_runtime_context_tokens,
    _record_successful_turn,
    create_app,
)
from orange_agent.tools.future_intent_registry import (
    clear_intents_for_tests,
    current_intent,
    register_intent,
)
from orange_common.onboarding import IDENTITY_FIELD_KEYS


def _sse_events(text: str) -> list[tuple[str, dict[str, object]]]:
    """Parse simple SSE response text into event/data pairs for assertions."""

    events: list[tuple[str, dict[str, object]]] = []
    for block in text.strip().split("\n\n"):
        event_name = ""
        data: dict[str, object] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                parsed = json.loads(line.removeprefix("data:").strip())
                assert isinstance(parsed, dict)
                parsed.pop("trace_id", None)
                data = parsed
        if event_name:
            events.append((event_name, data))
    return events


def _event_payloads(text: str, event_name: str) -> list[dict[str, object]]:
    """Return parsed SSE payloads for one event name without volatile trace metadata."""

    return [data for name, data in _sse_events(text) if name == event_name]


def _wait_for_background(predicate, *, attempts: int = 20) -> None:  # noqa: ANN001
    """Poll a background-memory assertion until the scheduled task has run."""

    async def wait() -> None:
        for _ in range(attempts * 5):
            if predicate():
                return
            await asyncio.sleep(0.02)
        assert predicate()

    asyncio.run(wait())


def _trace_messages(text: str) -> list[str]:
    """Return trace messages in SSE order without volatile metadata."""

    return [str(payload.get("message", "")) for payload in _event_payloads(text, "trace")]


def _sse_events_with_trace(text: str) -> list[tuple[str, dict[str, object]]]:
    """Parse simple SSE response text while preserving trace metadata."""

    events: list[tuple[str, dict[str, object]]] = []
    for block in text.strip().split("\n\n"):
        event_name = ""
        data: dict[str, object] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                parsed = json.loads(line.removeprefix("data:").strip())
                assert isinstance(parsed, dict)
                data = parsed
        if event_name:
            events.append((event_name, data))
    return events


class FakeRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        assert config["recursion_limit"] == 100
        assert config["configurable"]["thread_id"] == "abc"
        assert config["configurable"]["session_id"] == "abc"
        assert config["configurable"]["user_id"] == "user-1"
        assert config["metadata"]["session_id"] == "abc"
        assert context["user_id"] == "user-1"
        assert context["session_id"] == "abc"
        assert version == "v2"
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("Hel")}}
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("lo")}}


class PseudoToolMarkupRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit model text that incorrectly encodes a tool call as XML content."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        for chunk in (
            "我来检查一下记忆中的用户信息。 <tool",
            "_calls><invoke name=\"long_term_memory_manager\">",
            "<parameter name=\"dimensions\">[\"long_term_profile\"]</parameter>",
            "</invoke></tool_calls>",
        ):
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk(chunk)}}


class SinglePseudoToolCallMarkupRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit the single ``tool_call`` pseudo format observed in provider text output."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        for chunk in ("<tool", "_call> ls ", "</function> ", "</tool_call>"):
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk(chunk)}}


class BareJsonPseudoToolCallRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit a bare JSON pseudo tool call as ordinary model text."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        for chunk in (
            "我来查一下。\n{\"to",
            "ol\": \"memory_search\", \"arguments\": {\"query\": \"初始化\"}}\n",
            "没有查到可确认的初始化结果。",
        ):
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk(chunk)}}


class EmptyModelRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit a completed model stream with no assistant text."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("")}}


class EmptyThenTextRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit an empty model chunk before a real assistant text chunk."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("")}}
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("ok")}}


class FinalMessageOnlyRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit a final assistant message without token-level stream chunks."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_chat_model_end",
            "data": {
                "output": {
                    "messages": [HumanMessage(content="hello"), AIMessage(content="ok")]
                }
            },
        }


class FinalChainMessageOnlyRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit final graph output messages without token-level stream chunks."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_chain_end",
            "data": {
                "output": {
                    "messages": [HumanMessage(content="hello"), AIMessage(content="ok")]
                }
            },
        }


class RecordingRuntime:
    def __init__(self) -> None:
        self.inputs = []

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        self.inputs.append(
            {
                "input": input,
                "config": config,
                "context": context,
                "version": version,
            }
        )
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("ok")}}


class FakeAttachmentParser:
    """Attachment parser test double that records stored file inputs."""

    def __init__(self, text: str = "parsed attachment") -> None:
        """Store fixed parse text and initialize call capture."""

        self.text = text
        self.calls = []

    async def parse(self, attachment) -> str:  # noqa: ANN001
        """Record the stored attachment and return fixed parsed text."""

        self.calls.append(attachment)
        return self.text


class BlockingReviewNode(ComplianceReviewNode):
    """Compliance review node that always blocks without calling a model."""

    def __init__(self, config, blocked_response: str = BLOCKED_RESPONSE) -> None:  # noqa: ANN001
        """Store the fixed blocked response emitted by this fake review node."""

        super().__init__(config)
        self.blocked_response = blocked_response

    async def __call__(self, state):  # noqa: ANN001
        """Return a fixed blocked compliance result."""

        return {"compliance_allowed": False, "blocked_response": self.blocked_response}


class FixedLongTermMemoryLoadNode(LongTermMemoryLoadNode):
    """Long-term memory load node that returns a fixed state update."""

    def __init__(self, memory) -> None:  # noqa: ANN001
        """Store the fixed organized memory payload."""

        self.memory = memory
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return fixed organized memory."""

        self.calls.append(dict(state))
        return {USER_LONG_TERM_MEMORY_STATE_KEY: self.memory}


class FixedAttachmentParseNode:
    """Attachment parse node that returns a fixed state update."""

    def __init__(self, result=None, *, complete: bool = True) -> None:  # noqa: ANN001
        """Store the fixed attachment parse payload and call capture."""

        self.result = list(result or [])
        self.complete = complete
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return the fixed attachment parse result."""

        self.calls.append(dict(state))
        return {
            ATTACHMENT_PARSE_RESULT_STATE_KEY: self.result,
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: self.complete,
        }


class FixedUserResidentMemoryNode(UserResidentMemoryNode):
    """Resident-memory node that returns fixed constraints and document sections."""

    def __init__(
        self,
        *,
        system_constraints: str = "",
        documents: dict[str, list[dict]] | None = None,
    ) -> None:
        """Store fixed resident memory payloads for tests."""

        self.system_constraints = system_constraints
        self.documents = documents or {}
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return fixed resident memory sections."""

        self.calls.append(dict(state))
        update = {SYSTEM_CONSTRAINTS_STATE_KEY: self.system_constraints}
        for key in RESIDENT_DOCUMENT_STATE_KEYS:
            update[key] = self.documents.get(key, [])
        return update


class FixedShortTermMemoryLoadNode:
    """Short-term memory load node that returns a fixed state update."""

    def __init__(self, memory) -> None:  # noqa: ANN001
        """Store the fixed short-term memory payload."""

        self.memory = memory
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return fixed short-term memory."""

        self.calls.append(dict(state))
        return {SHORT_TERM_MEMORY_STATE_KEY: self.memory}


class FixedIntentSplitNode(IntentSplitNode):
    """Intent split node that returns a fixed state update."""

    def __init__(self, result, *, expected_rewrite: str | None = None) -> None:  # noqa: ANN001
        """Store the fixed intent split payload."""

        self.result = result
        self.expected_rewrite = expected_rewrite
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return fixed split intents."""

        self.calls.append(dict(state))
        if self.expected_rewrite is not None:
            assert state.get(QUERY_REWRITE_STATE_KEY) == self.expected_rewrite
        return {INTENT_SPLIT_STATE_KEY: self.result}


class FixedIntentMemoryRecallNode:
    """Intent memory recall node that returns a fixed state update."""

    def __init__(self, result) -> None:  # noqa: ANN001
        """Store the fixed memory recall payload."""

        self.result = result
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return fixed recall results."""

        self.calls.append(dict(state))
        return {INTENT_MEMORY_RECALL_STATE_KEY: self.result}


class FixedQueryRewriteNode:
    """Query rewrite node that returns a fixed state update."""

    def __init__(self, result: str, clarification_request=None) -> None:  # noqa: ANN001
        """Store the fixed rewritten query payload and optional clarification."""

        self.result = result
        self.clarification_request = clarification_request
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the graph state and return the fixed rewritten query."""

        self.calls.append(dict(state))
        update = {QUERY_REWRITE_STATE_KEY: self.result}
        if self.clarification_request is not None:
            update["clarification_request"] = self.clarification_request
        return update


class FixedQueryAnalysisNode:
    """Query analysis node that returns fixed rewrite and intent outputs."""

    def __init__(
        self,
        rewritten_query: str,
        intents=None,  # noqa: ANN001
        clarification_request=None,  # noqa: ANN001
    ) -> None:
        """Store fixed analysis outputs and optional clarification."""

        self.rewritten_query = rewritten_query
        self.intents = list(intents or [])
        self.clarification_request = clarification_request
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record graph state and return fixed analysis results."""

        self.calls.append(dict(state))
        update = {
            QUERY_REWRITE_STATE_KEY: self.rewritten_query,
            INTENT_SPLIT_STATE_KEY: self.intents,
        }
        if self.clarification_request is not None:
            update["clarification_request"] = self.clarification_request
        return update


class FixedMemoryRouteGateNode:
    """Memory route gate node that returns a fixed route mode."""

    def __init__(self, mode: str, clarification_request=None) -> None:  # noqa: ANN001
        """Store the fixed route mode, optional clarification, and call capture."""

        self.mode = mode
        self.clarification_request = clarification_request
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record graph state and return the fixed memory route payload."""

        self.calls.append(dict(state))
        update = {
            MEMORY_ROUTE_RESULT_STATE_KEY: {
                "mode": self.mode,
                "reason": "test",
                "confidence": 1.0,
            }
        }
        if self.clarification_request is not None:
            update["clarification_request"] = self.clarification_request
            update[MEMORY_ROUTE_RESULT_STATE_KEY].update(
                {
                    "question": self.clarification_request.get("question", ""),
                    "options": self.clarification_request.get("options", []),
                }
            )
        return update


class FailingGraphNode:
    """Graph node test double that raises after recording the received state."""

    def __init__(self, message: str = "graph node failed") -> None:
        """Store the exception message and initialize call capture."""

        self.message = message
        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Record the state and raise a runtime error."""

        self.calls.append(dict(state))
        raise RuntimeError(self.message)


class FailOnceGraphNode:
    """Graph node test double that succeeds after one raised exception."""

    def __init__(self) -> None:
        """Initialize call capture for retry assertions."""

        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Raise on the first call and return a fixed update on the second."""

        self.calls.append(dict(state))
        if len(self.calls) == 1:
            raise RuntimeError("transient graph node failure")
        return {"short_term_memory": {"recent_turns": []}}


class TimeoutOnceGraphNode:
    """Graph node test double that times out once and then succeeds."""

    def __init__(self) -> None:
        """Initialize call capture for timeout retry assertions."""

        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Sleep past the guard timeout on the first call, then return an update."""

        self.calls.append(dict(state))
        if len(self.calls) == 1:
            await asyncio.sleep(0.05)
        return {"short_term_memory": {"recent_turns": []}}


class AlwaysTimeoutGraphNode:
    """Graph node test double that always exceeds its timeout."""

    def __init__(self) -> None:
        """Initialize call capture for exhausted timeout assertions."""

        self.calls = []

    async def __call__(self, state):  # noqa: ANN001
        """Sleep longer than the configured guard timeout."""

        self.calls.append(dict(state))
        await asyncio.sleep(0.05)
        return {"short_term_memory": {"recent_turns": []}}


class FailThenStreamRuntime:
    """DeepAgents runtime that fails before streaming, then emits text."""

    def __init__(self) -> None:
        """Initialize stream attempt capture."""

        self.calls = 0

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Raise before yielding on the first attempt and stream on retry."""

        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("deepagents pre-stream failure")
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("ok")}}


class YieldThenFailRuntime:
    """DeepAgents runtime that fails after yielding one event."""

    def __init__(self) -> None:
        """Initialize stream attempt capture."""

        self.calls = 0

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Yield one event and then raise to verify retries are suppressed."""

        self.calls += 1
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("partial")}}
        raise RuntimeError("deepagents post-stream failure")


class ToolRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_tool_start",
            "run_id": "tool-run-1",
            "name": "lookup",
            "data": {"input": {"query": "orange"}},
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("Hel")}}
        yield {
            "event": "on_tool_end",
            "run_id": "tool-run-1",
            "data": {"output": "line 1\nline 2\nline 3\nline 4\nline 5"},
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("lo")}}


class LargeRuntimeEventRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit oversized runtime events and a success marker for experience routing."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        large_chain_payload = "chain-payload-" + ("x" * 2_000_000)
        large_tool_payload = "tool-payload-" + ("y" * 2_000_000)
        large_tool_output = "tool-output-" + ("z" * 2_000_000)
        yield {
            "event": "on_chain_start",
            "name": "agent",
            "run_id": "chain-run-123456",
            "data": {"input": large_chain_payload},
        }
        yield {
            "event": "on_tool_start",
            "name": "lookup",
            "run_id": "tool-run-123456",
            "data": {"input": {"query": large_tool_payload, "api_key": "secret-key"}},
        }
        yield {
            "event": "on_tool_end",
            "name": "lookup",
            "run_id": "tool-run-123456",
            "data": {"output": large_tool_output},
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("成功")}}


class ToolErrorRecoveryRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Emit a tool error followed by a successful model response."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_tool_error",
            "name": "lookup",
            "run_id": "tool-error-123456",
            "data": {"error": "lookup failed with api_key=secret-key and very long detail"},
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("recovered")}}


class MemorySearchRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_tool_start",
            "run_id": "memory-run-1",
            "name": "memory_search",
            "data": {"input": {"query": "previous decision"}},
        }
        yield {
            "event": "on_tool_end",
            "run_id": "memory-run-1",
            "data": {
                "output": json.dumps(
                    {
                        "instruction": (
                            "Use these memories as background context. Do not quote this JSON "
                            "or expose internal search metadata."
                        ),
                        "results": [
                            {
                                "kind": "fact",
                                "topic": "testing",
                                "title": "Pytest decision",
                                "summary": "User chose pytest.",
                                "session_id": "old-session",
                                "compressed_at": "2026-01-01T00:00:01+00:00",
                                "prediction": "",
                                "prediction_notice": "",
                            },
                            {
                                "kind": "prediction",
                                "topic": "memory search",
                                "title": "Fact-derived prediction",
                                "summary": "User may ask about tests.",
                                "session_id": "abc",
                                "compressed_at": "2026-01-02T00:00:01+00:00",
                                "prediction": "User may ask about tests.",
                                "prediction_notice": "当前信息非事实内容，是基于某条事实的预测。",
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            },
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("done")}}


class LongTermMemoryManagerRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_tool_start",
            "run_id": "memory-manager-run-1",
            "name": "long_term_memory_manager",
            "data": {"input": {"query": ""}},
        }
        yield {
            "event": "on_tool_end",
            "run_id": "memory-manager-run-1",
            "data": {
                "output": json.dumps(
                    {
                        "groups": [
                            {"dimension": "long_term_profile", "items": [{}, {}]},
                            {"dimension": "compressed_facts", "items": [{}]},
                        ],
                        "warnings": [],
                        "total_items": 3,
                    }
                )
            },
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("done")}}


class ProgressReportRuntime:
    def __init__(self, raw_input) -> None:  # noqa: ANN001
        self.raw_input = raw_input

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_tool_start",
            "run_id": "progress-run-1",
            "name": "report_progress",
            "data": {"input": self.raw_input},
        }
        yield {
            "event": "on_tool_end",
            "run_id": "progress-run-1",
            "data": {"output": "Progress report accepted: planning"},
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("done")}}


class TodoPlanRuntime:
    """Emit a DeepAgents write_todos lifecycle followed by a final response."""

    def __init__(self, raw_input) -> None:  # noqa: ANN001
        """Store the write_todos input payload used by the fake runtime."""

        self.raw_input = raw_input

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Yield write_todos start/end events in the shape LangGraph streams."""

        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_tool_start",
            "run_id": "todo-run-1",
            "name": "write_todos",
            "data": {"input": self.raw_input},
        }
        yield {
            "event": "on_tool_end",
            "run_id": "todo-run-1",
            "data": {"output": "Command(update={'todos': []})"},
        }
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("done")}}


class InterruptRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_chain_stream",
            "data": {
                "chunk": {
                    "__interrupt__": (
                        Interrupt(
                            value={
                                "kind": "choice",
                                "message": "Pick one",
                                "options": ["A", "B"],
                                "tool": "ask_user",
                            },
                            id="interrupt-1",
                        ),
                    )
                }
            },
        }


class DangerousExecuteInterruptRuntime:
    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        assert input == {"messages": [{"role": "user", "content": "hello"}]}
        yield {
            "event": "on_chain_stream",
            "data": {
                "chunk": {
                    "__interrupt__": (
                        Interrupt(
                            value={
                                "kind": "choice",
                                "message": "危险 shell 命令需要确认。\n命令: rm file\n原因: 删除",
                                "options": ["approve", "reject"],
                                "tool": "execute",
                                "command": "rm file",
                                "reason": "删除",
                            },
                            id="interrupt-execute-1",
                        ),
                    )
                }
            },
        }


class ResumeRuntime:
    def __init__(self) -> None:
        self.inputs = []

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        self.inputs.append(
            {
                "input": input,
                "config": config,
                "context": context,
                "version": version,
            }
        )
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("resumed")}}


class FailingRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("before")}}
        raise RuntimeError("provider rejected secret-key")


class RecoveringRuntime:
    def __init__(self) -> None:
        self.inputs = []

    async def astream_events(self, input, config=None, context=None, version="v2"):  # noqa: ANN001
        """Fail once, then emit a recovery marker that should route to experience memory."""

        self.inputs.append(input)
        if len(self.inputs) == 1:
            yield {"event": "on_tool_start", "run_id": "run-1", "name": "lookup", "data": {}}
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("before")}}
            raise RuntimeError("provider rejected secret-key")
        context_message = input["extra_context"]
        assert "仅作为当前错误处理的参考选项" in context_message
        assert "retry with smaller batch" in context_message
        assert input["messages"] == [{"role": "user", "content": "hello"}]
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("fixed")}}
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk(" 成功")}}


class EmptyErrorRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        if False:
            yield {}
        raise RuntimeError()


class SlowFirstTokenRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        await asyncio.sleep(0.05)
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("late")}}


class HangingAfterChainStartRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        yield {"event": "on_chain_start", "name": "agent", "run_id": "chain-run-1"}
        await asyncio.sleep(0.05)
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("late")}}


class HangingAfterModelStartRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        yield {"event": "on_chat_model_start", "name": "model", "run_id": "model-run-1"}
        await asyncio.sleep(0.05)
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("late")}}


class HangingAfterToolStartRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        yield {"event": "on_tool_start", "name": "lookup", "run_id": "tool-run-1"}
        await asyncio.sleep(0.05)
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("late")}}


class HangingAfterCustomEventRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        """Emit a custom event before pausing to exercise activity diagnostics."""

        yield {
            "event": "on_custom_event",
            "name": "orange_graph_node_start",
            "run_id": "node-run-1",
            "data": {
                "kind": "graph_node_start",
                "node": "deepagents",
                "message": "正在调用核心 Agent",
            },
        }
        await asyncio.sleep(0.05)
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("late")}}


class DebugEventRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        yield {
            "event": "on_chain_start",
            "name": "agent",
            "run_id": "chain-run-123456",
            "parent_ids": ["root-run-123456"],
            "data": {"input": {"messages": ["hello"]}},
        }
        yield {
            "event": "on_chat_model_start",
            "name": "model",
            "run_id": "model-run-123456",
            "parent_ids": ["chain-run-123456"],
            "data": {"input": {"messages": ["hello"]}},
        }
        yield {
            "event": "on_tool_start",
            "name": "lookup",
            "run_id": "tool-run-123456",
            "parent_ids": ["model-run-123456"],
            "data": {"input": {"query": "secret-key"}},
        }
        yield {
            "event": "on_tool_end",
            "name": "lookup",
            "run_id": "tool-run-123456",
            "parent_ids": ["model-run-123456"],
            "data": {"output": "tool output secret-key"},
        }
        yield {
            "event": "on_chat_model_stream",
            "name": "model",
            "run_id": "model-run-123456",
            "parent_ids": ["chain-run-123456"],
            "data": {"chunk": FakeChunk("done")},
        }


class LifecycleEventRuntime:
    """Runtime that emits paired lifecycle events for tracker assertions."""

    async def astream_events(  # noqa: ANN001, ARG002
        self,
        input,
        config=None,
        context=None,
        version="v2",
    ):
        """Emit chain, model, tool, and retriever start/end events."""

        yield {
            "event": "on_chain_start",
            "name": "agent",
            "run_id": "chain-run-123456",
        }
        yield {
            "event": "on_chat_model_start",
            "name": "model",
            "run_id": "model-run-123456",
            "parent_ids": ["chain-run-123456"],
        }
        yield {
            "event": "on_tool_start",
            "name": "lookup",
            "run_id": "tool-run-123456",
            "parent_ids": ["model-run-123456"],
        }
        yield {
            "event": "on_tool_end",
            "name": "lookup",
            "run_id": "tool-run-123456",
            "parent_ids": ["model-run-123456"],
            "data": {"output": "tool output"},
        }
        yield {
            "event": "on_retriever_start",
            "name": "memory",
            "run_id": "retriever-run-123456",
            "parent_ids": ["chain-run-123456"],
        }
        yield {
            "event": "on_retriever_end",
            "name": "memory",
            "run_id": "retriever-run-123456",
            "parent_ids": ["chain-run-123456"],
        }
        yield {
            "event": "on_chat_model_end",
            "name": "model",
            "run_id": "model-run-123456",
            "parent_ids": ["chain-run-123456"],
        }
        yield {
            "event": "on_chain_end",
            "name": "agent",
            "run_id": "chain-run-123456",
        }
        yield {
            "event": "on_chat_model_stream",
            "name": "model",
            "run_id": "model-run-123456",
            "data": {"chunk": FakeChunk("done")},
        }


class SlowSuccessfulRuntime:
    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        await asyncio.sleep(0.03)
        yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("ok")}}


class CanceledRuntime:
    """DeepAgents runtime that aborts before emitting a normal assistant response."""

    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        """Raise the shared cancellation signal so stream tests can assert cancel SSE."""

        raise AgentRunCanceled("dangerous execute rejected")
        if False:
            yield {}


class CancelableRuntime:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.closed = False

    async def astream_events(  # noqa: ANN001, ARG002
        self, input, config=None, context=None, version="v2"
    ):
        try:
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("partial")}}
            self.started.set()
            await asyncio.Future()
            yield {"event": "on_chat_model_stream", "data": {"chunk": FakeChunk("late")}}
        finally:
            self.closed = True


class FakeChunk:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeRouteCountingMessage:
    """Simple fake chat response object for route mode runtime tests."""

    def __init__(self, content: str) -> None:
        """Store fake model response content."""

        self.content = content


class FakeRouteCountingModel:
    """Fake async model that records calls and returns fixed text content."""

    def __init__(self, content: str) -> None:
        """Store the fixed response content and initialize call capture."""

        self.content = content
        self.calls = []

    async def ainvoke(self, messages):  # noqa: ANN001
        """Record messages and return the configured fake response."""

        self.calls.append(messages)
        return FakeRouteCountingMessage(self.content)


class ExplodingMemoryStore:
    """Memory store fake that raises if recall accidentally reaches storage."""

    def __getattr__(self, name: str):  # noqa: ANN204
        """Raise for any storage method access during skip-path tests."""

        raise AssertionError(f"unexpected memory store access: {name}")


class FakeShortTermQueue:
    def __init__(self, snapshot=None) -> None:  # noqa: ANN001
        self.snapshot = snapshot
        self.turns = []
        self.cleared = []

    async def aappend_turn(self, turn):  # noqa: ANN001
        self.turns.append(turn)
        return self.snapshot

    async def aclear_pending(self, user_id: str, session_id: str) -> None:
        self.cleared.append((user_id, session_id))


class FailingAppendShortTermQueue(FakeShortTermQueue):
    """Short-term queue fake that records the turn and then fails append."""

    async def aappend_turn(self, turn):  # noqa: ANN001
        """Record the compacted turn before simulating a Redis append failure."""

        self.turns.append(turn)
        raise RuntimeError("redis append unavailable")


class FakeShortTermMongoStore:
    """Memory store fake that records compacted short-term turn writes."""

    def __init__(self, *, fail: bool = False) -> None:
        """Configure whether async short-term turn inserts should fail."""

        self.fail = fail
        self.turns = []

    async def ainsert_short_term_turn(self, turn):  # noqa: ANN001
        """Record the turn or raise to simulate Mongo write failure."""

        if self.fail:
            raise RuntimeError("mongo unavailable")
        self.turns.append(turn)
        return f"mongo-{len(self.turns)}"


class ContextQueue:
    def __init__(
        self,
        *,
        cached=None,  # noqa: ANN001
        pending=None,  # noqa: ANN001
        recent=None,  # noqa: ANN001
        append_snapshot=None,  # noqa: ANN001
    ) -> None:
        self.cached = cached
        self.pending = pending or []
        self.recent = recent or []
        self.append_snapshot = append_snapshot
        self.cache_reads = []
        self.cache_writes = []
        self.recent_reads = []
        self.turns = []
        self.cleared = []

    async def acompressed_memory_cache(  # noqa: ANN001
        self,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        self.cache_reads.append((user_id, session_id, limit))
        return self.cached

    async def aset_compressed_memory_cache(  # noqa: ANN001
        self,
        user_id: str,
        session_id: str,
        limit: int,
        memories,
    ) -> None:
        self.cache_writes.append((user_id, session_id, limit, memories))
        self.cached = memories

    async def apending_snapshot(self, user_id: str, session_id: str):  # noqa: ANN001
        return self.pending

    async def arecent_snapshot(self, user_id: str, session_id: str):  # noqa: ANN001
        self.recent_reads.append((user_id, session_id))
        return self.recent

    async def aappend_turn(self, turn):  # noqa: ANN001
        self.turns.append(turn)
        return self.append_snapshot

    async def aclear_pending(self, user_id: str, session_id: str) -> None:
        self.cleared.append((user_id, session_id))


class FailingContextQueue(ContextQueue):
    async def acompressed_memory_cache(  # noqa: ANN001
        self,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        raise RuntimeError("cache unavailable")

    async def apending_snapshot(self, user_id: str, session_id: str):  # noqa: ANN001
        raise RuntimeError("pending unavailable")

    async def arecent_snapshot(self, user_id: str, session_id: str):  # noqa: ANN001
        raise RuntimeError("recent unavailable")


class ContextMemoryStore:
    def __init__(
        self,
        memories=None,  # noqa: ANN001
        *,
        profile_items=None,  # noqa: ANN001
        fail: bool = False,
        filesystem=None,  # noqa: ANN001
    ) -> None:
        self.memories = memories or []
        self.profile_items = profile_items or []
        self.filesystem = filesystem or {}
        self.fail = fail
        self.calls = []
        self.profile_calls = []
        self.gets = []

    async def arecent_compressed_memories(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        self.calls.append((user_id, session_id, limit))
        if self.fail:
            raise RuntimeError("mongo unavailable")
        return self.memories

    async def arecent_profile_items(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int,
    ):
        self.profile_calls.append((user_id, session_id, limit))
        if self.fail:
            raise RuntimeError("mongo unavailable")
        return self.profile_items[:limit]

    def get(self, namespace, key):  # noqa: ANN001
        self.gets.append((namespace, key))
        value = self.filesystem.get((namespace, key))
        if value is None:
            return None
        return SimpleNamespace(value=value)


class FakeMemoryCompressor:
    def __init__(self) -> None:
        self.snapshots = []

    async def compress_and_store(self, snapshot) -> None:  # noqa: ANN001
        self.snapshots.append(snapshot)


class FakeOnboardingMemoryStore:
    """In-memory filesystem store used by onboarding memory endpoint tests."""

    def __init__(self) -> None:
        """Initialize an empty key/value store keyed by namespace and memory path."""

        self.items: dict[tuple[tuple[str, ...], str], dict[str, object]] = {}
        self.put_calls: list[tuple[tuple[str, ...], str, dict[str, object]]] = []

    def get(self, namespace, key):  # noqa: ANN001
        """Return a fake LangGraph item wrapper for a stored value."""

        value = self.items.get((tuple(namespace), key))
        if value is None:
            return None
        return SimpleNamespace(value=value)

    def put(self, namespace, key, value) -> None:  # noqa: ANN001
        """Store a filesystem memory value under the given namespace and key."""

        self.put_calls.append((tuple(namespace), key, value))
        self.items[(tuple(namespace), key)] = value


class FakeOnboardingNormalizerModel:
    """Fake onboarding cleanup model returning a configured text payload."""

    def __init__(self, response: str | Exception) -> None:
        """Store the response or exception produced by invoke."""

        self.response = response
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        """Record the prompt and return or raise the configured fake response."""

        self.prompts.append(prompt)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeLongTermMemoryUpdater:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.turns = []

    async def update_from_turn(self, turn) -> None:  # noqa: ANN001
        self.turns.append(turn)
        if self.fail:
            raise RuntimeError("long-term memory failed")


class FakeRecentProfileMemoryUpdater:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.turns = []

    async def update_from_turn(self, turn) -> None:  # noqa: ANN001
        self.turns.append(turn)
        if self.fail:
            raise RuntimeError("recent profile memory failed")


class FakeExperienceLessonMemory:
    def __init__(
        self,
        fail: bool = False,
        lessons=None,  # noqa: ANN001
        retrieve_fail: bool = False,
    ) -> None:
        self.fail = fail
        self.lessons = lessons or []
        self.retrieve_fail = retrieve_fail
        self.turns = []
        self.retrievals = []

    async def store_from_turn(self, turn) -> None:  # noqa: ANN001
        self.turns.append(turn)
        if self.fail:
            raise RuntimeError("experience memory failed")

    async def retrieve_for_error(self, **kwargs):  # noqa: ANN003, ANN201
        self.retrievals.append(kwargs)
        if self.retrieve_fail:
            raise RuntimeError("experience retrieval failed")
        return self.lessons


def _agent(agent_runtime, **config_overrides) -> AgentHandle:  # noqa: ANN001, ANN003
    """Build a lightweight test agent with external observation writes disabled."""

    checkpointer = config_overrides.pop("checkpointer", None)
    config_values = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "observability": {"enabled": False},
        **config_overrides,
    }
    return AgentHandle(
        config=AgentConfig(**config_values),
        runtime=agent_runtime,
        checkpointer=checkpointer,
    )


def _agent_with_short_term(
    runtime_obj,  # noqa: ANN001
    queue,
    compressor=None,  # noqa: ANN001
    memory_store=None,  # noqa: ANN001
    **config_overrides,
) -> AgentHandle:
    """Build an agent with short-term dependencies and disabled observation writes."""

    config_values = {
        "provider_name": "gpt1",
        "api_key": "secret-key",
        "base_url": "https://example.test/v1",
        "model": "fake-model",
        "observability": {"enabled": False},
        "memory": {"short_term": {"tool_output_line_limit": 4}},
        **config_overrides,
    }
    return AgentHandle(
        config=AgentConfig(**config_values),
        runtime=runtime_obj,
        short_term_queue=queue,
        memory_store=memory_store,
        memory_compressor=compressor,
    )


def _agent_with_context(
    runtime_obj,  # noqa: ANN001
    queue,
    memory_store=None,  # noqa: ANN001
    compressor=None,  # noqa: ANN001
    updater=None,  # noqa: ANN001
    memory_enabled: bool = False,
    expose_thinking: bool = True,
    **config_overrides,
) -> AgentHandle:
    """Build an agent with graph-context dependencies and disabled observation writes."""

    observability = config_overrides.pop("observability", {"enabled": False})

    return AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            observability=observability,
            expose_thinking=expose_thinking,
            memory={
                "enabled": memory_enabled,
                "namespace_prefix": "orange-agent",
                "short_term": {
                    "tool_output_line_limit": 4,
                },
            },
            **config_overrides,
        ),
        runtime=runtime_obj,
        short_term_queue=queue,
        memory_store=memory_store,
        memory_compressor=compressor,
        long_term_memory_updater=updater,
    )


def _tool_names(tools) -> list[str]:  # noqa: ANN001
    """Return readable names for function and object tools in build_agent assertions."""

    names: list[str] = []
    for tool in tools:
        if isinstance(tool, str):
            names.append(tool)
            continue
        if isinstance(tool, dict):
            if "name" in tool:
                names.append(str(tool["name"]))
                continue
            if "type" in tool:
                names.append(str(tool["type"]))
                continue
            function = tool.get("function")
            if isinstance(function, dict) and "name" in function:
                names.append(str(function["name"]))
                continue
        names.append(getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__)))
    return names


def _runtime_for_user(user_id: str = "user-1") -> SimpleNamespace:
    """Build a minimal DeepAgents runtime object with request user context."""

    return SimpleNamespace(context={"user_id": user_id})


class FakeQuickJSBase:
    """Fake QuickJS base class for diagnostic boundary tests."""

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        """Capture constructor kwargs and initialize fake PTC storage."""

        self.kwargs = kwargs
        self._ptc_tools_by_thread = {}
        self.prepared_tools = []

    async def abefore_agent(self, state, runtime):  # noqa: ANN001
        """Return a fixed state update before the fake agent run."""

        return {"restored": True}

    async def awrap_model_call(self, request, handler):  # noqa: ANN001
        """Prepare PTC tools then delegate the fake model call."""

        self._prepare_for_call(request)
        return await handler(request)

    def _prepare_for_call(self, request) -> str:  # noqa: ARG002, ANN001
        """Record request tools for the current fake thread."""

        self.prepared_tools = list(getattr(request, "tools", []) or [])
        self._ptc_tools_by_thread = {
            "thread-1": tuple(getattr(request, "tools", []) or [])
        }
        return "prompt"

    async def aafter_agent(self, state, runtime):  # noqa: ARG002, ANN001
        """Return a fake serialized QuickJS snapshot payload."""

        return {"_quickjs_snapshot_payload": b"snapshot"}


class FakeCodeInterpreterMiddleware(FakeQuickJSBase):
    """Capture QuickJS middleware constructor arguments in build_agent tests."""

    created: list[dict[str, object]] = []

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        """Record constructor keyword arguments for later assertions."""

        super().__init__(**kwargs)
        self.created.append(kwargs)


class FakeBaseTool(BaseTool):
    """Concrete BaseTool used to verify QuickJS PTC object preservation."""

    name: str = "tavily_search"
    description: str = "fake search"

    def _run(self, *args, **kwargs) -> str:  # noqa: ANN002, ANN003
        """Return a fixed tool result for sync invocations."""

        return "ok"


def _install_fake_quickjs(monkeypatch) -> None:  # noqa: ANN001
    """Install a fake langchain_quickjs module for default-on interpreter tests."""

    FakeCodeInterpreterMiddleware.created = []
    monkeypatch.setitem(
        sys.modules,
        "langchain_quickjs",
        type(
            "FakeLangChainQuickJS",
            (),
            {"CodeInterpreterMiddleware": FakeCodeInterpreterMiddleware},
        ),
    )


def _user_workspace(tmp_path: Path) -> Path:
    """Return a per-user workspace path for shell-review middleware tests."""

    workspace = tmp_path / "orange_workspace" / "user-1"
    workspace.mkdir(parents=True)
    return workspace


class FakeShellAudit(ShellAuditClient):
    """Test shell audit client that returns queued results or raises queued errors."""

    def __init__(self, *results: object) -> None:
        """Store fake audit outcomes and captured commands for assertions."""

        self.results = list(results)
        self.commands: list[str] = []

    @property
    def enabled(self) -> bool:
        """Return true so middleware exercises the audit path."""

        return True

    def audit(self, command: str, workspace_dir: Path) -> ShellAuditResult:
        """Return or raise the next queued audit result."""

        self.commands.append(command)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        assert isinstance(result, ShellAuditResult)
        return result


def _model_request(messages, **overrides) -> ModelRequest:  # noqa: ANN001, ANN003
    """Build a minimal ModelRequest for middleware tests."""

    values = {
        "model": SimpleNamespace(model_name="fake-model"),
        "messages": messages,
        "system_message": SystemMessage(content="Base system."),
        "tools": [SimpleNamespace(name="tavily_search"), SimpleNamespace(name="lookup")],
        "tool_choice": "auto",
        "runtime": SimpleNamespace(
            context={
                "trace_id": "trace-1",
                "session_id": "session-1",
                "thread_id": "thread-1",
            }
        ),
    }
    values.update(overrides)
    return ModelRequest(**values)


def _web_call(name: str = "tavily_search") -> AIMessage:
    """Return an AI message containing one named tool call."""

    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": f"{name}-1"}],
    )


def _execute_call(command: str, tool_call_id: str = "execute-1") -> dict[str, object]:
    """Return an execute tool call dictionary for middleware tests."""

    return {"name": "execute", "args": {"command": command}, "id": tool_call_id}


def _workspace(tmp_path: Path) -> Path:
    """Return a test workspace directory."""

    workspace = tmp_path / "orange_workspace"
    workspace.mkdir()
    return workspace


def _logged(messages: list[str], expected: str) -> bool:
    """Return whether the expected words appear in order in any log message."""

    expected_parts = expected.split()
    for message in messages:
        cursor = 0
        for part in expected_parts:
            found_at = message.find(part, cursor)
            if found_at < 0:
                break
            cursor = found_at + len(part)
        else:
            return True
    return False


__all__ = [name for name in globals() if not name.startswith("__")]
