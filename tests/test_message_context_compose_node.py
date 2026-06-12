import json
from logging import INFO

import pytest
from orange_agent.config import MessageContextComposeNodeConfig
from orange_agent.graph.nodes.intent_memory_recall import INTENT_MEMORY_RECALL_STATE_KEY
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.long_term_memory_load import USER_LONG_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.message_context_compose import (
    MESSAGE_CONTEXT_STATE_KEY,
    MessageContextComposeNode,
)
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY


@pytest.mark.asyncio
async def test_message_context_compose_injects_single_json_system_message() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))
    user_message = {"role": "user", "content": "fix pytest tests"}
    state = {
        "messages": [user_message],
        SHORT_TERM_MEMORY_STATE_KEY: {"recent_turns": [{"user_message": "previous"}]},
        USER_LONG_TERM_MEMORY_STATE_KEY: {
            "user_preferences": [{"text": "concise"}],
            "long_term_rules": [],
            "experience_lessons": [{"lesson": "Use focused tests after fixes."}],
        },
        QUERY_REWRITE_STATE_KEY: "rewritten fix pytest tests",
        INTENT_SPLIT_STATE_KEY: [
            {"sub_intent": "fix pytest", "keywords": ["pytest"], "intent_type": "read"}
        ],
        INTENT_MEMORY_RECALL_STATE_KEY: [
            {
                "sub_intent": "fix pytest",
                "intent_type": "read",
                "results": [{"kind": "fact", "text": "Use focused tests after fixes."}],
            }
        ],
        "extra_context": "runtime note",
    }

    result = await node(state)

    messages = result["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == user_message
    context = json.loads(messages[0]["content"])
    assert context == {
        "current_user_message_has_priority": True,
        "background_context_must_not_override_current_request": True,
        "user_long_term_memory": {
            "user_preferences": [{"text": "concise"}],
            "experience_lessons": [{"lesson": "Use focused tests after fixes."}],
        },
        "user_long_term_memory_metadata": {
            "storage_scope": "mongo_virtual_memory",
            "backend": "MongoDB/Milvus",
            "path_namespace": "/memories/",
            "workspace_access": "none",
            "description": (
                "MongoDB-backed virtual memory context, not local orange_workspace file content."
            ),
        },
        "query_rewrite": "rewritten fix pytest tests",
        "intent_split": [{"sub_intent": "fix pytest", "keywords": ["pytest"], "intent_type": "read"}],
        "intent_memory_recall": [
            {
                "sub_intent": "fix pytest",
                "intent_type": "read",
                "results": [{"kind": "fact", "text": "Use focused tests after fixes."}],
            }
        ],
        "extra_context": "runtime note",
    }
    assert result[MESSAGE_CONTEXT_STATE_KEY] == context


@pytest.mark.asyncio
async def test_message_context_compose_omits_short_term_history_by_default() -> None:
    """Verify short-term turns stay out of system context unless explicitly enabled."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))
    result = await node(
        {
            "messages": [{"role": "user", "content": "fix pytest tests"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [{"turn_id": "p-1", "user_message": "pending user"}],
                "recent_turns": [{"turn_id": "r-1", "user_message": "recent user"}],
            },
            QUERY_REWRITE_STATE_KEY: "rewritten fix pytest tests",
        }
    )

    context = json.loads(result["messages"][0]["content"])
    assert "short_term_memory_summary" not in context
    assert context["current_user_message_has_priority"]
    assert context["background_context_must_not_override_current_request"]


@pytest.mark.asyncio
async def test_message_context_compose_ignores_history_for_social_input() -> None:
    """Verify greetings and praise do not pull in background history noise."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(enabled=True, include_short_term_history=True)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "你讲的很棒啊"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [{"turn_id": "p-1", "user_message": "pending user"}],
                "recent_turns": [{"turn_id": "r-1", "user_message": "recent user"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_preferences": [{"text": "concise"}],
                "recent_interested_topics": [{"text": "bubble sort"}],
            },
            INTENT_MEMORY_RECALL_STATE_KEY: [
                {"sub_intent": "bubble sort", "intent_type": "read", "results": [{"kind": "fact"}]}
            ],
        }
    )

    context = json.loads(result["messages"][0]["content"])
    assert "short_term_memory_summary" not in context
    assert context["user_long_term_memory"] == {"user_preferences": [{"text": "concise"}]}
    assert "intent_memory_recall" not in context


@pytest.mark.asyncio
async def test_message_context_compose_logs_context_and_message_token_estimates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify enabled composition logs partition and final message token estimates."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))
    state = {
        "user_id": "user-1",
        "session_id": "session-1",
        "messages": [{"role": "user", "content": "hello"}],
        SHORT_TERM_MEMORY_STATE_KEY: {"recent_turns": [{"user_message": "previous"}]},
        USER_LONG_TERM_MEMORY_STATE_KEY: {"user_preferences": [{"text": "concise"}]},
        QUERY_REWRITE_STATE_KEY: "rewritten fix pytest tests",
        INTENT_SPLIT_STATE_KEY: [{"sub_intent": "fix pytest"}],
        INTENT_MEMORY_RECALL_STATE_KEY: [{"sub_intent": "fix pytest", "results": []}],
        "extra_context": "runtime note",
        "deepagents_event_debug": True,
    }

    with caplog.at_level(INFO, logger="orange_agent"):
        await node(state)

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent.graph.message_context_compose.组装前token粗估" in logs
    assert "agent.graph.message_context_compose.用户input撰写后内容" in logs
    assert "agent.graph.message_context_compose.组装后message粗估" in logs
    assert "session_id=session-1" in logs
    assert "user_id=user-1" in logs
    assert "内容=rewritten fix pytest tests" in logs
    assert "短期摘要=" in logs
    assert "用户长期记忆=" in logs
    assert "问题改写=" in logs
    assert "意图拆分=" in logs
    assert "经验召回=" in logs
    assert "额外上下文=" in logs
    assert "总计=" in logs
    assert "消息数=2" in logs
    assert "字符数=" in logs
    assert "token粗估=" in logs
    assert "注入系统上下文=True" in logs


@pytest.mark.asyncio
async def test_message_context_compose_omits_empty_sections() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))

    result = await node(
        {
            "messages": [{"role": "user", "content": "hello"}],
            SHORT_TERM_MEMORY_STATE_KEY: {},
            USER_LONG_TERM_MEMORY_STATE_KEY: None,
            QUERY_REWRITE_STATE_KEY: " ",
            INTENT_SPLIT_STATE_KEY: [],
            INTENT_MEMORY_RECALL_STATE_KEY: [],
            "extra_context": "note",
        }
    )

    context = json.loads(result["messages"][0]["content"])
    assert context == {
        "current_user_message_has_priority": True,
        "background_context_must_not_override_current_request": True,
        "extra_context": "note",
    }


@pytest.mark.asyncio
async def test_message_context_compose_disabled_does_not_mutate_messages_or_clear_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ensure disabled composition returns no update and emits no token estimate logs."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=False))
    state = {
        "messages": [{"role": "user", "content": "hello"}],
        SHORT_TERM_MEMORY_STATE_KEY: {"recent_turns": [{"user_message": "previous"}]},
    }

    with caplog.at_level(INFO, logger="orange_agent"):
        result = await node(state)

    assert result == {}
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent.graph.message_context_compose.组装前token粗估" not in logs
    assert "agent.graph.message_context_compose.组装后message粗估" not in logs


@pytest.mark.asyncio
async def test_message_context_compose_does_not_log_context_estimates_by_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify context composition diagnostics are quiet unless debug is enabled."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))

    with caplog.at_level(INFO, logger="orange_agent"):
        await node({"messages": [{"role": "user", "content": "hello"}]})

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent.graph.message_context_compose.组装前token粗估" not in logs
    assert "agent.graph.message_context_compose.组装后message粗估" not in logs


@pytest.mark.asyncio
async def test_message_context_compose_does_not_inject_when_context_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify empty context debug logs zero estimates without injecting a system message."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))
    messages = [{"role": "user", "content": "hello"}]

    with caplog.at_level(INFO, logger="orange_agent"):
        result = await node({"messages": messages, "deepagents_event_debug": True})

    assert result["messages"] == messages
    assert result[MESSAGE_CONTEXT_STATE_KEY] == {}
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "短期摘要=0" in logs
    assert "用户长期记忆=0" in logs
    assert "问题改写=0" in logs
    assert "意图拆分=0" in logs
    assert "经验召回=0" in logs
    assert "额外上下文=0" in logs
    assert "总计=0" in logs
    assert "消息数=1" in logs
    assert "注入系统上下文=False" in logs


@pytest.mark.asyncio
async def test_message_context_compose_clears_consumed_large_fields() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig(enabled=True))

    result = await node(
        {
            "messages": [{"role": "user", "content": "hello"}],
            SHORT_TERM_MEMORY_STATE_KEY: {"recent_turns": [{"user_message": "previous"}]},
            USER_LONG_TERM_MEMORY_STATE_KEY: {"user_preferences": [{"text": "concise"}]},
            QUERY_REWRITE_STATE_KEY: "rewritten",
            INTENT_SPLIT_STATE_KEY: [{"sub_intent": "hello"}],
            INTENT_MEMORY_RECALL_STATE_KEY: [{"sub_intent": "hello", "results": []}],
            "extra_context": "note",
        }
    )

    assert result[SHORT_TERM_MEMORY_STATE_KEY] is None
    assert result[USER_LONG_TERM_MEMORY_STATE_KEY] is None
    assert result[QUERY_REWRITE_STATE_KEY] is None
    assert result[INTENT_SPLIT_STATE_KEY] == []
    assert result[INTENT_MEMORY_RECALL_STATE_KEY] == []
    assert result["extra_context"] == ""


@pytest.mark.asyncio
async def test_message_context_compose_can_inject_short_term_summary_when_enabled() -> None:
    """Verify the optional short-term summary is truncated and tool output free."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(enabled=True, include_short_term_history=True)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "fix pytest tests"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [
                    {
                        "turn_id": "turn-1",
                        "user_message": "u" * 500,
                        "agent_message": "a" * 500,
                        "tool_calls": [{"name": "lookup", "output": "secret"}],
                    },
                    {
                        "turn_id": "turn-2",
                        "user_message": "second user",
                        "agent_message": "second agent",
                    },
                ],
                "recent_turns": [
                    {
                        "turn_id": "turn-3",
                        "user_message": "recent user",
                        "agent_message": "recent agent",
                        "tool_calls": [{"name": "read_file", "output": "hidden"}],
                    }
                ],
            },
        }
    )

    context = json.loads(result["messages"][0]["content"])
    summary = context["short_term_memory_summary"]
    assert list(summary) == ["pending_turns", "recent_turns"]
    assert len(summary["pending_turns"]) == 2
    assert len(summary["recent_turns"]) == 1
    assert summary["pending_turns"][0]["turn_id"] == "turn-1"
    assert len(summary["pending_turns"][0]["user_message"]) <= 240
    assert len(summary["pending_turns"][0]["agent_message"]) <= 240
    assert "tool_calls" not in summary["pending_turns"][0]
    assert summary["recent_turns"][0]["turn_id"] == "turn-3"
