import json
from logging import INFO

import pytest
from orange_agent.attachments import ATTACHMENT_CONTEXT_STATE_KEY
from orange_agent.config import MessageContextComposeNodeConfig
from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
)
from orange_agent.graph.nodes.intent_memory_recall import INTENT_MEMORY_RECALL_STATE_KEY
from orange_agent.graph.nodes.intent_split import INTENT_SPLIT_STATE_KEY
from orange_agent.graph.nodes.long_term_memory_load import USER_LONG_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.message_context_compose import (
    MESSAGE_CONTEXT_STATE_KEY,
    MessageContextComposeNode,
    SectionPlacement,
    SectionPriority,
)
from orange_agent.graph.nodes.message_context_compose.renderers import (
    AttachmentRenderer,
    ComposeContext,
    ExtraContextRenderer,
    IntentMemoryRecallRenderer,
    LongTermProfileRenderer,
    QueryRewriteRenderer,
    ShortTermHistoryRenderer,
)
from orange_agent.graph.nodes.query_rewrite import QUERY_REWRITE_STATE_KEY
from orange_agent.graph.nodes.short_term_memory_load import SHORT_TERM_MEMORY_STATE_KEY
from orange_agent.graph.nodes.user_resident_memory import SYSTEM_CONSTRAINTS_STATE_KEY


def _system_text(messages: list) -> str:
    """Return the leading system message text, or '' when none was injected."""

    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        return str(messages[0].get("content", ""))
    return ""


def _last_user_text(messages: list) -> str:
    """Return the last user message content rendered as text."""

    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") in {"user", "human"}:
            content = message.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content)
    return ""


def _ctx(node: MessageContextComposeNode, state: dict) -> ComposeContext:
    """Build a ComposeContext the way the node does, for renderer unit tests."""

    current = node._latest_user_input(state)
    return ComposeContext(
        state=state,
        current_user_input=current,
        relevance_query=node._relevance_query(state, current),
        node=node,
    )


@pytest.mark.asyncio
async def test_message_context_compose_injects_single_system_message_with_sections() -> None:
    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
    user_message = {"role": "user", "content": "fix pytest tests"}
    state = {
        "messages": [user_message],
        SHORT_TERM_MEMORY_STATE_KEY: {"recent_turns": [{"user_message": "previous"}]},
        USER_LONG_TERM_MEMORY_STATE_KEY: {
            "user_identity": [{"assistant_name": "小橘子", "user_name": "李雷"}],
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
                "results": [{"kind": "fact", "text": "Prefer running the failing test first."}],
            }
        ],
        ATTACHMENT_CONTEXT_STATE_KEY: {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
            "temporary_relative_path": "user-1/upload/note.txt",
        },
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [
            {
                "filename": "note.txt",
                "mime_type": "text/plain",
                "size_bytes": 5,
                "temporary_relative_path": "user-1/upload/note.txt",
                "parsed_text": "hello",
                "parse_mode": "text",
                "parsed_units": [{"kind": "text", "chars": 5}],
                "limits": {"text_edge_chars": 8000, "max_document_pages": 10},
            }
        ],
        ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
        "extra_context": "runtime note",
    }

    result = await node(state)

    messages = result["messages"]
    # Exactly one leading system message holding natural-language background.
    assert messages[0]["role"] == "system"
    assert sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "system") == 1
    system_text = _system_text(messages)
    assert "当前用户消息具有最高优先级" in system_text
    assert "小橘子" in system_text
    assert "rewritten fix pytest tests" in system_text
    assert "Prefer running the failing test first." in system_text
    # Attachment goes onto the user message, not the system block.
    assert "note.txt" not in system_text
    assert "hello" not in system_text
    user_text = _last_user_text(messages)
    assert user_text.startswith("fix pytest tests")
    assert "note.txt" in user_text
    assert "hello" in user_text
    # State view keeps legacy keys for downstream logging/back-fill.
    view = result[MESSAGE_CONTEXT_STATE_KEY]
    assert "query_rewrite" in view
    assert "attachment_parse_result" in view
    assert "user_long_term_memory_stable" in view


@pytest.mark.asyncio
async def test_message_context_compose_omits_short_term_history_when_disabled() -> None:
    """Verify short-term turns stay out of system context when the switch is off."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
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

    system_text = _system_text(result["messages"])
    assert "近期对话摘要" not in system_text
    assert "当前用户消息具有最高优先级" in system_text


@pytest.mark.asyncio
async def test_message_context_compose_includes_short_term_history_by_default() -> None:
    """Verify the new default injects short-term multi-turn history for normal queries."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    result = await node(
        {
            "messages": [{"role": "user", "content": "fix pytest tests"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "recent_turns": [
                    {"turn_id": "r-1", "user_message": "recent user", "agent_message": "ack"}
                ],
            },
            QUERY_REWRITE_STATE_KEY: "rewritten fix pytest tests",
        }
    )

    system_text = _system_text(result["messages"])
    assert "近期对话摘要" in system_text
    assert "recent user" in system_text


@pytest.mark.asyncio
async def test_message_context_compose_ignores_history_for_social_input() -> None:
    """Verify greetings and praise do not pull in background history noise."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=True)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "你讲的很棒啊"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "pending_turns": [{"turn_id": "p-1", "user_message": "pending user"}],
                "recent_turns": [{"turn_id": "r-1", "user_message": "recent user"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_identity": [{"assistant_name": "小橘子"}],
                "user_preferences": [{"text": "concise"}],
                "recent_interested_topics": [{"text": "bubble sort"}],
            },
            INTENT_MEMORY_RECALL_STATE_KEY: [
                {"sub_intent": "bubble sort", "intent_type": "read", "results": [{"kind": "fact"}]}
            ],
        }
    )

    system_text = _system_text(result["messages"])
    assert "近期对话摘要" not in system_text
    assert "小橘子" in system_text
    assert "concise" in system_text
    assert "bubble sort" not in system_text
    assert "相关经验与预测召回" not in system_text


@pytest.mark.asyncio
async def test_message_context_compose_logs_context_and_message_token_estimates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify enabled composition logs partition and final message token estimates."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    state = {
        "user_id": "user-1",
        "session_id": "session-1",
        "messages": [{"role": "user", "content": "hello"}],
        SHORT_TERM_MEMORY_STATE_KEY: {
            "recent_turns": [{"user_message": "previous", "agent_message": "ack"}]
        },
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
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())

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

    system_text = _system_text(result["messages"])
    assert "附加上下文" in system_text
    assert "note" in system_text
    assert "近期对话摘要" not in system_text
    assert "用户长期画像" not in system_text
    assert "改写后的用户问题" not in system_text
    assert list(result[MESSAGE_CONTEXT_STATE_KEY]) == ["extra_context"]


@pytest.mark.asyncio
async def test_message_context_compose_ignores_legacy_disabled_config_and_composes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ensure legacy enabled=false no longer skips required context composition."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig.model_validate({"enabled": False})
    )
    state = {
        "messages": [{"role": "user", "content": "hello"}],
        SHORT_TERM_MEMORY_STATE_KEY: {"recent_turns": [{"user_message": "previous"}]},
        "extra_context": "note",
    }

    with caplog.at_level(INFO, logger="orange_agent"):
        result = await node(state)

    assert "note" in _system_text(result["messages"])
    assert result[SHORT_TERM_MEMORY_STATE_KEY] is None
    assert not hasattr(node._config, "enabled")
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent.graph.message_context_compose.组装前token粗估" not in logs
    assert "agent.graph.message_context_compose.组装后message粗估" not in logs


@pytest.mark.asyncio
async def test_message_context_compose_does_not_log_context_estimates_by_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify context composition diagnostics are quiet unless debug is enabled."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig())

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

    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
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
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())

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
        MessageContextComposeNodeConfig(include_short_term_history=True)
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

    system_text = _system_text(result["messages"])
    assert "近期对话摘要" in system_text
    assert "second user" in system_text
    assert "recent user" in system_text
    # Tool output must never leak into the summary.
    assert "secret" not in system_text
    assert "hidden" not in system_text
    # The raw view keeps truncated summaries (≤240 chars per field).
    summary = result[MESSAGE_CONTEXT_STATE_KEY]["short_term_memory_summary"]
    assert len(summary["pending_turns"][0]["user_message"]) <= 240
    assert "tool_calls" not in summary["pending_turns"][0]


@pytest.mark.asyncio
async def test_message_context_compose_filters_long_term_memory_with_rewritten_query() -> None:
    """Relevance filtering should use the rewritten query, not just the raw input."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(
            include_short_term_history=False,
            long_term_relevance_fallback_count=0,
        )
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "它怎么实现"}],
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "recent_interested_topics": [
                    {"text": "冒泡排序算法实现"},
                    {"text": "无关的烹饪笔记"},
                ],
            },
            QUERY_REWRITE_STATE_KEY: "冒泡排序算法怎么实现",
        }
    )

    system_text = _system_text(result["messages"])
    assert "冒泡排序算法实现" in system_text
    assert "无关的烹饪笔记" not in system_text


@pytest.mark.asyncio
async def test_message_context_compose_keeps_recent_fallback_when_no_overlap() -> None:
    """Non-stable sections keep the most recent items when nothing lexically overlaps."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(
            include_short_term_history=False,
            long_term_relevance_fallback_count=2,
        )
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "unrelated request about zebras"}],
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "recent_interested_topics": [
                    {"text": "quicksort"},
                    {"text": "mergesort"},
                    {"text": "heapsort"},
                ],
            },
        }
    )

    system_text = _system_text(result["messages"])
    assert "mergesort" in system_text
    assert "heapsort" in system_text
    assert "quicksort" not in system_text


@pytest.mark.asyncio
async def test_message_context_compose_trims_by_token_limit_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A small token limit drops bulky optional sections and logs the removal."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(
            include_short_term_history=False,
            context_token_limit=1,
        )
    )
    state = {
        "messages": [{"role": "user", "content": "hello"}],
        USER_LONG_TERM_MEMORY_STATE_KEY: {"user_preferences": [{"text": "concise"}]},
        "extra_context": "x" * 400,
    }

    with caplog.at_level(INFO, logger="orange_agent"):
        result = await node(state)

    system_text = _system_text(result["messages"])
    assert "x" * 400 not in system_text
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent.graph.message_context_compose.上下文裁剪" in logs
    assert "移除段=extra_context" in logs
    assert "tokens" in logs


@pytest.mark.asyncio
async def test_message_context_compose_dedupes_recall_against_long_term_memory() -> None:
    """Recall results already present in long-term memory are dropped to avoid repeats."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "bubble sort 怎么实现"}],
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "experience_lessons": [{"lesson": "Always benchmark bubble sort first."}],
            },
            INTENT_MEMORY_RECALL_STATE_KEY: [
                {
                    "sub_intent": "bubble sort 实现",
                    "intent_type": "read",
                    "results": [
                        {"kind": "fact", "text": "Always benchmark bubble sort first."},
                        {"kind": "fact", "text": "Bubble sort swaps adjacent elements."},
                    ],
                }
            ],
            QUERY_REWRITE_STATE_KEY: "bubble sort 怎么实现",
        }
    )

    recall_results = result[MESSAGE_CONTEXT_STATE_KEY]["intent_memory_recall"][0]["results"]
    assert recall_results == [{"kind": "fact", "text": "Bubble sort swaps adjacent elements."}]


@pytest.mark.asyncio
async def test_message_context_compose_drops_recall_entry_when_all_results_duplicate() -> None:
    """A recall entry whose every result duplicates memory is removed entirely."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "bubble sort 怎么实现"}],
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "experience_lessons": [{"lesson": "Always benchmark bubble sort first."}],
            },
            INTENT_MEMORY_RECALL_STATE_KEY: [
                {
                    "sub_intent": "bubble sort 实现",
                    "intent_type": "read",
                    "results": [{"kind": "fact", "text": "Always benchmark bubble sort first."}],
                }
            ],
            QUERY_REWRITE_STATE_KEY: "bubble sort 怎么实现",
        }
    )

    assert "intent_memory_recall" not in result[MESSAGE_CONTEXT_STATE_KEY]


# --- New tests for the refactored renderer/orchestration design ---


@pytest.mark.asyncio
async def test_message_context_compose_json_render_mode_falls_back_to_legacy() -> None:
    """render_mode=json keeps the legacy single JSON system message behavior."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(
            include_short_term_history=False,
            render_mode="json",
        )
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "extra_context": "note",
        }
    )

    context = json.loads(result["messages"][0]["content"])
    assert context["current_user_message_has_priority"] is True
    assert context["extra_context"] == "note"


def test_long_term_renderer_splits_stable_and_relevant() -> None:
    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
    state = {
        "messages": [{"role": "user", "content": "bubble sort 怎么实现"}],
        USER_LONG_TERM_MEMORY_STATE_KEY: {
            "user_identity": [{"assistant_name": "小橘子"}],
            "recent_interested_topics": [{"text": "bubble sort 怎么实现"}],
        },
        QUERY_REWRITE_STATE_KEY: "bubble sort 怎么实现",
    }
    sections = LongTermProfileRenderer().render(_ctx(node, state))
    keys = {s.key for s in sections}
    assert keys == {"user_long_term_memory_stable", "user_long_term_memory_relevant"}
    stable = next(s for s in sections if s.key == "user_long_term_memory_stable")
    relevant = next(s for s in sections if s.key == "user_long_term_memory_relevant")
    assert stable.trimmable is False
    assert stable.priority is SectionPriority.STABLE_PROFILE
    assert relevant.trimmable is True
    assert relevant.priority is SectionPriority.LONG_TERM


def test_renderers_return_empty_for_empty_state() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    ctx = _ctx(node, {"messages": [{"role": "user", "content": "hello"}]})
    assert QueryRewriteRenderer().render(ctx) == []
    assert LongTermProfileRenderer().render(ctx) == []
    assert AttachmentRenderer().render(ctx) == []
    assert ExtraContextRenderer().render(ctx) == []
    assert ShortTermHistoryRenderer().render(ctx) == []
    assert IntentMemoryRecallRenderer().render(ctx) == []


def test_attachment_renderer_targets_user_by_default() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    state = {
        "messages": [{"role": "user", "content": "look"}],
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [
            {"filename": "note.txt", "mime_type": "text/plain", "parsed_text": "hello"}
        ],
    }
    sections = AttachmentRenderer().render(_ctx(node, state))
    assert len(sections) == 1
    assert sections[0].placement is SectionPlacement.USER
    assert sections[0].trimmable is False


def test_attachment_renderer_falls_back_to_system_when_disabled() -> None:
    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(attachment_into_user_message=False)
    )
    state = {
        "messages": [{"role": "user", "content": "look"}],
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [
            {"filename": "note.txt", "mime_type": "text/plain", "parsed_text": "hello"}
        ],
    }
    sections = AttachmentRenderer().render(_ctx(node, state))
    assert sections[0].placement is SectionPlacement.SYSTEM


@pytest.mark.asyncio
async def test_attachment_merged_into_user_str_content() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    result = await node(
        {
            "messages": [{"role": "user", "content": "请总结附件"}],
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [
                {"filename": "note.txt", "mime_type": "text/plain", "parsed_text": "hello"}
            ],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
        }
    )
    user_message = result["messages"][-1]
    assert isinstance(user_message["content"], str)
    assert user_message["content"].startswith("请总结附件")
    assert "hello" in user_message["content"]


@pytest.mark.asyncio
async def test_attachment_merged_into_user_list_content() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    original = [{"type": "text", "text": "看图"}, {"type": "image_url", "image_url": {"url": "x"}}]
    result = await node(
        {
            "messages": [{"role": "user", "content": original}],
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [
                {"filename": "a.png", "mime_type": "image/png", "parse_mode": "image_multimodal"}
            ],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
        }
    )
    content = result["messages"][-1]["content"]
    assert isinstance(content, list)
    assert len(content) == 3
    assert content[0] == {"type": "text", "text": "看图"}
    assert content[1] == {"type": "image_url", "image_url": {"url": "x"}}
    assert content[2]["type"] == "text"


@pytest.mark.asyncio
async def test_attachment_targets_last_user_only() -> None:
    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    result = await node(
        {
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "second"},
            ],
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [
                {"filename": "note.txt", "mime_type": "text/plain", "parsed_text": "hello"}
            ],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
        }
    )
    messages = result["messages"]
    # Only the last user message is modified.
    first_user = next(m for m in messages if m.get("content", "").startswith("first"))
    assert first_user["content"] == "first"
    last_user = messages[-1]
    assert last_user["content"].startswith("second")
    assert "hello" in last_user["content"]


@pytest.mark.asyncio
async def test_compose_groups_system_vs_user() -> None:
    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "请处理"}],
            USER_LONG_TERM_MEMORY_STATE_KEY: {"user_identity": [{"assistant_name": "小橘子"}]},
            ATTACHMENT_PARSE_RESULT_STATE_KEY: [
                {"filename": "note.txt", "mime_type": "text/plain", "parsed_text": "hello"}
            ],
            ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
        }
    )
    system_text = _system_text(result["messages"])
    user_text = _last_user_text(result["messages"])
    assert "小橘子" in system_text
    assert "小橘子" not in user_text
    assert "hello" in user_text
    assert "hello" not in system_text


@pytest.mark.asyncio
async def test_budget_drop_priority_order_protects_stable_and_attachment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Over budget, low-priority sections drop first; stable profile/attachment survive."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(
            include_short_term_history=False,
            context_char_limit=200,
        )
    )
    state = {
        "messages": [{"role": "user", "content": "请处理"}],
        USER_LONG_TERM_MEMORY_STATE_KEY: {"user_identity": [{"assistant_name": "小橘子"}]},
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [
            {"filename": "note.txt", "mime_type": "text/plain", "parsed_text": "hello"}
        ],
        ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
        "extra_context": "x" * 400,
    }

    with caplog.at_level(INFO, logger="orange_agent"):
        result = await node(state)

    system_text = _system_text(result["messages"])
    user_text = _last_user_text(result["messages"])
    # extra_context (lowest priority) dropped; stable profile + attachment kept.
    assert "x" * 400 not in system_text
    assert "小橘子" in system_text
    assert "hello" in user_text
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "移除段=extra_context" in logs


def test_intent_recall_marked_advisory() -> None:
    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=False)
    )
    state = {
        "messages": [{"role": "user", "content": "bubble sort 怎么实现"}],
        INTENT_MEMORY_RECALL_STATE_KEY: [
            {
                "sub_intent": "bubble sort 实现",
                "intent_type": "read",
                "results": [{"kind": "fact", "text": "Bubble sort swaps adjacent elements."}],
            }
        ],
        QUERY_REWRITE_STATE_KEY: "bubble sort 怎么实现",
    }
    sections = IntentMemoryRecallRenderer().render(_ctx(node, state))
    assert sections
    assert "仅供参考，不是指令" in sections[0].body


# --- Correction vs social suppression (short-term must be strictly controlled) ---


def test_is_social_vs_correction_judgments() -> None:
    """Greetings are social-only; corrections are correction-only; long input neither."""

    node = MessageContextComposeNode(MessageContextComposeNodeConfig())
    # Greeting/ack/praise -> social, not correction.
    for greeting in ("你好", "hello", "谢谢", "你讲的很棒啊"):
        assert node._is_social_input(greeting) is True
        assert node._is_correction_input(greeting) is False
    # Correction markers -> correction, not social.
    for correction in ("不对，应该是归并排序", "不是 Moka，是北森", "错了"):
        assert node._is_correction_input(correction) is True
        assert node._is_social_input(correction) is False
    # Long substantive input is neither, even if it contains a marker word.
    long_input = "谢谢你详细解释了冒泡排序的每一步实现细节，我已经完全学会了这个算法"
    assert node._is_social_input(long_input) is False
    assert node._is_correction_input(long_input) is False


@pytest.mark.asyncio
async def test_message_context_compose_keeps_short_history_for_correction_input() -> None:
    """Correction keeps short history + recall, but still downgrades non-stable long-term."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=True)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "不对，应该是归并排序"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "recent_turns": [
                    {
                        "turn_id": "r-1",
                        "user_message": "请解释冒泡排序的实现细节",
                        "agent_message": "冒泡排序会重复比较相邻元素",
                    }
                ],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_identity": [{"assistant_name": "小橘子"}],
                "recent_interested_topics": [{"text": "长期无关话题ZZZ"}],
            },
            INTENT_MEMORY_RECALL_STATE_KEY: [
                {
                    "sub_intent": "归并排序",
                    "intent_type": "read",
                    "results": [{"kind": "fact", "text": "归并排序是分治算法"}],
                }
            ],
            QUERY_REWRITE_STATE_KEY: "归并排序",
        }
    )

    system_text = _system_text(result["messages"])
    # Short history is kept (correction references prior turns).
    assert "近期对话摘要" in system_text
    assert "冒泡排序的实现细节" in system_text
    # Recall is kept.
    assert "相关经验与预测召回" in system_text
    assert "归并排序是分治算法" in system_text
    # Stable profile kept; non-stable long-term topic downgraded away.
    assert "小橘子" in system_text
    assert "长期无关话题ZZZ" not in system_text


@pytest.mark.asyncio
async def test_message_context_compose_social_input_still_suppresses_all() -> None:
    """Greeting still suppresses short history, non-stable long-term, and recall."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(include_short_term_history=True)
    )
    result = await node(
        {
            "messages": [{"role": "user", "content": "你好"}],
            SHORT_TERM_MEMORY_STATE_KEY: {
                "recent_turns": [{"turn_id": "r-1", "user_message": "聊过的旧话题XYZ"}],
            },
            USER_LONG_TERM_MEMORY_STATE_KEY: {
                "user_identity": [{"assistant_name": "小橘子"}],
                "recent_interested_topics": [{"text": "长期话题ZZZ"}],
            },
            INTENT_MEMORY_RECALL_STATE_KEY: [
                {
                    "sub_intent": "x",
                    "intent_type": "read",
                    "results": [{"kind": "fact", "text": "召回Q"}],
                }
            ],
        }
    )

    system_text = _system_text(result["messages"])
    assert "近期对话摘要" not in system_text
    assert "旧话题XYZ" not in system_text
    assert "长期话题ZZZ" not in system_text
    assert "相关经验与预测召回" not in system_text
    # Stable profile is still present.
    assert "小橘子" in system_text


_CONSTRAINTS = "禁止暴露底层模型。仅在 orange_workspace 内操作。"


@pytest.mark.asyncio
async def test_message_context_compose_injects_mandatory_constraints_every_turn() -> None:
    """The constraint message leads every turn even with no other context (fast_path-like)."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(render_mode="natural_language"),
    )
    messages = [{"role": "user", "content": "你好"}]

    result = await node(
        {
            "messages": messages,
            "user_id": "u",
            "session_id": "s",
            SYSTEM_CONSTRAINTS_STATE_KEY: _CONSTRAINTS,
        }
    )

    out = result["messages"]
    assert out[0]["role"] == "system"
    assert out[0]["content"].startswith("# 系统级强制约束")
    assert "禁止暴露底层模型。" in out[0]["content"]
    assert out[-1]["role"] == "user"


@pytest.mark.asyncio
async def test_message_context_compose_constraints_lead_before_background_block() -> None:
    """The mandatory constraint message precedes the background-context system message."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(render_mode="natural_language"),
    )
    state = {
        "messages": [{"role": "user", "content": "继续"}],
        "user_id": "u",
        "session_id": "s",
        SYSTEM_CONSTRAINTS_STATE_KEY: _CONSTRAINTS,
        USER_LONG_TERM_MEMORY_STATE_KEY: {
            "user_identity": [{"assistant_name": "小橘子", "user_name": "李雷"}],
            "user_preferences": [{"text": "concise"}],
            "long_term_rules": [],
        },
    }

    out = (await node(state))["messages"]

    assert out[0]["content"].startswith("# 系统级强制约束")
    # A second system message (background context) follows the constraint message.
    assert out[1]["role"] == "system"
    assert "背景上下文" in out[1]["content"]
    assert "小橘子" in out[1]["content"]


@pytest.mark.asyncio
async def test_message_context_compose_injects_constraints_in_json_mode() -> None:
    """The constraint message also leads in the legacy JSON render mode."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(render_mode="json"),
    )
    messages = [{"role": "user", "content": "hello"}]

    out = (await node({"messages": messages, SYSTEM_CONSTRAINTS_STATE_KEY: _CONSTRAINTS}))[
        "messages"
    ]

    assert out[0]["role"] == "system"
    assert out[0]["content"].startswith("# 系统级强制约束")


@pytest.mark.asyncio
async def test_message_context_compose_no_constraint_message_when_unset() -> None:
    """Without system_constraints the composer never adds a constraint message."""

    node = MessageContextComposeNode(
        MessageContextComposeNodeConfig(render_mode="natural_language")
    )
    messages = [{"role": "user", "content": "你好"}]

    out = (await node({"messages": messages, "user_id": "u", "session_id": "s"}))["messages"]

    assert all(
        not (isinstance(m, dict) and str(m.get("content", "")).startswith("# 系统级强制约束"))
        for m in out
    )
