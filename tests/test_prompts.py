"""Coverage for centralized model-facing prompt metadata."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from orange_agent.config import AgentConfig, ComplianceReviewNodeConfig, IntentSplitNodeConfig
from orange_agent.prompts.agent import render_agent_system_prompt
from orange_agent.prompts.attachment import (
    render_attachment_document_summary_prompt,
    render_attachment_image_prompt,
    render_multimodal_attachment_parse_prompt,
)
from orange_agent.prompts.audit import (
    render_shell_audit_prompt,
    render_shell_audit_system_prompt,
    render_shell_audit_user_prompt,
)
from orange_agent.prompts.experience import (
    render_experience_error_filter_prompt,
    render_experience_lesson_compression_prompt,
    render_experience_lesson_dedupe_prompt,
    render_experience_lesson_extract_prompt,
)
from orange_agent.prompts.graph_nodes import (
    render_compliance_review_system_prompt,
    render_intent_memory_recall_rank_prompt,
    render_intent_memory_recall_system_prompt,
    render_intent_split_system_prompt,
    render_long_term_memory_load_system_prompt,
    render_memory_route_gate_system_prompt,
    render_query_rewrite_memory_compression_human_prompt,
    render_query_rewrite_memory_compression_system_prompt,
    render_query_rewrite_messages,
    render_query_rewrite_prompt,
    render_query_rewrite_system_prompt,
)
from orange_agent.prompts.heartbeat import (
    render_heartbeat_organize_prompt,
    render_heartbeat_selection_prompt,
)
from orange_agent.prompts.memory import (
    render_long_term_memory_update_prompt,
    render_memory_compression_summary_prompt,
    render_memory_compression_summary_repair_prompt,
    render_memory_compression_topic_prompt,
    render_memory_prediction_prompt,
    render_memory_search_rewrite_prompt,
    render_memory_search_selection_prompt,
    render_recent_profile_prompt,
    render_short_term_turn_compaction_prompt,
)
from orange_agent.prompts.onboarding import render_onboarding_normalization_prompt
from orange_agent.prompts.repair import render_json_repair_prompt
from orange_agent.prompts.types import PromptKind, PromptMessages, PromptSpec


def _agent_config() -> AgentConfig:
    """Return a minimal valid agent config for prompt rendering tests."""

    return AgentConfig(
        model="fake-model",
        api_key="fake-key",
        base_url="https://example.invalid/v1",
    )


def _all_rendered_prompts() -> list[PromptSpec | PromptMessages]:
    """Render one representative prompt from every public prompt renderer."""

    turn = SimpleNamespace(
        mentioned_at="2026-06-20T00:00:00Z",
        user_message="remember I prefer pytest",
        suppress_explicit_memories=False,
    )
    heartbeat_request = SimpleNamespace(
        triggered_at="2026-06-20T12:00:00+08:00",
        timezone="Asia/Shanghai",
        session_id="session-1",
    )
    candidate = {
        "id": "candidate-1",
        "text": "User prefers pytest.",
        "sources": ["vector"],
    }
    lesson = {
        "id": "lesson-1",
        "scenario": "Runtime error",
        "guidance": "Retry with smaller input",
        "lesson": "Use bounded input",
        "trigger_reasons": ["self_recovery"],
    }
    return [
        render_agent_system_prompt(_agent_config()),
        render_attachment_document_summary_prompt("document text"),
        render_attachment_image_prompt(),
        render_multimodal_attachment_parse_prompt(),
        render_shell_audit_system_prompt(),
        render_shell_audit_user_prompt("ls", Path("/tmp/workspace")),
        render_shell_audit_prompt("ls", Path("/tmp/workspace")),
        render_experience_error_filter_prompt(
            user_message="fix it",
            error_message="failed",
            runtime_events=[],
            candidates=[lesson],
        ),
        render_experience_lesson_compression_prompt(
            user_message="fix it",
            error_message="failed",
            runtime_events=[],
            lessons=[lesson],
            max_lessons=1,
            max_tokens=200,
        ),
        render_experience_lesson_dedupe_prompt(lesson, [lesson]),
        render_experience_lesson_extract_prompt({"user_message": "thanks", "runtime_events": []}),
        render_compliance_review_system_prompt(),
        render_intent_memory_recall_rank_prompt(
            intent={"sub_intent": "pytest preference", "intent_type": "read"},
            candidates=[candidate],
            top_k=1,
        ),
        render_intent_memory_recall_system_prompt(),
        render_intent_split_system_prompt(3),
        render_long_term_memory_load_system_prompt(),
        render_memory_route_gate_system_prompt(),
        render_query_rewrite_memory_compression_human_prompt("memory"),
        render_query_rewrite_memory_compression_system_prompt(),
        render_query_rewrite_messages("它呢", "last turn"),
        render_query_rewrite_prompt("它呢", "last turn"),
        render_query_rewrite_system_prompt(),
        render_heartbeat_organize_prompt([{"heartbeat_id": "hb-1"}], 20),
        render_heartbeat_selection_prompt(heartbeat_request, [{"heartbeat_id": "hb-1"}]),
        render_long_term_memory_update_prompt(
            turn=turn,
            current_payload={
                "user_identity": {},
                "user_preferences": [],
                "recent_interests": [],
                "explicit_memories": [],
            },
            memory_types={"user_preferences": "User preferences."},
            user_identity_allowed_fields=["user_name"],
        ),
        render_memory_compression_summary_prompt(
            topic="testing",
            title="Testing",
            target_tokens=100,
            source_text="source",
        ),
        render_memory_compression_summary_repair_prompt(
            topic="testing",
            title="Testing",
            previous_output="bad",
            response_limit=100,
        ),
        render_memory_compression_topic_prompt(2, {"turns": []}),
        render_memory_prediction_prompt(fact={"summary": "pytest"}, context={}, limit=1),
        render_memory_search_rewrite_prompt(
            payload={"current_user_input": "old"},
            max_subqueries=2,
        ),
        render_memory_search_selection_prompt(
            payload={"candidates": []},
            prediction_notice="notice",
        ),
        render_recent_profile_prompt({"user_message": "I like hiking", "agent_output": ""}),
        render_short_term_turn_compaction_prompt({"user_message": "u", "agent_message": "a"}),
        render_onboarding_normalization_prompt(
            {"user_name": " 李雷 "},
            fields=("user_name", "assistant_name"),
            context_window=4096,
        ),
        render_json_repair_prompt(
            original_prompt="Return JSON",
            messages=None,
            invalid_response="not json",
            response_limit=100,
        ),
    ]


def test_prompt_renderers_return_metadata_and_content() -> None:
    """Verify every representative prompt carries required audit metadata."""

    for prompt in _all_rendered_prompts():
        assert prompt.id
        assert prompt.version
        assert isinstance(prompt.kind, PromptKind)
        assert prompt.used_by
        assert "." in prompt.used_by
        assert prompt.purpose
        assert len(prompt.purpose.split()) >= 4
        if isinstance(prompt, PromptSpec):
            assert prompt.text.strip()
        else:
            assert prompt.messages
            assert all(message.get("content") for message in prompt.messages)


def test_prompt_renderers_use_chinese_user_facing_text() -> None:
    """Verify representative prompt bodies now contain Chinese instructions."""

    assert "路径命名空间规则" in render_agent_system_prompt(_agent_config()).text
    assert "edit_document" in render_agent_system_prompt(_agent_config()).text
    assert "write_document" in render_agent_system_prompt(_agent_config()).text
    assert "memory_search" in render_agent_system_prompt(_agent_config()).text
    assert "只返回严格 JSON" in render_long_term_memory_update_prompt(
        turn=SimpleNamespace(
            mentioned_at="2026-06-20T00:00:00Z",
            user_message="remember I prefer pytest",
            suppress_explicit_memories=False,
        ),
        current_payload={
            "user_identity": {},
            "user_preferences": [],
            "recent_interests": [],
            "explicit_memories": [],
        },
        memory_types={"user_preferences": "User preferences."},
        user_identity_allowed_fields=["user_name"],
    ).text
    assert "只返回 JSON" in render_shell_audit_system_prompt().text
    assert "请将这一轮对话压缩为短期记忆" in render_short_term_turn_compaction_prompt(
        {"user_message": "u", "agent_message": "a"}
    ).text
    assert "你要整理 assistant 的主动 heartbeat 行为记录" in render_heartbeat_organize_prompt(
        [{"heartbeat_id": "hb-1"}],
        20,
    ).text
    heartbeat_text = render_agent_system_prompt(
        AgentConfig(
            model="fake-model",
            api_key="fake-key",
            base_url="https://example.invalid/v1",
            memory={"enabled": True, "heartbeat": {"enabled": True}},
        )
    ).text
    assert "heartbeat_manager" in heartbeat_text
    assert "原始指令" in render_json_repair_prompt(
        original_prompt="Return JSON",
        messages=None,
        invalid_response="not json",
        response_limit=100,
    ).text
    extract_text = render_experience_lesson_extract_prompt(
        {"user_message": "thanks", "runtime_events": []}
    ).text
    assert "先按下面顺序判断" in extract_text
    assert "user_correction" in extract_text
    assert "user_satisfaction_after_iterations" in extract_text
    assert "self_recovery" in extract_text
    assert "普通问答、单轮成功、普通追问、新需求" in extract_text
    assert "scenario 写未来可复用的具体场景" in extract_text
    assert "solved 只有在本轮已经成功处理时才为 true" in extract_text


def test_agent_prompt_routes_unclear_intent_to_ask_user() -> None:
    """Verify low-confidence user intent is routed to clarification before tool use."""

    text = render_agent_system_prompt(_agent_config()).text

    assert "无法理解用户的准确意图" in text
    assert "必须先调用 ask_user 澄清" in text
    assert "2-3 个可能方向" in text
    assert "不要擅自执行工具、写文件、创建任务、搜索或修改记忆" in text


def test_agent_prompt_prioritizes_current_turn_before_historical_error_followup() -> None:
    """Verify historical error follow-up cannot override the current user input."""

    text = render_agent_system_prompt(_agent_config()).text

    assert "当前用户本轮输入优先" in text
    assert "历史错误" in text
    assert "本轮回答完成后" in text
    assert "不能抢占、改写或延迟本轮用户请求" in text


def test_intent_split_prompt_is_pure_split_contract() -> None:
    """Verify unclear-intent clarification is no longer owned by intent split."""

    prompt = render_intent_split_system_prompt(3)

    assert '[{"sub_intent":"...","keywords":["..."],"intent_type":"read|write"}]' == (
        prompt.output_contract
    )
    assert "需要澄清" not in prompt.text
    assert "澄清用户真实意图" not in prompt.text
    assert '"sub_intent":"子语句"' in prompt.text
    assert '"keywords":["关键词1","关键词2"]' in prompt.text
    assert '"intent_type":"read"' in prompt.text


def test_memory_route_gate_prompt_includes_clarify_contract() -> None:
    """Verify route gate can ask for clarification before rewrite or recall."""

    prompt = render_memory_route_gate_system_prompt()

    assert "fast_path|rewrite_only|full_recall|clarify" in prompt.output_contract
    assert '"question":"..."' in prompt.output_contract
    assert '"options":["...","..."]' in prompt.output_contract
    assert "clarify 表示无法识别用户想让 Orange 做什么" in prompt.text
    assert "options 是 2-3 个可推测方向" in prompt.text
    assert "优先使用 rewrite_only" in prompt.text


def test_query_rewrite_prompt_includes_clarification_json_marker() -> None:
    """Verify rewrite can emit the fixed clarification marker for ambiguous input."""

    prompt = render_query_rewrite_system_prompt()

    assert '{"action":"clarify","question":"...","options":["...","..."]}' in (
        prompt.output_contract
    )
    assert '{"action":"clarify"' in prompt.text
    assert "options 必须是 2-3 个可推测方向" in prompt.text


def test_prompt_ids_are_unique() -> None:
    """Ensure every public renderer has a unique prompt id."""

    prompt_ids = [prompt.id for prompt in _all_rendered_prompts()]
    assert len(prompt_ids) == len(set(prompt_ids))


def test_json_like_prompts_describe_output_contract() -> None:
    """Ensure JSON, repair, and audit prompts publish a non-empty output contract."""

    json_kinds = {PromptKind.LLM_TASK, PromptKind.GRAPH_NODE, PromptKind.REPAIR, PromptKind.AUDIT}
    for prompt in _all_rendered_prompts():
        combined = (
            prompt.output_contract
            + " "
            + (prompt.text if isinstance(prompt, PromptSpec) else str(prompt.messages))
        )
        if prompt.kind in json_kinds and "json" in combined.lower():
            assert prompt.output_contract


def test_compatibility_prompt_functions_still_return_strings() -> None:
    """Verify legacy private prompt helpers remain thin string-returning wrappers."""

    from orange_agent.agent import _system_prompt
    from orange_agent.graph.nodes.compliance_review.compliance_review_node import (
        ComplianceReviewNode,
    )
    from orange_agent.graph.nodes.intent_split.intent_split_node import IntentSplitNode

    config = _agent_config()
    assert isinstance(_system_prompt(config), str)
    assert isinstance(ComplianceReviewNode(ComplianceReviewNodeConfig())._system_prompt(), str)
    assert isinstance(IntentSplitNode(IntentSplitNodeConfig())._system_prompt(), str)
