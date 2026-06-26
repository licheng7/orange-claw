"""Centralized prompts for heartbeat preparation LLM tasks."""

from __future__ import annotations

import json
from typing import Any

from orange_agent.prompts.types import PromptKind, PromptSpec


def render_heartbeat_organize_prompt(entries: list[dict[str, Any]], max_records: int) -> PromptSpec:
    """渲染 heartbeat 条目整理所需的严格 JSON 提示。"""

    payload = json.dumps({"entries": entries, "max_records": max_records}, ensure_ascii=False)
    return PromptSpec(
        id="heartbeat.organize",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.heartbeat.service.HeartbeatPrepareService._organized_document",
        purpose="Merge, prune, and normalize proactive heartbeat behavior records.",
        output_contract=(
            '{"entries":[{"heartbeat_id":"...","behavior":"...","created_at":"...",'
            '"source":{"user_input":"...","session_id":"...","trace_id":"..."}}]}'
        ),
        text=(
            "你要整理 assistant 的主动 heartbeat 行为记录。\n"
            "合并重复行为。若两条记录冲突，保留 created_at 更晚的记录，并丢弃更早且冲突的行为。"
            "保留被选中记录的 heartbeat_id、created_at 和 source。最多保留 max_records 条记录；"
            "超过上限时删除 created_at 最早的记录。只返回 JSON："
            '{"entries":[{"heartbeat_id":"...","behavior":"...","created_at":"...",'
            '"source":{"user_input":"...","session_id":"...","trace_id":"..."}}]}.\n'
            f"Input: {payload}"
        ),
    )


def render_heartbeat_selection_prompt(request: Any, entries: list[dict[str, Any]]) -> PromptSpec:
    """渲染 heartbeat 执行选择所需的严格 JSON 提示。"""

    payload = json.dumps(
        {
            "triggered_at": request.triggered_at,
            "timezone": request.timezone,
            "session_id": request.session_id,
            "entries": entries,
        },
        ensure_ascii=False,
    )
    return PromptSpec(
        id="heartbeat.selection",
        version="1.0",
        kind=PromptKind.LLM_TASK,
        used_by="orange_agent.heartbeat.service.HeartbeatPrepareService._selected_entries",
        purpose="Select proactive heartbeat behaviors worth executing for an online session.",
        output_contract='{"selected_heartbeat_ids":["id1"],"reason":"short reason"}',
        text=(
            "判断哪些主动 heartbeat 行为值得在当前在线 assistant 会话中执行。选择在当前时刻仍有意义的记录。只返回 JSON："
            '{"selected_heartbeat_ids":["id1"],"reason":"short reason"}.\n'
            f"Input: {payload}"
        ),
    )
