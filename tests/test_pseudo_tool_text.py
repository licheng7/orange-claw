from orange_agent.pseudo_tool_text import (
    contains_pseudo_tool_call_text,
    strip_pseudo_tool_calls_from_text,
)


def test_strip_pseudo_tool_calls_removes_xml_blocks() -> None:
    """XML-like pseudo tool blocks should be removed from assistant text."""

    text = (
        "先确认。\n"
        "<tool_call>{\"tool\": \"memory_search\", \"arguments\": {}}</tool_call>\n"
        "完成。"
    )

    cleaned = strip_pseudo_tool_calls_from_text(text)

    assert cleaned == "先确认。\n\n完成。"
    assert not contains_pseudo_tool_call_text(cleaned)


def test_strip_pseudo_tool_calls_removes_tool_code_eval_blocks() -> None:
    """Provider ``tool_code`` and ``eval`` pseudo-code blocks are internal only."""

    text = (
        "先获取时间。 "
        "<tool_code><eval>{\"code\":\"await tools.execute({command:'date'})\"}</eval></tool_code>"
        " 已设置。"
    )

    cleaned = strip_pseudo_tool_calls_from_text(text)

    assert cleaned == "先获取时间。  已设置。"
    assert "tools.execute" not in cleaned
    assert not contains_pseudo_tool_call_text(cleaned)


def test_strip_pseudo_tool_calls_removes_bare_tool_json() -> None:
    """Bare JSON tool payloads should not survive as public assistant text."""

    text = (
        "我来查一下。\n"
        "{\"tool\": \"memory_search\", \"arguments\": {\"query\": \"初始化\"}}\n"
        "没有查到。"
    )

    cleaned = strip_pseudo_tool_calls_from_text(text)

    assert "我来查一下" in cleaned
    assert "没有查到" in cleaned
    assert "memory_search" not in cleaned
    assert "{\"tool\"" not in cleaned


def test_strip_pseudo_tool_calls_removes_tool_calls_json() -> None:
    """OpenAI-style tool_calls JSON should be treated as internal protocol text."""

    text = (
        "前置说明 "
        "{\"tool_calls\": [{\"function\": {\"name\": \"lookup\", \"arguments\": \"{}\"}}]}"
        " 后续说明"
    )

    cleaned = strip_pseudo_tool_calls_from_text(text)

    assert cleaned == "前置说明  后续说明"
    assert not contains_pseudo_tool_call_text(cleaned)


def test_strip_pseudo_tool_calls_removes_function_json() -> None:
    """Provider function-call JSON should be removed even when the key is not first."""

    text = (
        "A "
        "{\"id\": \"call-1\", \"type\": \"function\", "
        "\"function\": {\"name\": \"lookup\", \"arguments\": \"{}\"}}"
        " B"
    )

    cleaned = strip_pseudo_tool_calls_from_text(text)

    assert cleaned == "A  B"
    assert "lookup" not in cleaned


def test_strip_pseudo_tool_calls_keeps_safe_json() -> None:
    """Normal JSON answers should be preserved when they are not tool-call shaped."""

    text = "结果：{\"status\": \"ok\", \"count\": 2}"

    assert strip_pseudo_tool_calls_from_text(text) == text
    assert not contains_pseudo_tool_call_text(text)
