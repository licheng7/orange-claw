from pathlib import Path

import pytest
from orange_agent.config import AgentConfig, AttachmentParseNodeConfig
from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
    AttachmentParseNode,
)
from pydantic import SecretStr


def _agent_config(tmp_path: Path) -> AgentConfig:
    """Build a minimal agent config whose sandbox workspace points at tmp_path."""

    return AgentConfig(
        api_key=SecretStr("agent-key"),
        base_url="https://agent.example.test/v1",
        model="agent-model",
        sandbox={"workspace_dir": tmp_path},
    )


def _attachment_context(tmp_path: Path, relative_path: str, mime_type: str) -> dict[str, object]:
    """Build stored attachment metadata matching the service graph state."""

    path = tmp_path / relative_path
    return {
        "filename": path.name,
        "mime_type": mime_type,
        "size_bytes": path.stat().st_size,
        "temporary_relative_path": relative_path,
    }


@pytest.mark.asyncio
async def test_attachment_parse_returns_complete_empty_result_without_attachment(
    tmp_path: Path,
) -> None:
    """No uploaded attachment should produce an empty complete parse result."""

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node({})

    assert result == {
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [],
        ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
    }


@pytest.mark.asyncio
async def test_attachment_parse_disabled_returns_normalized_empty_result(
    tmp_path: Path,
) -> None:
    """Disabled node must return an empty complete result to keep graph topology stable."""

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=False),
        agent_config=_agent_config(tmp_path),
    )

    result = await node({})

    assert result == {
        ATTACHMENT_PARSE_RESULT_STATE_KEY: [],
        ATTACHMENT_PARSE_COMPLETE_STATE_KEY: True,
    }


@pytest.mark.asyncio
async def test_attachment_parse_extracts_short_text_completely(tmp_path: Path) -> None:
    """Short TXT attachments are included whole and marked complete."""

    path = tmp_path / "user-1/upload/note.txt"
    path.parent.mkdir(parents=True)
    path.write_text("hello world", encoding="utf-8")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True, text_edge_chars=6),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/note.txt",
                "text/plain",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parsed_text"] == "hello world"
    assert parsed["parse_mode"] == "text"
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is True


@pytest.mark.asyncio
async def test_attachment_parse_truncates_long_markdown_edges(tmp_path: Path) -> None:
    """Long Markdown keeps original text structure at the leading and trailing edges."""

    path = tmp_path / "user-1/upload/readme.md"
    path.parent.mkdir(parents=True)
    path.write_text("# Title\n" + ("middle\n" * 8) + "tail", encoding="utf-8")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True, text_edge_chars=10),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/readme.md",
                "text/markdown",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "markdown"
    assert parsed["parsed_text"].startswith("# Title")
    assert "\n...\n" in parsed["parsed_text"]
    assert parsed["parsed_text"].endswith("le\ntail")
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_html_ignores_script_and_style(tmp_path: Path) -> None:
    """HTML parsing should keep visible text and drop script/style content."""

    path = tmp_path / "user-1/upload/page.html"
    path.parent.mkdir(parents=True)
    path.write_text(
        "<html><style>.x{}</style><body><h1>Hello</h1><script>secret()</script><p>World</p></body></html>",
        encoding="utf-8",
    )
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True, text_edge_chars=100),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/page.html",
                "text/html",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "html_text"
    assert parsed["parsed_text"] == "Hello\nWorld"
    assert "secret" not in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is True


@pytest.mark.asyncio
async def test_attachment_parse_reports_unsupported_doc(tmp_path: Path) -> None:
    """Legacy DOC files should return a clear unsupported parse result."""

    path = tmp_path / "user-1/upload/old.doc"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"legacy")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/old.doc",
                "application/msword",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "unsupported"
    assert ".doc" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_degrades_when_file_missing(tmp_path: Path) -> None:
    """A missing attachment file degrades to an unsupported result without raising."""

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": {
                "filename": "ghost.txt",
                "mime_type": "text/plain",
                "size_bytes": 10,
                "temporary_relative_path": "user-1/upload/ghost.txt",
            }
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "unsupported"
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_degrades_on_unexpected_parser_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-AttachmentProcessingError during parsing degrades instead of raising."""

    path = tmp_path / "user-1/upload/note.txt"
    path.parent.mkdir(parents=True)
    path.write_text("hello", encoding="utf-8")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    def _boom(_attachment: object) -> None:
        raise RuntimeError("corrupt file")

    monkeypatch.setattr(node, "_parse_stored_attachment", _boom)

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path, "user-1/upload/note.txt", "text/plain"
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "unsupported"
    assert "corrupt file" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_xlsx_unconfigured_uses_text_mode(tmp_path: Path) -> None:
    """Without a configured model, XLSX parse mode reflects text, not a summary."""

    from openpyxl import Workbook

    path = tmp_path / "user-1/upload/data.xlsx"
    path.parent.mkdir(parents=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["name", "value"])
    sheet.append(["alpha", 1])
    workbook.save(path)

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/data.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "xlsx_text"
    assert "alpha" in parsed["parsed_text"]


@pytest.mark.asyncio
async def test_attachment_parse_image_uses_model_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parse model client is constructed with the configured timeout and no retries."""

    import openai

    path = tmp_path / "user-1/upload/pic.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n fake image bytes")

    captured: dict[str, object] = {}

    class _FakeCompletions:
        def create(self, **_kwargs: object) -> object:
            message = type("M", (), {"content": "an image"})()
            choice = type("C", (), {"message": message})()
            return type("R", (), {"choices": [choice]})()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self.chat = _FakeChat()

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(
            enabled=True,
            model="vision-model",
            url="https://vision.example.test/v1",
            api_key=SecretStr("vision-key"),
            model_timeout_seconds=12.0,
        ),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {"attachment_context": _attachment_context(tmp_path, "user-1/upload/pic.png", "image/png")}
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "image_multimodal"
    assert captured["timeout"] == 12.0
    assert captured["max_retries"] == 0
