from pathlib import Path

import pytest
from orange_agent.attachments.processor import AttachmentProcessingError
from orange_agent.config import AgentConfig, AttachmentParseNodeConfig
from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
    AttachmentParseNode,
)
from orange_agent.graph.nodes.attachment_parse.attachment_parse_node import ParsedAttachment
from pydantic import SecretStr


def _agent_config(tmp_path: Path) -> AgentConfig:
    """Build a minimal agent config whose sandbox workspace points at tmp_path."""

    return AgentConfig(
        api_key=SecretStr("agent-key"),
        base_url="https://agent.example.test/v1",
        model="agent-model",
        sandbox={"workspace_dir": tmp_path},
    )


def _vision_config() -> AttachmentParseNodeConfig:
    """Build an attachment parse config with a fake multimodal model provider."""

    return AttachmentParseNodeConfig(
        enabled=True,
        model="vision-model",
        url="https://vision.example.test/v1",
        api_key=SecretStr("vision-key"),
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
async def test_attachment_parse_reuses_cached_parse_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated parsing of identical bytes should reuse the cached parse payload."""

    path = tmp_path / "user-1/upload/note.txt"
    path.parent.mkdir(parents=True)
    path.write_text("hello world", encoding="utf-8")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )
    calls: list[str] = []

    def _parse_once(_stored, *, remote_images_approved=False):  # noqa: ANN001
        """Return a deterministic parse result while recording actual parser calls."""

        calls.append(str(_stored.relative_path))
        return ParsedAttachment(
            parsed_text="cached body",
            parse_mode="text",
            parsed_units=[{"kind": "text", "chars": 11}],
            complete=True,
            limits={"text_edge_chars": 8000},
        )

    monkeypatch.setattr(node, "_parse_stored_attachment", _parse_once)
    state = {
        "attachment_context": _attachment_context(
            tmp_path,
            "user-1/upload/note.txt",
            "text/plain",
        )
    }

    first = await node(state)
    second = await node(state)

    assert calls == ["user-1/upload/note.txt"]
    assert first[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]["parsed_text"] == "cached body"
    assert second[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]["parsed_text"] == "cached body"
    assert second[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is True


@pytest.mark.asyncio
async def test_attachment_parse_caches_degraded_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parser failures become stable unsupported results instead of repeated retries."""

    path = tmp_path / "user-1/upload/bad.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF bad")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )
    calls = 0

    def _fail_once(_stored, *, remote_images_approved=False):  # noqa: ANN001
        """Raise an expected parser error while recording actual parser calls."""

        nonlocal calls
        calls += 1
        raise AttachmentProcessingError("附件解析失败：模拟失败。")

    monkeypatch.setattr(node, "_parse_stored_attachment", _fail_once)
    state = {
        "attachment_context": _attachment_context(
            tmp_path,
            "user-1/upload/bad.pdf",
            "application/pdf",
        )
    }

    first = await node(state)
    second = await node(state)

    assert calls == 1
    assert first[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False
    assert second[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False
    assert second[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]["parse_mode"] == "unsupported"
    assert "模拟失败" in second[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]["parsed_text"]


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
async def test_attachment_parse_pdf_text_uses_local_extraction_with_configured_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PDF files with extractable text should not require model summarization."""

    path = tmp_path / "user-1/upload/report.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF-1.4 fake")

    class _FakePage:
        def __init__(self, text: str) -> None:
            """Store text returned by the fake PDF page."""

            self._text = text

        def extract_text(self) -> str:
            """Return fake PDF page text."""

            return self._text

    class _FakePdfReader:
        def __init__(self, _path: str) -> None:
            """Expose fake pages without reading the PDF bytes."""

            self.pages = [_FakePage("第一章 业务概览"), _FakePage("第二章 财务表现")]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", _FakePdfReader)

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(
            enabled=True,
            model="summary-model",
            url="https://summary.example.test/v1",
            api_key=SecretStr("summary-key"),
        ),
        agent_config=_agent_config(tmp_path),
    )

    def _unexpected_model_call(*, messages: list[dict[str, object]]) -> str:
        """Fail if PDF local text mode tries to call the configured model."""

        raise AssertionError(f"unexpected model call: {messages!r}")

    monkeypatch.setattr(node, "_call_openai_compatible_model", _unexpected_model_call)

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/report.pdf",
                "application/pdf",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "pdf_text"
    assert "第一章 业务概览" in parsed["parsed_text"]
    assert "第二章 财务表现" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is True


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


@pytest.mark.asyncio
async def test_attachment_parse_txt_never_calls_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TXT attachments should always use local text extraction only."""

    path = tmp_path / "user-1/upload/plain.txt"
    path.parent.mkdir(parents=True)
    path.write_text("plain text", encoding="utf-8")
    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )

    def _unexpected_model_call(*, messages: list[dict[str, object]]) -> str:
        """Fail the test if local text parsing tries to call the model."""

        raise AssertionError(f"unexpected model call: {messages!r}")

    monkeypatch.setattr(node, "_call_openai_compatible_model", _unexpected_model_call)

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/plain.txt",
                "text/plain",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "text"
    assert parsed["parsed_text"] == "plain text"
    assert parsed["has_multimodal_content"] is False


@pytest.mark.asyncio
async def test_attachment_parse_pdf_with_image_renders_pages_for_multimodal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PDF pages with image XObjects should render to PNGs and use the vision model."""

    path = tmp_path / "user-1/upload/report.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF-1.4 fake")

    class _FakePage:
        def extract_text(self) -> str:
            """Return text that is still overridden by image-content preflight."""

            return "local text"

        def get(self, key: str) -> object:
            """Expose a minimal image XObject resource tree."""

            if key == "/Resources":
                return {"/XObject": {"/Im1": {"/Subtype": "/Image"}}}
            return None

    class _FakePdfReader:
        def __init__(self, _path: str) -> None:
            """Expose one fake image-bearing page."""

            self.pages = [_FakePage()]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", _FakePdfReader)

    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )
    monkeypatch.setattr(
        node,
        "_render_pdf_pages_as_data_urls",
        lambda _attachment, _page_limit: [
            {"page": 1, "data_url": "data:image/png;base64,cGFnZQ=="}
        ],
    )
    monkeypatch.setattr(
        node,
        "_call_multimodal_unit_model",
        lambda *, data_url, context: f"parsed {context} from {data_url}",
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/report.pdf",
                "application/pdf",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "pdf_multimodal"
    assert parsed["multimodal_reasons"] == ["pdf_embedded_image"]
    assert parsed["rendered_units"] == [
        {"kind": "pdf_page_image", "page": 1, "mime_type": "image/png"}
    ]
    assert "[page=1]" in parsed["parsed_text"]


@pytest.mark.asyncio
async def test_attachment_parse_pdf_visual_requires_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scanned PDF should return unsupported when no vision model is configured."""

    path = tmp_path / "user-1/upload/scan.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF-1.4 fake")

    class _FakePage:
        def extract_text(self) -> str:
            """Return no text so visual parsing is required."""

            return ""

    class _FakePdfReader:
        def __init__(self, _path: str) -> None:
            """Expose one textless fake page."""

            self.pages = [_FakePage()]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", _FakePdfReader)
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/scan.pdf",
                "application/pdf",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "unsupported"
    assert "模型未配置" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_xlsx_with_media_uses_sheet_multimodal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XLSX sheets with images/charts should render sheet PNGs for the vision model."""

    from openpyxl import Workbook

    path = tmp_path / "user-1/upload/media.xlsx"
    path.parent.mkdir(parents=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["month", "value"])
    sheet.append(["Jan", 10])
    workbook.save(path)

    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )
    monkeypatch.setattr(node, "_xlsx_has_visual_media", lambda _workbook: True)
    monkeypatch.setattr(
        node,
        "_render_xlsx_sheets_as_data_urls",
        lambda _workbook: [
            {"sheet": "Sales", "data_url": "data:image/png;base64,c2hlZXQ="}
        ],
    )
    monkeypatch.setattr(
        node,
        "_call_multimodal_unit_model",
        lambda *, data_url, context: f"sheet parsed: {context}",
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/media.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "xlsx_multimodal"
    assert parsed["multimodal_reasons"] == ["xlsx_embedded_media"]
    assert parsed["rendered_units"] == [
        {"kind": "xlsx_sheet_image", "sheet": "Sales", "mime_type": "image/png"}
    ]
    assert "[sheet=Sales]" in parsed["parsed_text"]


@pytest.mark.asyncio
async def test_attachment_parse_markdown_local_image_uses_multimodal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Markdown local workspace images should be encoded and sent to the vision model."""

    upload_dir = tmp_path / "user-1/upload"
    upload_dir.mkdir(parents=True)
    (upload_dir / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\nimage")
    md_path = upload_dir / "note.md"
    md_path.write_text("# Note\n![diagram](diagram.png)", encoding="utf-8")
    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )
    calls: list[dict[str, str]] = []

    def _fake_unit_parse(*, data_url: str, context: str) -> str:
        """Record the visual unit request and return fake extracted content."""

        calls.append({"data_url": data_url, "context": context})
        return "diagram text"

    monkeypatch.setattr(node, "_call_multimodal_unit_model", _fake_unit_parse)

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/note.md",
                "text/markdown",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "markdown_multimodal"
    assert "diagram text" in parsed["parsed_text"]
    assert parsed["multimodal_reasons"] == ["markdown_local_image"]
    assert calls[0]["data_url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_attachment_parse_markdown_remote_image_requests_clarification(
    tmp_path: Path,
) -> None:
    """Remote Markdown images should be skipped while preserving Markdown text."""

    path = tmp_path / "user-1/upload/remote.md"
    path.parent.mkdir(parents=True)
    path.write_text("# Remote\n![remote](https://example.test/image.png)", encoding="utf-8")
    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/remote.md",
                "text/markdown",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "markdown"
    assert "# Remote" in parsed["parsed_text"]
    assert parsed["multimodal_reasons"] == ["markdown_remote_image_skipped"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_markdown_remote_image_reject_keeps_text_only(
    tmp_path: Path,
) -> None:
    """Remote Markdown images should not emit an unresumable clarification request."""

    path = tmp_path / "user-1/upload/remote.md"
    path.parent.mkdir(parents=True)
    path.write_text("# Remote\n![remote](https://example.test/image.png)", encoding="utf-8")
    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/remote.md",
                "text/markdown",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "markdown"
    assert parsed["rendered_units"] == []
    assert "clarification_request" not in result


@pytest.mark.asyncio
async def test_attachment_parse_markdown_local_image_model_failure_keeps_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local Markdown image model failures should retain extracted Markdown text."""

    upload_dir = tmp_path / "user-1/upload"
    upload_dir.mkdir(parents=True)
    (upload_dir / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\nimage")
    md_path = upload_dir / "note.md"
    md_path.write_text("# Note\nbody\n![diagram](diagram.png)", encoding="utf-8")
    node = AttachmentParseNode(
        _vision_config(),
        agent_config=_agent_config(tmp_path),
    )

    def _fail_unit_parse(*, data_url: str, context: str) -> str:
        """Raise like a configured model provider timeout."""

        _ = (data_url, context)
        from orange_agent.attachments.processor import AttachmentProcessingError

        raise AttachmentProcessingError("附件解析失败：模型调用失败（timeout）。")

    monkeypatch.setattr(node, "_call_multimodal_unit_model", _fail_unit_parse)

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/note.md",
                "text/markdown",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "markdown_text_fallback"
    assert "# Note" in parsed["parsed_text"]
    assert "部分视觉内容未解析" in parsed["parsed_text"]
    assert "visual_parse_failed" in parsed["multimodal_reasons"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_pdf_image_model_failure_keeps_extracted_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PDF image preflight failures should keep extractable page text."""

    path = tmp_path / "user-1/upload/report.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF-1.4 fake")

    class _FakePage:
        def extract_text(self) -> str:
            """Return text even though the page advertises an image XObject."""

            return "local page text"

        def get(self, key: str) -> object:
            """Expose a minimal image XObject resource tree."""

            if key == "/Resources":
                return {"/XObject": {"/Im1": {"/Subtype": "/Image"}}}
            return None

    class _FakePdfReader:
        def __init__(self, _path: str) -> None:
            """Expose one fake page."""

            self.pages = [_FakePage()]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", _FakePdfReader)
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/report.pdf",
                "application/pdf",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "pdf_text_fallback"
    assert "local page text" in parsed["parsed_text"]
    assert "模型未配置" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_xlsx_media_model_failure_keeps_sheet_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XLSX visual parsing failures should retain extractable sheet values."""

    from openpyxl import Workbook

    path = tmp_path / "user-1/upload/media.xlsx"
    path.parent.mkdir(parents=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["month", "value"])
    sheet.append(["Jan", 10])
    workbook.save(path)

    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )
    monkeypatch.setattr(node, "_xlsx_has_visual_media", lambda _workbook: True)

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/media.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "xlsx_text_fallback"
    assert "Jan" in parsed["parsed_text"]
    assert "模型未配置" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_docx_with_media_is_unsupported(tmp_path: Path) -> None:
    """DOCX files with embedded images should be rejected until visual DOCX is supported."""

    from docx import Document
    from PIL import Image

    path = tmp_path / "user-1/upload/with-image.docx"
    path.parent.mkdir(parents=True)
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (4, 4), "white").save(image_path)
    document = Document()
    document.add_paragraph("hello")
    document.add_picture(str(image_path))
    document.save(path)
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/with-image.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "unsupported"
    assert "DOCX 视觉解析" in parsed["parsed_text"]
    assert result[ATTACHMENT_PARSE_COMPLETE_STATE_KEY] is False


@pytest.mark.asyncio
async def test_attachment_parse_docx_text_is_extracted(tmp_path: Path) -> None:
    """Pure text DOCX files should still use local text extraction."""

    from docx import Document

    path = tmp_path / "user-1/upload/text.docx"
    path.parent.mkdir(parents=True)
    document = Document()
    document.add_paragraph("hello docx")
    document.save(path)
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/text.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "docx_text"
    assert "hello docx" in parsed["parsed_text"]


@pytest.mark.asyncio
async def test_attachment_parse_reports_unsupported_xls(tmp_path: Path) -> None:
    """Legacy XLS files should return a clear unsupported parse result."""

    path = tmp_path / "user-1/upload/old.xls"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"legacy excel")
    node = AttachmentParseNode(
        AttachmentParseNodeConfig(enabled=True),
        agent_config=_agent_config(tmp_path),
    )

    result = await node(
        {
            "attachment_context": _attachment_context(
                tmp_path,
                "user-1/upload/old.xls",
                "application/vnd.ms-excel",
            )
        }
    )

    parsed = result[ATTACHMENT_PARSE_RESULT_STATE_KEY][0]
    assert parsed["parse_mode"] == "unsupported"
    assert "旧版 .xls" in parsed["parsed_text"]
