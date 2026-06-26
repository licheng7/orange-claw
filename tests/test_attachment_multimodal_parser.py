import asyncio
import base64
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from orange_agent.attachments.multimodal_parser import DashScopeAttachmentParser
from orange_agent.attachments.processor import AttachmentProcessingError, StoredAttachment
from orange_agent.config import AgentConfig


def _config() -> AgentConfig:
    """Return a parser config that targets the DashScope compatible chat endpoint."""

    return AgentConfig(
        provider_name="multimodal",
        api_key="secret-key",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen3.7-plus",
    )


def _stored_attachment(
    path: Path,
    *,
    mime_type: str = "image/jpeg",
    filename: str = "3911781258055_.pic.jpg",
) -> StoredAttachment:
    """Build stored attachment metadata for parser unit tests."""

    return StoredAttachment(
        original_filename=filename,
        safe_filename=filename,
        mime_type=mime_type,
        size_bytes=path.stat().st_size,
        absolute_path=path,
        relative_path=f"user-1/upload/{filename}",
    )


def _install_fake_openai(monkeypatch: pytest.MonkeyPatch, create_result) -> list[dict[str, object]]:  # noqa: ANN001
    """Install a fake OpenAI SDK module and capture chat completion calls."""

    calls: list[dict[str, object]] = []

    class FakeCompletions:
        """Fake completions resource that records create kwargs."""

        def create(self, **kwargs):  # noqa: ANN003, ANN201
            """Record request kwargs and return or raise the configured result."""

            calls.append(kwargs)
            if isinstance(create_result, Exception):
                raise create_result
            return create_result

    class FakeOpenAI:
        """Fake OpenAI client exposing the chat.completions.create path."""

        def __init__(self, **kwargs):  # noqa: ANN003
            """Capture client construction settings for assertions."""

            self.kwargs = kwargs
            calls.append({"client": kwargs})
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    return calls


def test_dashscope_attachment_parser_sends_image_data_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify image parsing uses OpenAI-compatible image_url data URLs."""

    image_bytes = b"\xff\xd8\xffimage-bytes"
    image_path = tmp_path / "3911781258055_.pic.jpg"
    image_path.write_bytes(image_bytes)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="visible error text"))]
    )
    calls = _install_fake_openai(monkeypatch, response)

    result = asyncio.run(
        DashScopeAttachmentParser(_config()).parse(_stored_attachment(image_path))
    )

    assert result == "visible error text"
    assert calls[0]["client"] == {
        "api_key": "secret-key",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }
    request = calls[1]
    assert request["model"] == "qwen3.7-plus"
    content = request["messages"][0]["content"]
    image_url = content[0]["image_url"]["url"]
    assert image_url == f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('ascii')}"
    assert "file://" not in str(request)
    assert content[1]["type"] == "text"


def test_dashscope_attachment_parser_corrects_png_magic_mime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefer PNG magic bytes over misleading JPEG upload metadata."""

    image_bytes = b"\x89PNG\r\n\x1a\npng-bytes"
    image_path = tmp_path / "3911781258055_.pic.jpg"
    image_path.write_bytes(image_bytes)
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="png"))])
    calls = _install_fake_openai(monkeypatch, response)

    result = asyncio.run(
        DashScopeAttachmentParser(_config()).parse(_stored_attachment(image_path))
    )

    assert result == "png"
    image_url = calls[1]["messages"][0]["content"][0]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")


def test_dashscope_attachment_parser_reports_provider_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expose provider status, code, message, and request id on failures."""

    class FakeProviderError(RuntimeError):
        """Provider exception carrying OpenAI-style diagnostic fields."""

        status_code = 400
        code = "InvalidParameter"
        request_id = "req-123"
        message = "content must be image_url"

    image_path = tmp_path / "screen.jpg"
    image_path.write_bytes(b"\xff\xd8\xffbroken")
    _install_fake_openai(monkeypatch, FakeProviderError("provider failed"))

    with pytest.raises(AttachmentProcessingError) as exc_info:
        asyncio.run(DashScopeAttachmentParser(_config()).parse(_stored_attachment(image_path)))

    message = str(exc_info.value)
    assert "status_code=400" in message
    assert "code=InvalidParameter" in message
    assert "request_id=req-123" in message
    assert "content must be image_url" in message


def test_dashscope_attachment_parser_rejects_non_image_without_provider_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject document attachments before constructing image_url requests."""

    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.7")
    calls = _install_fake_openai(
        monkeypatch,
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="unused"))]),
    )

    with pytest.raises(AttachmentProcessingError, match="暂不支持.*application/pdf"):
        asyncio.run(
            DashScopeAttachmentParser(_config()).parse(
                _stored_attachment(
                    pdf_path,
                    mime_type="application/pdf",
                    filename="report.pdf",
                )
            )
        )

    assert calls == []


def test_dashscope_attachment_parser_empty_response_includes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Include response shape details when the model returns no assistant text."""

    image_path = tmp_path / "screen.jpg"
    image_path.write_bytes(b"\xff\xd8\xffempty")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=""),
            )
        ]
    )
    _install_fake_openai(monkeypatch, response)

    with pytest.raises(AttachmentProcessingError) as exc_info:
        asyncio.run(DashScopeAttachmentParser(_config()).parse(_stored_attachment(image_path)))

    message = str(exc_info.value)
    assert "多模态模型未返回文本" in message
    assert "choices_count" in message
    assert "finish_reason" in message
