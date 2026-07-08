"""Tests for the web image research tools (extract_page_images + read_image)."""

from __future__ import annotations

import json

import pytest
from orange_agent.agent import _append_web_image_tools
from orange_agent.config import WebImageReaderConfig
from orange_agent.multimodal import image_describe
from orange_agent.multimodal.image_describe import ImageDescribeError, describe_image
from orange_agent.tools import web_image_reader
from orange_agent.tools.web_image_extractor import PageImageExtractorTool
from orange_agent.tools.web_image_reader import WebImageReaderTool
from orange_agent.web_fetch import WebFetchError, is_safe_public_url

# --- web_fetch SSRF guard ---------------------------------------------------


def _patch_dns(monkeypatch, address: str) -> None:
    monkeypatch.setattr(
        "orange_agent.web_fetch.socket.getaddrinfo",
        lambda host, port: [(2, 1, 6, "", (address, port or 0))],
    )


def test_is_safe_public_url_rejects_non_http(monkeypatch) -> None:  # noqa: ANN001
    _patch_dns(monkeypatch, "8.8.8.8")
    assert not is_safe_public_url("ftp://example.com/x")
    assert not is_safe_public_url("file:///etc/passwd")
    assert not is_safe_public_url("notaurl")


def test_is_safe_public_url_rejects_private_and_loopback(monkeypatch) -> None:  # noqa: ANN001
    _patch_dns(monkeypatch, "127.0.0.1")
    assert not is_safe_public_url("http://localhost/x")
    _patch_dns(monkeypatch, "10.0.0.5")
    assert not is_safe_public_url("http://internal.test/x")
    _patch_dns(monkeypatch, "169.254.1.1")
    assert not is_safe_public_url("http://link.local/x")


def test_is_safe_public_url_allows_public(monkeypatch) -> None:  # noqa: ANN001
    _patch_dns(monkeypatch, "93.184.216.34")
    assert is_safe_public_url("https://example.com/page")


# --- describe_image: passthrough + base64 fallback --------------------------


def test_describe_image_url_passthrough_success(monkeypatch) -> None:  # noqa: ANN001
    calls = []

    def fake_invoke(*, image_ref, **kwargs):  # noqa: ANN001, ANN003
        calls.append(image_ref)
        return "described via url"

    def fail_fetch(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("fetch must not be called when passthrough succeeds")

    monkeypatch.setattr(image_describe, "_invoke_model", fake_invoke)
    monkeypatch.setattr(image_describe, "fetch_image_data_url", fail_fetch)

    out = describe_image(
        image_url="https://x/flow.png", prompt="p", model="m", url="u", api_key="k"
    )
    assert out == "described via url"
    assert calls == ["https://x/flow.png"]  # remote URL passed straight through


def test_describe_image_falls_back_to_base64(monkeypatch) -> None:  # noqa: ANN001
    attempts = []

    def fake_invoke(*, image_ref, **kwargs):  # noqa: ANN001, ANN003
        attempts.append(image_ref)
        if image_ref.startswith("http"):
            raise RuntimeError("model could not fetch remote url")
        return "described via base64"

    monkeypatch.setattr(image_describe, "_invoke_model", fake_invoke)
    monkeypatch.setattr(
        image_describe,
        "fetch_image_data_url",
        lambda url, **kwargs: "data:image/png;base64,QQ==",  # noqa: ANN001, ANN003
    )

    out = describe_image(
        image_url="https://x/flow.png", prompt="p", model="m", url="u", api_key="k"
    )
    assert out == "described via base64"
    assert attempts == ["https://x/flow.png", "data:image/png;base64,QQ=="]


def test_describe_image_raises_when_both_paths_fail(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(
        image_describe,
        "_invoke_model",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),  # noqa: ANN003
    )

    def fail_fetch(url, **kwargs):  # noqa: ANN001, ANN003
        raise WebFetchError("download blocked")

    monkeypatch.setattr(image_describe, "fetch_image_data_url", fail_fetch)

    with pytest.raises(ImageDescribeError):
        describe_image(image_url="https://x/a.png", prompt="p", model="m", url="u", api_key="k")


# --- extract_page_images ----------------------------------------------------


def test_extract_page_images_parses_resolves_and_dedupes() -> None:
    ext = PageImageExtractorTool(max_images_per_page=10)
    html = (
        "<html><body>"
        '<figure><img src="/img/flow1.png" alt="流程图"><figcaption>登录流程</figcaption></figure>'
        '<img src="https://cdn.x/a.svg">'
        '<img src="data:image/png;base64,xx">'  # inline data → skipped
        '<img data-src="/lazy.png">'  # lazy-load
        '<img src="/img/flow1.png">'  # duplicate of first → deduped
        "</body></html>"
    )
    images = ext._parse_images(html, base_url="https://docs.example.com/page")
    urls = [img["image_url"] for img in images]
    assert urls == [
        "https://docs.example.com/img/flow1.png",
        "https://cdn.x/a.svg",
        "https://docs.example.com/lazy.png",
    ]
    assert images[0]["alt"] == "流程图"
    assert images[0]["context"] == "登录流程"


def test_extract_page_images_respects_max(monkeypatch) -> None:  # noqa: ANN001
    ext = PageImageExtractorTool(max_images_per_page=2)
    html = "".join(f'<img src="/i{i}.png">' for i in range(5))
    images = ext._parse_images(html, base_url="https://e.com/")
    assert len(images) == 2


def test_extract_page_images_returns_error_json_on_fetch_failure(monkeypatch) -> None:  # noqa: ANN001
    ext = PageImageExtractorTool()
    monkeypatch.setattr(
        "orange_agent.tools.web_image_extractor.fetch_text",
        lambda url, **kwargs: (_ for _ in ()).throw(WebFetchError("blocked")),  # noqa: ANN001, ANN003
    )
    result = json.loads(ext.extract("http://internal/x"))
    assert result["images"] == []
    assert "blocked" in result["error"]


# --- read_image -------------------------------------------------------------


def test_read_image_returns_description(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(
        web_image_reader,
        "describe_image",
        lambda **kwargs: "a login flowchart with 3 steps",  # noqa: ANN003
    )
    reader = WebImageReaderTool(model="m", url="u", api_key="k")
    assert reader.read("https://x/flow.png", "登录流程") == "a login flowchart with 3 steps"


def test_read_image_returns_error_message_on_failure(monkeypatch) -> None:  # noqa: ANN001
    def boom(**kwargs):  # noqa: ANN003
        raise ImageDescribeError("model down")

    monkeypatch.setattr(web_image_reader, "describe_image", boom)
    reader = WebImageReaderTool(model="m", url="u", api_key="k")
    out = reader.read("https://x/flow.png")
    assert "read_image error" in out


def test_read_image_empty_url() -> None:
    reader = WebImageReaderTool(model="m", url="u", api_key="k")
    assert "empty" in reader.read("")


# --- tool registration gating ----------------------------------------------


def test_append_web_image_tools_registers_both_when_configured() -> None:
    tools: list = []
    _append_web_image_tools(tools, WebImageReaderConfig(api_key="k"))
    assert [t.name for t in tools] == ["extract_page_images", "read_image"]


def test_append_web_image_tools_skips_read_image_when_unconfigured() -> None:
    tools: list = []
    _append_web_image_tools(tools, WebImageReaderConfig())  # no api_key
    assert [t.name for t in tools] == ["extract_page_images"]


def test_append_web_image_tools_registers_nothing_when_disabled() -> None:
    tools: list = []
    _append_web_image_tools(tools, WebImageReaderConfig(enabled=False))
    assert tools == []


def test_web_image_reader_config_defaults_timeout_to_180_seconds() -> None:
    """Verify the web image reader uses the documented 180s default timeout."""

    assert WebImageReaderConfig().fetch_timeout_seconds == 180.0
