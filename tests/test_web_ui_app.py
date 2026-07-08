from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from orange_channel.web_ui.app import create_web_ui_app
from orange_channel.web_ui.config import WebUiChannelConfig


def _client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    with_build: bool = True,
    **overrides: object,
) -> TestClient:
    """Create a Web UI TestClient against an isolated fake Vite build directory."""

    static_dir = tmp_path / "static"
    if with_build:
        assets_dir = static_dir / "assets"
        assets_dir.mkdir(parents=True)
        (static_dir / "index.html").write_text(
            "<!doctype html><div id=\"root\">Orange Claw</div>",
            encoding="utf-8",
        )
        (static_dir / "favicon.svg").write_text(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\">"
            "<title>Orange Claw</title><circle cx=\"32\" cy=\"32\" r=\"24\"/>"
            "</svg>",
            encoding="utf-8",
        )
        (assets_dir / "main.js").write_text("console.log('ok');", encoding="utf-8")
    monkeypatch.setattr("orange_channel.web_ui.app._static_dir", lambda: static_dir)
    config = WebUiChannelConfig(gateway_url="http://gateway.test", **overrides)
    return TestClient(create_web_ui_app(config))


def test_config_js_exposes_runtime_values_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify the browser runtime config includes the new toggle and no server-only fields."""

    client = _client(
        monkeypatch,
        tmp_path,
        auto_generate_user_id=True,
        page_title="Orange Web Test",
    )
    response = client.get("/config.js")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/javascript")
    body = response.text
    assert "window.ORANGE_WEB_UI_CONFIG" in body
    assert '"gatewayUrl": "http://gateway.test/"' in body
    assert '"source": "web-ui"' in body
    assert '"autoGenerateUserId": true' in body
    assert '"pageTitle": "Orange Web Test"' in body
    assert '".html": "text/html"' in body
    # Server-only fields must never leak into browser config.
    assert "host" not in body
    assert "port" not in body


def test_config_js_serializes_auto_generate_disabled_as_js_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify the toggle renders as a JS boolean literal, not a Python bool string."""

    client = _client(monkeypatch, tmp_path, auto_generate_user_id=False)
    body = client.get("/config.js").text

    assert '"autoGenerateUserId": false' in body
    assert "False" not in body


def test_index_route_serves_vite_html_shell_when_build_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify the entrypoint returns the bundled Web UI HTML."""

    client = _client(monkeypatch, tmp_path)
    response = client.get("/")

    assert response.status_code == 200
    assert "Orange Claw" in response.text


def test_assets_route_serves_nested_vite_assets_when_build_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Vite's nested assets directory is mounted as /assets."""

    client = _client(monkeypatch, tmp_path)
    response = client.get("/assets/main.js")

    assert response.status_code == 200
    assert "console.log" in response.text


def test_favicon_route_serves_svg_icon_when_build_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify the browser tab icon is served before the SPA fallback route."""

    client = _client(monkeypatch, tmp_path)
    response = client.get("/favicon.svg")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert "Orange Claw" in response.text


def test_favicon_ico_route_serves_svg_fallback_when_build_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify legacy favicon probes still receive the orange tab icon."""

    client = _client(monkeypatch, tmp_path)
    response = client.get("/favicon.ico")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert "Orange Claw" in response.text


def test_index_route_returns_clear_error_when_build_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify startup succeeds but the browser sees an actionable build error."""

    client = _client(monkeypatch, tmp_path, with_build=False)
    response = client.get("/")

    assert response.status_code == 503
    assert "Orange Web UI build missing" in response.text
    assert "npm install && npm run build" in response.text
