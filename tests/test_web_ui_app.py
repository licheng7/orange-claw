from fastapi.testclient import TestClient
from orange_channel.web_ui.app import create_web_ui_app
from orange_channel.web_ui.config import WebUiChannelConfig


def _client(**overrides: object) -> TestClient:
    config = WebUiChannelConfig(gateway_url="http://gateway.test", **overrides)
    return TestClient(create_web_ui_app(config))


def test_config_js_exposes_runtime_values_without_secrets() -> None:
    """Verify the browser runtime config includes the new toggle and no server-only fields."""

    client = _client(auto_generate_user_id=True, page_title="Orange Web Test")
    response = client.get("/config.js")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/javascript")
    body = response.text
    assert "window.ORANGE_WEB_UI_CONFIG" in body
    assert "gatewayUrl: 'http://gateway.test/'" in body
    assert "autoGenerateUserId: true," in body
    assert "pageTitle: 'Orange Web Test'" in body
    # Server-only fields must never leak into browser config.
    assert "host" not in body
    assert "port" not in body


def test_config_js_serializes_auto_generate_disabled_as_js_false() -> None:
    """Verify the toggle renders as a JS boolean literal, not a Python bool string."""

    client = _client(auto_generate_user_id=False)
    body = client.get("/config.js").text

    assert "autoGenerateUserId: false," in body
    assert "False" not in body


def test_index_route_serves_html_shell() -> None:
    """Verify the entrypoint returns the bundled Web UI HTML."""

    client = _client()
    response = client.get("/")

    assert response.status_code == 200
    assert "Orange Claw" in response.text
