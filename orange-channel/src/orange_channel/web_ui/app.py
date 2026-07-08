"""ASGI application factory for the bundled Orange Web UI."""

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from orange_common.attachments import MAX_ATTACHMENT_BYTES, SUPPORTED_EXTENSIONS

from orange_channel.web_ui.config import WebUiChannelConfig

WEB_UI_SOURCE = "web-ui"


def _static_dir() -> Path:
    """Return the directory where the Vite build writes browser assets."""

    return Path(__file__).resolve().parent / "static"


def _has_vite_build(static_dir: Path) -> bool:
    """Return whether the Vite build entrypoint and asset directory are present."""

    return (static_dir / "index.html").is_file() and (static_dir / "assets").is_dir()


def _missing_build_response() -> HTMLResponse:
    """Return a clear browser error when the React build has not been generated."""

    return HTMLResponse(
        content=(
            "<!doctype html><html><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>Orange Web UI build missing</title>"
            "<style>body{font-family:ui-sans-serif,system-ui;margin:0;padding:32px;"
            "color:#172026;background:#f6f8f9}main{max-width:760px;margin:auto;"
            "background:white;border:1px solid #d9e1df;border-radius:8px;padding:24px}"
            "code{background:#eef2f1;padding:2px 6px;border-radius:4px}</style>"
            "</head><body><main><h1>Orange Web UI build missing</h1>"
            "<p>React/Vite assets were not found. Run "
            "<code>cd orange-channel/web-ui && npm install && npm run build</code> "
            "before starting the Web UI server.</p></main></body></html>"
        ),
        status_code=503,
    )


def _runtime_config_payload(config: WebUiChannelConfig) -> dict[str, object]:
    """Build browser-readable config without exposing server-only startup fields."""

    return {
        "gatewayUrl": str(config.gateway_url),
        "source": WEB_UI_SOURCE,
        "defaultTenantId": config.default_tenant_id,
        "defaultUserId": config.default_user_id,
        "defaultSessionId": config.default_session_id,
        "autoGenerateUserId": config.auto_generate_user_id,
        "pageTitle": config.page_title,
        "maxAttachmentBytes": MAX_ATTACHMENT_BYTES,
        "attachmentMimeByExtension": dict(sorted(SUPPORTED_EXTENSIONS.items())),
    }


def _favicon_response(static_dir: Path) -> Response:
    """Return the browser tab icon for both explicit SVG and default icon probes."""

    favicon_path = static_dir / "favicon.svg"
    if not favicon_path.is_file():
        return Response(status_code=404)
    return FileResponse(favicon_path, media_type="image/svg+xml")


def create_web_ui_app(config: WebUiChannelConfig) -> FastAPI:
    """Create the static Web UI app with runtime config exposed to the browser."""

    app = FastAPI(title=config.page_title)
    static_dir = _static_dir()
    has_build = _has_vite_build(static_dir)
    app.state.web_ui_config = config
    app.state.web_ui_static_dir = static_dir
    app.state.web_ui_build_available = has_build
    if has_build:
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    @app.get("/")
    async def index() -> Response:
        """Return the bundled Web UI entrypoint or a build instruction page."""

        if not _has_vite_build(static_dir):
            return _missing_build_response()
        return FileResponse(static_dir / "index.html")

    @app.get("/favicon.svg")
    async def favicon() -> Response:
        """Serve the tab icon outside the SPA fallback route."""

        return _favicon_response(static_dir)

    @app.get("/favicon.ico")
    async def favicon_ico() -> Response:
        """Serve the same orange icon for browsers that probe the legacy ico path."""

        return _favicon_response(static_dir)

    @app.get("/config.js")
    async def runtime_config() -> Response:
        """Return browser-readable runtime values without exposing server secrets."""

        body = (
            "window.ORANGE_WEB_UI_CONFIG = "
            + json.dumps(_runtime_config_payload(config), ensure_ascii=False, indent=2)
            + ";\n"
        )
        return Response(content=body, media_type="application/javascript")

    @app.get("/{path:path}")
    async def spa_fallback(path: str) -> Response:
        """Serve the React entrypoint for client-side routes after static assets mount."""

        if not _has_vite_build(static_dir):
            return _missing_build_response()
        return FileResponse(static_dir / "index.html")

    return app
