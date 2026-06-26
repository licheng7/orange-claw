"""ASGI application factory for the bundled Orange Web UI."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from orange_channel.web_ui.config import WebUiChannelConfig


def create_web_ui_app(config: WebUiChannelConfig) -> FastAPI:
    """Create the static Web UI app with runtime config exposed to the browser."""

    app = FastAPI(title=config.page_title)
    static_dir = Path(__file__).resolve().parent / "static"
    app.state.web_ui_config = config
    app.mount("/assets", StaticFiles(directory=static_dir), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        """Return the bundled Web UI entrypoint."""

        return FileResponse(static_dir / "index.html")

    @app.get("/config.js")
    async def runtime_config() -> Response:
        """Return browser-readable runtime values without exposing server secrets."""

        body = "\n".join(
            [
                "window.ORANGE_WEB_UI_CONFIG = {",
                f"  gatewayUrl: {str(config.gateway_url)!r},",
                f"  defaultTenantId: {config.default_tenant_id!r},",
                f"  defaultUserId: {config.default_user_id!r},",
                f"  defaultSessionId: {config.default_session_id!r},",
                f"  autoGenerateUserId: {'true' if config.auto_generate_user_id else 'false'},",
                f"  pageTitle: {config.page_title!r},",
                "};",
                "",
            ]
        )
        return Response(content=body, media_type="application/javascript")

    return app
