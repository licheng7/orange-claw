"""Tool that reads a web image (flowchart/diagram) via the multimodal model.

Given an image URL (typically one surfaced by ``extract_page_images``), it calls the
configured multimodal model and returns a structured text description, so the text-only
main agent can incorporate flowchart/diagram content into its research answer.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.tools import tool

from orange_agent.multimodal.image_describe import ImageDescribeError, describe_image
from orange_agent.prompts.attachment import render_web_image_describe_prompt

logger = logging.getLogger("orange_agent")

READ_IMAGE_TOOL_NAME = "read_image"


class WebImageReaderTool:
    """Describe a remote web image with the configured multimodal model."""

    def __init__(
        self,
        *,
        model: str,
        url: str,
        api_key: str,
        timeout_seconds: float = 15.0,
        max_image_bytes: int = 10 * 1024 * 1024,
        prefer_url_passthrough: bool = True,
    ) -> None:
        """Store the multimodal model endpoint and fetch bounds."""

        self._model = model
        self._url = url
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._max_image_bytes = max_image_bytes
        self._prefer_url_passthrough = prefer_url_passthrough

    def as_tool(self) -> Any:
        """Return the LangChain structured tool exposed to DeepAgents."""

        reader = self

        @tool(
            READ_IMAGE_TOOL_NAME,
            description=(
                "Read a single web image and return a text description. Use for "
                "flowcharts, diagrams, architecture/sequence charts and screenshots whose "
                "content matters to your research; pass the image URL (e.g. one returned "
                "by extract_page_images) and optionally a 'focus' describing what you need "
                "from it. Do not use on decorative images or icons."
            ),
        )
        async def read_image(image_url: str, focus: str = "") -> str:
            """Describe the image at ``image_url`` with the multimodal model."""

            return await asyncio.to_thread(reader.read, image_url, focus)

        return read_image

    def read(self, image_url: str, focus: str = "") -> str:
        """Describe one image, returning a safe message instead of raising on failure."""

        cleaned = (image_url or "").strip()
        if not cleaned:
            return "read_image error: image_url is empty."
        prompt = render_web_image_describe_prompt(focus or "").text
        try:
            return describe_image(
                image_url=cleaned,
                prompt=prompt,
                model=self._model,
                url=self._url,
                api_key=self._api_key,
                timeout=self._timeout,
                max_bytes=self._max_image_bytes,
                prefer_url_passthrough=self._prefer_url_passthrough,
            )
        except ImageDescribeError as exc:
            logger.warning("agent.read_image.failed image_url=%s error=%s", cleaned, exc)
            return f"read_image error: could not read image {cleaned} ({exc})."
