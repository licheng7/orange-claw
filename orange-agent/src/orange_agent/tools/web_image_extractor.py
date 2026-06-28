"""Tool that lists image references found on a web page.

Web extract tools return page text and drop images, so the agent never sees the
flowchart/diagram images on a researched page. This tool fetches the page HTML (through
the SSRF-guarded fetcher), parses ``<img>`` / ``<picture><source srcset>`` references,
resolves them to absolute URLs, and returns each with its ``alt`` text and nearby caption
as context — so the agent can pick which images to read with ``read_image``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
from urllib.parse import urljoin, urlsplit

from langchain_core.tools import tool

from orange_agent.web_fetch import WebFetchError, fetch_text

logger = logging.getLogger("orange_agent")

EXTRACT_PAGE_IMAGES_TOOL_NAME = "extract_page_images"


class PageImageExtractorTool:
    """List image references on a web page for downstream multimodal reading."""

    def __init__(
        self,
        *,
        max_images_per_page: int = 20,
        fetch_timeout_seconds: float = 15.0,
        max_page_bytes: int = 5 * 1024 * 1024,
    ) -> None:
        """Store fetch and result-size bounds."""

        self._max_images = max(1, max_images_per_page)
        self._timeout = fetch_timeout_seconds
        self._max_page_bytes = max_page_bytes

    def as_tool(self) -> Any:
        """Return the LangChain structured tool exposed to DeepAgents."""

        extractor = self

        @tool(
            EXTRACT_PAGE_IMAGES_TOOL_NAME,
            description=(
                "List the image references (with alt text and nearby caption) on a web "
                "page so you can decide which to read. Use when researching a URL whose "
                "flowcharts/diagrams/charts matter and page text is not enough. Pass the "
                "page URL; then call read_image on the relevant image URLs. Only static "
                "<img>/<picture> images are found (not JS-rendered canvas or inline SVG)."
            ),
        )
        async def extract_page_images(url: str) -> str:
            """Return JSON list of {image_url, alt, context} for the page at ``url``."""

            return await asyncio.to_thread(extractor.extract, url)

        return extract_page_images

    def extract(self, url: str) -> str:
        """Fetch the page and return a JSON string of image references."""

        cleaned = (url or "").strip()
        if not cleaned:
            return json.dumps({"error": "url is empty", "images": []}, ensure_ascii=False)
        try:
            html = fetch_text(cleaned, timeout=self._timeout, max_bytes=self._max_page_bytes)
        except WebFetchError as exc:
            logger.warning("agent.extract_page_images.fetch_failed url=%s error=%s", cleaned, exc)
            return json.dumps({"error": str(exc), "images": []}, ensure_ascii=False)

        images = self._parse_images(html, base_url=cleaned)
        return json.dumps(
            {"page_url": cleaned, "image_count": len(images), "images": images},
            ensure_ascii=False,
        )

    def _parse_images(self, html: str, *, base_url: str) -> list[dict[str, str]]:
        """Parse <img>/<picture> image references with alt + caption context."""

        try:
            from bs4 import BeautifulSoup
        except ImportError:  # pragma: no cover - dependency present in prod
            logger.warning("agent.extract_page_images.bs4_missing")
            return []

        soup = BeautifulSoup(html, "html.parser")
        results: list[dict[str, str]] = []
        seen: set[str] = set()
        for img in soup.find_all("img"):
            src = self._best_src(img)
            if not src:
                continue
            absolute = urljoin(base_url, src)
            if not self._is_http_url(absolute) or absolute in seen:
                continue
            seen.add(absolute)
            results.append(
                {
                    "image_url": absolute,
                    "alt": str(img.get("alt") or "").strip(),
                    "context": self._nearby_context(img),
                }
            )
            if len(results) >= self._max_images:
                break
        return results

    def _best_src(self, img: Any) -> str:
        """Return the most useful src for an <img>, tolerating lazy-load attributes."""

        for attr in ("src", "data-src", "data-original"):
            value = str(img.get(attr) or "").strip()
            if value and not value.startswith("data:"):
                return value
        srcset = str(img.get("srcset") or img.get("data-srcset") or "").strip()
        if srcset:
            first = srcset.split(",")[0].strip().split(" ")[0].strip()
            if first and not first.startswith("data:"):
                return first
        return ""

    def _nearby_context(self, img: Any) -> str:
        """Return caption/alt context near the image for relevance hints."""

        figure = img.find_parent("figure")
        if figure is not None:
            caption = figure.find("figcaption")
            if caption is not None:
                text = caption.get_text(" ", strip=True)
                if text:
                    return text[:300]
        title = str(img.get("title") or "").strip()
        return title[:300]

    def _is_http_url(self, url: str) -> bool:
        """Return whether the resolved URL uses http/https."""

        return urlsplit(url).scheme in ("http", "https")
