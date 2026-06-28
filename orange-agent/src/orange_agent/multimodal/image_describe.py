"""Describe a remote image with an OpenAI-compatible multimodal model.

Bridges web research (text-only main model) to the configured multimodal model
(``qwen3.7-plus`` via the bailian_multimodal provider): given an image URL, it returns a
text description. It first passes the remote URL straight to the model (cheapest path);
if that fails (the model cannot reach the URL, hotlink protection, etc.) it falls back to
downloading the image through the SSRF-guarded fetcher and inlining it as a base64 data
URL. Reuses the OpenAI-compatible vision call shape from the attachment parse node.
"""

from __future__ import annotations

import logging
from typing import Any

from orange_agent.web_fetch import WebFetchError, fetch_image_data_url

logger = logging.getLogger("orange_agent")

_DEFAULT_TIMEOUT_SECONDS = 15.0
_DEFAULT_MAX_BYTES = 10 * 1024 * 1024


class ImageDescribeError(RuntimeError):
    """Raised when an image cannot be described by the multimodal model."""


def describe_image(
    *,
    image_url: str,
    prompt: str,
    model: str,
    url: str,
    api_key: str,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    prefer_url_passthrough: bool = True,
) -> str:
    """Return a multimodal model's text description of the image at ``image_url``.

    With ``prefer_url_passthrough`` the remote URL is sent to the model directly first;
    on failure (or when disabled) the image is downloaded via the SSRF-guarded fetcher
    and re-sent as a base64 data URL. Raises ``ImageDescribeError`` only when both the
    passthrough and the download+inline attempts fail.
    """

    cleaned_url = (image_url or "").strip()
    if not cleaned_url:
        raise ImageDescribeError("image_url is empty")

    passthrough_error: Exception | None = None
    if prefer_url_passthrough:
        try:
            return _invoke_model(
                image_ref=cleaned_url,
                prompt=prompt,
                model=model,
                url=url,
                api_key=api_key,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            passthrough_error = exc
            logger.warning(
                "agent.image_describe.url_passthrough_failed image_url=%s error=%s",
                cleaned_url,
                exc,
            )

    try:
        data_url = fetch_image_data_url(cleaned_url, timeout=timeout, max_bytes=max_bytes)
    except WebFetchError as exc:
        raise ImageDescribeError(
            f"failed to fetch image {cleaned_url}: {exc}"
            + (f"; url passthrough also failed: {passthrough_error}" if passthrough_error else "")
        ) from exc

    try:
        return _invoke_model(
            image_ref=data_url,
            prompt=prompt,
            model=model,
            url=url,
            api_key=api_key,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        raise ImageDescribeError(
            f"multimodal model failed to describe image {cleaned_url}: {exc}"
        ) from exc


def _invoke_model(
    *,
    image_ref: str,
    prompt: str,
    model: str,
    url: str,
    api_key: str,
    timeout: float,
) -> str:
    """Call the OpenAI-compatible multimodal model with one image and a text prompt."""

    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - dependency always present in prod
        raise ImageDescribeError("openai SDK is not installed") from exc

    client = OpenAI(api_key=api_key or "", base_url=url, timeout=timeout, max_retries=0)
    response = client.chat.completions.create(
        model=str(model),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_ref}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    text = _extract_response_text(response)
    if not text.strip():
        raise ImageDescribeError("multimodal model returned no text")
    return text.strip()


def _extract_response_text(response: Any) -> str:
    """Extract assistant text from common OpenAI-compatible response shapes."""

    choices = getattr(response, "choices", None)
    if isinstance(choices, list) and choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            return "".join(parts)
    return ""
