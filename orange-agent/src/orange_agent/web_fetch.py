"""SSRF-guarded HTTP fetch helpers for web research tools.

Both the page-image extractor and the multimodal image reader fetch arbitrary
user/model-supplied URLs, so every fetch goes through here: only http/https is allowed,
the resolved host must be a public address (blocking loopback/private/link-local to
mitigate SSRF), and responses are size- and time-bounded.
"""

from __future__ import annotations

import base64
import ipaddress
import socket
from urllib.parse import urlsplit

import httpx

_DEFAULT_TIMEOUT_SECONDS = 15.0
_DEFAULT_MAX_BYTES = 10 * 1024 * 1024


class WebFetchError(RuntimeError):
    """Raised when a URL is unsafe, unreachable, too large, or the wrong type."""


def is_safe_public_url(url: str) -> bool:
    """Return whether ``url`` is http(s) and resolves only to public IP addresses.

    Resolves the hostname and rejects the URL if any resolved address is loopback,
    private, link-local, reserved, or unspecified — best-effort SSRF protection against
    URLs that point at internal services. Returns False (never raises) on any parse or
    resolution error.
    """

    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or None)
    except OSError:
        return False
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return False
        if (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_unspecified
            or ip.is_multicast
        ):
            return False
    return True


def _read_capped(response: httpx.Response, max_bytes: int) -> bytes:
    """Read a streamed response body up to ``max_bytes``, raising if exceeded."""

    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise WebFetchError(f"response exceeds max_bytes={max_bytes}")
        chunks.append(chunk)
    return b"".join(chunks)


def fetch_text(
    url: str,
    *,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> str:
    """Fetch ``url`` and return decoded text, guarded against SSRF and oversized bodies."""

    if not is_safe_public_url(url):
        raise WebFetchError(f"refusing to fetch unsafe or non-public URL: {url}")
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, max_redirects=5) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                body = _read_capped(response, max_bytes)
    except httpx.HTTPError as exc:
        raise WebFetchError(f"failed to fetch {url}: {exc}") from exc
    encoding = "utf-8"
    return body.decode(encoding, errors="replace")


def fetch_image_data_url(
    url: str,
    *,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> str:
    """Fetch an image URL and return a base64 ``data:`` URL, guarded and type-checked.

    Sends a Referer header (the image's own origin) so simple hotlink protections pass.
    Raises WebFetchError when the URL is unsafe, too large, unreachable, or the response
    content type is not an image.
    """

    if not is_safe_public_url(url):
        raise WebFetchError(f"refusing to fetch unsafe or non-public URL: {url}")
    parts = urlsplit(url)
    referer = f"{parts.scheme}://{parts.hostname}/"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, max_redirects=5) as client:
            with client.stream("GET", url, headers={"Referer": referer}) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";")[0].strip()
                if not content_type.startswith("image/"):
                    raise WebFetchError(
                        f"URL did not return an image (content-type={content_type or 'unknown'})"
                    )
                body = _read_capped(response, max_bytes)
    except httpx.HTTPError as exc:
        raise WebFetchError(f"failed to fetch image {url}: {exc}") from exc
    encoded = base64.b64encode(body).decode("ascii")
    return f"data:{content_type};base64,{encoded}"
