"""DashScope multimodal parsing for uploaded chat attachments."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from orange_agent.attachments.processor import AttachmentProcessingError, StoredAttachment
from orange_agent.config import AgentConfig
from orange_agent.prompts.attachment import render_multimodal_attachment_parse_prompt

ATTACHMENT_PARSE_PROMPT = render_multimodal_attachment_parse_prompt().text


class DashScopeAttachmentParser:
    """Parse image attachments with DashScope's OpenAI-compatible chat API."""

    def __init__(self, config: AgentConfig) -> None:
        """Store the multimodal provider config used for attachment parsing."""

        self._config = config

    async def parse(self, attachment: StoredAttachment) -> str:
        """Call the configured multimodal model and return extracted image text."""

        return await asyncio.to_thread(self._parse_sync, attachment)

    def _parse_sync(self, attachment: StoredAttachment) -> str:
        """Run the blocking OpenAI-compatible provider call for one stored image."""

        if not self._is_image_attachment(attachment):
            raise AttachmentProcessingError(
                f"附件解析失败：暂不支持通过多模态图片接口解析 {attachment.mime_type} 附件。"
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise AttachmentProcessingError("openai 未安装，无法解析附件。") from exc

        client = OpenAI(
            api_key=self._config.api_key.get_secret_value(),
            base_url=self._config.base_url,
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._image_data_url(attachment)},
                    },
                    {"type": "text", "text": ATTACHMENT_PARSE_PROMPT},
                ],
            }
        ]
        try:
            response = client.chat.completions.create(
                model=self._config.model,
                messages=messages,
            )
        except Exception as exc:
            raise AttachmentProcessingError(
                f"附件解析失败：多模态服务调用失败（{self._provider_error_summary(exc)}）。"
            ) from exc
        return self._extract_text(response)

    def _is_image_attachment(self, attachment: StoredAttachment) -> bool:
        """Return whether the attachment can be sent as an image_url content part."""

        return attachment.mime_type.startswith("image/")

    def _image_data_url(self, attachment: StoredAttachment) -> str:
        """Return an OpenAI-compatible base64 data URL for a stored local image."""

        content = attachment.absolute_path.read_bytes()
        mime_type = self._image_mime_type(attachment.mime_type, content)
        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    def _image_mime_type(self, declared_mime_type: str, content: bytes) -> str:
        """Prefer magic-header image MIME types over misleading upload metadata."""

        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if content.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        return declared_mime_type

    def _extract_text(self, response: Any) -> str:
        """Extract assistant text from common OpenAI-compatible response shapes."""

        choices = _mapping_get(response, "choices")
        if isinstance(choices, list) and choices:
            message = _mapping_get(choices[0], "message")
            content = _mapping_get(message, "content")
            text = self._content_text(content)
            if text:
                return text
        dumped = _model_dump(response)
        if dumped is not None:
            choices = dumped.get("choices")
            if isinstance(choices, list) and choices:
                message = _mapping_get(choices[0], "message")
                content = _mapping_get(message, "content")
                text = self._content_text(content)
                if text:
                    return text
        text = self._content_text(_mapping_get(response, "content"))
        if text:
            return text
        raise AttachmentProcessingError(
            f"附件解析失败：多模态模型未返回文本（响应摘要：{self._response_summary(response)}）。"
        )

    def _content_text(self, content: Any) -> str:
        """Normalize OpenAI-compatible text content into a single string."""

        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(part.strip() for part in parts if part.strip())
        if isinstance(content, dict) and isinstance(content.get("text"), str):
            return content["text"].strip()
        return ""

    def _provider_error_summary(self, exc: Exception) -> str:
        """Return safe provider error diagnostics without credentials or attachment bytes."""

        details: list[str] = []
        status_code = getattr(exc, "status_code", None)
        if status_code is not None:
            details.append(f"status_code={status_code}")
        code = getattr(exc, "code", None)
        if code is not None:
            details.append(f"code={code}")
        request_id = getattr(exc, "request_id", None)
        if request_id is not None:
            details.append(f"request_id={request_id}")
        message = getattr(exc, "message", None) or str(exc)
        if message:
            details.append(f"message={_truncate(str(message), 240)}")
        return "; ".join(details) or exc.__class__.__name__

    def _response_summary(self, response: Any) -> str:
        """Return safe response shape diagnostics when no assistant text is present."""

        dumped = _model_dump(response)
        source = dumped if dumped is not None else response
        choices = _mapping_get(source, "choices")
        if isinstance(choices, list):
            summary: dict[str, Any] = {"choices_count": len(choices)}
            if choices:
                first = choices[0]
                summary["finish_reason"] = _mapping_get(first, "finish_reason")
                message = _mapping_get(first, "message")
                content = _mapping_get(message, "content")
                summary["content_type"] = type(content).__name__
                summary["content_chars"] = len(content) if isinstance(content, str) else None
            return str(summary)
        if isinstance(source, dict):
            return str({"top_level_keys": list(source.keys())})
        return response.__class__.__name__


def _mapping_get(value: Any, key: str) -> Any:
    """Read a key from dict-like or SDK object response values."""

    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _model_dump(value: Any) -> dict[str, Any] | None:
    """Return a Pydantic/OpenAI SDK dump when available."""

    dump = getattr(value, "model_dump", None)
    if not callable(dump):
        return None
    dumped = dump()
    return dumped if isinstance(dumped, dict) else None


def _truncate(value: str, limit: int) -> str:
    """Return text shortened to a diagnostic-safe maximum length."""

    if len(value) <= limit:
        return value
    return f"{value[: limit - 3]}..."
