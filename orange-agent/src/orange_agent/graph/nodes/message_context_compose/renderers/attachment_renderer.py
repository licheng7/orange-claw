"""Attachment parse-result section renderer.

Attachment text is this-turn input, so by default it is placed onto the current
user message (``attachment_into_user_message``). When disabled it falls back to
the system background block.
"""

from typing import Any

from orange_agent.graph.nodes.attachment_parse import (
    ATTACHMENT_PARSE_COMPLETE_STATE_KEY,
    ATTACHMENT_PARSE_RESULT_STATE_KEY,
)
from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.section_result import (
    SectionPlacement,
    SectionPriority,
    SectionResult,
)


class AttachmentRenderer(SectionRenderer):
    """Render parsed attachment text as this-turn user-side data (or system fallback)."""

    key = "attachment_parse_result"

    def render(self, ctx: ComposeContext) -> list[SectionResult]:
        """Return the attachment section placed on the user message or system."""

        node = ctx.node
        result = ctx.state.get(ATTACHMENT_PARSE_RESULT_STATE_KEY)
        if node._is_empty(result):
            return []
        into_user = bool(getattr(node._config, "attachment_into_user_message", True))
        placement = SectionPlacement.USER if into_user else SectionPlacement.SYSTEM
        body = _render_attachments(result)
        if not body.strip():
            return []
        return [
            SectionResult(
                key=self.key,
                title="## 本轮附件解析结果",
                body=body,
                placement=placement,
                priority=SectionPriority.ATTACHMENT,
                trimmable=False,
                metadata={
                    "raw": result,
                    "complete": bool(ctx.state.get(ATTACHMENT_PARSE_COMPLETE_STATE_KEY)),
                },
            )
        ]


def _render_attachments(result: Any) -> str:
    """Render parsed attachment entries into natural-language blocks.

    Unsupported parse results are rendered as status text instead of current-request
    document content so downstream prompts do not confuse an error string with the
    user's attachment body.
    """

    if not isinstance(result, list):
        return ""
    usable_items = [
        item
        for item in result
        if isinstance(item, dict)
        and str(item.get("parse_mode", "")).strip() != "unsupported"
    ]
    if usable_items:
        blocks: list[str] = ["（以下为用户本轮上传文件的解析文本，属于当前请求的一部分）"]
    else:
        blocks = ["（以下为用户本轮上传文件的解析状态，不属于附件正文。）"]
    for item in result:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename", "")).strip() or "（未命名文件）"
        mime = str(item.get("mime_type", "")).strip()
        size = item.get("size_bytes")
        header = f"- 文件 {filename}"
        meta_bits = [bit for bit in (mime, f"{size} bytes" if size is not None else "") if bit]
        if meta_bits:
            header += f"（{'，'.join(meta_bits)}）"
        blocks.append(header + "：")
        parsed_text = str(item.get("parsed_text", "")).strip()
        parse_mode = str(item.get("parse_mode", "")).strip()
        if parsed_text and parse_mode == "unsupported":
            blocks.append(f"附件解析状态：{parsed_text}")
        elif parsed_text:
            blocks.append(parsed_text)
        elif parse_mode:
            blocks.append("（该附件为图片或非文本内容，已随消息提供，请结合原始附件作答。）")
    return "\n".join(blocks)
