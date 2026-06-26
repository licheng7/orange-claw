"""Model-facing attachment parsing prompts."""

from __future__ import annotations

from orange_agent.prompts.types import PromptKind, PromptSpec


def render_attachment_image_prompt() -> PromptSpec:
    """渲染多模态附件模型的图片解析指令。"""

    return PromptSpec(
        id="attachment.image_parse",
        version="1.0",
        kind=PromptKind.ATTACHMENT,
        used_by="orange_agent.graph.nodes.attachment_parse.AttachmentParseNode._parse_image",
        purpose="Ask a multimodal model to extract answer-relevant facts from an image.",
        output_contract="Plain text description of visible useful content; no invented facts.",
        text=(
            "请解析这个用户上传的图片，提取其中对回答用户当前问题有用的内容。"
            "请描述可见文字、对象、表格、关键信息和不确定之处。"
        ),
    )


def render_attachment_document_summary_prompt(text: str) -> PromptSpec:
    """渲染基于提取附件文本的文档摘要提示。"""

    return PromptSpec(
        id="attachment.document_summary",
        version="1.0",
        kind=PromptKind.ATTACHMENT,
        used_by=(
            "orange_agent.graph.nodes.attachment_parse."
            "AttachmentParseNode._summarize_document_text"
        ),
        purpose="Ask a model to summarize extracted attachment text for the current answer.",
        output_contract="Plain text summary preserving only facts present in the attachment.",
        text=(
            "请基于下面提取出的附件文本，整理对回答用户当前问题有用的信息。"
            "保留关键事实、结构、表格含义和可引用文本，不要编造未出现的信息。"
            f"\n\n{text}"
        ),
    )


def render_multimodal_attachment_parse_prompt() -> PromptSpec:
    """渲染通用的 DashScope 多模态附件解析提示。"""

    return PromptSpec(
        id="attachment.multimodal_parse",
        version="1.0",
        kind=PromptKind.ATTACHMENT,
        used_by="orange_agent.attachments.multimodal_parser.DashScopeAttachmentParser",
        purpose="Ask a multimodal model to extract useful content from a user attachment.",
        output_contract="Plain text extracted/summarized attachment content.",
        text=(
            "请解析这个用户上传的附件，提取其中对回答用户当前问题有用的内容。"
            "如果是图片，请描述可见文字、对象、表格和关键信息；"
            "如果是文档，请总结结构、主要事实和可引用的文本。"
        ),
    )
