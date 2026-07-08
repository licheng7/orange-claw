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


def render_attachment_visual_unit_prompt(context: str) -> PromptSpec:
    """渲染附件分页、工作表或 Markdown 图片单元的多模态解析指令。"""

    context_line = f"\n当前单元：{context.strip()}" if context.strip() else ""
    return PromptSpec(
        id="attachment.visual_unit_parse",
        version="1.0",
        kind=PromptKind.ATTACHMENT,
        used_by=(
            "orange_agent.graph.nodes.attachment_parse."
            "AttachmentParseNode._call_multimodal_unit_model"
        ),
        purpose="Ask a multimodal model to transcribe one rendered attachment unit.",
        output_contract=(
            "Plain text description limited to visible text, tables, charts, objects, "
            "and explicitly marked uncertainty from this unit only."
        ),
        text=(
            "请只解析当前附件单元中的可见内容，不要引用其他页面或上下文，"
            "也不要编造图中不存在的信息。请提取可见文字、表格结构、图表含义、"
            "关键对象和数值；无法确定的内容请标注“不确定”。"
            f"{context_line}"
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


def render_web_image_describe_prompt(focus: str = "") -> PromptSpec:
    """渲染网页图片（尤其流程图/架构图/图表）的多模态描述提示。

    ``focus`` 注入用户当前的调研目标，让模型只提取与之相关的图中信息。
    """

    focus_line = (
        f"\n用户当前关注：{focus.strip()}。请优先提取与之相关的信息。" if focus.strip() else ""
    )
    return PromptSpec(
        id="web.image_describe",
        version="1.0",
        kind=PromptKind.ATTACHMENT,
        used_by="orange_agent.multimodal.image_describe.describe_image",
        purpose="Describe a web image (especially flowcharts/diagrams) as structured text.",
        output_contract=(
            "Plain text. For flowcharts/diagrams: structured description of nodes, edges, "
            "branches and ordered steps. No invented facts."
        ),
        text=(
            "请阅读这张来自网页的图片，并用文字完整转述其信息。"
            "如果它是流程图、架构图、时序图或图表，请按"
            "“节点/步骤 → 连线/箭头方向 → 分支与条件 → 整体逻辑顺序”结构化描述其流程，"
            "并提取图中所有可见文字、标签和数值。"
            "如果只是装饰性图片或图标，请直接说明“无有效信息”。"
            "不要编造图中不存在的内容；不确定处请标注。"
            f"{focus_line}"
        ),
    )
