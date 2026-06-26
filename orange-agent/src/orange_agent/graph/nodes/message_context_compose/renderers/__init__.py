"""Section renderers for message-context composition.

``ALL_RENDERERS`` is the ordered renderer list the compose node iterates. The
order controls how system-block sections are laid out (stable profile first,
volatile/advisory context after); the attachment renderer targets the user
message so its position here does not affect system ordering.
"""

from orange_agent.graph.nodes.message_context_compose.renderers.attachment_renderer import (
    AttachmentRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.base import (
    ComposeContext,
    SectionRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.extra_context_renderer import (
    ExtraContextRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.intent_recall_renderer import (
    IntentMemoryRecallRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.intent_split_renderer import (
    IntentSplitRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.long_term_renderer import (
    LongTermProfileRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.query_rewrite_renderer import (
    QueryRewriteRenderer,
)
from orange_agent.graph.nodes.message_context_compose.renderers.short_term_renderer import (
    ShortTermHistoryRenderer,
)

ALL_RENDERERS: tuple[SectionRenderer, ...] = (
    LongTermProfileRenderer(),
    QueryRewriteRenderer(),
    IntentSplitRenderer(),
    ShortTermHistoryRenderer(),
    IntentMemoryRecallRenderer(),
    ExtraContextRenderer(),
    AttachmentRenderer(),
)

__all__ = [
    "ALL_RENDERERS",
    "AttachmentRenderer",
    "ComposeContext",
    "ExtraContextRenderer",
    "IntentMemoryRecallRenderer",
    "IntentSplitRenderer",
    "LongTermProfileRenderer",
    "QueryRewriteRenderer",
    "SectionRenderer",
    "ShortTermHistoryRenderer",
]
