"""Tests for LangChain web channel adapter reasoning-signal mapping."""

from orange_gateway.channel.adapters import LangChainWebChannelAdapter
from orange_gateway.channel.models import CHANNEL_SIGNAL_REASONING


def test_agent_event_reasoning_maps_to_reasoning_signal() -> None:
    adapter = LangChainWebChannelAdapter()
    assert adapter._signal_type_for_agent_event("reasoning") == CHANNEL_SIGNAL_REASONING


def test_outbound_chat_reasoning_maps_to_reasoning_signal() -> None:
    adapter = LangChainWebChannelAdapter()
    assert adapter._signal_type_for_outbound_event("chat.reasoning") == CHANNEL_SIGNAL_REASONING


def test_reasoning_signal_payload_carries_content() -> None:
    adapter = LangChainWebChannelAdapter()
    payload = adapter._signal_payload(CHANNEL_SIGNAL_REASONING, {"content": "weighing options"})
    assert payload == {"content": "weighing options"}
