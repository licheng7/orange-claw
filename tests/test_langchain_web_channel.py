from __future__ import annotations

import asyncio

import pytest
from orange_gateway.channel import (
    CHANNEL_COMMAND_REPLY_INTERRUPT,
    CHANNEL_COMMAND_SEND_MESSAGE,
    CHANNEL_SIGNAL_DELTA,
    CHANNEL_SIGNAL_DEQUEUED,
    CHANNEL_SIGNAL_DONE,
    CHANNEL_SIGNAL_NOTICE,
    CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED,
    CanonicalOutboundMessage,
    ChannelEnvelope,
    LangChainWebChannelAdapter,
    WebSocketChannelAdapter,
)
from orange_gateway.channel.events import ChannelEventBroker, ChannelEventSubscription
from orange_gateway.conversation import MESSAGE_KIND_INTERRUPT_REPLY, MESSAGE_KIND_USER


def test_channel_envelope_rejects_blank_fields_and_unsupported_schema() -> None:
    """Verify standard channel envelopes enforce required headers and schema version."""

    with pytest.raises(ValueError, match="channel must not be empty"):
        ChannelEnvelope(
            channel=" ",
            tenant_id="tenant-1",
            user_id="user-1",
            conversation_id="conv-1",
            session_id="session-1",
            trace_id="trace-1",
            message_id="message-1",
            upstream_message_id="upstream-1",
        )

    with pytest.raises(ValueError, match="Unsupported channel schema_version"):
        ChannelEnvelope(
            channel="langchain-web",
            tenant_id="tenant-1",
            user_id="user-1",
            conversation_id="conv-1",
            session_id="session-1",
            trace_id="trace-1",
            message_id="message-1",
            upstream_message_id="upstream-1",
            schema_version="9.9",
        )


def test_langchain_web_adapter_builds_stable_canonical_user_message() -> None:
    """Verify LangChain Web ingress strips raw attachment bytes from recovery payloads."""

    adapter = LangChainWebChannelAdapter()
    attachment = {
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "content_base64": "aGVsbG8=",
    }
    command = adapter.from_request_payload(
        {
            "message_id": "ui-message-1",
            "trace_id": "trace-1",
            "tenant_id": "tenant-1",
            "user_id": "user-1",
            "conversation_id": "conversation-1",
            "session_id": "session-1",
            "content": "hello",
            "attachments": [attachment],
            "metadata": {"thread_id": "thread-1"},
            "timezone": "Asia/Shanghai",
        }
    )
    inbound = adapter.to_canonical_inbound(command)

    assert command.command_type == CHANNEL_COMMAND_SEND_MESSAGE
    assert command.envelope.idempotency_key == "langchain-web:tenant-1:ui-message-1"
    assert inbound.message_kind == MESSAGE_KIND_USER
    assert inbound.idempotency_key == "ui-message-1"
    assert inbound.conversation_key == "langchain-web:tenant-1:conversation-1"
    assert inbound.body == "hello"
    assert inbound.attachments == [attachment]
    assert inbound.metadata["agent_payload"]["source"] == "langchain-web"
    assert inbound.metadata["agent_payload"]["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
        }
    ]
    assert inbound.metadata["timezone"] == "Asia/Shanghai"
    conversation_message = inbound.to_conversation_message()
    assert conversation_message.metadata["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
        }
    ]
    assert "content_base64" not in conversation_message.metadata["attachments"][0]
    assert conversation_message.metadata["agent_payload"]["attachments"] == [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 5,
        }
    ]


def test_langchain_web_adapter_rejects_invalid_attachment_contract() -> None:
    """Verify HTTP channel uploads use the same attachment validation as WebSocket."""

    adapter = LangChainWebChannelAdapter()

    with pytest.raises(ValueError, match="Attachment MIME type does not match file extension"):
        adapter.from_request_payload(
            {
                "message_id": "ui-message-1",
                "user_id": "user-1",
                "session_id": "session-1",
                "content": "hello",
                "attachments": [
                    {
                        "filename": "note.txt",
                        "mime_type": "image/png",
                        "size_bytes": 5,
                        "content_base64": "aGVsbG8=",
                    }
                ],
            }
        )


def test_langchain_web_adapter_preserves_interrupt_reply_id() -> None:
    """Verify interrupt replies map to the conversation interrupt reply message kind."""

    adapter = LangChainWebChannelAdapter()
    command = adapter.from_request_payload(
        {
            "command": "reply_interrupt",
            "message_id": "reply-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "content": "approve",
            "reply_to_interrupt_id": "interrupt-1",
        }
    )
    inbound = adapter.to_canonical_inbound(command)

    assert command.command_type == CHANNEL_COMMAND_REPLY_INTERRUPT
    assert inbound.message_kind == MESSAGE_KIND_INTERRUPT_REPLY
    assert inbound.reply_to_interrupt_id == "interrupt-1"


def test_langchain_web_adapter_maps_outbound_events_to_ui_payloads() -> None:
    """Verify Agent stream events render as the standard Web UI event shape."""

    adapter = LangChainWebChannelAdapter()
    command = adapter.from_request_payload(
        {
            "message_id": "ui-message-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "content": "hello",
        }
    )

    delta = adapter.to_channel_payload(
        adapter.from_agent_event(
            "delta",
            {"content": "hi"},
            command=command,
        )
    )
    done = adapter.to_channel_payload(
        adapter.from_agent_event(
            "done",
            {"session_id": "session-1"},
            command=command,
        )
    )

    assert delta["event"] == CHANNEL_SIGNAL_DELTA
    assert delta["payload"] == {"content": "hi"}
    assert done["event"] == CHANNEL_SIGNAL_DONE
    assert done["session_id"] == "session-1"


def test_langchain_web_adapter_maps_queue_outbound_events_to_ui_payloads() -> None:
    """Verify queue egress events render as explicit LangChain Web signals."""

    adapter = LangChainWebChannelAdapter()
    dequeued = adapter.to_channel_payload(
        adapter.from_canonical_outbound(
            CanonicalOutboundMessage(
                event_type="chat.dequeued",
                channel="langchain-web",
                tenant_id="tenant-1",
                conversation_id="conversation-1",
                user_id="user-1",
                session_id="session-1",
                conversation_key="langchain-web:tenant-1:conversation-1",
                payload={"message_id": "message-1"},
                message_id="message-1",
                trace_id="trace-1",
                delivery_id="delivery-1",
            )
        )
    )
    queue_changed = adapter.to_channel_payload(
        adapter.from_canonical_outbound(
            CanonicalOutboundMessage(
                event_type="queue.position_changed",
                channel="langchain-web",
                tenant_id="tenant-1",
                conversation_id="conversation-1",
                user_id="user-1",
                session_id="session-1",
                conversation_key="langchain-web:tenant-1:conversation-1",
                payload={"items": [{"message_id": "message-2", "queue_position": 1}]},
                message_id="message-2",
                trace_id="trace-2",
                delivery_id="delivery-2",
            )
        )
    )

    assert dequeued["event"] == CHANNEL_SIGNAL_DEQUEUED
    assert dequeued["payload"] == {"message_id": "message-1"}
    assert queue_changed["event"] == CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED
    assert queue_changed["payload"] == {
        "items": [{"message_id": "message-2", "queue_position": 1}]
    }


def test_langchain_web_adapter_maps_notice_outbound_event_to_ui_payload() -> None:
    """Verify notice egress events render as a public chat.notice payload."""

    adapter = LangChainWebChannelAdapter()
    notice = adapter.to_channel_payload(
        adapter.from_canonical_outbound(
            CanonicalOutboundMessage(
                event_type="chat.notice",
                channel="langchain-web",
                tenant_id="tenant-1",
                conversation_id="conversation-1",
                user_id="user-1",
                session_id="session-1",
                conversation_key="langchain-web:tenant-1:conversation-1",
                payload={"message": "回答已完成，无需取消。"},
                message_id="message-1",
                trace_id="trace-1",
                delivery_id="delivery-1",
            )
        )
    )

    assert notice["event"] == CHANNEL_SIGNAL_NOTICE
    assert notice["payload"] == {"message": "回答已完成，无需取消。"}


def test_channel_event_broker_filters_subscriptions() -> None:
    """Verify the SSE broker only yields events matching the requested identity."""

    async def subscribed_scenario() -> dict[str, object]:
        broker = ChannelEventBroker()
        subscription = ChannelEventSubscription(
            channel="langchain-web",
            tenant_id="tenant-1",
            user_id="user-1",
            session_id="session-1",
        )
        stream = broker.subscribe(subscription)
        pending = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0)
        ignored = await broker.publish(
            {
                "event": "done",
                "channel": "langchain-web",
                "tenant_id": "tenant-2",
                "user_id": "user-1",
                "session_id": "session-1",
            }
        )
        delivered = await broker.publish(
            {
                "event": "done",
                "channel": "langchain-web",
                "tenant_id": "tenant-1",
                "user_id": "user-1",
                "session_id": "session-1",
            }
        )
        event = await pending
        await stream.aclose()
        return {"ignored": ignored, "delivered": delivered, "event": event}

    result = asyncio.run(subscribed_scenario())

    assert result["ignored"] == 0
    assert result["delivered"] == 1
    assert result["event"] == {
        "event": "done",
        "channel": "langchain-web",
        "tenant_id": "tenant-1",
        "user_id": "user-1",
        "session_id": "session-1",
    }


def test_websocket_adapter_render_event_matches_legacy_chat_wire_format() -> None:
    """Verify the centralized renderer reproduces the TUI chat.* wire payloads exactly."""

    adapter = WebSocketChannelAdapter()

    assert adapter.render_event(
        CHANNEL_SIGNAL_DELTA,
        trace_id="oc-1",
        session_id="s-1",
        payload={"content": "hi"},
    ) == {
        "type": "chat.delta",
        "trace_id": "oc-1",
        "session_id": "s-1",
        "content": "hi",
    }
    assert adapter.render_event(
        CHANNEL_SIGNAL_DONE,
        trace_id="oc-1",
        session_id="s-1",
    ) == {
        "type": "chat.done",
        "trace_id": "oc-1",
        "session_id": "s-1",
    }
    assert adapter.render_event(
        CHANNEL_SIGNAL_QUEUE_POSITION_CHANGED,
        trace_id="oc-1",
        session_id="s-1",
        payload={"items": []},
    )["type"] == "queue.position_changed"
    assert adapter.render_event(
        CHANNEL_SIGNAL_NOTICE,
        trace_id="oc-1",
        session_id="s-1",
        payload={"message": "回答已完成，无需取消。"},
    ) == {
        "type": "chat.notice",
        "trace_id": "oc-1",
        "session_id": "s-1",
        "message": "回答已完成，无需取消。",
    }


def test_websocket_adapter_render_event_rejects_unknown_signal() -> None:
    """Verify unmapped signal types fail loudly rather than emitting a malformed event."""

    adapter = WebSocketChannelAdapter()

    with pytest.raises(ValueError, match="Unsupported WebSocket signal type"):
        adapter.render_event("not-a-signal", trace_id="t", session_id="s")
