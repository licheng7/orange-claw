"""Compatibility entrypoint for the Gateway FastAPI application."""

from orange_gateway.api.factory import (
    _log_heartbeat_task_done,
    _log_scheduler_notification_task_done,
    _run_gateway_heartbeat,
    _run_scheduler_notification_listener,
    create_app,
)
from orange_gateway.api.factory_support import (
    _get_conversation_store,
    _get_heartbeat_run_store,
    _get_scheduled_task_store,
    _get_session_store,
    _LazyHeartbeatRunStore,
    _new_trace_id,
    _preview,
    _response_time_ms,
)
from orange_gateway.api.websocket.audit import (
    _cancel_input_record,
    _complete_input_record,
    _create_input_record,
    _fail_input_record,
    _mark_input_waiting_for_user,
)
from orange_gateway.api.websocket.handler import (
    _send_logged,
    _send_onboarding_prompt,
    _stream_agent_events_with_heartbeat,
)
from orange_gateway.api.websocket.payloads import (
    _coerce_client_hello_payload,
    _coerce_error_message,
    _coerce_message_payload,
    _coerce_onboarding_reply_payload,
)

__all__ = [
    "_LazyHeartbeatRunStore",
    "_cancel_input_record",
    "_coerce_client_hello_payload",
    "_coerce_error_message",
    "_coerce_message_payload",
    "_coerce_onboarding_reply_payload",
    "_complete_input_record",
    "_get_conversation_store",
    "_create_input_record",
    "_fail_input_record",
    "_get_heartbeat_run_store",
    "_get_scheduled_task_store",
    "_get_session_store",
    "_log_heartbeat_task_done",
    "_log_scheduler_notification_task_done",
    "_mark_input_waiting_for_user",
    "_new_trace_id",
    "_preview",
    "_response_time_ms",
    "_run_gateway_heartbeat",
    "_run_scheduler_notification_listener",
    "_send_logged",
    "_send_onboarding_prompt",
    "_stream_agent_events_with_heartbeat",
    "app",
    "create_app",
]

app = create_app()
