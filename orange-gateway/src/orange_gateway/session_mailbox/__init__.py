"""Session mailbox models, stores, and lifecycle helpers."""

from orange_gateway.session_mailbox.models import (
    ERROR_NOTIFICATION_MESSAGE_TYPE,
    MAILBOX_SEND_DELIVERED,
    MAILBOX_SEND_RECIPIENT_INACTIVE,
    MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
    NORMAL_MESSAGE_TYPE,
    SessionMail,
    SessionMailboxAckRequest,
    SessionMailboxAckResponse,
    SessionMailboxReceiveRequest,
    SessionMailboxReceiveResponse,
    SessionMailboxSendRequest,
    SessionMailboxSendResponse,
    SessionMailboxSendStatus,
)
from orange_gateway.session_mailbox.mongo_store import MongoSessionMailboxStore
from orange_gateway.session_mailbox.redis_store import RedisSessionMailboxStore
from orange_gateway.session_mailbox.runner import SessionMailboxLifecycleRunner
from orange_gateway.session_mailbox.service import (
    SessionMailboxInactiveReceiverError,
    SessionMailboxInactiveSenderError,
    SessionMailboxMessageTooLargeError,
    SessionMailboxNotificationUnavailableError,
    SessionMailboxReceiveBusyError,
    SessionMailboxService,
)
from orange_gateway.session_mailbox.target_resolution import (
    SessionMailboxTargetCandidate,
    SessionMailboxTargetResolver,
)

__all__ = [
    "ERROR_NOTIFICATION_MESSAGE_TYPE",
    "MAILBOX_SEND_DELIVERED",
    "MAILBOX_SEND_RECIPIENT_INACTIVE",
    "MAILBOX_SEND_RECIPIENT_QUEUE_FULL",
    "NORMAL_MESSAGE_TYPE",
    "MongoSessionMailboxStore",
    "RedisSessionMailboxStore",
    "SessionMail",
    "SessionMailboxAckRequest",
    "SessionMailboxAckResponse",
    "SessionMailboxInactiveReceiverError",
    "SessionMailboxInactiveSenderError",
    "SessionMailboxLifecycleRunner",
    "SessionMailboxMessageTooLargeError",
    "SessionMailboxNotificationUnavailableError",
    "SessionMailboxReceiveRequest",
    "SessionMailboxReceiveResponse",
    "SessionMailboxReceiveBusyError",
    "SessionMailboxService",
    "SessionMailboxTargetCandidate",
    "SessionMailboxTargetResolver",
    "SessionMailboxSendRequest",
    "SessionMailboxSendResponse",
    "SessionMailboxSendStatus",
]
