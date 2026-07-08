"""Mongo-backed durable mailbox storage for Gateway sessions."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.errors import ConfigurationError, InvalidOperation, OperationFailure

from orange_gateway.session_mailbox.models import (
    MAILBOX_SEND_DELIVERED,
    MAILBOX_SEND_RECIPIENT_QUEUE_FULL,
    SessionMail,
    SessionMailboxAckRequest,
    SessionMailboxAckResponse,
    SessionMailboxSendStatus,
)

logger = logging.getLogger("orange_gateway.session_mailbox")
T = TypeVar("T")


def _utc_now() -> datetime:
    """Return the current UTC timestamp for mailbox state transitions."""

    return datetime.now(UTC)


class MongoSessionMailboxStore:
    """Persist mailbox messages in MongoDB with claim tokens and owner leases."""

    def __init__(
        self,
        client: Any | None,
        state_collection: Any,
        messages_collection: Any,
        *,
        owner_id: str,
        key_prefix: str,
        queue_max_messages: int,
        owner_ttl_seconds: int,
        claim_visibility_timeout_seconds: float,
        acked_message_retention_seconds: int,
    ) -> None:
        """Store Mongo collections, owner identity, and mailbox limits."""

        self._client = client
        self._state = state_collection
        self._messages = messages_collection
        self._owner_id = owner_id.strip()
        self._key_prefix = key_prefix.strip().rstrip(":")
        self._queue_max_messages = queue_max_messages
        self._owner_ttl_seconds = owner_ttl_seconds
        self._claim_visibility_timeout_seconds = claim_visibility_timeout_seconds
        self._acked_message_retention_seconds = acked_message_retention_seconds
        if not self._owner_id:
            raise ValueError("owner_id must not be empty.")
        if not self._key_prefix:
            raise ValueError("key_prefix must not be empty.")
        if queue_max_messages < 1:
            raise ValueError("queue_max_messages must be at least 1.")
        if owner_ttl_seconds < 1:
            raise ValueError("owner_ttl_seconds must be at least 1.")
        if claim_visibility_timeout_seconds <= 0:
            raise ValueError("claim_visibility_timeout_seconds must be greater than 0.")
        if acked_message_retention_seconds < 1:
            raise ValueError("acked_message_retention_seconds must be at least 1.")
        self._ensure_indexes()

    @classmethod
    def from_config(
        cls,
        mongo_config: Any,
        mailbox_config: Any,
        *,
        owner_id: str,
    ) -> MongoSessionMailboxStore:
        """Build the durable mailbox store from Gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for session mailbox.") from exc

        kwargs: dict[str, Any] = {
            "host": mongo_config.host,
            "port": mongo_config.port,
            "authSource": mongo_config.auth_source,
            **mongo_config.client_timeout_kwargs(),
        }
        if mongo_config.username is not None:
            kwargs["username"] = mongo_config.username
        if mongo_config.password is not None:
            kwargs["password"] = mongo_config.password.get_secret_value()

        client = MongoClient(**kwargs)
        database = client[mongo_config.database]
        return cls(
            client,
            database[mongo_config.session_mailbox_state_collection],
            database[mongo_config.session_mailbox_messages_collection],
            owner_id=owner_id,
            key_prefix=mailbox_config.key_prefix,
            queue_max_messages=mailbox_config.queue_max_messages,
            owner_ttl_seconds=mailbox_config.owner_ttl_seconds,
            claim_visibility_timeout_seconds=mailbox_config.claim_visibility_timeout_seconds,
            acked_message_retention_seconds=mailbox_config.acked_message_retention_seconds,
        )

    def _ensure_indexes(self) -> None:
        """Create the indexes required for claim, ack, and lease lookups."""

        self._state.create_index(
            [("doc_type", 1), ("mailbox_key", 1)],
            unique=True,
            name="mailbox_state_unique",
            partialFilterExpression={"doc_type": "state"},
        )
        self._state.create_index(
            [("doc_type", 1), ("owner_key", 1)],
            unique=True,
            name="mailbox_owner_unique",
            partialFilterExpression={"doc_type": "owner_lease"},
        )
        self._state.create_index(
            [("doc_type", 1), ("mailbox_key", 1), ("expires_at", 1)],
            name="mailbox_owner_expiry",
        )
        self._state.create_index(
            [("expires_at", 1)],
            name="mailbox_owner_ttl",
            expireAfterSeconds=0,
        )
        self._messages.create_index([("message_id", 1)], unique=True, name="message_id_unique")
        self._messages.create_index(
            [("mailbox_key", 1), ("status", 1), ("sent_at", 1)],
            name="mailbox_status_sent_at",
        )
        self._messages.create_index([("claim_token", 1)], name="claim_token_lookup")
        self._messages.create_index(
            [("retention_until", 1)],
            name="acked_retention_ttl",
            expireAfterSeconds=0,
        )

    async def activate(self, *, user_id: str, session_id: str) -> None:
        """Upsert one process lease for a session mailbox owner."""

        await asyncio.to_thread(self._activate_sync, user_id, session_id)

    async def refresh(self, *, user_id: str, session_id: str) -> bool:
        """Refresh one process lease when the stored owner still matches."""

        return await asyncio.to_thread(self._refresh_sync, user_id, session_id)

    async def has_owner(self, *, user_id: str, session_id: str) -> bool:
        """Return whether at least one live process lease still exists."""

        return await asyncio.to_thread(self._has_owner_sync, user_id, session_id)

    async def send(self, mail: SessionMail) -> SessionMailboxSendStatus:
        """Persist one mailbox message and enforce the configured backlog cap."""

        return await asyncio.to_thread(self._send_sync, mail)

    async def receive(
        self,
        *,
        user_id: str,
        session_id: str,
        max_count: int,
        timeout_seconds: float,
    ) -> list[SessionMail]:
        """Claim up to max_count messages in FIFO order, waiting for the first one."""

        if max_count < 1:
            raise ValueError("max_count must be at least 1.")
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must be at least 0.")
        return await asyncio.to_thread(
            self._receive_sync,
            user_id,
            session_id,
            max_count,
            timeout_seconds,
        )

    async def ack(self, request: SessionMailboxAckRequest) -> SessionMailboxAckResponse:
        """Acknowledge claimed messages and release their queue capacity."""

        return await asyncio.to_thread(self._ack_sync, request)

    async def release(self, *, user_id: str, session_id: str) -> int:
        """Release one owner lease without deleting durable mailbox messages."""

        return await asyncio.to_thread(self._release_sync, user_id, session_id)

    async def cleanup_expired_owner(self, *, user_id: str, session_id: str) -> int:
        """Remove expired owner leases for one session mailbox."""

        return await asyncio.to_thread(self._cleanup_expired_owner_sync, user_id, session_id)

    async def close(self) -> None:
        """Close the underlying Mongo client when the driver exposes one."""

        if self._client is None:
            return
        close = getattr(self._client, "close", None)
        if close is not None:
            await asyncio.to_thread(close)

    def _send_sync(self, mail: SessionMail) -> SessionMailboxSendStatus:
        """Persist one message when the mailbox has available capacity."""

        mailbox_key = self._mailbox_key(mail.recipient_user_id, mail.recipient_session_id)
        now = _utc_now()
        message_document = self._message_document(mail, mailbox_key=mailbox_key, now=now)
        return self._run_atomic(
            lambda session: self._send_with_state(
                mail=mail,
                mailbox_key=mailbox_key,
                message_document=message_document,
                now=now,
                session=session,
            ),
            fallback=lambda: self._send_without_transaction(
                mail=mail,
                mailbox_key=mailbox_key,
                message_document=message_document,
                now=now,
            ),
        )

    def _receive_sync(
        self,
        user_id: str,
        session_id: str,
        max_count: int,
        timeout_seconds: float,
    ) -> list[SessionMail]:
        """Claim up to max_count pending messages with visibility timeout control."""

        mailbox_key = self._mailbox_key(user_id, session_id)
        deadline = time.monotonic() + timeout_seconds
        messages: list[SessionMail] = []
        while len(messages) < max_count:
            now = _utc_now()
            message = self._messages.find_one_and_update(
                {
                    "doc_type": "mail",
                    "mailbox_key": mailbox_key,
                    "recipient_user_id": user_id,
                    "recipient_session_id": session_id,
                    "$or": [
                        {"status": "pending"},
                        {
                            "status": "claimed",
                            "claim_expires_at": {"$lte": now},
                        },
                    ],
                },
                {
                    "$set": {
                        "status": "claimed",
                        "claim_token": str(uuid4()),
                        "claimed_at": now,
                        "claim_expires_at": now + timedelta(
                            seconds=self._claim_visibility_timeout_seconds
                        ),
                        "updated_at": now,
                    }
                },
                sort=[("sent_at", 1), ("message_id", 1)],
                return_document=ReturnDocument.AFTER,
            )
            if message is None:
                if messages or timeout_seconds <= 0 or time.monotonic() >= deadline:
                    break
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                continue
            message["claim_token"] = str(message.get("claim_token") or "")
            messages.append(SessionMail.model_validate(message))
        return messages

    def _ack_sync(self, request: SessionMailboxAckRequest) -> SessionMailboxAckResponse:
        """Mark claimed mailbox messages acknowledged and reclaim queue capacity."""

        if not request.claim_tokens:
            return SessionMailboxAckResponse(acked_count=0)
        mailbox_key = self._mailbox_key(request.user_id, request.session_id)
        now = _utc_now()
        return self._run_atomic(
            lambda session: self._ack_with_state(
                request=request,
                mailbox_key=mailbox_key,
                now=now,
                session=session,
            ),
            fallback=lambda: self._ack_without_transaction(
                request=request,
                mailbox_key=mailbox_key,
                now=now,
            ),
        )

    def _activate_sync(self, user_id: str, session_id: str) -> None:
        """Create or refresh one owner lease document."""

        now = _utc_now()
        self._state.update_one(
            {"doc_type": "owner_lease", "owner_key": self._owner_key(user_id, session_id)},
            {
                "$setOnInsert": {
                    "doc_type": "owner_lease",
                    "owner_key": self._owner_key(user_id, session_id),
                    "mailbox_key": self._mailbox_key(user_id, session_id),
                    "user_id": user_id,
                    "session_id": session_id,
                    "owner_id": self._owner_id,
                    "created_at": now,
                },
                "$set": {
                    "mailbox_key": self._mailbox_key(user_id, session_id),
                    "user_id": user_id,
                    "session_id": session_id,
                    "owner_id": self._owner_id,
                    "expires_at": now + timedelta(seconds=self._owner_ttl_seconds),
                    "updated_at": now,
                },
            },
            upsert=True,
        )

    def _refresh_sync(self, user_id: str, session_id: str) -> bool:
        """Refresh one owner lease only when the owner identity still matches."""

        now = _utc_now()
        result = self._state.update_one(
            {
                "doc_type": "owner_lease",
                "owner_key": self._owner_key(user_id, session_id),
                "owner_id": self._owner_id,
            },
            {
                "$set": {
                    "expires_at": now + timedelta(seconds=self._owner_ttl_seconds),
                    "updated_at": now,
                }
            },
            upsert=False,
        )
        return bool(getattr(result, "matched_count", 0))

    def _has_owner_sync(self, user_id: str, session_id: str) -> bool:
        """Return whether any unexpired owner lease remains for one session."""

        now = _utc_now()
        return (
            self._state.count_documents(
                {
                    "doc_type": "owner_lease",
                    "mailbox_key": self._mailbox_key(user_id, session_id),
                    "expires_at": {"$gt": now},
                }
            )
            > 0
        )

    def _release_sync(self, user_id: str, session_id: str) -> int:
        """Delete one owner lease without touching durable mailbox messages."""

        result = self._state.delete_one(
            {
                "doc_type": "owner_lease",
                "owner_key": self._owner_key(user_id, session_id),
                "owner_id": self._owner_id,
            }
        )
        return int(getattr(result, "deleted_count", 0))

    def _cleanup_expired_owner_sync(self, user_id: str, session_id: str) -> int:
        """Remove expired owner leases for one mailbox."""

        now = _utc_now()
        result = self._state.delete_many(
            {
                "doc_type": "owner_lease",
                "mailbox_key": self._mailbox_key(user_id, session_id),
                "expires_at": {"$lte": now},
            }
        )
        return int(getattr(result, "deleted_count", 0))

    def _message_document(
        self,
        mail: SessionMail,
        *,
        mailbox_key: str,
        now: datetime,
    ) -> dict[str, Any]:
        """Build the Mongo document used for one persisted mailbox message."""

        document = mail.model_dump()
        document.update(
            {
                "doc_type": "mail",
                "mailbox_key": mailbox_key,
                "status": "pending",
                "claim_token": None,
                "claimed_at": None,
                "claim_expires_at": None,
                "acked_at": None,
                "retention_until": None,
                "created_at": now,
                "updated_at": now,
            }
        )
        return document

    def _mailbox_key(self, user_id: str, session_id: str) -> str:
        """Return the stable mailbox key for one user/session pair."""

        return f"{self._key_prefix}:{self._key_part(user_id)}:{self._key_part(session_id)}"

    def _owner_key(self, user_id: str, session_id: str) -> str:
        """Return the stable owner lease key for one user/session pair."""

        return f"{self._mailbox_key(user_id, session_id)}:{self._key_part(self._owner_id)}"

    def _key_part(self, value: str) -> str:
        """Encode one identity fragment into a stable Mongo key component."""

        return json.dumps(value.strip(), ensure_ascii=False, separators=(",", ":"))

    def _run_atomic(
        self,
        operation: Callable[[Any | None], T],
        *,
        fallback: Callable[[], T],
    ) -> T:
        """Run one mailbox mutation in a Mongo transaction when supported."""

        if self._client is None or not callable(getattr(self._client, "start_session", None)):
            return fallback()
        try:
            with self._client.start_session() as session:
                return session.with_transaction(lambda _: operation(session))
        except (ConfigurationError, InvalidOperation, OperationFailure):
            logger.debug("gateway.session_mailbox.transaction_fallback")
            return fallback()

    def _send_with_state(
        self,
        *,
        mail: SessionMail,
        mailbox_key: str,
        message_document: dict[str, Any],
        now: datetime,
        session: Any | None,
    ) -> SessionMailboxSendStatus:
        """Reserve capacity and persist one message inside a Mongo transaction."""

        session_kwargs = self._session_kwargs(session)
        state = self._state.find_one(
            {"doc_type": "state", "mailbox_key": mailbox_key},
            projection={"queued_count": 1},
            **session_kwargs,
        )
        queued_count = int(state.get("queued_count") or 0) if state else 0
        if queued_count >= self._queue_max_messages:
            return MAILBOX_SEND_RECIPIENT_QUEUE_FULL
        if state is None:
            self._state.insert_one(
                {
                    "doc_type": "state",
                    "mailbox_key": mailbox_key,
                    "user_id": mail.recipient_user_id,
                    "session_id": mail.recipient_session_id,
                    "queued_count": 1,
                    "created_at": now,
                    "updated_at": now,
                    "last_message_at": now,
                },
                **session_kwargs,
            )
        else:
            self._state.update_one(
                {"doc_type": "state", "mailbox_key": mailbox_key},
                {
                    "$inc": {"queued_count": 1},
                    "$set": {
                        "user_id": mail.recipient_user_id,
                        "session_id": mail.recipient_session_id,
                        "updated_at": now,
                        "last_message_at": now,
                    },
                },
                **session_kwargs,
            )
        self._messages.insert_one(message_document, **session_kwargs)
        return MAILBOX_SEND_DELIVERED

    def _send_without_transaction(
        self,
        *,
        mail: SessionMail,
        mailbox_key: str,
        message_document: dict[str, Any],
        now: datetime,
    ) -> SessionMailboxSendStatus:
        """Reserve capacity and persist one message without a Mongo transaction."""

        for _ in range(3):
            state = self._state.find_one({"doc_type": "state", "mailbox_key": mailbox_key})
            queued_count = int(state.get("queued_count") or 0) if state else 0
            if queued_count >= self._queue_max_messages:
                return MAILBOX_SEND_RECIPIENT_QUEUE_FULL
            if state is None:
                try:
                    self._state.insert_one(
                        {
                            "doc_type": "state",
                            "mailbox_key": mailbox_key,
                            "user_id": mail.recipient_user_id,
                            "session_id": mail.recipient_session_id,
                            "queued_count": 1,
                            "created_at": now,
                            "updated_at": now,
                            "last_message_at": now,
                        }
                    )
                except Exception:
                    continue
            else:
                result = self._state.update_one(
                    {
                        "doc_type": "state",
                        "mailbox_key": mailbox_key,
                        "queued_count": queued_count,
                    },
                    {
                        "$inc": {"queued_count": 1},
                        "$set": {
                            "user_id": mail.recipient_user_id,
                            "session_id": mail.recipient_session_id,
                            "updated_at": now,
                            "last_message_at": now,
                        },
                    },
                )
                if int(getattr(result, "modified_count", 0)) == 0:
                    continue
            try:
                self._messages.insert_one(message_document)
                return MAILBOX_SEND_DELIVERED
            except Exception:
                self._state.update_one(
                    {"doc_type": "state", "mailbox_key": mailbox_key},
                    {"$inc": {"queued_count": -1}, "$set": {"updated_at": now}},
                )
                raise
        return MAILBOX_SEND_RECIPIENT_QUEUE_FULL

    def _ack_with_state(
        self,
        *,
        request: SessionMailboxAckRequest,
        mailbox_key: str,
        now: datetime,
        session: Any | None,
    ) -> SessionMailboxAckResponse:
        """Acknowledge claimed messages inside a Mongo transaction."""

        session_kwargs = self._session_kwargs(session)
        acked_count = 0
        for claim_token in request.claim_tokens:
            result = self._messages.update_one(
                {
                    "doc_type": "mail",
                    "mailbox_key": mailbox_key,
                    "recipient_user_id": request.user_id,
                    "recipient_session_id": request.session_id,
                    "claim_token": claim_token,
                    "status": "claimed",
                    "claim_expires_at": {"$gt": now},
                },
                {
                    "$set": {
                        "status": "acked",
                        "acked_at": now,
                        "retention_until": now
                        + timedelta(seconds=self._acked_message_retention_seconds),
                        "updated_at": now,
                        "claim_token": None,
                    }
                },
                **session_kwargs,
            )
            acked_count += int(getattr(result, "modified_count", 0))
        if acked_count > 0:
            self._state.update_one(
                {"doc_type": "state", "mailbox_key": mailbox_key},
                {
                    "$inc": {"queued_count": -acked_count},
                    "$set": {
                        "user_id": request.user_id,
                        "session_id": request.session_id,
                        "updated_at": now,
                    },
                },
                **session_kwargs,
            )
        return SessionMailboxAckResponse(acked_count=acked_count)

    def _ack_without_transaction(
        self,
        *,
        request: SessionMailboxAckRequest,
        mailbox_key: str,
        now: datetime,
    ) -> SessionMailboxAckResponse:
        """Acknowledge claimed messages without a Mongo transaction."""

        acked_count = 0
        for claim_token in request.claim_tokens:
            result = self._messages.update_one(
                {
                    "doc_type": "mail",
                    "mailbox_key": mailbox_key,
                    "recipient_user_id": request.user_id,
                    "recipient_session_id": request.session_id,
                    "claim_token": claim_token,
                    "status": "claimed",
                    "claim_expires_at": {"$gt": now},
                },
                {
                    "$set": {
                        "status": "acked",
                        "acked_at": now,
                        "retention_until": now
                        + timedelta(seconds=self._acked_message_retention_seconds),
                        "updated_at": now,
                        "claim_token": None,
                    }
                },
            )
            acked_count += int(getattr(result, "modified_count", 0))
        if acked_count > 0:
            self._state.update_one(
                {"doc_type": "state", "mailbox_key": mailbox_key},
                {
                    "$inc": {"queued_count": -acked_count},
                    "$set": {
                        "user_id": request.user_id,
                        "session_id": request.session_id,
                        "updated_at": now,
                    },
                },
            )
        return SessionMailboxAckResponse(acked_count=acked_count)
