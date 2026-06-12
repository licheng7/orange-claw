"""MongoDB-backed user and session persistence for the gateway."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

ACTIVE_SESSION_STATUS = "active"
INVALID_SESSION_STATUS = "invalid"
INPUT_STATUS_QUEUED = "queued"
INPUT_STATUS_SUCCEEDED = "succeeded"
INPUT_STATUS_FAILED = "failed"
INPUT_STATUS_CANCELED = "canceled"
DEFAULT_SESSION_ID = "default"
ONBOARDING_NOT_STARTED = "not_started"
ONBOARDING_IN_PROGRESS = "in_progress"
ONBOARDING_COMPLETED = "completed"
ONBOARDING_DEFERRED = "deferred"
ONBOARDING_INITIAL_STEP = "greeting"
INPUT_TEXT_LIMIT = 300
INPUT_TEXT_EDGE_LIMIT = 150
INPUT_TEXT_TRUNCATION_MARKER = "\n\t ... \n\t"


class SessionOwnershipError(ValueError):
    """Raised when a user tries to activate a session owned by another user."""


class MongoSessionStore:
    """Persist gateway users, chat sessions, and input audit records in MongoDB."""

    def __init__(
        self,
        users_collection: Any,
        sessions_collection: Any,
        inputs_collection: Any,
    ) -> None:
        self._users = users_collection
        self._sessions = sessions_collection
        self._inputs = inputs_collection
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: Any) -> MongoSessionStore:
        """Build a Mongo session store from gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for MongoDB gateway sessions.") from exc

        kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "authSource": config.auth_source,
        }
        if config.username is not None:
            kwargs["username"] = config.username
        if config.password is not None:
            kwargs["password"] = config.password.get_secret_value()

        client = MongoClient(**kwargs)
        database = client[config.database]
        return cls(
            database[config.users_collection],
            database[config.sessions_collection],
            database[config.inputs_collection],
        )

    def _ensure_indexes(self) -> None:
        """Create lookup and uniqueness indexes required by gateway session rules."""

        self._users.create_index([("user_id", 1)], unique=True, name="user_id_unique")
        self._sessions.create_index(
            [("session_id", 1)],
            unique=True,
            name="session_id_unique",
        )
        self._sessions.create_index(
            [("user_id", 1), ("status", 1)],
            unique=True,
            name="user_active_session_unique",
            partialFilterExpression={"status": ACTIVE_SESSION_STATUS},
        )
        self._inputs.create_index(
            [("input_id", 1)],
            unique=True,
            name="input_id_unique",
        )
        self._inputs.create_index(
            [("user_id", 1), ("session_id", 1), ("received_at", -1)],
            name="user_session_received_at",
        )
        self._inputs.create_index(
            [("status", 1), ("updated_at", 1)],
            name="status_updated_at",
        )

    def upsert_user(self, user_id: str) -> None:
        """Create a user document if this is the user's first gateway message."""

        self._users.update_one(
            {"user_id": user_id},
            {"$setOnInsert": {"user_id": user_id, "first_login_at": _utc_now()}},
            upsert=True,
        )

    def ensure_user_for_hello(
        self,
        *,
        user_id: str,
        requested_session_id: str,
        terminal_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Create or load a user for client hello and decide onboarding behavior."""

        now = _utc_now()
        user = self._users.find_one({"user_id": user_id})
        if user is None:
            user = {
                "user_id": user_id,
                "first_login_at": now,
                "onboarding_status": ONBOARDING_IN_PROGRESS,
                "onboarding_step": ONBOARDING_INITIAL_STEP,
                "onboarding_data": {},
                "onboarding_started_at": now,
                "onboarding_updated_at": now,
            }
            self._users.update_one(
                {"user_id": user_id},
                {"$setOnInsert": user},
                upsert=True,
            )
        elif user.get("onboarding_status") == ONBOARDING_DEFERRED:
            self._users.update_one(
                {"user_id": user_id},
                {
                    "$set": {
                        "onboarding_status": ONBOARDING_IN_PROGRESS,
                        "onboarding_step": ONBOARDING_INITIAL_STEP,
                        "onboarding_data": {},
                        "onboarding_started_at": now,
                        "onboarding_updated_at": now,
                    }
                },
                upsert=False,
            )

        session_id = self.ensure_active_session(
            user_id=user_id,
            requested_session_id=requested_session_id,
            terminal_info=terminal_info,
        )
        user = self._users.find_one({"user_id": user_id}) or {"user_id": user_id}
        status = user.get("onboarding_status")
        should_onboard = status in {ONBOARDING_IN_PROGRESS, ONBOARDING_DEFERRED}
        return {
            "user_id": user_id,
            "session_id": session_id,
            "should_onboard": should_onboard,
            "onboarding_id": _onboarding_id(user_id),
            "onboarding_step": str(user.get("onboarding_step") or ONBOARDING_INITIAL_STEP),
            "onboarding_data": (
                user.get("onboarding_data")
                if isinstance(user.get("onboarding_data"), dict)
                else {}
            ),
            "onboarding_status": status,
        }

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """Return a gateway user document by user ID."""

        return self._users.find_one({"user_id": user_id})

    def update_onboarding_progress(
        self,
        *,
        user_id: str,
        onboarding_step: str,
        onboarding_data: dict[str, Any],
    ) -> None:
        """Persist the current onboarding step and collected structured answers."""

        self._users.update_one(
            {"user_id": user_id},
            {
                "$set": {
                    "onboarding_status": ONBOARDING_IN_PROGRESS,
                    "onboarding_step": onboarding_step,
                    "onboarding_data": onboarding_data,
                    "onboarding_updated_at": _utc_now(),
                }
            },
            upsert=False,
        )

    def defer_onboarding(
        self,
        *,
        user_id: str,
        onboarding_step: str,
        onboarding_data: dict[str, Any],
    ) -> None:
        """Mark onboarding as deferred so the next client hello asks again."""

        self._users.update_one(
            {"user_id": user_id},
            {
                "$set": {
                    "onboarding_status": ONBOARDING_DEFERRED,
                    "onboarding_step": onboarding_step,
                    "onboarding_data": onboarding_data,
                    "onboarding_updated_at": _utc_now(),
                }
            },
            upsert=False,
        )

    def complete_onboarding(self, *, user_id: str, onboarding_data: dict[str, Any]) -> None:
        """Mark onboarding complete after durable agent memory has been written."""

        now = _utc_now()
        self._users.update_one(
            {"user_id": user_id},
            {
                "$set": {
                    "onboarding_status": ONBOARDING_COMPLETED,
                    "onboarding_step": "completed",
                    "onboarding_data": onboarding_data,
                    "onboarding_updated_at": now,
                    "onboarding_completed_at": now,
                }
            },
            upsert=False,
        )

    def ensure_active_session(
        self,
        *,
        user_id: str,
        requested_session_id: str,
        terminal_info: dict[str, Any],
    ) -> str:
        """Return or switch the user's active session, rejecting cross-user takeover."""

        requested_session_id = requested_session_id.strip()
        should_reuse_active = not requested_session_id or requested_session_id == DEFAULT_SESSION_ID
        session_id = (
            requested_session_id if not should_reuse_active else _new_session_id()
        )
        existing_session = None
        if not should_reuse_active:
            existing_session = self._sessions.find_one({"session_id": session_id})
            if (
                existing_session is not None
                and str(existing_session.get("user_id", "")) != user_id
            ):
                raise SessionOwnershipError("Session belongs to another user.")

        self.upsert_user(user_id)
        active_session = self._sessions.find_one(
            {"user_id": user_id, "status": ACTIVE_SESSION_STATUS}
        )
        now = _utc_now()
        if active_session is not None:
            active_session_id = str(active_session["session_id"])
            if should_reuse_active or requested_session_id == active_session_id:
                self._sessions.update_one(
                    {"session_id": active_session_id},
                    {"$set": {"terminal_info": terminal_info, "updated_at": now}},
                    upsert=False,
                )
                return active_session_id
            self._sessions.update_one(
                {"session_id": active_session_id},
                {"$set": {"status": INVALID_SESSION_STATUS, "updated_at": now}},
                upsert=False,
            )

        if existing_session is not None:
            self._activate_session(
                session_id=session_id,
                user_id=user_id,
                terminal_info=terminal_info,
                now=now,
            )
            return session_id

        self._insert_active_session(
            session_id=session_id,
            user_id=user_id,
            terminal_info=terminal_info,
            now=now,
        )
        return session_id

    def _activate_session(
        self,
        *,
        session_id: str,
        user_id: str,
        terminal_info: dict[str, Any],
        now: datetime,
    ) -> None:
        """Update an existing session document to be the user's active session."""

        self._sessions.update_one(
            {"session_id": session_id},
            {
                "$set": {
                    "user_id": user_id,
                    "terminal_info": terminal_info,
                    "updated_at": now,
                    "status": ACTIVE_SESSION_STATUS,
                }
            },
            upsert=False,
        )

    def create_new_session(
        self,
        *,
        user_id: str,
        terminal_info: dict[str, Any],
        session_id: str | None = None,
    ) -> str:
        """Invalidate the user's current sessions and create a fresh active session."""

        self.upsert_user(user_id)
        now = _utc_now()
        self._sessions.update_many(
            {"user_id": user_id, "status": ACTIVE_SESSION_STATUS},
            {"$set": {"status": INVALID_SESSION_STATUS, "updated_at": now}},
        )
        resolved_session_id = session_id or _new_session_id()
        self._insert_active_session(
            session_id=resolved_session_id,
            user_id=user_id,
            terminal_info=terminal_info,
            now=now,
        )
        return resolved_session_id

    def create_input_record(
        self,
        *,
        user_id: str,
        session_id: str,
        terminal_info: dict[str, Any],
        input_text: str,
    ) -> str:
        """Insert a queued input audit record and return its generated input ID."""

        input_id = str(uuid4())
        now = _utc_now()
        self._inputs.insert_one(
            {
                "input_id": input_id,
                "user_id": user_id,
                "session_id": session_id,
                "terminal_info": terminal_info,
                "received_at": now,
                "updated_at": now,
                "completed_at": None,
                "input": _truncate_input_text(input_text),
                "status": INPUT_STATUS_QUEUED,
                "result": "",
                "response_time_ms": None,
            }
        )
        return input_id

    def complete_input_record(
        self,
        *,
        input_id: str,
        result: str,
        response_time_ms: int,
    ) -> None:
        """Mark an input audit record succeeded with its aggregated delta result."""

        now = _utc_now()
        self._inputs.update_one(
            {"input_id": input_id},
            {
                "$set": {
                    "updated_at": now,
                    "completed_at": now,
                    "status": INPUT_STATUS_SUCCEEDED,
                    "result": _truncate_input_text(result),
                    "response_time_ms": response_time_ms,
                }
            },
            upsert=False,
        )

    def fail_input_record(
        self,
        *,
        input_id: str,
        result: str,
        error_message: str,
        response_time_ms: int,
    ) -> None:
        """Mark an input audit record failed and store the truncated error message."""

        now = _utc_now()
        self._inputs.update_one(
            {"input_id": input_id},
            {
                "$set": {
                    "updated_at": now,
                    "completed_at": now,
                    "status": INPUT_STATUS_FAILED,
                    "result": _truncate_input_text(result),
                    "response_time_ms": response_time_ms,
                    "error_message": _truncate_input_text(error_message),
                }
            },
            upsert=False,
        )

    def cancel_input_record(
        self,
        *,
        input_id: str,
        result: str,
        response_time_ms: int,
    ) -> None:
        """Mark an input audit record canceled after the client disconnects."""

        now = _utc_now()
        self._inputs.update_one(
            {"input_id": input_id},
            {
                "$set": {
                    "updated_at": now,
                    "completed_at": now,
                    "status": INPUT_STATUS_CANCELED,
                    "result": _truncate_input_text(result),
                    "response_time_ms": response_time_ms,
                }
            },
            upsert=False,
        )

    def _insert_active_session(
        self,
        *,
        session_id: str,
        user_id: str,
        terminal_info: dict[str, Any],
        now: datetime,
    ) -> None:
        """Insert a session document using the gateway session schema."""

        self._sessions.insert_one(
            {
                "session_id": session_id,
                "user_id": user_id,
                "terminal_info": terminal_info,
                "created_at": now,
                "updated_at": now,
                "status": ACTIVE_SESSION_STATUS,
            }
        )


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


def _new_session_id() -> str:
    """Return a random session identifier suitable for gateway sessions."""

    return str(uuid4())


def _truncate_input_text(value: str) -> str:
    """Return input audit text with long values shortened by preserving both edges."""

    if len(value) <= INPUT_TEXT_LIMIT:
        return value
    return (
        value[:INPUT_TEXT_EDGE_LIMIT]
        + INPUT_TEXT_TRUNCATION_MARKER
        + value[-INPUT_TEXT_EDGE_LIMIT:]
    )


def _onboarding_id(user_id: str) -> str:
    """Return the stable onboarding interaction identifier for a gateway user."""

    return f"onboarding:{user_id}"
