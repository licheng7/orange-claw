"""Resolve session mailbox targets from user and session identity inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from orange_gateway.session_store import ACTIVE_SESSION_STATUS, MongoSessionStore

MailboxTargetSource = Literal["session_id", "user_id", "user_name"]


@dataclass(frozen=True)
class SessionMailboxTargetCandidate:
    """One resolved mailbox target candidate returned to the caller."""

    user_id: str
    session_id: str
    user_name: str | None = None
    source: MailboxTargetSource = "session_id"

    def as_dict(self) -> dict[str, Any]:
        """Return a serializable view used by HTTP and agent tool responses."""

        payload: dict[str, Any] = {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "source": self.source,
        }
        if self.user_name is not None:
            payload["user_name"] = self.user_name
        return payload


class SessionMailboxTargetResolver:
    """Resolve recipient identity to a unique active session or a set of candidates."""

    def __init__(self, *, session_store: MongoSessionStore) -> None:
        """Store the session persistence boundary used for target resolution."""

        self._session_store = session_store

    def resolve(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        user_name: str | None = None,
    ) -> list[SessionMailboxTargetCandidate]:
        """Resolve one mailbox target by explicit session, user ID, or user name."""

        normalized_session_id = _normalized(session_id)
        normalized_user_id = _normalized(user_id)
        normalized_user_name = _normalized(user_name)
        if not normalized_session_id and not normalized_user_id and not normalized_user_name:
            raise ValueError("session_id, user_id, or user_name is required.")

        if normalized_session_id:
            candidate = self._resolve_by_session_id(normalized_session_id)
            self._assert_consistent(
                candidate,
                user_id=normalized_user_id,
                user_name=normalized_user_name,
            )
            return [candidate]
        if normalized_user_id:
            candidates = self._resolve_by_user_id(normalized_user_id)
            if normalized_user_name:
                candidates = [
                    candidate
                    for candidate in candidates
                    if _normalized(candidate.user_name) == normalized_user_name
                ]
                if not candidates:
                    raise ValueError("user_id and user_name point to different users.")
            return candidates
        return self._resolve_by_user_name(normalized_user_name or "")

    def _resolve_by_session_id(self, session_id: str) -> SessionMailboxTargetCandidate:
        """Return one candidate for an explicit active session ID."""

        session = self._session_store.get_session(session_id=session_id)
        if session is None:
            raise ValueError("session_id not found.")
        if str(session.get("status") or "") != ACTIVE_SESSION_STATUS:
            raise ValueError("session_id is not active.")
        user_id = str(session.get("user_id") or "").strip()
        if not user_id:
            raise ValueError("session_id is missing user_id.")
        user = self._session_store.get_user(user_id)
        user_name = _normalized_user_name(user) if user is not None else None
        return SessionMailboxTargetCandidate(
            user_id=user_id,
            session_id=session_id,
            user_name=user_name,
            source="session_id",
        )

    def _assert_consistent(
        self,
        candidate: SessionMailboxTargetCandidate,
        *,
        user_id: str,
        user_name: str,
    ) -> None:
        """Reject conflicting lower-priority identity fields for one resolved target."""

        if user_id and candidate.user_id != user_id:
            raise ValueError("session_id and user_id point to different users.")
        if user_name and (candidate.user_name is None or candidate.user_name != user_name):
            raise ValueError("session_id and user_name point to different users.")

    def _resolve_by_user_id(self, user_id: str) -> list[SessionMailboxTargetCandidate]:
        """Return all active sessions for one user ID."""

        user = self._session_store.get_user(user_id)
        if user is None:
            raise ValueError("user_id not found.")
        sessions = self._session_store.list_active_sessions_for_user(user_id=user_id)
        candidates = [
            SessionMailboxTargetCandidate(
                user_id=user_id,
                session_id=str(session.get("session_id") or "").strip(),
                user_name=_normalized_user_name(user),
                source="user_id",
            )
            for session in sessions
            if str(session.get("session_id") or "").strip()
        ]
        if not candidates:
            raise ValueError("user_id has no active sessions.")
        return candidates

    def _resolve_by_user_name(self, user_name: str) -> list[SessionMailboxTargetCandidate]:
        """Return active sessions for users whose onboarded name matches exactly."""

        normalized_name = _normalized(user_name)
        if not normalized_name:
            raise ValueError("user_name is required.")
        users = self._session_store.list_users_by_name(normalized_name)
        candidates: list[SessionMailboxTargetCandidate] = []
        for user in users:
            user_id = str(user.get("user_id") or "").strip()
            if not user_id:
                continue
            sessions = self._session_store.list_active_sessions_for_user(user_id=user_id)
            for session in sessions:
                session_id = str(session.get("session_id") or "").strip()
                if not session_id:
                    continue
                candidates.append(
                    SessionMailboxTargetCandidate(
                        user_id=user_id,
                        session_id=session_id,
                        user_name=_normalized_user_name(user),
                        source="user_name",
                    )
                )
        if not candidates:
            raise ValueError("user_name not found.")
        return candidates


def _normalized(value: str | None) -> str:
    """Trim an optional text field for comparison and lookup."""

    return "" if value is None else str(value).strip()


def _normalized_user_name(onboarding_data: Any) -> str | None:
    """Extract a normalized user name from onboarding data when present."""

    if not isinstance(onboarding_data, dict):
        return None
    raw_data = onboarding_data.get("onboarding_data")
    if isinstance(raw_data, dict):
        raw = raw_data.get("user_name")
    else:
        raw = onboarding_data.get("user_name")
    if not isinstance(raw, str):
        return None
    normalized = "".join(raw.split())
    return normalized or None
