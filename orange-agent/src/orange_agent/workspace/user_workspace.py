"""Per-user workspace path resolution for shared Orange Agent workspace roots."""

from __future__ import annotations

import re
from pathlib import Path

_SAFE_USER_ID_PATTERN = re.compile(r"[A-Za-z0-9_.@-]{1,128}")


class UserWorkspaceError(ValueError):
    """Raised when a request cannot be mapped to a safe user workspace."""


class UserWorkspaceManager:
    """Resolve request user IDs to isolated directories under one shared root."""

    def __init__(self, workspace_root: str | Path) -> None:
        """Store the shared workspace root without creating any user directory yet."""

        self.workspace_root = Path(workspace_root).expanduser().resolve()

    def workspace_for(self, user_id: object) -> Path:
        """Create and return the dedicated workspace directory for one user.

        The returned directory is always `<workspace_root>/<user_id>`. Invalid
        user IDs and symlink escapes are rejected instead of falling back to a
        shared default directory.
        """

        safe_user_id = self.validate_user_id(user_id)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        user_workspace = self.workspace_root / safe_user_id
        self._ensure_workspace_path_is_safe(user_workspace)
        user_workspace.mkdir(mode=0o700, parents=False, exist_ok=True)
        self._ensure_workspace_path_is_safe(user_workspace)
        return user_workspace.resolve()

    def root_for(self, user_id: object) -> Path:
        """Return the resolved per-user workspace root without creating subdirectories.

        The returned path is `<workspace_root>/<user_id>` and is suitable for
        downstream policy checks that should fail closed before any filesystem
        mutation occurs.
        """

        safe_user_id = self.validate_user_id(user_id)
        user_workspace = self.workspace_root / safe_user_id
        self._ensure_workspace_path_is_safe(user_workspace)
        return user_workspace.resolve() if user_workspace.exists() else user_workspace

    def validate_user_id(self, user_id: object) -> str:
        """Return a safe folder name or raise when the user ID is not allowed."""

        if not isinstance(user_id, str):
            raise UserWorkspaceError("user_id must be a string.")
        if user_id != user_id.strip():
            raise UserWorkspaceError("user_id must not contain leading or trailing whitespace.")
        if user_id in {"", ".", ".."}:
            raise UserWorkspaceError("user_id must not be empty, '.', or '..'.")
        if not _SAFE_USER_ID_PATTERN.fullmatch(user_id):
            raise UserWorkspaceError(
                "user_id may only contain A-Z, a-z, 0-9, '_', '.', '@', and '-'."
            )
        return user_id

    def _ensure_workspace_path_is_safe(self, user_workspace: Path) -> None:
        """Reject non-directories and symlinks that would escape the shared root."""

        root = self.workspace_root.resolve()
        if user_workspace.is_symlink():
            raise UserWorkspaceError("user workspace path must be a real directory, not a symlink.")
        if user_workspace.exists() and not user_workspace.is_dir():
            raise UserWorkspaceError("user workspace path exists but is not a directory.")
        resolved = user_workspace.resolve() if user_workspace.exists() else user_workspace
        try:
            resolved.relative_to(root)
        except ValueError:
            raise UserWorkspaceError(
                "user workspace path escapes the shared workspace root."
            ) from None
