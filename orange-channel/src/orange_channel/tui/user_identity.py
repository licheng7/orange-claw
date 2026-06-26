"""Persistent local user identity helpers for the Orange TUI."""

import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

DEVICE_USER_ID_PATTERN = re.compile(r"^device-[0-9a-f]{32}$")
IDENTITY_FILE_VERSION = 1
logger = logging.getLogger("orange_channel.tui")


def device_user_id_path() -> Path:
    """Return the user-level application config path for the persisted TUI user ID."""

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "orange-claw2" / "tui-user.json"
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / "Orange Claw 2" / "tui-user.json"
        return Path.home() / "AppData" / "Roaming" / "Orange Claw 2" / "tui-user.json"

    base = os.environ.get("XDG_CONFIG_HOME")
    if base:
        return Path(base) / "orange-claw2" / "tui-user.json"
    return Path.home() / ".config" / "orange-claw2" / "tui-user.json"


def load_or_create_device_user_id() -> str:
    """Load the persisted device user ID, or create and persist one when unavailable."""

    path = device_user_id_path()
    user_id = _read_device_user_id(path)
    if user_id is not None:
        return user_id

    user_id = _new_device_user_id()
    _write_device_user_id(path, user_id)
    return user_id


def _read_device_user_id(path: Path) -> str | None:
    """Return a valid persisted device user ID, treating unreadable data as missing."""

    try:
        raw_identity = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None

    if not isinstance(raw_identity, dict):
        return None
    user_id = raw_identity.get("user_id")
    if isinstance(user_id, str) and DEVICE_USER_ID_PATTERN.fullmatch(user_id):
        return user_id
    return None


def _new_device_user_id() -> str:
    """Return a new local-only device user ID with the stable wire prefix."""

    return f"device-{uuid.uuid4().hex}"


def _write_device_user_id(path: Path, user_id: str) -> None:
    """Persist the device user ID atomically, logging and continuing on write failure."""

    payload: dict[str, Any] = {"version": IDENTITY_FILE_VERSION, "user_id": user_id}
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temp_path.replace(path)
    except OSError as exc:
        logger.warning("Unable to persist TUI device user ID at %s: %s", path, exc)
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Unable to remove temporary TUI identity file at %s", temp_path)
