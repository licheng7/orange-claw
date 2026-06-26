import json
import re
from pathlib import Path

import pytest
from orange_channel.tui import user_identity


def _identity_path(tmp_path: Path) -> Path:
    """Return a test-local identity file path."""

    return tmp_path / "config" / "orange-claw2" / "tui-user.json"


def test_load_or_create_device_user_id_creates_persisted_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify first use creates the device user ID JSON file."""

    path = _identity_path(tmp_path)
    monkeypatch.setattr(user_identity, "device_user_id_path", lambda: path)

    user_id = user_identity.load_or_create_device_user_id()

    assert re.fullmatch(r"device-[0-9a-f]{32}", user_id)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "version": 1,
        "user_id": user_id,
    }


def test_load_or_create_device_user_id_reuses_existing_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify later calls reuse a valid persisted device user ID."""

    path = _identity_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"version": 1, "user_id": "device-11111111111111111111111111111111"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(user_identity, "device_user_id_path", lambda: path)

    assert (
        user_identity.load_or_create_device_user_id()
        == "device-11111111111111111111111111111111"
    )


@pytest.mark.parametrize(
    "body",
    [
        "",
        "{not-json",
        json.dumps({"version": 1, "user_id": "user-1"}),
        json.dumps({"version": 1, "user_id": "device-XYZ"}),
        json.dumps({"version": 1}),
    ],
)
def test_load_or_create_device_user_id_recovers_invalid_identity(
    body: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify missing, damaged, or invalid identity data is replaced."""

    path = _identity_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")
    monkeypatch.setattr(user_identity, "device_user_id_path", lambda: path)

    user_id = user_identity.load_or_create_device_user_id()

    assert re.fullmatch(r"device-[0-9a-f]{32}", user_id)
    assert json.loads(path.read_text(encoding="utf-8"))["user_id"] == user_id


def test_load_or_create_device_user_id_returns_memory_identity_when_write_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify write failures do not prevent the TUI from getting a runtime ID."""

    blocked_parent = tmp_path / "blocked-parent"
    blocked_parent.write_text("not a directory", encoding="utf-8")
    path = blocked_parent / "tui-user.json"
    monkeypatch.setattr(user_identity, "device_user_id_path", lambda: path)

    user_id = user_identity.load_or_create_device_user_id()

    assert re.fullmatch(r"device-[0-9a-f]{32}", user_id)
    assert "Unable to persist TUI device user ID" in caplog.text


def test_device_user_id_path_uses_platform_config_locations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify platform-specific identity file locations."""

    monkeypatch.setattr(user_identity.sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert user_identity.device_user_id_path() == (
        tmp_path / "Library" / "Application Support" / "orange-claw2" / "tui-user.json"
    )

    monkeypatch.setattr(user_identity.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    assert user_identity.device_user_id_path() == (
        tmp_path / "roaming" / "Orange Claw 2" / "tui-user.json"
    )

    monkeypatch.setattr(user_identity.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert user_identity.device_user_id_path() == (
        tmp_path / "xdg" / "orange-claw2" / "tui-user.json"
    )
