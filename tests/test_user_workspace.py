from pathlib import Path

import pytest
from orange_agent.workspace import UserWorkspaceError, UserWorkspaceManager


def test_workspace_for_creates_user_directory_under_shared_root(tmp_path: Path) -> None:
    """Create and reuse a user workspace at `<root>/<user_id>`."""

    manager = UserWorkspaceManager(tmp_path)

    workspace = manager.workspace_for("user-1")
    reused = manager.workspace_for("user-1")

    assert workspace == tmp_path.resolve() / "user-1"
    assert workspace.is_dir()
    assert reused == workspace


def test_root_for_returns_user_workspace_without_creating_it(tmp_path: Path) -> None:
    """Return the per-user workspace boundary without creating the directory."""

    manager = UserWorkspaceManager(tmp_path)

    root = manager.root_for("user-1")

    assert root == tmp_path.resolve() / "user-1"
    assert not root.exists()


@pytest.mark.parametrize(
    "user_id",
    [
        "",
        " ",
        " user",
        "user ",
        "../x",
        "a/b",
        r"a\b",
        ".",
        "..",
        "x" * 129,
        "line\nbreak",
    ],
)
def test_workspace_for_rejects_unsafe_user_ids(tmp_path: Path, user_id: str) -> None:
    """Reject user IDs that could escape or alias the shared workspace root."""

    manager = UserWorkspaceManager(tmp_path)

    with pytest.raises(UserWorkspaceError):
        manager.workspace_for(user_id)


def test_workspace_for_rejects_existing_user_file(tmp_path: Path) -> None:
    """Reject an existing non-directory path for the requested user ID."""

    (tmp_path / "user-1").write_text("not a directory", encoding="utf-8")
    manager = UserWorkspaceManager(tmp_path)

    with pytest.raises(UserWorkspaceError):
        manager.workspace_for("user-1")


def test_workspace_for_rejects_user_directory_symlink_escape(tmp_path: Path) -> None:
    """Reject a user workspace symlink instead of following it outside the root."""

    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    try:
        (tmp_path / "user-1").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    manager = UserWorkspaceManager(tmp_path)

    with pytest.raises(UserWorkspaceError):
        manager.workspace_for("user-1")


def test_root_for_rejects_existing_user_file(tmp_path: Path) -> None:
    """Reject a non-directory path before using it as a user workspace boundary."""

    (tmp_path / "user-1").write_text("not a directory", encoding="utf-8")
    manager = UserWorkspaceManager(tmp_path)

    with pytest.raises(UserWorkspaceError):
        manager.root_for("user-1")
