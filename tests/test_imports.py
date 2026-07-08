from importlib import import_module
from pathlib import Path

from setuptools import find_packages


def test_packages_import() -> None:
    import orange_agent
    import orange_channel.tui
    import orange_common
    import orange_gateway

    assert orange_common.setup_logging
    assert orange_common.BackgroundTaskManager
    assert orange_common.KafkaAgentCompletionMiddleware
    assert orange_agent.build_agent
    assert orange_gateway.create_app
    assert orange_channel.tui.OrangeTuiApp


def test_setuptools_package_discovery_covers_all_source_packages() -> None:
    """Verify every import package with __init__.py is covered by package discovery."""

    repo_root = Path(__file__).resolve().parents[1]
    source_roots = [
        repo_root / "orange-agent" / "src",
        repo_root / "orange-channel" / "src",
        repo_root / "orange-common" / "src",
        repo_root / "orange-gateway" / "src",
    ]
    discovered = {
        package
        for source_root in source_roots
        for package in find_packages(where=str(source_root))
        if package.startswith(
            ("orange_agent", "orange_channel", "orange_common", "orange_gateway")
        )
    }
    actual = {
        ".".join(init_file.relative_to(source_root).with_suffix("").parts[:-1])
        for source_root in source_roots
        for init_file in source_root.rglob("__init__.py")
    }

    assert actual <= discovered
    for package in sorted(actual):
        import_module(package)
