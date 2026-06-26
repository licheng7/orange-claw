from pathlib import Path

import pytest
from orange_channel.tui.config import (
    TuiChannelConfigError,
    load_tui_channel_config,
)
from orange_channel.tui.config import (
    default_config_path as default_tui_config_path,
)
from orange_channel.web_ui.config import (
    WebUiChannelConfig,
    WebUiChannelConfigError,
    load_web_ui_channel_config,
)
from orange_channel.web_ui.config import (
    default_config_path as default_web_ui_config_path,
)


def test_default_tui_channel_config_path_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify TUI channel config discovery uses the dedicated template."""

    module_file = tmp_path / "orange-channel" / "src" / "orange_channel" / "tui" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    template_path = tmp_path / "config" / "templates" / "orange-channel-tui.yaml"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("enabled: true\n", encoding="utf-8")
    monkeypatch.setattr("orange_channel.tui.config.__file__", str(module_file))

    assert default_tui_config_path() == template_path


def test_default_web_ui_channel_config_path_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Web UI channel config discovery uses the dedicated template."""

    module_file = tmp_path / "orange-channel" / "src" / "orange_channel" / "web_ui" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    template_path = tmp_path / "config" / "templates" / "orange-channel-web.yaml"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("enabled: true\n", encoding="utf-8")
    monkeypatch.setattr("orange_channel.web_ui.config.__file__", str(module_file))

    assert default_web_ui_config_path() == template_path


def test_load_tui_channel_config_reads_yaml_and_overrides(tmp_path: Path) -> None:
    """Verify TUI channel YAML is loaded and CLI values take precedence."""

    config_path = tmp_path / "orange-channel-tui.yaml"
    config_path.write_text(
        """
gateway_url: "http://gateway.test"
gateway_retry_attempts: 7
gateway_retry_interval_seconds: 1.5
default_user_id: "user-1"
logging:
  log_dir: "log"
""",
        encoding="utf-8",
    )

    config = load_tui_channel_config(
        config_path,
    )

    assert str(config.gateway_url) == "http://gateway.test/"
    assert config.gateway_retry_attempts == 7
    assert config.gateway_retry_interval_seconds == 1.5
    assert config.default_user_id == "user-1"


def test_load_tui_channel_config_rejects_unrelated_top_level_keys(tmp_path: Path) -> None:
    """Verify TUI config keeps only channel settings plus logging."""

    config_path = tmp_path / "orange-channel-tui.yaml"
    config_path.write_text(
        """
enabled: true
gateway_url: "http://gateway.test"
agent_url: "http://agent.test"
""",
        encoding="utf-8",
    )

    with pytest.raises(TuiChannelConfigError, match="agent_url"):
        load_tui_channel_config(config_path)


def test_load_web_ui_channel_config_reads_yaml(tmp_path: Path) -> None:
    """Verify Web UI channel YAML is loaded independently."""

    config_path = tmp_path / "orange-channel-web.yaml"
    config_path.write_text(
        """
host: "0.0.0.0"
port: 3100
gateway_url: "http://gateway-web.test"
default_tenant_id: "tenant-1"
default_user_id: "web-user"
default_session_id: "session-1"
auto_generate_user_id: false
page_title: "Orange Web"
logging:
  log_dir: "log"
""",
        encoding="utf-8",
    )

    config = load_web_ui_channel_config(config_path)

    assert config.host == "0.0.0.0"
    assert config.port == 3100
    assert str(config.gateway_url) == "http://gateway-web.test/"
    assert config.page_title == "Orange Web"
    assert config.auto_generate_user_id is False


def test_web_ui_channel_config_auto_generate_user_id_defaults_true() -> None:
    """Verify the device-id auto-generation toggle defaults on."""

    config = WebUiChannelConfig()

    assert config.auto_generate_user_id is True


def test_load_web_ui_channel_config_rejects_unrelated_top_level_keys(tmp_path: Path) -> None:
    """Verify Web UI config rejects non-channel top-level fields."""

    config_path = tmp_path / "orange-channel-web.yaml"
    config_path.write_text(
        """
enabled: true
gateway_url: "http://gateway-web.test"
agent_url: "http://agent.test"
""",
        encoding="utf-8",
    )

    with pytest.raises(WebUiChannelConfigError, match="agent_url"):
        load_web_ui_channel_config(config_path)


@pytest.mark.parametrize(
    ("body", "field", "loader"),
    [
        ("gateway_retry_attempts: 0", "gateway_retry_attempts", load_tui_channel_config),
        ("port: 70000", "port", load_web_ui_channel_config),
    ],
)
def test_channel_configs_reject_invalid_fields(
    tmp_path: Path,
    body: str,
    field: str,
    loader,
) -> None:
    """Verify invalid channel YAML is rejected before startup."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text(body, encoding="utf-8")

    if loader is load_tui_channel_config:
        error_type = TuiChannelConfigError
    else:
        error_type = WebUiChannelConfigError

    with pytest.raises(error_type, match=field):
        loader(config_path)
