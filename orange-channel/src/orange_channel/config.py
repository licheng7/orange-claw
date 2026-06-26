"""Compatibility exports for channel client configuration types."""

from orange_channel.tui.config import (
    TuiChannelConfig,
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

default_config_path = default_web_ui_config_path
load_channel_config = load_web_ui_channel_config
ChannelConfigError = WebUiChannelConfigError
TuiConfig = TuiChannelConfig
TuiConfigError = TuiChannelConfigError

__all__ = [
    "ChannelConfigError",
    "TuiChannelConfig",
    "TuiChannelConfigError",
    "TuiConfig",
    "TuiConfigError",
    "WebUiChannelConfig",
    "WebUiChannelConfigError",
    "default_config_path",
    "default_tui_config_path",
    "default_web_ui_config_path",
    "load_channel_config",
    "load_tui_channel_config",
    "load_web_ui_channel_config",
]
