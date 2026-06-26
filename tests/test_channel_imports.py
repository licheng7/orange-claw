def test_channel_packages_import_cleanly() -> None:
    """Verify the new orange_channel package exports the expected entry modules."""

    import orange_channel
    import orange_channel.cli
    import orange_channel.config
    import orange_channel.scripts
    import orange_channel.tui.app
    import orange_channel.web_ui.app

    assert orange_channel.__doc__ is not None
    assert orange_channel.cli is not None
    assert orange_channel.config is not None
    assert orange_channel.scripts is not None
    assert orange_channel.tui.app is not None
    assert orange_channel.web_ui.app is not None
