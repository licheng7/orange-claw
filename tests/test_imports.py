def test_packages_import() -> None:
    import orange_agent
    import orange_common
    import orange_gateway
    import orange_tui

    assert orange_common.setup_logging
    assert orange_agent.build_agent
    assert orange_gateway.create_app
    assert orange_tui.OrangeTuiApp
