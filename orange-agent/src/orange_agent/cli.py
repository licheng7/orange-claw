"""Command line interface for the agent package."""

import argparse
from pathlib import Path

from orange_common import setup_logging

from orange_agent.agent import build_agent
from orange_agent.config import load_agent_config, load_graph_config
from orange_agent.service import create_app


def _format_model(config_model: str, reasoning_effort: str | None) -> str:
    if reasoning_effort is None:
        return config_model
    return f"{config_model} reasoning_effort={reasoning_effort}"


def run(
    model: str | None = None,
    provider: str = "bailian",
    config_path: str | None = None,
    graph_config_path: str | None = None,
    check: bool = False,
    build_runtime: bool = False,
    host: str = "127.0.0.1",
    port: int = 8081,
) -> None:
    """Create the agent or start its HTTP service with the selected provider."""

    logger = setup_logging("orange-agent", config_path=config_path)

    config = load_agent_config(path=config_path, provider_name=provider)
    graph_config = load_graph_config(path=graph_config_path)
    if model is not None:
        config = config.model_copy(update={"model": model})

    if check:
        logger.info("Orange agent configuration ready")
        model_label = _format_model(config.model, config.reasoning_effort)
        print(
            "Orange agent configuration ready "
            f"(provider={config.provider_name}, model={model_label})."
        )
        return

    if build_runtime:
        agent = build_agent(config, graph_config=graph_config)
        logger.info("Orange agent runtime ready")
        model_label = _format_model(agent.config.model, agent.config.reasoning_effort)
        print(
            "Orange agent runtime ready "
            f"(provider={agent.config.provider_name}, model={model_label})."
        )
        return

    logger.info(
        "Starting Orange Agent service on %s:%s with provider=%s model=%s reasoning_effort=%s",
        host,
        port,
        config.provider_name,
        config.model,
        config.reasoning_effort,
    )
    try:
        import uvicorn
    except ImportError as exc:
        logger.exception("uvicorn is required to run the orange-agent service")
        raise RuntimeError("uvicorn is required to run the orange-agent service.") from exc

    uvicorn.run(create_app(config, graph_config=graph_config), host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Orange Agent skeleton CLI.")
    parser.add_argument("--model", default=None, help="Override the configured model identifier.")
    parser.add_argument(
        "--provider",
        default="bailian",
        help="Provider key under api_keys in config/orange-agent.yaml.",
    )
    parser.add_argument(
        "--config",
        default=None,
        type=Path,
        help="Path to orange-agent.yaml. Defaults to the repository config.",
    )
    parser.add_argument(
        "--graph-config",
        default=None,
        type=Path,
        help="Path to graph settings. Defaults to the repository orange-agent.yaml.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate agent configuration and exit without starting the service.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind in service mode.",
    )
    parser.add_argument("--port", default=8081, type=int, help="Port to bind in service mode.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Build the runtime and exit without starting the service.",
    )
    args = parser.parse_args(argv)

    run(
        model=args.model,
        provider=args.provider,
        config_path=args.config,
        graph_config_path=args.graph_config,
        check=args.check,
        build_runtime=args.run,
        host=args.host,
        port=args.port,
    )
