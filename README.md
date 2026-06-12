# Orange Claw 2

Orange Claw 2 is a Python monorepo skeleton for an Orange Agent system. It starts with
three installable modules and enough runnable surface area to support early iteration.

## Modules

- `orange-agent/`: DeepAgents-facing agent package. Exposes configuration models,
  the real model runtime, and the `orange-agent` CLI.
- `orange-gateway/`: FastAPI gateway package. Exposes `create_app()`, health and
  capabilities endpoints, and the `orange-gateway` CLI.
- `orange-tui/`: Textual client package. Exposes `OrangeTuiApp` and the `orange-tui`
  CLI.

Directory names use hyphens for repo readability. Python import packages use
underscores: `orange_agent`, `orange_gateway`, and `orange_tui`.

## Setup

Create an environment with Python 3.11 or newer, then install the project in editable
mode:

```sh
python -m pip install -e ".[dev]"
```

## Run

Start the agent service:

```sh
orange-agent
```

Start the gateway:

```sh
orange-gateway --host 127.0.0.1 --port 8080
```

Start the TUI client:

```sh
orange-tui --gateway-url http://127.0.0.1:8080
```

Check the agent configuration without starting the service:

```sh
orange-agent --check
```

## Development

Run tests:

```sh
python -m pytest
```

Run lint checks:

```sh
python -m ruff check .
```
