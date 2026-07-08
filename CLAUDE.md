# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Orange Claw 2 is a locally-runnable, separately-deployable AI assistant system, structured as a Python monorepo (requires Python 3.11+). Four installable packages share one root `pyproject.toml`:

- `orange-agent/src/orange_agent/` — DeepAgents/LangGraph runtime, tools, memory, user workspace, sandbox.
- `orange-gateway/src/orange_gateway/` — FastAPI gateway: session entry, audit, attachments, WebSocket/SSE, evals, heartbeat, scheduled-task APIs, plus background workers.
- `orange-channel/src/orange_channel/` — unified Channel package hosting the TUI (`orange_channel.tui`) and browser Web UI (`orange_channel.web_ui`).
- `orange-common/src/orange_common/` — shared logging/runtime helpers.

**Naming convention:** directory names use hyphens; Python import package names use underscores (e.g. dir `orange-agent` → package `orange_agent`).

## Commands

```sh
# Install (editable, with dev tools)
python -m pip install -e ".[dev]"

# Test + lint (run both before considering work done)
python -m pytest
python -m ruff check .

# Single test file / single test
python -m pytest tests/test_gateway.py
python -m pytest tests/test_gateway.py::test_name
```

Ruff is the linter (line-length 100, rules `E,F,I,UP,B`). When lint/format rules change, update `pyproject.toml` in the same change.

### Running services locally

```sh
orange-agent --config config/orange-agent.yaml --check          # validate config only
orange-agent --config config/orange-agent.yaml --run            # build runtime, no HTTP
orange-agent --config config/orange-agent.yaml --host 127.0.0.1 --port 8081   # default 127.0.0.1:8081
orange-agent --provider <name> ...                              # switch api_keys provider (default: bailian)

orange-gateway serve --host 127.0.0.1 --port 8080 --agent-url http://127.0.0.1:8081  # default :8080
orange-channel tui start --gateway-url http://127.0.0.1:8080
orange-channel web-ui start --gateway-url http://127.0.0.1:8080  # default :3000; `web-ui stop` to stop
```

Background workers (must run as long-lived processes; API processes only create records):

```sh
orange-gateway-sw --worker-id worker-1            # scheduled-task worker (alias: gateway-scheduler-worker)
gateway-conversation-worker --worker-id conv-1    # optional Kafka conversation orchestration
orange-agent-post-turn-worker                     # durable post-turn memory jobs
```

All entry points are defined under `[project.scripts]` in `pyproject.toml`.

## Configuration

Config drives almost all behavior. At runtime, services prefer local `config/<name>.yaml`, falling back to `config/templates/<name>.yaml`. Only templates are committed to git (`.gitignore` ignores `config/*` except `config/templates/`). Copy a template to `config/<name>.yaml` and edit secrets/addresses for local work.

Key files: `orange-agent.yaml`, `orange-gateway.yaml`, `orange-gateway-sw.yaml`, `orange-channel-tui.yaml`, `orange-channel-web.yaml`. The Agent's YAML doubles as the LangGraph source of truth (`load_graph_config` reads `orange-agent.yaml`).

**Required when adding/changing a config field:** update the comment next to that field in the template YAML, documenting its purpose, accepted values, and what an empty/`null` value does. This is a hard project rule.

Config dataclasses live in `orange_agent/config.py` (~1500 lines — the canonical schema) and `orange_gateway/config.py` / `scheduler_config.py`.

## Architecture

### Request flow

TUI/Web UI/channel → **Gateway** (validates user/session/attachments, writes audit) → **Agent** SSE (`/v1/chat/stream`) → outer LangGraph → DeepAgents → OpenAI-compatible models. Gateway forwards delta/trace/ask/done/error/canceled back to the client.

### Agent outer graph

Built in `orange_agent/graph/runtime.py::build_orange_graph_runtime` (nodes live under `orange_agent/graph/nodes/<node>/`). `compliance_review` runs first, then `user_resident_memory` loads always-resident user memory (the mandatory `config/ORANGE-AGENT.md` system constraints, via `agent.memory.source_path`, plus the resident long-term Mongo documents: identity, preferences, recent interests, explicit memories, and long-term rules) into graph state, then `memory_route_gate` classifies a route mode and decides which optional memory-flow nodes execute (and in what order) via conditional edges:

```
compliance_review → user_resident_memory → memory_route_gate
  → [ attachment_parse → short_term_memory_load → long_term_memory_load
      → query_rewrite → intent_split → intent_memory_recall ]
  → message_context_compose → deepagents → END
```

`user_resident_memory` runs **unconditionally before the route gate** (no LLM, cached file read) so the mandatory constraints reach every turn regardless of route mode; `message_context_compose` injects them as the highest-priority system message (read from the `system_constraints` state key, never trimmed). The bracketed nodes are conditional on the route mode (see `_route_execution_nodes`): `full_recall` runs them all; `rewrite_only` runs only `short_term_memory_load` + `query_rewrite`; `fast_path` runs only `short_term_memory_load` (recent-turn context is near-free and indispensable) and skips the expensive recall nodes (`long_term_memory_load`, `query_rewrite`, `intent_split`, `intent_memory_recall`); `clarify` skips all and may branch to `clarification_interrupt`. **`attachment_parse` runs only when the turn carries an attachment** (it is always included in `full_recall`, and added to other modes only if an attachment is present) — note this means `memory_route_gate` runs *before* `attachment_parse`, not after.

`compliance_review` can branch to `blocked_response`; clarification can branch to `clarification_interrupt`. **Disabled/skipped nodes return empty/fallback results but the graph topology stays stable** — keep this invariant when editing nodes. `build_agent` in `agent.py` assembles the chat model, tools, middleware, and SubAgents, then hands off to the graph runtime.

### Inside DeepAgents

`agent.py` registers tools (`_build_tools`), middleware (`_build_middleware`), and SubAgents based on config. Tools include document read/write/edit, web search/extract, memory inspection/search, scheduled-task creation, a QuickJS interpreter, and a per-user `execute` sandbox. SubAgents: built-in `general-purpose` plus custom registry (`subagents.py`). Skills are loaded from a configured skill-source directory (`skill/`, gitignored).

### Memory system

Layered, mostly under `orange_agent/`: Redis short-term queue + checkpoints (`redis_checkpoint.py`, `short_term_memory.py`), MongoDB long-term (`long_term_memory.py`), recent profile (`recent_profile_memory.py`), experience/lessons (`experience/`), predictions (`memory_prediction.py`), and Milvus vector recall (`memory_search.py`). After a successful turn, short-term memory is written and **post-turn jobs** (`post_turn_jobs.py`) are queued for the post-turn worker to do compression, long-term write, profile, experience, and prediction processing.

### Gateway internals

FastAPI app is created by `orange_gateway/api/factory.py::create_app` (`app.py` is a compatibility re-export shim — `app = create_app()`). Subsystems: `scheduling/` (worker, store, coordinator with ZooKeeper sharding, recurrence, executor), `heartbeat/`, `sessions/`, `session_mailbox/` (Redis online-session delivery), `channel/` (Kafka ingress/egress adapters), `maintenance/` (system inspection tasks), `onboarding/`, `evals.py`.

### External dependencies (degrade or disable if absent)

MongoDB (sessions/audit/eval/tasks/memory), Redis (checkpoint/short-term/cancel-bus/mailbox/scheduler notify), Milvus (vector recall), ZooKeeper (scheduler sharding), Kafka (optional conversation worker), OpenAI-compatible model service (chat/multimodal/moderation/embedding).

## Evals

JSONL datasets, one single-turn case per line; smoke set at `evals/smoke.jsonl`. `expected` supports deterministic rules `contains_any`/`contains_all`/`not_contains_any`/`regex_any`; optional `rubric` runs an LLM judge only when `eval_judge` is configured. Upload via `POST /v1/evals/datasets`. See README "Gateway 评测" for the full field reference.

## Project conventions (from AGENTS.md)

- **Method documentation is required.** When adding/changing a Python function or method, add/update a concise docstring covering its responsibility, important side effects, and any non-obvious validation or fallback behavior.
- **Encapsulation:** each method does one thing; favor small, reviewable modules.
- **Custom tools** go in their own folder, one tool per class file.
- **Change log:** for each code-change session, add a new file under `change-log/` named `change-log-YYYY-MM-DD-HH-MM-SS`, written in Chinese, describing what changed.
- Tests use pytest, named `test_<feature>.py`, asserting public behavior; include regression coverage when fixing bugs. Tests mirror the package/behavior being covered and share fakes via `tests/agent_fakes.py`. Note: there is no `conftest.py`; `pyproject.toml` sets `pythonpath` to the four `src` dirs.
- Commit messages: imperative mood with clear scope (e.g. `Add parser tests`). Much of AGENTS.md / README.md is written in Chinese — match the surrounding language when editing docs.
