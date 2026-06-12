import asyncio
import json
from typing import Any

from orange_agent.config import AgentConfig
from orange_agent.short_term_memory import CHAR_TRUNCATION_MARKER, ShortTermTurn
from orange_agent.short_term_turn_compactor import (
    SHORT_TERM_TRUNCATION_MARKER,
    ShortTermTurnCompactor,
)


class FakeJSONChatModel:
    """Fake memory chat model that returns queued raw JSON-compatible responses."""

    def __init__(self, responses: list[Any]) -> None:
        """Store queued responses and capture prompts for later assertions."""

        self.responses = responses
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> Any:
        """Return the next fake response for an OpenAI-compatible JSON invocation."""

        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _config(**short_term_overrides: Any) -> AgentConfig:
    """Build an agent config with focused short-term memory overrides."""

    short_term = {
        "enabled": True,
        "single_turn_token_limit": 100,
        "tool_output_line_limit": 10,
        "tool_output_char_limit": 120,
        **short_term_overrides,
    }
    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"short_term": short_term},
    )


def _turn(
    *,
    user_message: str = "hello",
    agent_message: str = "answer",
    tool_output: str = "",
) -> ShortTermTurn:
    """Build a deterministic short-term turn for compactor assertions."""

    tool_calls = []
    if tool_output:
        tool_calls = [{"name": "lookup", "input": '{"query":"orange"}', "output": tool_output}]
    return ShortTermTurn(
        turn_id="turn-1",
        session_id="session-1",
        user_id="user-1",
        user_message=user_message,
        agent_message=agent_message,
        tool_calls=tool_calls,
        source="test",
        created_at="2026-01-01T00:00:00+00:00",
    )


def test_turn_compactor_keeps_small_turn_without_llm() -> None:
    chat_model = FakeJSONChatModel([])
    compactor = ShortTermTurnCompactor(config=_config(), chat_model=chat_model)
    turn = _turn(user_message="remember pytest", agent_message="I will use pytest.")

    result = asyncio.run(compactor.compact_for_queue(turn))

    assert result.turn == turn
    assert result.stage == "none"
    assert not result.used_llm
    assert not result.used_fallback
    assert chat_model.prompts == []


def test_turn_compactor_shrinks_tool_outputs_before_llm() -> None:
    chat_model = FakeJSONChatModel([])
    compactor = ShortTermTurnCompactor(
        config=_config(single_turn_token_limit=80, tool_output_char_limit=40),
        chat_model=chat_model,
    )
    turn = _turn(tool_output="tool-result-" + ("x" * 400))

    result = asyncio.run(compactor.compact_for_queue(turn))

    assert result.stage == "tool_outputs"
    assert not result.used_llm
    assert CHAR_TRUNCATION_MARKER in result.turn.tool_calls[0]["output"]
    assert result.final_tokens <= 80
    assert chat_model.prompts == []


def test_turn_compactor_uses_llm_when_tool_compaction_still_exceeds_limit() -> None:
    chat_model = FakeJSONChatModel(
        [
            json.dumps(
                {
                    "user_message": "User asked to inspect a large log.",
                    "agent_message": "Assistant found the root cause and next step.",
                    "tool_calls": [
                        {
                            "name": "lookup",
                            "input": '{"query":"orange"}',
                            "output": "Log summary: timeout caused the failure.",
                        }
                    ],
                }
            )
        ]
    )
    compactor = ShortTermTurnCompactor(
        config=_config(single_turn_token_limit=80, tool_output_char_limit=120),
        chat_model=chat_model,
    )
    turn = _turn(
        user_message="please inspect " + ("u" * 300),
        agent_message="analysis " + ("a" * 300),
        tool_output="tool " + ("x" * 300),
    )

    result = asyncio.run(compactor.compact_for_queue(turn))

    assert result.stage == "llm"
    assert result.used_llm
    assert not result.used_fallback
    assert result.turn.user_message == "User asked to inspect a large log."
    assert result.turn.tool_calls[0]["output"] == "Log summary: timeout caused the failure."
    assert result.final_tokens <= 80
    assert len(chat_model.prompts) == 1


def test_turn_compactor_falls_back_when_llm_returns_oversized_turn() -> None:
    chat_model = FakeJSONChatModel(
        [
            json.dumps(
                {
                    "user_message": "u" * 300,
                    "agent_message": "a" * 300,
                    "tool_calls": [],
                }
            )
        ]
    )
    compactor = ShortTermTurnCompactor(
        config=_config(single_turn_token_limit=60),
        chat_model=chat_model,
    )
    turn = _turn(user_message="u" * 500, agent_message="a" * 500)

    result = asyncio.run(compactor.compact_for_queue(turn))

    assert result.stage == "fallback_after_llm"
    assert result.used_llm
    assert result.used_fallback
    assert SHORT_TERM_TRUNCATION_MARKER in (
        result.turn.user_message + result.turn.agent_message
    )
    assert result.final_tokens <= 60


def test_turn_compactor_falls_back_when_llm_fails() -> None:
    chat_model = FakeJSONChatModel([RuntimeError("model unavailable")])
    compactor = ShortTermTurnCompactor(
        config=_config(single_turn_token_limit=60),
        chat_model=chat_model,
    )
    turn = _turn(user_message="u" * 500, agent_message="a" * 500)

    result = asyncio.run(compactor.compact_for_queue(turn))

    assert result.stage == "fallback"
    assert not result.used_llm
    assert result.used_fallback
    assert SHORT_TERM_TRUNCATION_MARKER in (
        result.turn.user_message + result.turn.agent_message
    )
    assert result.final_tokens <= 60


def test_turn_compactor_directly_llm_compacts_text_only_turn() -> None:
    chat_model = FakeJSONChatModel(
        [
            json.dumps(
                {
                    "user_message": "User wants a concise project summary.",
                    "agent_message": "Assistant summarized the project status.",
                    "tool_calls": [],
                }
            )
        ]
    )
    compactor = ShortTermTurnCompactor(
        config=_config(single_turn_token_limit=50),
        chat_model=chat_model,
    )
    turn = _turn(user_message="u" * 400, agent_message="a" * 400)

    result = asyncio.run(compactor.compact_for_queue(turn))

    assert result.stage == "llm"
    assert result.used_llm
    assert result.turn.tool_calls == []
    assert result.final_tokens <= 50
