from orange_agent.config import AgentConfig
from orange_agent.reflection import ReflectionMemory


class FakeMemoryStore:
    def __init__(self) -> None:
        self.evaluations = []
        self.candidates = []

    def record_reflection_evaluation(self, evaluation):  # noqa: ANN001
        self.evaluations.append(evaluation)

    def upsert_reflection_candidate(self, **kwargs):  # noqa: ANN003
        self.candidates.append(kwargs)

    def recent_reflection_candidates(self, *, user_id: str, issue_type: str, limit: int):  # noqa: ANN003
        return []

    def get(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        return None

    def put(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        return None


def _config() -> AgentConfig:
    return AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        memory={"enabled": True},
    )


def test_reflection_memory_gates_user_correction() -> None:
    """Verify explicit user correction enters the reflection pipeline."""

    memory = ReflectionMemory(config=_config(), memory_store=FakeMemoryStore())

    decision = memory.decide(
        {
            "trace_id": "trace-1",
            "turn_id": "turn-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "user_message": "不是这个，你错了。",
            "agent_output": "抱歉，我重新回答。",
            "runtime_events": [],
        }
    )

    assert decision.should_reflect
    assert decision.issue_type == "user_correction"
    assert decision.confidence >= 0.9
