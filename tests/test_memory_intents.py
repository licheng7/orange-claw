import pytest
from orange_agent.memory_intents import detect_memory_intent


@pytest.mark.parametrize(
    "message",
    [
        "你叫什么名字啊？",
        "你叫什么名字",
        "你叫啥",
        "你叫什么",
        "你是谁？",
        "叫我什么名字？",
        "你应该怎么称呼我？",
    ],
)
def test_detect_memory_intent_ignores_identity_questions(message: str) -> None:
    """Identity questions should go through the model, not local template replies."""

    intent = detect_memory_intent(message)

    assert intent.matched is False
    assert intent.value == ""


@pytest.mark.parametrize(
    ("message", "intent_type", "value"),
    [
        (
            "以后你就叫可爱的橘橘橘",
            "assistant_alias",
            "可爱的橘橘橘",
        ),
        (
            "你以后就叫小橘子",
            "assistant_alias",
            "小橘子",
        ),
        (
            "以后叫我大橙子爸爸",
            "user_call_name",
            "大橙子爸爸",
        ),
    ],
)
def test_detect_memory_intent_keeps_explicit_name_commands(
    message: str,
    intent_type: str,
    value: str,
) -> None:
    """Explicit alias/call-name commands remain available for post-turn memory routing."""

    intent = detect_memory_intent(message)

    assert intent.matched is True
    assert intent.intent_type == intent_type
    assert intent.value == value
    assert intent.text
