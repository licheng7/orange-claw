from orange_agent.graph.clarification import (
    DEFAULT_CLARIFICATION_OPTIONS,
    FREEFORM_CLARIFICATION_OPTION,
    clarification_interrupt_payload,
    normalize_clarification_request,
)


def test_predictive_clarification_payload_preserves_freeform_option() -> None:
    """Verify public graph asks keep executable predictions plus custom input."""

    request = normalize_clarification_request(
        question="你想让我处理哪个对象？",
        options=["补充对象", "说明目标", "提供上下文"],
        source="query_analysis",
        reason="missing_object",
    )

    payload = clarification_interrupt_payload(request)

    assert payload["kind"] == "choice"
    assert payload["options"] == [
        *DEFAULT_CLARIFICATION_OPTIONS,
        FREEFORM_CLARIFICATION_OPTION,
    ]


def test_predictive_clarification_payload_keeps_model_predictions() -> None:
    """Verify valid model predictions remain selectable without extra text."""

    request = normalize_clarification_request(
        question="你希望我按哪种方向处理？",
        options=["按当前输入做一般回应", "解释这句话可能表达的含义", "结合上下文继续处理"],
        source="memory_route_gate",
        reason="missing_goal",
    )

    payload = clarification_interrupt_payload(request)

    assert payload["options"] == [
        "按当前输入做一般回应",
        "解释这句话可能表达的含义",
        "结合上下文继续处理",
        FREEFORM_CLARIFICATION_OPTION,
    ]


def test_attachment_clarification_payload_does_not_add_freeform_option() -> None:
    """Verify approval-style interrupts keep their explicit action choices only."""

    request = normalize_clarification_request(
        question="是否允许读取远程图片？",
        options=["approve", "reject"],
        source="attachment_parse",
        reason="markdown_remote_images",
    )

    payload = clarification_interrupt_payload(request)

    assert payload["options"] == ["approve", "reject"]
