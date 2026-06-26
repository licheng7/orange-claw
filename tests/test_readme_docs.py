from pathlib import Path


def test_readme_documents_deployment_config_architecture_and_evals() -> None:
    """Verify README keeps deployment, config, architecture, and eval guidance visible."""

    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert "## 快速开始" in text
    assert "orange-agent --config config/orange-agent.yaml --check" in text
    assert "orange-gateway serve" in text
    assert "orange-channel web-ui start" in text
    assert "config/orange-gateway-sw.yaml" in text
    assert text.count("config/orange-channel-tui.yaml") >= 2
    assert "config/orange-channel-web.yaml" in text
    assert "orange-gateway-sw --worker-id worker-1" in text
    assert "orange-agent-post-turn-worker" in text
    assert "## 配置文件使用指南" in text
    assert "agent.subagents" in text
    assert "gateway.evals" in text
    assert "## 架构" in text
    assert "flowchart LR" in text
    assert "## Gateway 评测" in text
    assert "evals/smoke.jsonl" in text
    assert "## 最近实现的新功能" in text
    assert "general-purpose" in text
    assert "自定义 SubAgent registry" in text
