from pathlib import Path

import pytest
from orange_gateway.config import GatewayConfigError, load_gateway_config


def test_load_gateway_config_reads_gateway_settings(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  agent_wait_heartbeat_seconds: 3
  mongodb:
    host: "mongo.test"
    port: 27018
    username: ""
    password: ""
    auth_source: "admin"
    database: "orange_test"
    users_collection: "users"
    sessions_collection: "sessions"
    inputs_collection: "inputs"
    scheduled_tasks_collection: "tasks"
    scheduled_task_runs_collection: "runs"
  scheduler:
    shard_count: 64
    poll_interval_seconds: 2
    lease_seconds: 15
    batch_size: 5
    default_max_lifetime_days: 30
    zookeeper:
      hosts: "zk.test:2181"
      namespace: "/orange/test/scheduler"
""",
        encoding="utf-8",
    )

    config = load_gateway_config(config_path)

    assert str(config.agent_url) == "http://agent.test/"
    assert config.agent_wait_heartbeat_seconds == 3
    assert config.mongodb.host == "mongo.test"
    assert config.mongodb.port == 27018
    assert config.mongodb.username is None
    assert config.mongodb.password is None
    assert config.mongodb.database == "orange_test"
    assert config.mongodb.users_collection == "users"
    assert config.mongodb.sessions_collection == "sessions"
    assert config.mongodb.inputs_collection == "inputs"
    assert config.mongodb.scheduled_tasks_collection == "tasks"
    assert config.mongodb.scheduled_task_runs_collection == "runs"
    assert config.scheduler.shard_count == 64
    assert config.scheduler.poll_interval_seconds == 2
    assert config.scheduler.lease_seconds == 15
    assert config.scheduler.batch_size == 5
    assert config.scheduler.default_max_lifetime_days == 30
    assert config.scheduler.zookeeper.hosts == "zk.test:2181"
    assert config.scheduler.zookeeper.namespace == "/orange/test/scheduler"


def test_load_gateway_config_applies_agent_url_override(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
""",
        encoding="utf-8",
    )

    config = load_gateway_config(config_path, agent_url="http://override.test")

    assert str(config.agent_url) == "http://override.test/"


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ("mongodb:\n    host: ''", "host"),
        ("mongodb:\n    port: 70000", "port"),
        ("mongodb:\n    database: ''", "database"),
        ("mongodb:\n    users_collection: ''", "users_collection"),
        ("mongodb:\n    sessions_collection: ''", "sessions_collection"),
        ("mongodb:\n    inputs_collection: ''", "inputs_collection"),
        ("mongodb:\n    scheduled_tasks_collection: ''", "scheduled_tasks_collection"),
        (
            "mongodb:\n    scheduled_task_runs_collection: ''",
            "scheduled_task_runs_collection",
        ),
        ("agent_wait_heartbeat_seconds: 0", "agent_wait_heartbeat_seconds"),
        ("scheduler:\n    shard_count: 0", "shard_count"),
        ("scheduler:\n    poll_interval_seconds: 0", "poll_interval_seconds"),
        ("scheduler:\n    lease_seconds: 0", "lease_seconds"),
        ("scheduler:\n    batch_size: 0", "batch_size"),
        ("scheduler:\n    default_max_lifetime_days: 0", "default_max_lifetime_days"),
        ("scheduler:\n    zookeeper:\n      hosts: ''", "hosts"),
        ("scheduler:\n    zookeeper:\n      namespace: ''", "namespace"),
    ],
)
def test_load_gateway_config_rejects_invalid_fields(
    tmp_path: Path,
    body: str,
    field: str,
) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        f"""
gateway:
  agent_url: "http://agent.test"
  {body}
""",
        encoding="utf-8",
    )

    with pytest.raises(GatewayConfigError, match=field):
        load_gateway_config(config_path)
