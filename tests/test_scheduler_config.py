from pathlib import Path

import pytest
from orange_gateway.scheduler_config import SchedulerConfigError, load_scheduler_config


def test_load_scheduler_config_uses_public_defaults(tmp_path: Path) -> None:
    """Verify the dedicated scheduler worker config publishes non-local defaults."""

    config_path = tmp_path / "orange-gateway-sw.yaml"
    config_path.write_text(
        """
logging:
  log_dir: "log"
agent_url: "http://agent.test"
""",
        encoding="utf-8",
    )

    config = load_scheduler_config(config_path)

    assert str(config.agent_url) == "http://agent.test/"
    assert config.mongodb.host == "10.88.7.104"
    assert config.mongodb.username == "orange"
    assert config.mongodb.password is not None
    assert config.mongodb.password.get_secret_value() == "orange123"
    assert config.zookeeper.hosts == "10.88.7.104:2181"
    assert config.notification.redis.host == "10.88.7.104"
    assert config.reaper.enabled is True
    assert config.reaper.interval_seconds == 300.0
    assert config.reaper.orphan_after_seconds == 900.0


def test_load_scheduler_config_rejects_unrelated_top_level_keys(tmp_path: Path) -> None:
    """Verify scheduler worker config ignores logging but rejects foreign keys."""

    config_path = tmp_path / "orange-gateway-sw.yaml"
    config_path.write_text(
        """
agent_url: "http://agent.test"
logging:
  log_dir: "log"
gateway:
  enabled: true
""",
        encoding="utf-8",
    )

    with pytest.raises(SchedulerConfigError, match="gateway"):
        load_scheduler_config(config_path)


def test_load_scheduler_config_rejects_blank_kafka_related_hosts(tmp_path: Path) -> None:
    """Verify scheduler worker config rejects blank host overrides."""

    config_path = tmp_path / "orange-gateway-sw.yaml"
    config_path.write_text(
        """
mongodb:
  host: ""
zookeeper:
  hosts: ""
notification:
  redis:
    host: ""
""",
        encoding="utf-8",
    )

    with pytest.raises(SchedulerConfigError, match="config is invalid"):
        load_scheduler_config(config_path)


def test_load_scheduler_config_rejects_renewal_interval_not_below_lease(tmp_path: Path) -> None:
    """Verify renewal cadence must stay below the lease so the lock never expires mid-execution."""

    config_path = tmp_path / "orange-gateway-sw.yaml"
    config_path.write_text(
        """
lease_seconds: 30
lease_renewal_interval_seconds: 30
""",
        encoding="utf-8",
    )

    with pytest.raises(SchedulerConfigError, match="lease_renewal_interval_seconds"):
        load_scheduler_config(config_path)


def test_load_scheduler_config_allows_renewal_interval_below_lease(tmp_path: Path) -> None:
    """Verify a renewal cadence shorter than the lease is accepted."""

    config_path = tmp_path / "orange-gateway-sw.yaml"
    config_path.write_text(
        """
lease_seconds: 30
lease_renewal_interval_seconds: 10
""",
        encoding="utf-8",
    )

    config = load_scheduler_config(config_path)

    assert config.lease_renewal_interval_seconds == 10
    assert config.lease_seconds == 30
