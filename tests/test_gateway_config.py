from pathlib import Path

import pytest
from orange_gateway.config import GatewayConfigError, default_config_path, load_gateway_config


def test_default_gateway_config_path_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Gateway config discovery works when only templates are published."""

    module_file = tmp_path / "orange-gateway" / "src" / "orange_gateway" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    template_path = tmp_path / "config" / "templates" / "orange-gateway.yaml"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("gateway: {}\n", encoding="utf-8")
    monkeypatch.setattr("orange_gateway.config.__file__", str(module_file))

    assert default_config_path() == template_path


def test_default_gateway_config_path_does_not_fall_back_to_legacy_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify gateway defaults ignore the legacy monolithic config template."""

    module_file = tmp_path / "orange-gateway" / "src" / "orange_gateway" / "config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# test module marker\n", encoding="utf-8")
    legacy_template_path = tmp_path / "config" / "templates" / "orange-claw.yaml"
    legacy_template_path.parent.mkdir(parents=True)
    legacy_template_path.write_text("gateway: {}\n", encoding="utf-8")
    monkeypatch.setattr("orange_gateway.config.__file__", str(module_file))

    assert default_config_path() == tmp_path / "config" / "orange-gateway.yaml"


def test_load_gateway_config_uses_scheduler_poll_interval_default(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
""",
        encoding="utf-8",
    )

    config = load_gateway_config(config_path)

    assert config.scheduler.shard_count == 1024
    assert config.scheduler.default_max_lifetime_days == 90
    assert config.scheduler.notification.enabled is False
    assert config.scheduler.notification.redis.host == "10.88.7.104"
    assert config.scheduler.notification.redis.port == 6379
    assert config.scheduler.notification.redis.username is None
    assert config.scheduler.notification.redis.password is None
    assert config.scheduler.notification.redis.db == 0
    assert config.scheduler.notification.redis.channel == "orange-claw:gateway:scheduler-events"
    assert config.conversation.kafka.host == "10.88.7.104"
    assert config.conversation.kafka.port == 9092
    assert config.conversation.kafka.request_timeout_ms == 40_000
    assert config.conversation.kafka.retry_backoff_ms == 500
    assert config.conversation.redis_queue.host == "10.88.7.104"
    assert config.conversation.redis_queue.port == 6379
    assert config.conversation.redis_queue.username is None
    assert config.conversation.redis_queue.password is None
    assert config.conversation.redis_queue.db == 0
    assert config.conversation.redis_queue.max_connections == 50
    assert config.conversation.redis_queue.blocking_max_connections == 100
    assert config.conversation.redis_queue.key_prefix == "orange-claw:gateway:conversation-queue"
    assert config.conversation.redis_queue.queue_max_messages == 10
    assert config.conversation.redis_queue.idle_ttl_seconds == 1800
    assert config.conversation.redis_queue.command_timeout_seconds == 10.0
    assert config.conversation.lease_seconds == 120
    assert config.conversation.lease_renewal_interval_seconds == 30.0
    assert config.conversation.stuck_scan_interval_seconds == 30.0
    assert config.conversation.recovery_batch_size == 20
    assert config.conversation.max_actor_count == 1000
    assert config.conversation.actor_queue_size == 100
    assert config.attachment_workspace_dir == (
        Path(__file__).resolve().parents[1] / "orange_workspace"
    )
    assert config.langchain_web.enabled is True
    assert config.langchain_web.channel_name == "langchain-web"
    assert config.langchain_web.transport == "sse"
    assert config.langchain_web.allowed_origins == ["http://localhost:3000"]
    assert config.langchain_web.ui_submodule_path == "web/agent-chat-ui"
    assert config.langchain_web.default_tenant_id == "default"
    assert config.langchain_web.default_session_id == "default"
    assert config.heartbeat.enabled is True
    assert config.heartbeat.interval_seconds == 1800.0
    assert config.session_mailbox.enabled is False
    assert config.session_mailbox.redis.host == "10.88.7.104"
    assert config.session_mailbox.redis.port == 6379
    assert config.session_mailbox.redis.username is None
    assert config.session_mailbox.redis.password is None
    assert config.session_mailbox.redis.db == 0
    assert config.session_mailbox.redis.max_connections == 50
    assert config.session_mailbox.redis.blocking_max_connections == 100
    assert config.session_mailbox.key_prefix == "orange-claw:gateway:session-mailbox"
    assert config.session_mailbox.queue_max_messages == 100
    assert config.session_mailbox.receive_max_count == 20
    assert config.session_mailbox.receive_max_timeout_seconds == 30.0
    assert config.session_mailbox.owner_ttl_seconds == 60
    assert config.session_mailbox.refresh_interval_seconds == 15.0
    assert config.session_mailbox.refresh_concurrency == 16
    assert config.session_mailbox.receive_max_concurrency == 100
    assert config.session_mailbox.message_max_bytes == 262_144
    assert config.session_mailbox.claim_visibility_timeout_seconds == 300.0
    assert config.session_mailbox.acked_message_retention_seconds == 604_800
    assert config.public_error_message == "服务暂时遇到问题，请稍后重试。"


def test_load_gateway_config_reads_gateway_settings(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  agent_wait_heartbeat_seconds: 3
  attachment_workspace_dir: "custom_uploads"
  langchain_web:
    channel_name: "langchain-web-test"
    transport: "sse"
    allowed_origins:
      - "http://localhost:5173"
    ui_submodule_path: "external/agent-chat-ui"
    default_tenant_id: "tenant-default"
    default_session_id: "session-default"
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
    heartbeat_runs_collection: "heartbeat_runs_test"
    system_tasks_collection: "system_tasks_test"
    system_task_runs_collection: "system_task_runs_test"
    channel_messages_collection: "channel_messages_test"
    conversation_state_collection: "conversation_state_test"
    channel_deliveries_collection: "channel_deliveries_test"
    interrupt_sessions_collection: "interrupt_sessions_test"
  conversation:
    kafka:
      host: "kafka.test"
      port: 19092
      event_topic: "event.test"
      egress_topic: "egress.test"
      consumer_group: "gateway-conversation-test"
      request_timeout_ms: 12345
      retry_backoff_ms: 250
    redis_queue:
      host: "redis.queue.test"
      port: 6381
      username: "redis-user"
      password: "redis-pass"
      db: 3
      max_connections: 7
      blocking_max_connections: 8
      key_prefix: "queue:test"
      queue_max_messages: 12
      idle_ttl_seconds: 60
      command_timeout_seconds: 4
    lease_seconds: 90
    lease_renewal_interval_seconds: 10
    stuck_scan_interval_seconds: 11
    recovery_batch_size: 12
    max_actor_count: 13
    actor_queue_size: 14
  scheduler:
    shard_count: 64
    default_max_lifetime_days: 30
    notification:
      enabled: false
      redis:
        host: "redis.test"
        port: 6380
        username: "redis-user"
        password: "redis-pass"
        db: 2
        channel: "scheduler-events-test"
  session_mailbox:
    enabled: true
    redis:
      host: "redis.test"
      port: 6380
      username: "redis-user"
      password: "redis-pass"
      db: 2
      max_connections: 9
      blocking_max_connections: 10
    key_prefix: "mailbox:test"
    queue_max_messages: 11
    receive_max_count: 7
    receive_max_timeout_seconds: 3
    owner_ttl_seconds: 12
    refresh_interval_seconds: 2
    refresh_concurrency: 4
    receive_max_concurrency: 5
    message_max_bytes: 1234
    claim_visibility_timeout_seconds: 180
    acked_message_retention_seconds: 7200
  public_error_message: "Gateway is temporarily unavailable."
""",
        encoding="utf-8",
    )

    config = load_gateway_config(config_path)

    assert str(config.agent_url) == "http://agent.test/"
    assert config.agent_wait_heartbeat_seconds == 3
    assert config.attachment_workspace_dir == Path(__file__).resolve().parents[1] / "custom_uploads"
    assert config.langchain_web.enabled is True
    assert config.langchain_web.channel_name == "langchain-web-test"
    assert config.langchain_web.transport == "sse"
    assert config.langchain_web.allowed_origins == ["http://localhost:5173"]
    assert config.langchain_web.ui_submodule_path == "external/agent-chat-ui"
    assert config.langchain_web.default_tenant_id == "tenant-default"
    assert config.langchain_web.default_session_id == "session-default"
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
    assert config.mongodb.heartbeat_runs_collection == "heartbeat_runs_test"
    assert config.mongodb.system_tasks_collection == "system_tasks_test"
    assert config.mongodb.system_task_runs_collection == "system_task_runs_test"
    assert config.mongodb.channel_messages_collection == "channel_messages_test"
    assert config.mongodb.conversation_state_collection == "conversation_state_test"
    assert config.mongodb.channel_deliveries_collection == "channel_deliveries_test"
    assert config.mongodb.interrupt_sessions_collection == "interrupt_sessions_test"
    assert config.conversation.kafka.host == "kafka.test"
    assert config.conversation.kafka.port == 19092
    assert config.conversation.kafka.event_topic == "event.test"
    assert config.conversation.kafka.egress_topic == "egress.test"
    assert config.conversation.kafka.consumer_group == "gateway-conversation-test"
    assert config.conversation.kafka.request_timeout_ms == 12345
    assert config.conversation.kafka.retry_backoff_ms == 250
    assert config.conversation.redis_queue.host == "redis.queue.test"
    assert config.conversation.redis_queue.port == 6381
    assert config.conversation.redis_queue.username == "redis-user"
    assert config.conversation.redis_queue.password is not None
    assert config.conversation.redis_queue.password.get_secret_value() == "redis-pass"
    assert config.conversation.redis_queue.db == 3
    assert config.conversation.redis_queue.max_connections == 7
    assert config.conversation.redis_queue.blocking_max_connections == 8
    assert config.conversation.redis_queue.key_prefix == "queue:test"
    assert config.conversation.redis_queue.queue_max_messages == 12
    assert config.conversation.redis_queue.idle_ttl_seconds == 60
    assert config.conversation.redis_queue.command_timeout_seconds == 4
    assert config.conversation.lease_seconds == 90
    assert config.conversation.lease_renewal_interval_seconds == 10
    assert config.conversation.stuck_scan_interval_seconds == 11
    assert config.conversation.recovery_batch_size == 12
    assert config.conversation.max_actor_count == 13
    assert config.conversation.actor_queue_size == 14
    assert config.scheduler.shard_count == 64
    assert config.scheduler.default_max_lifetime_days == 30
    assert config.scheduler.notification.enabled is False
    assert config.scheduler.notification.redis.host == "redis.test"
    assert config.scheduler.notification.redis.port == 6380
    assert config.scheduler.notification.redis.username == "redis-user"
    assert config.scheduler.notification.redis.password is not None
    assert config.scheduler.notification.redis.password.get_secret_value() == "redis-pass"
    assert config.scheduler.notification.redis.db == 2
    assert config.scheduler.notification.redis.channel == "scheduler-events-test"
    assert config.session_mailbox.enabled is True
    assert config.session_mailbox.redis.host == "redis.test"
    assert config.session_mailbox.redis.port == 6380
    assert config.session_mailbox.redis.username == "redis-user"
    assert config.session_mailbox.redis.password is not None
    assert config.session_mailbox.redis.password.get_secret_value() == "redis-pass"
    assert config.session_mailbox.redis.db == 2
    assert config.session_mailbox.redis.max_connections == 9
    assert config.session_mailbox.redis.blocking_max_connections == 10
    assert config.session_mailbox.key_prefix == "mailbox:test"
    assert config.session_mailbox.queue_max_messages == 11
    assert config.session_mailbox.receive_max_count == 7
    assert config.session_mailbox.receive_max_timeout_seconds == 3
    assert config.session_mailbox.owner_ttl_seconds == 12
    assert config.session_mailbox.refresh_interval_seconds == 2
    assert config.session_mailbox.refresh_concurrency == 4
    assert config.session_mailbox.receive_max_concurrency == 5
    assert config.session_mailbox.message_max_bytes == 1234
    assert config.session_mailbox.claim_visibility_timeout_seconds == 180
    assert config.session_mailbox.acked_message_retention_seconds == 7200
    assert config.public_error_message == "Gateway is temporarily unavailable."


def test_load_gateway_config_reads_default_mongo_credentials() -> None:
    """Verify the published Gateway config keeps Mongo authentication enabled."""

    config_path = Path(__file__).resolve().parents[1] / "config" / "orange-gateway.yaml"

    config = load_gateway_config(config_path)

    assert config.mongodb.username == "orange"
    assert config.mongodb.password is not None
    assert config.mongodb.password.get_secret_value() == "orange123"


def test_load_gateway_config_rejects_scheduler_worker_only_fields(tmp_path: Path) -> None:
    """Verify the Gateway config rejects scheduler worker settings after the split."""

    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  scheduler:
    shard_count: 64
    poll_interval_seconds: 2
    lease_seconds: 15
    lease_renewal_enabled: false
    lease_renewal_interval_seconds: 4
    batch_size: 5
    system_tasks:
      enabled: true
      interval_seconds: 120
      lease_seconds: 45
      batch_size: 3
    zookeeper:
      hosts: "zk.test:2181"
      namespace: "/orange/test/scheduler"
""",
        encoding="utf-8",
    )

    with pytest.raises(GatewayConfigError, match="extra_forbidden"):
        load_gateway_config(config_path)


def test_load_gateway_config_rejects_short_mailbox_owner_ttl(tmp_path: Path) -> None:
    """Verify owner TTL must be long enough for delayed mailbox refresh rounds."""

    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  session_mailbox:
    owner_ttl_seconds: 10
    refresh_interval_seconds: 4
""",
        encoding="utf-8",
    )

    with pytest.raises(GatewayConfigError, match="owner_ttl_seconds"):
        load_gateway_config(config_path)


def test_load_gateway_config_rejects_langchain_web_websocket_transport(
    tmp_path: Path,
) -> None:
    """Verify config does not advertise unimplemented LangChain Web WebSocket support."""

    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  langchain_web:
    transport: "websocket"
""",
        encoding="utf-8",
    )

    with pytest.raises(GatewayConfigError, match="transport"):
        load_gateway_config(config_path)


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


def test_load_gateway_config_uses_default_kafka_host(tmp_path: Path) -> None:
    """Verify Kafka egress host uses the published default when it is omitted."""

    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  mongodb:
    host: "10.88.7.104"
  conversation:
    kafka:
      port: 19092
""",
        encoding="utf-8",
    )

    config = load_gateway_config(config_path)

    assert config.mongodb.host == "10.88.7.104"
    assert config.conversation.kafka.host == "10.88.7.104"
    assert config.conversation.kafka.port == 19092


def test_load_gateway_config_rejects_blank_kafka_host(tmp_path: Path) -> None:
    """Verify a blank Kafka host is rejected instead of silently falling back."""

    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  mongodb:
    host: "10.88.7.105"
  conversation:
    kafka:
      host: ""
""",
        encoding="utf-8",
    )

    with pytest.raises(GatewayConfigError, match="conversation.kafka.host"):
        load_gateway_config(config_path)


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
        ("mongodb:\n    heartbeat_runs_collection: ''", "heartbeat_runs_collection"),
        ("mongodb:\n    system_tasks_collection: ''", "system_tasks_collection"),
        (
            "mongodb:\n    system_task_runs_collection: ''",
            "system_task_runs_collection",
        ),
        ("mongodb:\n    channel_messages_collection: ''", "channel_messages_collection"),
        ("mongodb:\n    conversation_state_collection: ''", "conversation_state_collection"),
        ("mongodb:\n    channel_deliveries_collection: ''", "channel_deliveries_collection"),
        ("mongodb:\n    interrupt_sessions_collection: ''", "interrupt_sessions_collection"),
        ("conversation:\n    kafka:\n      host: ''", "host"),
        ("conversation:\n    kafka:\n      port: 70000", "port"),
        ("conversation:\n    kafka:\n      event_topic: ''", "event_topic"),
        ("conversation:\n    kafka:\n      egress_topic: ''", "egress_topic"),
        ("conversation:\n    kafka:\n      consumer_group: ''", "consumer_group"),
        ("conversation:\n    redis_queue:\n      host: ''", "host"),
        ("conversation:\n    redis_queue:\n      key_prefix: ''", "key_prefix"),
        ("conversation:\n    redis_queue:\n      queue_max_messages: 0", "queue_max_messages"),
        ("conversation:\n    redis_queue:\n      idle_ttl_seconds: 0", "idle_ttl_seconds"),
        (
            "conversation:\n    redis_queue:\n      command_timeout_seconds: 0",
            "command_timeout_seconds",
        ),
        ("agent_wait_heartbeat_seconds: 0", "agent_wait_heartbeat_seconds"),
        ("scheduler:\n    shard_count: 0", "shard_count"),
        ("scheduler:\n    default_max_lifetime_days: 0", "default_max_lifetime_days"),
        (
            "scheduler:\n    notification:\n      enabled: false\n"
            "      redis:\n        host: ''",
            "host",
        ),
        (
            "scheduler:\n    notification:\n      enabled: false\n"
            "      redis:\n        channel: ''",
            "channel",
        ),
        ("heartbeat:\n    interval_seconds: 0", "interval_seconds"),
        ("public_error_message: ''", "public_error_message"),
        ("attachment_workspace_dir: ''", "attachment_workspace_dir"),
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


def test_load_gateway_config_reads_gateway_heartbeat_settings(tmp_path: Path) -> None:
    config_path = tmp_path / "orange-claw.yaml"
    config_path.write_text(
        """
gateway:
  agent_url: "http://agent.test"
  heartbeat:
    enabled: false
    interval_seconds: 60
""",
        encoding="utf-8",
    )

    config = load_gateway_config(config_path)

    assert config.heartbeat.enabled is False
    assert config.heartbeat.interval_seconds == 60
