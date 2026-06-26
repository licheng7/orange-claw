from __future__ import annotations

import asyncio
from logging import DEBUG, ERROR, INFO
from typing import Any

import pytest
from orange_agent.redis_checkpoint import PlainRedisCheckpointSaver


class FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[Any, Any]] = {}
        self.sets: dict[str, set[Any]] = {}
        self.strings: dict[str, Any] = {}
        self.expirations: dict[str, int] = {}
        self.hgetall_calls: list[str] = []
        self.smembers_calls: list[str] = []
        self.pipeline_execute_count = 0

    def hset(self, key: str, mapping: dict[Any, Any]) -> None:
        self.hashes.setdefault(key, {}).update(mapping)

    def hget(self, key: str, field: Any) -> Any | None:
        return self.hashes.get(key, {}).get(field)

    def hgetall(self, key: str) -> dict[Any, Any]:
        self.hgetall_calls.append(key)
        return dict(self.hashes.get(key, {}))

    def hkeys(self, key: str) -> list[Any]:
        return list(self.hashes.get(key, {}))

    def set(self, key: str, value: Any) -> None:
        self.strings[key] = value

    def get(self, key: str) -> Any | None:
        return self.strings.get(key)

    def sadd(self, key: str, *values: Any) -> None:
        self.sets.setdefault(key, set()).update(values)

    def smembers(self, key: str) -> set[Any]:
        self.smembers_calls.append(key)
        return set(self.sets.get(key, set()))

    def srem(self, key: str, *values: Any) -> None:
        if key in self.sets:
            self.sets[key].difference_update(values)

    def delete(self, *keys: str) -> None:
        for key in keys:
            self.hashes.pop(key, None)
            self.sets.pop(key, None)
            self.strings.pop(key, None)
            self.expirations.pop(key, None)

    def expire(self, key: str, ttl: int) -> None:
        self.expirations[key] = ttl

    def pipeline(self, transaction: bool = True) -> FakePipeline:  # noqa: ARG002
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis: FakeRedis) -> None:
        self.redis = redis
        self.keys: list[str] = []

    def hgetall(self, key: str) -> FakePipeline:
        self.keys.append(key)
        return self

    def execute(self) -> list[dict[Any, Any]]:
        self.redis.pipeline_execute_count += 1
        return [self.redis.hgetall(key) for key in self.keys]


def _checkpoint(checkpoint_id: str, channel_value: str) -> dict[str, Any]:
    return {
        "v": 1,
        "ts": checkpoint_id,
        "id": checkpoint_id,
        "channel_values": {"messages": channel_value},
        "channel_versions": {"messages": "1"},
        "versions_seen": {},
        "pending_sends": [],
    }


def _message_checkpoint(checkpoint_id: str, messages: list[str]) -> dict[str, Any]:
    checkpoint = _checkpoint(checkpoint_id, "")
    checkpoint["channel_values"] = {"messages": messages}
    return checkpoint


def _multi_checkpoint(
    checkpoint_id: str,
    channel_values: dict[str, Any],
    channel_versions: dict[str, str],
) -> dict[str, Any]:
    return {
        "v": 1,
        "ts": checkpoint_id,
        "id": checkpoint_id,
        "channel_values": channel_values,
        "channel_versions": channel_versions,
        "versions_seen": {},
        "pending_sends": [],
    }


def test_plain_redis_checkpoint_saver_round_trips_latest_list_writes_and_delete() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test", ttl_seconds=60)
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}

    saved_config = saver.put(
        config,
        _checkpoint("cp-1", "hello"),
        {"source": "input"},
        {"messages": "1"},
    )
    saver.put_writes(saved_config, [("messages", "draft")], "task-1")

    latest = saver.get_tuple({"configurable": {"thread_id": "thread-1"}})

    assert latest is not None
    assert latest.config["configurable"]["checkpoint_id"] == "cp-1"
    assert latest.checkpoint["channel_values"] == {"messages": "hello"}
    assert latest.metadata["source"] == "input"
    assert latest.pending_writes == [("task-1", "messages", "draft")]
    assert list(saver.list({"configurable": {"thread_id": "thread-1"}}))[0] == latest
    expected_expiring_keys = {
        saver._threads_key(),  # noqa: SLF001
        saver._thread_keys_key("thread-1"),  # noqa: SLF001
        saver._thread_namespaces_key("thread-1"),  # noqa: SLF001
        saver._checkpoint_ids_key("thread-1", ""),  # noqa: SLF001
        saver._latest_checkpoint_key("thread-1", ""),  # noqa: SLF001
        saver._checkpoint_key("thread-1", "", "cp-1"),  # noqa: SLF001
        saver._blob_key("thread-1", "", "messages", "1"),  # noqa: SLF001
        saver._writes_key("thread-1", "", "cp-1"),  # noqa: SLF001
    }
    assert expected_expiring_keys <= redis.expirations.keys()
    assert {redis.expirations[key] for key in expected_expiring_keys} == {60}

    saver.delete_thread("thread-1")

    assert saver.get_tuple({"configurable": {"thread_id": "thread-1"}}) is None


def test_plain_redis_checkpoint_saver_parent_and_filter() -> None:
    saver = PlainRedisCheckpointSaver(FakeRedis(), key_prefix="test")
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    cp1_config = saver.put(config, _checkpoint("cp-1", "one"), {"kind": "keep"}, {"messages": "1"})
    saver.put(cp1_config, _checkpoint("cp-2", "two"), {"kind": "drop"}, {"messages": "1"})

    cp2 = saver.get_tuple({"configurable": {"thread_id": "thread-1", "checkpoint_id": "cp-2"}})

    assert cp2 is not None
    assert cp2.parent_config == {
        "configurable": {
            "thread_id": "thread-1",
            "checkpoint_ns": "",
            "checkpoint_id": "cp-1",
        }
    }
    assert [
        item.config["configurable"]["checkpoint_id"]
        for item in saver.list(
            {"configurable": {"thread_id": "thread-1"}},
            filter={"kind": "keep"},
        )
    ] == ["cp-1"]


def test_plain_redis_checkpoint_saver_trims_loaded_message_history() -> None:
    saver = PlainRedisCheckpointSaver(FakeRedis(), key_prefix="test", max_model_messages=2)
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}

    saver.put(config, _message_checkpoint("cp-1", ["one", "two", "three"]), {}, {"messages": "1"})

    latest = saver.get_tuple({"configurable": {"thread_id": "thread-1"}})

    assert latest is not None
    assert latest.checkpoint["channel_values"]["messages"] == ["two", "three"]


def test_plain_redis_checkpoint_saver_reads_latest_pointer_without_scanning_ids() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test")
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}

    cp1_config = saver.put(config, _checkpoint("cp-1", "one"), {}, {"messages": "1"})
    saver.put(
        cp1_config,
        _multi_checkpoint("cp-2", {"messages": "two"}, {"messages": "2"}),
        {},
        {"messages": "2"},
    )
    redis.smembers_calls.clear()

    latest = saver.get_tuple({"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}})

    assert latest is not None
    assert latest.config["configurable"]["checkpoint_id"] == "cp-2"
    assert not any(key.endswith(":ids") for key in redis.smembers_calls)


def test_plain_redis_checkpoint_saver_repairs_missing_latest_pointer_from_ids() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test")
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    latest_key = saver._latest_checkpoint_key("thread-1", "")  # noqa: SLF001

    saver.put(config, _checkpoint("cp-1", "one"), {}, {"messages": "1"})
    redis.delete(latest_key)

    latest = saver.get_tuple({"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}})

    assert latest is not None
    assert latest.config["configurable"]["checkpoint_id"] == "cp-1"
    assert redis.get(latest_key) == "cp-1"


def test_plain_redis_checkpoint_saver_falls_back_from_stale_latest_pointer() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test")
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    saver.put(config, _checkpoint("cp-1", "one"), {}, {"messages": "1"})
    saver._set_latest_checkpoint("thread-1", "", "missing")  # noqa: SLF001

    latest = saver.get_tuple({"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}})

    assert latest is not None
    assert latest.config["configurable"]["checkpoint_id"] == "cp-1"
    assert redis.get(saver._latest_checkpoint_key("thread-1", "")) == "cp-1"  # noqa: SLF001


def test_plain_redis_checkpoint_saver_loads_blobs_with_pipeline_and_skips_empty() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test", max_model_messages=2)
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    checkpoint = _multi_checkpoint(
        "cp-1",
        {"messages": ["one", "two", "three"], "scratch": "note"},
        {"messages": "1", "scratch": "1", "empty_channel": "1"},
    )

    saver.put(config, checkpoint, {}, checkpoint["channel_versions"])
    latest = saver.get_tuple({"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}})

    assert latest is not None
    assert latest.checkpoint["channel_values"] == {
        "messages": ["two", "three"],
        "scratch": "note",
    }
    assert redis.pipeline_execute_count >= 1


def test_plain_redis_checkpoint_saver_delta_history_uses_lightweight_parent_walk() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test")
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    cp1_config = saver.put(
        config,
        _multi_checkpoint("cp-1", {"messages": "seed", "scratch": "ignored"}, {"messages": "1"}),
        {},
        {"messages": "1"},
    )
    saver.put_writes(cp1_config, [("messages", "first"), ("scratch", "skip")], "task-1")
    cp2_config = saver.put(
        cp1_config,
        _multi_checkpoint("cp-2", {}, {"messages": "2", "scratch": "1"}),
        {},
        {"messages": "2", "scratch": "1"},
    )
    saver.put_writes(cp2_config, [("messages", "second"), ("scratch", "skip")], "task-2")
    cp3_config = saver.put(
        cp2_config,
        _multi_checkpoint("cp-3", {}, {"messages": "3", "scratch": "2"}),
        {},
        {"messages": "3", "scratch": "2"},
    )
    saver.put_writes(cp3_config, [("messages", "target-write")], "task-3")

    def fail_full_tuple(*args: Any, **kwargs: Any) -> None:  # noqa: ARG001
        raise AssertionError("delta history should not load full checkpoint tuples")

    saver._load_tuple = fail_full_tuple  # type: ignore[method-assign]  # noqa: SLF001
    history = saver.get_delta_channel_history(config=cp3_config, channels=["messages"])

    assert history == {
        "messages": {
            "writes": [("task-2", "messages", "second")],
            "seed": "seed",
        }
    }


def test_plain_redis_checkpoint_saver_delta_history_handles_missing_parent_and_no_writes() -> None:
    saver = PlainRedisCheckpointSaver(FakeRedis(), key_prefix="test")
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    cp1_config = saver.put(
        config,
        _multi_checkpoint("cp-1", {}, {"messages": "1"}),
        {},
        {"messages": "1"},
    )
    cp2_config = saver.put(
        cp1_config,
        _multi_checkpoint("cp-2", {}, {"messages": "2"}),
        {},
        {"messages": "2"},
    )

    history = saver.get_delta_channel_history(config=cp2_config, channels=["messages"])

    assert history == {"messages": {"writes": []}}


def test_plain_redis_checkpoint_saver_prunes_old_checkpoint_records_writes_and_blobs() -> None:
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(
        redis,
        key_prefix="test",
        max_checkpoints_per_thread=2,
    )
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
    cp1_config = saver.put(config, _checkpoint("cp-1", "one"), {}, {"messages": "1"})
    saver.put_writes(cp1_config, [("messages", "draft-1")], "task-1")
    cp2_config = saver.put(
        cp1_config,
        _multi_checkpoint("cp-2", {"messages": "two"}, {"messages": "2"}),
        {},
        {"messages": "2"},
    )
    saver.put_writes(cp2_config, [("messages", "draft-2")], "task-2")
    cp3_config = saver.put(
        cp2_config,
        _multi_checkpoint("cp-3", {"messages": "three"}, {"messages": "3"}),
        {},
        {"messages": "3"},
    )
    saver.put_writes(cp3_config, [("messages", "draft-3")], "task-3")

    assert saver.get_tuple(
        {"configurable": {"thread_id": "thread-1", "checkpoint_ns": "", "checkpoint_id": "cp-1"}}
    ) is None
    assert [
        item.config["configurable"]["checkpoint_id"]
        for item in saver.list({"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}})
    ] == ["cp-3", "cp-2"]
    assert saver.get_tuple(
        {"configurable": {"thread_id": "thread-1", "checkpoint_ns": "", "checkpoint_id": "cp-2"}}
    ) is not None
    assert saver._writes_key("thread-1", "", "cp-1") not in redis.hashes  # noqa: SLF001
    assert saver._blob_key("thread-1", "", "messages", "1") not in redis.hashes  # noqa: SLF001


def test_plain_redis_checkpoint_saver_async_methods() -> None:
    async def run() -> None:
        saver = PlainRedisCheckpointSaver(FakeRedis(), key_prefix="test")
        config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}
        saved = await saver.aput(
            config,
            _checkpoint("cp-1", "hello"),
            {},
            {"messages": "1"},
        )
        await saver.aput_writes(saved, [("messages", "draft")], "task-1")
        assert await saver.aget_tuple({"configurable": {"thread_id": "thread-1"}}) is not None
        assert [
            item async for item in saver.alist({"configurable": {"thread_id": "thread-1"}})
        ]
        await saver.adelete_thread("thread-1")
        assert await saver.aget_tuple({"configurable": {"thread_id": "thread-1"}}) is None

    asyncio.run(run())


def test_plain_redis_checkpoint_saver_logs_safe_debug_timings(caplog) -> None:  # noqa: ANN001
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test", ttl_seconds=60)
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}

    with caplog.at_level(DEBUG, logger="orange_agent"):
        saved_config = saver.put(
            config,
            _checkpoint("cp-123456789", "hello"),
            {"source": "input"},
            {"messages": "1"},
        )
        saver.put_writes(saved_config, [("messages", "draft")], "task-1")
        latest = saver.get_tuple({"configurable": {"thread_id": "thread-1"}})
        listed = list(saver.list({"configurable": {"thread_id": "thread-1"}}))

    assert latest is not None
    assert listed
    logs = "\n".join(record.message for record in caplog.records)
    assert "checkpoint.put.start thread_id=thread-1" in logs
    assert "checkpoint.put.end thread_id=thread-1" in logs
    assert "channel_count=1" in logs
    assert "blob_bytes=" in logs
    assert "checkpoint.put_writes.end thread_id=thread-1" in logs
    assert "writes_count=1" in logs
    assert "checkpoint.get_tuple.start thread_id=thread-1" in logs
    assert "checkpoint.matching_checkpoint_ids.end thread_id=thread-1" in logs
    assert "checkpoint.load_tuple.end thread_id=thread-1" in logs
    assert "checkpoint.load_blobs.end thread_id=thread-1" in logs
    assert "checkpoint.load_writes.end thread_id=thread-1" in logs
    assert "checkpoint.list.end thread_id=thread-1" in logs
    assert "checkpoint_id=cp-123456789" in logs
    assert "hello" not in logs
    assert "draft" not in logs
    assert {record.levelno for record in caplog.records} == {DEBUG}


def test_plain_redis_checkpoint_saver_hides_timings_at_info(caplog) -> None:  # noqa: ANN001
    redis = FakeRedis()
    saver = PlainRedisCheckpointSaver(redis, key_prefix="test", ttl_seconds=60)
    config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}

    with caplog.at_level(INFO, logger="orange_agent"):
        saved_config = saver.put(
            config,
            _checkpoint("cp-123456789", "hello"),
            {"source": "input"},
            {"messages": "1"},
        )
        saver.put_writes(saved_config, [("messages", "draft")], "task-1")
        assert saver.get_tuple({"configurable": {"thread_id": "thread-1"}}) is not None

    logs = "\n".join(record.message for record in caplog.records)
    assert "checkpoint.put.start thread_id=thread-1" not in logs
    assert "checkpoint.put.end thread_id=thread-1" not in logs
    assert "checkpoint.put_writes.start thread_id=thread-1" not in logs
    assert "checkpoint.put_writes.end thread_id=thread-1" not in logs
    assert "checkpoint.get_tuple.start thread_id=thread-1" not in logs
    assert "checkpoint.get_tuple.end thread_id=thread-1" not in logs


def test_plain_redis_checkpoint_saver_logs_error_and_reraises(caplog) -> None:  # noqa: ANN001
    class FailingRedis(FakeRedis):
        def hgetall(self, key: str) -> dict[Any, Any]:  # noqa: ARG002
            raise RuntimeError("redis read blocked")

    saver = PlainRedisCheckpointSaver(FailingRedis(), key_prefix="test")
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "checkpoint_ns": "",
            "checkpoint_id": "cp-1",
        }
    }

    with caplog.at_level(INFO, logger="orange_agent"):
        with pytest.raises(RuntimeError, match="redis read blocked"):
            saver._load_tuple("thread-1", "", "cp-1")
        with pytest.raises(RuntimeError, match="redis read blocked"):
            saver.get_tuple(config)

    logs = "\n".join(record.message for record in caplog.records)
    assert "checkpoint.load_tuple.error thread_id=thread-1" in logs
    assert "checkpoint.get_tuple.error thread_id=thread-1" in logs
    assert "error_type=RuntimeError" in logs
    assert {record.levelno for record in caplog.records} == {ERROR}
