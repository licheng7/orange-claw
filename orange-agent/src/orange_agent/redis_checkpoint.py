"""Plain Redis LangGraph checkpoint saver."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
    PendingWrite,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

logger = logging.getLogger("orange_agent")


class PlainRedisCheckpointSaver(BaseCheckpointSaver[str]):
    """Checkpoint saver for standard Redis without RedisJSON or RediSearch."""

    def __init__(
        self,
        client: Any,
        *,
        async_client: Any | None = None,
        key_prefix: str = "orange-claw:agent:checkpoint",
        ttl_seconds: int | None = None,
        max_model_messages: int | None = None,
        max_checkpoints_per_thread: int | None = 50,
        prune_on_put: bool = True,
        serde: Any | None = None,
    ) -> None:
        """Store Redis clients plus checkpoint read and retention limits."""

        super().__init__(serde=serde)
        self._client = client
        self._async_client = async_client
        self._key_prefix = key_prefix.rstrip(":")
        self._ttl_seconds = ttl_seconds
        self._max_model_messages = max_model_messages
        self._max_checkpoints_per_thread = max_checkpoints_per_thread
        self._prune_on_put = prune_on_put

    @classmethod
    def from_config(cls, config: Any) -> PlainRedisCheckpointSaver:
        """Build a saver from an AgentConfig checkpoint.redis object."""

        try:
            import redis
            import redis.asyncio as async_redis
        except ImportError as exc:
            raise RuntimeError("redis is required for Redis agent checkpoints.") from exc

        redis_config = getattr(config, "redis", config)
        max_model_messages = getattr(config, "max_model_messages", None)
        max_checkpoints_per_thread = getattr(config, "max_checkpoints_per_thread", 50)
        prune_on_put = getattr(config, "prune_on_put", True)
        kwargs: dict[str, Any] = {
            "host": redis_config.host,
            "port": redis_config.port,
            "db": redis_config.db,
            "decode_responses": False,
        }
        if redis_config.username is not None:
            kwargs["username"] = redis_config.username
        if redis_config.password is not None:
            kwargs["password"] = redis_config.password.get_secret_value()
        return cls(
            redis.Redis(**kwargs),
            async_client=async_redis.Redis(**kwargs),
            key_prefix=redis_config.key_prefix,
            ttl_seconds=redis_config.ttl_seconds,
            max_model_messages=max_model_messages,
            max_checkpoints_per_thread=max_checkpoints_per_thread,
            prune_on_put=prune_on_put,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Load the latest or configured checkpoint tuple with diagnostic timings."""

        started_at = time.perf_counter()
        metadata = _config_metadata(config)
        _log_checkpoint_start("get_tuple", metadata)
        try:
            ids = self._matching_checkpoint_ids(config)
            if not ids:
                _log_checkpoint_end("get_tuple", started_at, metadata, checkpoint_count=0)
                return None
            checkpoint_id = ids[0]
            thread_id, checkpoint_ns = _thread_and_ns(config)
            result = self._load_tuple(thread_id, checkpoint_ns, checkpoint_id)
            if result is None and not get_checkpoint_id(config):
                ids = self._checkpoint_ids(thread_id, checkpoint_ns)
                result = None
                for fallback_checkpoint_id in ids:
                    if fallback_checkpoint_id == checkpoint_id:
                        continue
                    result = self._load_tuple(thread_id, checkpoint_ns, fallback_checkpoint_id)
                    if result is not None:
                        checkpoint_id = fallback_checkpoint_id
                        self._set_latest_checkpoint(thread_id, checkpoint_ns, checkpoint_id)
                        break
            _log_checkpoint_end(
                "get_tuple",
                started_at,
                metadata,
                checkpoint_id=checkpoint_id,
                checkpoint_found=result is not None,
                checkpoint_count=len(ids),
            )
            return result
        except Exception as exc:
            _log_checkpoint_error("get_tuple", started_at, metadata, exc)
            raise

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """Yield checkpoint tuples with diagnostic timings around Redis reads."""

        started_at = time.perf_counter()
        metadata = _config_metadata(config)
        _log_checkpoint_start(
            "list",
            metadata,
            has_filter=filter is not None,
            has_before=before is not None,
            limit=limit,
        )
        yielded = 0
        failed = False
        try:
            before_id = get_checkpoint_id(before) if before else None
            config_checkpoint_id = get_checkpoint_id(config) if config else None
            for thread_id in self._thread_ids(config):
                for checkpoint_ns in self._checkpoint_namespaces(config, thread_id):
                    for checkpoint_id in self._checkpoint_ids(thread_id, checkpoint_ns):
                        if config_checkpoint_id and checkpoint_id != config_checkpoint_id:
                            continue
                        if before_id and checkpoint_id >= before_id:
                            continue
                        item = self._load_tuple(thread_id, checkpoint_ns, checkpoint_id)
                        if item is None:
                            continue
                        if filter and not all(
                            item.metadata.get(key) == value for key, value in filter.items()
                        ):
                            continue
                        yield item
                        yielded += 1
                        if limit is not None and yielded >= limit:
                            return
        except Exception as exc:
            failed = True
            _log_checkpoint_error("list", started_at, metadata, exc, yielded=yielded)
            raise
        finally:
            if not failed:
                _log_checkpoint_end("list", started_at, metadata, yielded=yielded)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store one checkpoint and channel blobs with diagnostic timings."""

        started_at = time.perf_counter()
        log_metadata = _config_metadata(config)
        checkpoint_id = str(checkpoint.get("id", "unknown"))
        _log_checkpoint_start(
            "put",
            log_metadata,
            checkpoint_id=checkpoint_id,
            channel_count=len(new_versions),
        )
        try:
            thread_id, checkpoint_ns = _thread_and_ns(config)
            checkpoint_copy = checkpoint.copy()
            values = checkpoint_copy.pop("channel_values", {})

            blob_bytes = 0
            for channel, version in new_versions.items():
                blob = (
                    self.serde.dumps_typed(values[channel])
                    if channel in values
                    else ("empty", b"")
                )
                blob_bytes += len(blob[1])
                self._hset_typed(
                    self._blob_key(thread_id, checkpoint_ns, channel, version),
                    blob,
                )

            record_key = self._checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
            checkpoint_blob = self.serde.dumps_typed(checkpoint_copy)
            metadata_blob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
            self._hset_typed(record_key, checkpoint_blob, field="checkpoint")
            self._hset_typed(
                record_key,
                metadata_blob,
                field="metadata",
            )
            parent_id = config["configurable"].get("checkpoint_id", "")
            self._client.hset(record_key, mapping={"parent_checkpoint_id": parent_id})
            self._remember_checkpoint(thread_id, checkpoint_ns, checkpoint_id, record_key)
            self._expire(record_key)
            self._prune_checkpoints_after_put(thread_id, checkpoint_ns)
            result = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
            _log_checkpoint_end(
                "put",
                started_at,
                log_metadata,
                checkpoint_id=checkpoint_id,
                channel_count=len(new_versions),
                blob_bytes=blob_bytes,
                checkpoint_bytes=len(checkpoint_blob[1]),
                metadata_bytes=len(metadata_blob[1]),
            )
            return result
        except Exception as exc:
            _log_checkpoint_error(
                "put",
                started_at,
                log_metadata,
                exc,
                checkpoint_id=checkpoint_id,
                channel_count=len(new_versions),
            )
            raise

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store pending checkpoint writes with diagnostic timings."""

        started_at = time.perf_counter()
        log_metadata = _config_metadata(config)
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id", "unknown")
        _log_checkpoint_start(
            "put_writes",
            log_metadata,
            checkpoint_id=checkpoint_id,
            writes_count=len(writes),
        )
        try:
            thread_id, checkpoint_ns = _thread_and_ns(config)
            checkpoint_id = config["configurable"]["checkpoint_id"]
            writes_key = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)
            existing = self._client.hkeys(writes_key)
            existing_fields = {_to_text(field) for field in existing}
            mapping: dict[str, bytes] = {}
            for idx, (channel, value) in enumerate(writes):
                write_index = WRITES_IDX_MAP.get(channel, idx)
                field = json.dumps([task_id, write_index], separators=(",", ":"))
                if write_index >= 0 and field in existing_fields:
                    continue
                mapping[field] = _json_bytes(
                    {
                        "task_id": task_id,
                        "channel": channel,
                        "value": _encode_typed_text(self.serde.dumps_typed(value)),
                        "task_path": task_path,
                    }
                )
            if mapping:
                self._client.hset(writes_key, mapping=mapping)
                self._remember_key(thread_id, writes_key)
                self._expire(writes_key)
            _log_checkpoint_end(
                "put_writes",
                started_at,
                log_metadata,
                checkpoint_id=checkpoint_id,
                writes_count=len(writes),
                written_count=len(mapping),
                existing_count=len(existing_fields),
            )
        except Exception as exc:
            _log_checkpoint_error(
                "put_writes",
                started_at,
                log_metadata,
                exc,
                checkpoint_id=checkpoint_id,
                writes_count=len(writes),
            )
            raise

    def delete_thread(self, thread_id: str) -> None:
        keys = {_to_text(key) for key in self._client.smembers(self._thread_keys_key(thread_id))}
        keys.add(self._thread_keys_key(thread_id))
        keys.add(self._thread_namespaces_key(thread_id))
        for checkpoint_ns in self._checkpoint_namespaces(None, thread_id):
            keys.add(self._checkpoint_ids_key(thread_id, checkpoint_ns))
        if keys:
            self._client.delete(*keys)
        self._client.srem(self._threads_key(), thread_id)

    def get_delta_channel_history(
        self,
        *,
        config: RunnableConfig,
        channels: Sequence[str],
    ) -> Mapping[str, DeltaChannelHistory]:
        """Walk parent checkpoints for requested channels without full tuple loads."""

        if not channels:
            return {}
        from langgraph.checkpoint.serde.types import _DeltaSnapshot

        thread_id, checkpoint_ns = _thread_and_ns(config)
        checkpoint_id = self._resolved_checkpoint_id(config)
        if checkpoint_id is None:
            return {channel: {"writes": []} for channel in channels}

        target_summary = self._load_checkpoint_summary(thread_id, checkpoint_ns, checkpoint_id)
        current_id = target_summary[0] if target_summary is not None else None
        collected_by_ch: dict[str, list[PendingWrite]] = {channel: [] for channel in channels}
        seed_by_ch: dict[str, Any] = {}
        remaining = set(channels)

        while current_id and remaining:
            summary = self._load_checkpoint_summary(thread_id, checkpoint_ns, current_id)
            if summary is None:
                break
            parent_id, channel_versions = summary
            blob_value_by_ch = self._load_blobs(
                thread_id,
                checkpoint_ns,
                {
                    channel: channel_versions[channel]
                    for channel in remaining
                    if channel in channel_versions
                },
                trim_messages=False,
            )
            terminated_here = set(blob_value_by_ch)
            step_writes = self._load_writes(
                thread_id,
                checkpoint_ns,
                current_id,
                channels=remaining,
            )
            for write in reversed(step_writes):
                channel = write[1]
                if channel not in remaining:
                    continue
                blob_value = blob_value_by_ch.get(channel)
                if blob_value is not None and not isinstance(blob_value, _DeltaSnapshot):
                    continue
                collected_by_ch[channel].append(write)
            for channel in terminated_here:
                seed_by_ch[channel] = blob_value_by_ch[channel]
                remaining.discard(channel)
            current_id = parent_id

        result: dict[str, DeltaChannelHistory] = {}
        for channel in channels:
            history: DeltaChannelHistory = {"writes": list(reversed(collected_by_ch[channel]))}
            if channel in seed_by_ch:
                history["seed"] = seed_by_ch[channel]
            result[channel] = history
        return result

    async def aget_delta_channel_history(
        self,
        *,
        config: RunnableConfig,
        channels: Sequence[str],
    ) -> Mapping[str, DeltaChannelHistory]:
        """Load delta channel history through the synchronous optimized Redis path."""

        return await asyncio.to_thread(
            self.get_delta_channel_history,
            config=config,
            channels=channels,
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Load a checkpoint tuple through the async wrapper with entry diagnostics."""

        started_at = time.perf_counter()
        metadata = _config_metadata(config)
        _log_checkpoint_start("aget_tuple", metadata)
        try:
            result = await asyncio.to_thread(self.get_tuple, config)
        except Exception as exc:
            _log_checkpoint_error("aget_tuple", started_at, metadata, exc)
            raise
        _log_checkpoint_end("aget_tuple", started_at, metadata, checkpoint_found=result is not None)
        return result

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List checkpoints through the async wrapper with entry diagnostics."""

        started_at = time.perf_counter()
        metadata = _config_metadata(config)
        _log_checkpoint_start("alist", metadata, limit=limit)
        try:
            items = await asyncio.to_thread(
                lambda: list(self.list(config, filter=filter, before=before, limit=limit))
            )
        except Exception as exc:
            _log_checkpoint_error("alist", started_at, metadata, exc)
            raise
        _log_checkpoint_end("alist", started_at, metadata, yielded=len(items))
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store a checkpoint through the async wrapper with entry diagnostics."""

        started_at = time.perf_counter()
        log_metadata = _config_metadata(config)
        checkpoint_id = str(checkpoint.get("id", "unknown"))
        _log_checkpoint_start("aput", log_metadata, checkpoint_id=checkpoint_id)
        try:
            result = await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)
        except Exception as exc:
            _log_checkpoint_error(
                "aput",
                started_at,
                log_metadata,
                exc,
                checkpoint_id=checkpoint_id,
            )
            raise
        _log_checkpoint_end("aput", started_at, log_metadata, checkpoint_id=checkpoint_id)
        return result

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store pending writes through the async wrapper with entry diagnostics."""

        started_at = time.perf_counter()
        metadata = _config_metadata(config)
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id", "unknown")
        _log_checkpoint_start(
            "aput_writes",
            metadata,
            checkpoint_id=checkpoint_id,
            writes_count=len(writes),
        )
        try:
            await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)
        except Exception as exc:
            _log_checkpoint_error(
                "aput_writes",
                started_at,
                metadata,
                exc,
                checkpoint_id=checkpoint_id,
            )
            raise
        _log_checkpoint_end("aput_writes", started_at, metadata, checkpoint_id=checkpoint_id)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    def _matching_checkpoint_ids(self, config: RunnableConfig) -> list[str]:
        """Return candidate checkpoint IDs while logging lookup timing and count."""

        started_at = time.perf_counter()
        metadata = _config_metadata(config)
        _log_checkpoint_start("matching_checkpoint_ids", metadata)
        try:
            thread_id, checkpoint_ns = _thread_and_ns(config)
            checkpoint_id = get_checkpoint_id(config)
            if checkpoint_id:
                ids = [checkpoint_id]
            else:
                latest_checkpoint_id = self._latest_checkpoint_id(thread_id, checkpoint_ns)
                if latest_checkpoint_id:
                    ids = [latest_checkpoint_id]
                else:
                    ids = self._checkpoint_ids(thread_id, checkpoint_ns)
                if ids and latest_checkpoint_id is None:
                    self._set_latest_checkpoint(thread_id, checkpoint_ns, ids[0])
            _log_checkpoint_end(
                "matching_checkpoint_ids",
                started_at,
                metadata,
                checkpoint_count=len(ids),
            )
            return ids
        except Exception as exc:
            _log_checkpoint_error("matching_checkpoint_ids", started_at, metadata, exc)
            raise

    def _checkpoint_ids(self, thread_id: str, checkpoint_ns: str) -> list[str]:
        """Return known checkpoint IDs in latest-first lexical order."""

        values = self._client.smembers(self._checkpoint_ids_key(thread_id, checkpoint_ns))
        return sorted((_to_text(value) for value in values), reverse=True)

    def _thread_ids(self, config: RunnableConfig | None) -> list[str]:
        """Return configured or known thread IDs."""

        if config is not None:
            return [config["configurable"]["thread_id"]]
        return sorted(_to_text(value) for value in self._client.smembers(self._threads_key()))

    def _checkpoint_namespaces(
        self,
        config: RunnableConfig | None,
        thread_id: str,
    ) -> list[str]:
        """Return configured or known checkpoint namespaces for a thread."""

        if config is not None and config["configurable"].get("checkpoint_ns") is not None:
            return [config["configurable"].get("checkpoint_ns", "")]
        values = self._client.smembers(self._thread_namespaces_key(thread_id))
        return sorted(_to_text(value) for value in values)

    def _load_tuple(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> CheckpointTuple | None:
        """Load and deserialize one checkpoint tuple with diagnostic timings."""

        started_at = time.perf_counter()
        metadata_values = _checkpoint_metadata(thread_id, checkpoint_ns, checkpoint_id)
        _log_checkpoint_start("load_tuple", metadata_values, checkpoint_id=checkpoint_id)
        try:
            record = self._client.hgetall(
                self._checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
            )
            if not record:
                _log_checkpoint_end(
                    "load_tuple",
                    started_at,
                    metadata_values,
                    checkpoint_id=checkpoint_id,
                    checkpoint_found=False,
                )
                return None
            checkpoint_record = (
                record[b"checkpoint"] if b"checkpoint" in record else record["checkpoint"]
            )
            metadata_record = record[b"metadata"] if b"metadata" in record else record["metadata"]
            checkpoint = self.serde.loads_typed(_decode_typed(_to_text(checkpoint_record)))
            metadata = self.serde.loads_typed(_decode_typed(_to_text(metadata_record)))
            parent_checkpoint_id = _to_text(
                record.get(b"parent_checkpoint_id", record.get("parent_checkpoint_id", b""))
            )
            channel_versions = checkpoint["channel_versions"]
            checkpoint["channel_values"] = self._load_blobs(
                thread_id,
                checkpoint_ns,
                channel_versions,
            )
            self._trim_checkpoint_messages(checkpoint)
            writes = self._load_writes(thread_id, checkpoint_ns, checkpoint_id)
            result = CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                pending_writes=writes,
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": parent_checkpoint_id,
                        }
                    }
                    if parent_checkpoint_id
                    else None
                ),
            )
            _log_checkpoint_end(
                "load_tuple",
                started_at,
                metadata_values,
                checkpoint_id=checkpoint_id,
                checkpoint_found=True,
                channel_count=len(channel_versions),
                writes_count=len(writes),
            )
            return result
        except Exception as exc:
            _log_checkpoint_error(
                "load_tuple",
                started_at,
                metadata_values,
                exc,
                checkpoint_id=checkpoint_id,
            )
            raise

    def _trim_checkpoint_messages(self, checkpoint: Checkpoint) -> None:
        """Cap loaded message history before LangGraph resumes a thread state."""

        if self._max_model_messages is None:
            return
        channel_values = checkpoint.get("channel_values")
        if not isinstance(channel_values, dict):
            return
        messages = channel_values.get("messages")
        if isinstance(messages, list) and len(messages) > self._max_model_messages:
            channel_values["messages"] = messages[-self._max_model_messages :]

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
        *,
        trim_messages: bool = True,
    ) -> dict[str, Any]:
        """Load checkpoint channel blobs with diagnostic timings and counts."""

        started_at = time.perf_counter()
        metadata = _checkpoint_metadata(thread_id, checkpoint_ns, "")
        _log_checkpoint_start("load_blobs", metadata, channel_count=len(versions))
        try:
            values: dict[str, Any] = {}
            blob_count = 0
            blob_bytes = 0
            blob_keys = [
                self._blob_key(thread_id, checkpoint_ns, channel, version)
                for channel, version in versions.items()
            ]
            for channel, blob in zip(versions, self._pipeline_hgetall(blob_keys), strict=True):
                if not blob:
                    continue
                blob_count += 1
                raw_blob = blob[b"value"] if b"value" in blob else blob["value"]
                blob_bytes += len(raw_blob) if isinstance(raw_blob, bytes | str) else 0
                typed = _decode_typed(_to_text(raw_blob))
                if typed[0] == "empty":
                    continue
                values[channel] = self.serde.loads_typed(typed)
            if trim_messages:
                self._trim_checkpoint_messages({"channel_values": values})
            _log_checkpoint_end(
                "load_blobs",
                started_at,
                metadata,
                channel_count=len(versions),
                blob_count=blob_count,
                loaded_count=len(values),
                blob_bytes=blob_bytes,
            )
            return values
        except Exception as exc:
            _log_checkpoint_error("load_blobs", started_at, metadata, exc)
            raise

    def _load_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        *,
        channels: set[str] | None = None,
    ) -> list[PendingWrite]:
        """Load pending writes for one checkpoint, optionally filtering channels."""

        started_at = time.perf_counter()
        metadata = _checkpoint_metadata(thread_id, checkpoint_ns, checkpoint_id)
        _log_checkpoint_start("load_writes", metadata, checkpoint_id=checkpoint_id)
        try:
            raw_writes = self._client.hgetall(
                self._writes_key(thread_id, checkpoint_ns, checkpoint_id)
            )
            writes: list[tuple[int, PendingWrite]] = []
            raw_bytes = 0
            for field, raw_value in raw_writes.items():
                raw_bytes += len(raw_value) if isinstance(raw_value, bytes | str) else 0
                _, write_index = json.loads(_to_text(field))
                value = json.loads(_to_text(raw_value))
                if channels is not None and value["channel"] not in channels:
                    continue
                writes.append(
                    (
                        int(write_index),
                        (
                            value["task_id"],
                            value["channel"],
                            self.serde.loads_typed(_decode_typed(value["value"])),
                        ),
                    )
                )
            result = [write for _, write in sorted(writes, key=lambda item: item[0])]
            _log_checkpoint_end(
                "load_writes",
                started_at,
                metadata,
                checkpoint_id=checkpoint_id,
                writes_count=len(result),
                raw_count=len(raw_writes),
                raw_bytes=raw_bytes,
            )
            return result
        except Exception as exc:
            _log_checkpoint_error(
                "load_writes",
                started_at,
                metadata,
                exc,
                checkpoint_id=checkpoint_id,
            )
            raise

    def _hset_typed(self, key: str, typed: tuple[str, bytes], *, field: str = "value") -> None:
        """Store a typed value in a Redis hash field and apply thread bookkeeping."""

        self._client.hset(key, mapping={field: _encode_typed(typed)})
        self._remember_key(_thread_from_key(key, self._key_prefix), key)
        self._expire(key)

    def _remember_checkpoint(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        record_key: str,
    ) -> None:
        """Remember checkpoint indexes, refresh their TTLs, and update the latest pointer."""

        threads_key = self._threads_key()
        namespaces_key = self._thread_namespaces_key(thread_id)
        checkpoint_ids_key = self._checkpoint_ids_key(thread_id, checkpoint_ns)
        self._client.sadd(threads_key, thread_id)
        self._expire(threads_key)
        self._client.sadd(namespaces_key, checkpoint_ns)
        self._expire(namespaces_key)
        self._client.sadd(checkpoint_ids_key, checkpoint_id)
        self._expire(checkpoint_ids_key)
        self._remember_key(thread_id, record_key)
        self._set_latest_checkpoint(thread_id, checkpoint_ns, checkpoint_id)

    def _remember_key(self, thread_id: str, key: str) -> None:
        """Record a Redis key under its thread for delete-thread cleanup and TTL refresh."""

        thread_keys_key = self._thread_keys_key(thread_id)
        self._client.sadd(thread_keys_key, key)
        self._expire(thread_keys_key)

    def _expire(self, key: str) -> None:
        """Apply the configured TTL to a key when checkpoint TTL is enabled."""

        if self._ttl_seconds is not None:
            self._client.expire(key, self._ttl_seconds)

    def _resolved_checkpoint_id(self, config: RunnableConfig) -> str | None:
        """Return the explicit or latest checkpoint ID for a config."""

        checkpoint_id = get_checkpoint_id(config)
        if checkpoint_id:
            return checkpoint_id
        thread_id, checkpoint_ns = _thread_and_ns(config)
        latest_checkpoint_id = self._latest_checkpoint_id(thread_id, checkpoint_ns)
        if latest_checkpoint_id:
            return latest_checkpoint_id
        ids = self._checkpoint_ids(thread_id, checkpoint_ns)
        if not ids:
            return None
        self._set_latest_checkpoint(thread_id, checkpoint_ns, ids[0])
        return ids[0]

    def _load_checkpoint_summary(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> tuple[str | None, ChannelVersions] | None:
        """Load parent ID and channel versions without reading channel values."""

        key = self._checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
        checkpoint_record = self._client.hget(key, "checkpoint")
        if checkpoint_record is None:
            checkpoint_record = self._client.hget(key, b"checkpoint")
        if checkpoint_record is None:
            return None
        checkpoint = self.serde.loads_typed(_decode_typed(_to_text(checkpoint_record)))
        parent_checkpoint_id = self._client.hget(key, "parent_checkpoint_id")
        if parent_checkpoint_id is None:
            parent_checkpoint_id = self._client.hget(key, b"parent_checkpoint_id")
        parent_id = _to_text(parent_checkpoint_id) if parent_checkpoint_id else None
        return parent_id, checkpoint.get("channel_versions", {})

    def _pipeline_hgetall(self, keys: Sequence[str]) -> list[dict[Any, Any]]:
        """Load multiple Redis hashes with one pipeline round trip when supported."""

        if not keys:
            return []
        if not hasattr(self._client, "pipeline"):
            return [self._client.hgetall(key) for key in keys]
        try:
            pipeline = self._client.pipeline(transaction=False)
        except TypeError:
            pipeline = self._client.pipeline()
        for key in keys:
            pipeline.hgetall(key)
        return list(pipeline.execute())

    def _latest_checkpoint_id(self, thread_id: str, checkpoint_ns: str) -> str | None:
        """Read the latest checkpoint pointer for a thread namespace."""

        value = self._client.get(self._latest_checkpoint_key(thread_id, checkpoint_ns))
        return _to_text(value) if value else None

    def _set_latest_checkpoint(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> None:
        """Update and index the latest checkpoint pointer key."""

        latest_key = self._latest_checkpoint_key(thread_id, checkpoint_ns)
        self._client.set(latest_key, checkpoint_id)
        self._remember_key(thread_id, latest_key)
        self._expire(latest_key)

    def _prune_checkpoints_after_put(self, thread_id: str, checkpoint_ns: str) -> None:
        """Best-effort prune of old checkpoints after a successful put."""

        if not self._prune_on_put or self._max_checkpoints_per_thread is None:
            return
        try:
            self._prune_checkpoints(thread_id, checkpoint_ns, self._max_checkpoints_per_thread)
        except Exception:
            logger.warning(
                "checkpoint.prune.error thread_id=%s namespace=%s",
                thread_id,
                checkpoint_ns,
                exc_info=True,
            )

    def _prune_checkpoints(self, thread_id: str, checkpoint_ns: str, keep_count: int) -> None:
        """Delete checkpoint records older than the retention limit."""

        ids = self._checkpoint_ids(thread_id, checkpoint_ns)
        if len(ids) <= keep_count:
            return
        kept_ids = ids[:keep_count]
        stale_ids = ids[keep_count:]
        referenced_blob_keys = self._blob_keys_for_checkpoints(thread_id, checkpoint_ns, kept_ids)
        stale_blob_keys = self._blob_keys_for_checkpoints(thread_id, checkpoint_ns, stale_ids)
        delete_keys = {
            self._checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
            for checkpoint_id in stale_ids
        }
        delete_keys.update(
            self._writes_key(thread_id, checkpoint_ns, checkpoint_id) for checkpoint_id in stale_ids
        )
        delete_keys.update(stale_blob_keys - referenced_blob_keys)
        if delete_keys:
            self._client.delete(*delete_keys)
            self._client.srem(self._thread_keys_key(thread_id), *delete_keys)
        self._client.srem(self._checkpoint_ids_key(thread_id, checkpoint_ns), *stale_ids)

    def _blob_keys_for_checkpoints(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_ids: Sequence[str],
    ) -> set[str]:
        """Return blob keys referenced by checkpoint channel versions."""

        blob_keys: set[str] = set()
        if not checkpoint_ids:
            return blob_keys
        keys = [
            self._checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
            for checkpoint_id in checkpoint_ids
        ]
        for record in self._pipeline_hgetall(keys):
            versions = self._channel_versions_from_record(record)
            if versions is None:
                continue
            blob_keys.update(
                self._blob_key(thread_id, checkpoint_ns, channel, version)
                for channel, version in versions.items()
            )
        return blob_keys

    def _channel_versions_from_record(self, record: dict[Any, Any]) -> ChannelVersions | None:
        """Decode channel versions from a checkpoint hash, tolerating str/bytes field keys.

        Returns None when the hash has no serialized checkpoint field. Used by the pipelined
        prune path so blob-key discovery costs one round trip instead of per-checkpoint hgets.
        """

        checkpoint_record = record.get("checkpoint")
        if checkpoint_record is None:
            checkpoint_record = record.get(b"checkpoint")
        if checkpoint_record is None:
            return None
        checkpoint = self.serde.loads_typed(_decode_typed(_to_text(checkpoint_record)))
        return checkpoint.get("channel_versions", {})

    def _threads_key(self) -> str:
        """Return the set key containing all known thread IDs."""

        return f"{self._key_prefix}:threads"

    def _thread_keys_key(self, thread_id: str) -> str:
        """Return the per-thread cleanup key set."""

        return f"{self._key_prefix}:thread:{_component(thread_id)}:keys"

    def _thread_namespaces_key(self, thread_id: str) -> str:
        """Return the per-thread checkpoint namespace set key."""

        return f"{self._key_prefix}:thread:{_component(thread_id)}:namespaces"

    def _checkpoint_ids_key(self, thread_id: str, checkpoint_ns: str) -> str:
        """Return the checkpoint ID set key for a thread namespace."""

        return (
            f"{self._key_prefix}:thread:{_component(thread_id)}:"
            f"ns:{_component(checkpoint_ns)}:ids"
        )

    def _latest_checkpoint_key(self, thread_id: str, checkpoint_ns: str) -> str:
        """Return the latest checkpoint pointer key for a thread namespace."""

        return (
            f"{self._key_prefix}:thread:{_component(thread_id)}:"
            f"ns:{_component(checkpoint_ns)}:latest"
        )

    def _checkpoint_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        """Return the checkpoint record hash key."""

        return (
            f"{self._key_prefix}:thread:{_component(thread_id)}:"
            f"ns:{_component(checkpoint_ns)}:checkpoint:{_component(checkpoint_id)}"
        )

    def _writes_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        """Return the pending writes hash key for a checkpoint."""

        return (
            f"{self._key_prefix}:thread:{_component(thread_id)}:"
            f"ns:{_component(checkpoint_ns)}:writes:{_component(checkpoint_id)}"
        )

    def _blob_key(
        self,
        thread_id: str,
        checkpoint_ns: str,
        channel: str,
        version: str | int | float,
    ) -> str:
        """Return the channel blob hash key for a checkpoint channel version."""

        return (
            f"{self._key_prefix}:thread:{_component(thread_id)}:"
            f"ns:{_component(checkpoint_ns)}:blob:{_component(channel)}:{_component(str(version))}"
        )


def _thread_and_ns(config: RunnableConfig) -> tuple[str, str]:
    configurable = config["configurable"]
    return configurable["thread_id"], configurable.get("checkpoint_ns", "")


def _config_metadata(config: RunnableConfig | None) -> dict[str, str]:
    """Return safe checkpoint identifiers from runnable config."""

    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    return _checkpoint_metadata(
        str(configurable.get("thread_id", "unknown")),
        str(configurable.get("checkpoint_ns", "")),
        str(configurable.get("checkpoint_id", "")),
    )


def _checkpoint_metadata(
    thread_id: str,
    checkpoint_ns: str,
    checkpoint_id: str,
) -> dict[str, str]:
    """Return safe checkpoint metadata for logs without Redis key details."""

    return {
        "thread_id": thread_id or "unknown",
        "checkpoint_ns": checkpoint_ns,
        "checkpoint_id": checkpoint_id,
    }


def _log_checkpoint_start(
    operation: str,
    metadata: dict[str, str],
    **fields: Any,
) -> None:
    """Log a checkpoint operation start at DEBUG with safe scalar fields."""

    logger.debug(
        "checkpoint.%s.start thread_id=%s namespace=%s checkpoint_id=%s %s",
        operation,
        metadata["thread_id"],
        metadata["checkpoint_ns"],
        _short_checkpoint_id(metadata["checkpoint_id"]),
        _checkpoint_log_fields(fields),
    )


def _log_checkpoint_end(
    operation: str,
    started_at: float,
    metadata: dict[str, str],
    **fields: Any,
) -> None:
    """Log a successful checkpoint operation at DEBUG with elapsed milliseconds."""

    logger.debug(
        "checkpoint.%s.end thread_id=%s namespace=%s checkpoint_id=%s elapsed_ms=%.3f %s",
        operation,
        metadata["thread_id"],
        metadata["checkpoint_ns"],
        _short_checkpoint_id(str(fields.get("checkpoint_id") or metadata["checkpoint_id"])),
        (time.perf_counter() - started_at) * 1000,
        _checkpoint_log_fields(fields),
    )


def _log_checkpoint_error(
    operation: str,
    started_at: float,
    metadata: dict[str, str],
    exc: Exception,
    **fields: Any,
) -> None:
    """Log a failed checkpoint operation at ERROR and preserve the exception."""

    logger.error(
        (
            "checkpoint.%s.error thread_id=%s namespace=%s checkpoint_id=%s "
            "elapsed_ms=%.3f error_type=%s %s"
        ),
        operation,
        metadata["thread_id"],
        metadata["checkpoint_ns"],
        _short_checkpoint_id(str(fields.get("checkpoint_id") or metadata["checkpoint_id"])),
        (time.perf_counter() - started_at) * 1000,
        type(exc).__name__,
        _checkpoint_log_fields(fields),
    )


def _checkpoint_log_fields(fields: dict[str, Any]) -> str:
    """Format safe checkpoint diagnostic fields as key=value text."""

    parts: list[str] = []
    for key, value in fields.items():
        if key == "checkpoint_id":
            value = _short_checkpoint_id(str(value))
        parts.append(f"{key}={value}")
    return " ".join(parts)


def _short_checkpoint_id(value: str) -> str:
    """Return a short checkpoint identifier for correlation logs."""

    return value[:12] if value else "none"


def _encode_typed(value: tuple[str, bytes]) -> bytes:
    return _encode_typed_text(value).encode("utf-8")


def _encode_typed_text(value: tuple[str, bytes]) -> str:
    value_type, data = value
    return json.dumps(
        {
            "type": value_type,
            "data": base64.b64encode(data).decode("ascii"),
        },
        separators=(",", ":"),
    )


def _decode_typed(value: str) -> tuple[str, bytes]:
    parsed = json.loads(value)
    return parsed["type"], base64.b64decode(parsed["data"].encode("ascii"))


def _json_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def _component(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


def _to_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _thread_from_key(key: str, key_prefix: str) -> str:
    prefix = f"{key_prefix}:thread:"
    if not key.startswith(prefix):
        return ""
    encoded = key[len(prefix) :].split(":", 1)[0]
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii")).decode("utf-8")
