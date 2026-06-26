"""Scheduler shard coordination implementations."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from typing import Any, Protocol

from orange_gateway.scheduling.constants import DEFAULT_SHARD_COUNT

logger = logging.getLogger("orange_gateway.scheduler")

class ShardCoordinator(Protocol):
    """Coordinator interface that tells a worker which logical shards it owns."""

    def start(self) -> None:
        """Register this worker with the coordination backend."""

    def stop(self) -> None:
        """Release worker registration and shard leases."""

    def owned_shards(self) -> list[int]:
        """Return logical shard IDs currently owned by this worker."""


class StaticShardCoordinator:
    """Local coordinator for tests or single-worker deployments."""

    def __init__(self, shards: Iterable[int]) -> None:
        """Store the fixed shard set this worker should scan."""

        self._shards = sorted({int(shard) for shard in shards})

    def start(self) -> None:
        """No-op registration for static shard ownership."""

    def stop(self) -> None:
        """No-op release for static shard ownership."""

    def owned_shards(self) -> list[int]:
        """Return the configured static shard IDs."""

        return list(self._shards)


class ZooKeeperShardCoordinator:
    """ZooKeeper-backed worker registration and logical shard lease coordinator."""

    def __init__(
        self,
        *,
        hosts: str,
        namespace: str,
        worker_id: str,
        shard_count: int = DEFAULT_SHARD_COUNT,
    ) -> None:
        """Configure ZooKeeper paths and worker identity without opening a session."""

        self._hosts = hosts
        self._namespace = namespace.rstrip("/")
        self._worker_id = worker_id
        self._shard_count = shard_count
        self._client: Any | None = None
        self._owned_shards: set[int] = set()
        self._zk_state: Any | None = None
        self._worker_registered = False

    def start(self) -> None:
        """Open a ZooKeeper session and register the worker ephemeral node."""

        try:
            from kazoo.client import KazooClient
            from kazoo.protocol.states import KazooState
        except ImportError as exc:
            raise RuntimeError("kazoo is required for ZooKeeper scheduler coordination.") from exc

        client = KazooClient(hosts=self._hosts)
        client.add_listener(self._handle_state_change)
        client.start()
        self._zk_state = getattr(client, "state", KazooState.CONNECTED)
        workers_path = f"{self._namespace}/workers"
        shards_path = f"{self._namespace}/shards"
        client.ensure_path(workers_path)
        client.ensure_path(shards_path)
        self._client = client
        self._rebalance()

    def stop(self) -> None:
        """Release any shard leases held by this worker and close the session."""

        if self._client is None:
            return
        shards_path = f"{self._namespace}/shards"
        for shard_id in list(self._owned_shards):
            path = f"{shards_path}/{shard_id}"
            try:
                data, _ = self._client.get(path)
                if data.decode() == self._worker_id:
                    self._client.delete(path)
            except Exception:
                logger.debug("scheduler.zk.release_failed shard_id=%s", shard_id, exc_info=True)
        self._owned_shards.clear()
        self._worker_registered = False
        self._client.stop()
        self._client.close()
        self._client = None

    def owned_shards(self) -> list[int]:
        """Refresh ZooKeeper membership and return currently leased shards."""

        if not self._zookeeper_connected():
            self._owned_shards.clear()
            return []
        self._rebalance()
        return sorted(self._owned_shards)

    def _handle_state_change(self, state: Any) -> None:
        """Track Kazoo connection state and drop local leases while disconnected."""

        self._zk_state = state
        logger.info(
            "scheduler.zk.state_changed worker_id=%s state=%s",
            self._worker_id,
            self._zk_state_name(state),
        )
        if not self._zookeeper_connected():
            self._owned_shards.clear()
            self._worker_registered = False

    def _zookeeper_connected(self) -> bool:
        """Return whether the latest known Kazoo state allows ZooKeeper operations."""

        if self._client is None:
            return False
        if self._zk_state is None:
            return True
        return self._zk_state_name(self._zk_state) == "CONNECTED"

    def _zk_state_name(self, state: Any) -> str:
        """Normalize Kazoo state constants and test doubles to comparable names."""

        name = getattr(state, "name", None)
        if name is None:
            name = getattr(state, "value", None)
        if name is None:
            name = str(state)
        return str(name).rsplit(".", maxsplit=1)[-1].upper()

    def _connection_error_types(self) -> tuple[type[BaseException], ...]:
        """Return Kazoo exception classes that represent temporary connection loss."""

        try:
            from kazoo import exceptions as kazoo_exceptions
        except ImportError as exc:
            raise RuntimeError("kazoo is required for ZooKeeper scheduler coordination.") from exc

        names = ("ConnectionLoss", "SessionExpiredError", "ConnectionClosedError")
        return tuple(
            error_type
            for name in names
            if isinstance(error_type := getattr(kazoo_exceptions, name, None), type)
        )

    def _handle_temporary_connection_error(self, exc: Exception) -> None:
        """Forget local leases after a temporary ZooKeeper connection failure."""

        self._owned_shards.clear()
        self._worker_registered = False
        logger.warning(
            "scheduler.zk.connection_unavailable worker_id=%s state=%s error=%s",
            self._worker_id,
            self._zk_state_name(self._zk_state),
            exc.__class__.__name__,
        )

    def _ensure_worker_registered(self) -> None:
        """Create or validate this worker's ephemeral registration node."""

        if self._client is None or self._worker_registered:
            return
        try:
            from kazoo.exceptions import NodeExistsError, NoNodeError
        except ImportError as exc:
            raise RuntimeError("kazoo is required for ZooKeeper scheduler coordination.") from exc

        worker_path = f"{self._namespace}/workers/{self._worker_id}"
        try:
            self._client.create(worker_path, self._worker_id.encode(), ephemeral=True)
            self._worker_registered = True
        except NodeExistsError:
            try:
                data, _ = self._client.get(worker_path)
            except NoNodeError:
                self._client.create(worker_path, self._worker_id.encode(), ephemeral=True)
                self._worker_registered = True
                return
            if data.decode() != self._worker_id:
                self._client.delete(worker_path)
                self._client.create(worker_path, self._worker_id.encode(), ephemeral=True)
            self._worker_registered = True

    def _rebalance(self) -> None:
        """Claim target shards when connected and ignore temporary connection loss."""

        if self._client is None:
            return
        if not self._zookeeper_connected():
            self._owned_shards.clear()
            return
        try:
            from kazoo.exceptions import NodeExistsError, NoNodeError
        except ImportError as exc:
            raise RuntimeError("kazoo is required for ZooKeeper scheduler coordination.") from exc

        try:
            self._ensure_worker_registered()
            workers_path = f"{self._namespace}/workers"
            shards_path = f"{self._namespace}/shards"
            worker_ids = sorted(self._client.get_children(workers_path))
            assignments = assign_shards(worker_ids, self._shard_count)
            target = set(assignments.get(self._worker_id, []))

            for shard_id in sorted(self._owned_shards - target):
                path = f"{shards_path}/{shard_id}"
                try:
                    data, _ = self._client.get(path)
                    if data.decode() == self._worker_id:
                        self._client.delete(path)
                except NoNodeError:
                    pass
                self._owned_shards.discard(shard_id)

            for shard_id in sorted(target):
                path = f"{shards_path}/{shard_id}"
                try:
                    self._client.create(path, self._worker_id.encode(), ephemeral=True)
                    self._owned_shards.add(shard_id)
                except NodeExistsError:
                    try:
                        data, _ = self._client.get(path)
                    except NoNodeError:
                        logger.debug("scheduler.zk.shard_claim_raced shard_id=%s", shard_id)
                        continue
                    if data.decode() == self._worker_id:
                        self._owned_shards.add(shard_id)
        except Exception as exc:
            if isinstance(exc, self._connection_error_types()):
                self._handle_temporary_connection_error(exc)
                return
            raise




def assign_shards(worker_ids: Iterable[str], shard_count: int) -> dict[str, list[int]]:
    """Assign fixed logical shards evenly across sorted worker IDs."""

    if shard_count < 1:
        raise ValueError("shard_count must be at least 1.")
    workers = sorted({worker_id for worker_id in worker_ids if worker_id})
    assignments = {worker_id: [] for worker_id in workers}
    if not workers:
        return assignments
    for shard_id in range(shard_count):
        worker_id = workers[shard_id % len(workers)]
        assignments[worker_id].append(shard_id)
    return assignments


def stable_task_shard(task_id: str, shard_count: int = DEFAULT_SHARD_COUNT) -> int:
    """Return a deterministic shard ID for a task ID."""

    if shard_count < 1:
        raise ValueError("shard_count must be at least 1.")
    digest = hashlib.sha256(task_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


