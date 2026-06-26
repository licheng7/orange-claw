"""Turn-scoped coordination for future-intent tools."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from threading import Lock
from typing import Any, Literal

FutureIntentKind = Literal["scheduled_task", "heartbeat"]

_MAX_TRACKED_TRACES = 2048
_TURN_INTENTS: OrderedDict[str, FutureIntentKind] = OrderedDict()
_LOCK = Lock()


def trace_id_from_runtime(runtime: Any | None) -> str:
    """Return the request trace_id from a RunnableConfig-like runtime object."""

    value = _runtime_value(runtime, "trace_id")
    return "" if value is None else str(value).strip()


def current_intent(trace_id: str) -> FutureIntentKind | None:
    """Return the future-intent kind already created for a trace, if any."""

    normalized = trace_id.strip()
    if not normalized:
        return None
    with _LOCK:
        kind = _TURN_INTENTS.get(normalized)
        if kind is not None:
            _TURN_INTENTS.move_to_end(normalized)
        return kind


def register_intent(trace_id: str, kind: FutureIntentKind) -> None:
    """Record a successfully created future-intent kind for one traced turn."""

    normalized = trace_id.strip()
    if not normalized:
        return
    with _LOCK:
        _TURN_INTENTS[normalized] = kind
        _TURN_INTENTS.move_to_end(normalized)
        while len(_TURN_INTENTS) > _MAX_TRACKED_TRACES:
            _TURN_INTENTS.popitem(last=False)


def clear_intents_for_tests() -> None:
    """Clear registry state for unit tests that exercise same-trace behavior."""

    with _LOCK:
        _TURN_INTENTS.clear()


def _runtime_value(runtime: Any | None, key: str) -> object | None:
    """Read one key from configurable or metadata runtime mappings."""

    if not isinstance(runtime, Mapping):
        return None
    configurable = runtime.get("configurable")
    if isinstance(configurable, Mapping) and key in configurable:
        return configurable[key]
    metadata = runtime.get("metadata")
    if isinstance(metadata, Mapping):
        return metadata.get(key)
    return None
