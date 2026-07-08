"""Shared Milvus result and filter normalization helpers."""

from __future__ import annotations

import json
from typing import Any


def _escape_filter_value(value: str) -> str:
    """Escape quotes in Milvus filter string values."""

    return value.replace("\\", "\\\\").replace('"', '\\"')


def _normalize_search_results(results: Any) -> list[dict[str, Any]]:
    """Normalize common Milvus search result shapes into metadata dictionaries."""

    rows = results[0] if isinstance(results, list) and results else results
    if rows is None:
        return []
    normalized: list[dict[str, Any]] = []
    for row in rows:
        entity = row.get("entity", row) if isinstance(row, dict) else getattr(row, "entity", {})
        if not isinstance(entity, dict):
            entity = {}
        record = dict(entity)
        if isinstance(row, dict):
            score = row.get("score", row.get("distance"))
        else:
            score = getattr(row, "score", getattr(row, "distance", None))
        if score is not None:
            record["score"] = float(score)
        if "id" not in record:
            row_id = row.get("id") if isinstance(row, dict) else getattr(row, "id", None)
            if row_id is not None:
                record["id"] = str(row_id)
        if "id" in record:
            record["id"] = str(record["id"])
        record["trigger_reasons"] = _normalize_trigger_reasons(record.get("trigger_reasons", []))
        normalized.append(record)
    return normalized


def _normalize_trigger_reasons(raw: Any) -> list[str]:
    """Normalize stored trigger reasons from JSON text or iterable values."""

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = [raw]
    else:
        parsed = raw
    if not isinstance(parsed, list):
        return []
    return [str(reason).strip() for reason in parsed if str(reason).strip()]
