"""Evaluation dataset ingestion, execution, and result persistence."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

DATASET_STATUS_READY = "ready"
EVAL_RUN_STATUS_FAILED = "failed"
EVAL_RUN_STATUS_RUNNING = "running"
EVAL_RUN_STATUS_SUCCEEDED = "succeeded"
CASE_STATUS_FAILED = "failed"
CASE_STATUS_SUCCEEDED = "succeeded"

AgentEventStreamer = Callable[
    [str, dict[str, Any]],
    AsyncIterator[tuple[str, dict[str, Any]]],
]
EvalJudge = Callable[[dict[str, Any], str], Any]
_SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[^'\"\s,}]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{12,}"),
]
_TRACE_ID_PART_PATTERN = re.compile(r"[^A-Za-z0-9_.:-]+")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp for eval records."""

    return datetime.now(UTC)


def elapsed_ms(started_at: float) -> int:
    """Return elapsed whole milliseconds since a monotonic start timestamp."""

    return max(0, int((time.perf_counter() - started_at) * 1000))


def sanitize_text(value: Any, *, limit: int = 2000) -> str:
    """Return a redacted and bounded one-line string for persisted eval diagnostics."""

    text = " ".join(str(value).split())
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_redact_match, text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def sanitize_metadata(value: Any) -> Any:
    """Recursively redact secret-looking fields and values before persisting metadata."""

    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            lowered = key_text.lower()
            secret_parts = ("api_key", "apikey", "token", "secret", "password")
            if any(part in lowered for part in secret_parts):
                result[key_text] = "[redacted]"
            else:
                result[key_text] = sanitize_metadata(item)
        return result
    if isinstance(value, list):
        return [sanitize_metadata(item) for item in value[:100]]
    if isinstance(value, str):
        return sanitize_text(value, limit=2000)
    if isinstance(value, int | float | bool) or value is None:
        return value
    return sanitize_text(value, limit=2000)


def preview_text(value: str, *, limit: int) -> str:
    """Return a redacted bounded output preview for eval case result listings."""

    return sanitize_text(value, limit=limit)


def safe_trace_id_part(value: Any, *, limit: int = 120) -> str:
    """Return a log-safe trace ID segment derived from user-provided eval case IDs."""

    normalized = _TRACE_ID_PART_PATTERN.sub("-", str(value or "unknown").strip())
    normalized = normalized.strip("-") or "unknown"
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit].rstrip("-") or "unknown"


def _redact_match(match: re.Match[str]) -> str:
    """Return a stable replacement for supported eval secret text patterns."""

    if match.lastindex:
        return f"{match.group(1)}=[redacted]"
    return "[redacted]"


class EvalExpectedRules(BaseModel):
    """Deterministic expected-output rule contract for one eval case."""

    contains_any: list[str] = Field(default_factory=list)
    contains_all: list[str] = Field(default_factory=list)
    not_contains_any: list[str] = Field(default_factory=list)
    regex_any: list[str] = Field(default_factory=list)

    @field_validator("contains_any", "contains_all", "not_contains_any", "regex_any")
    @classmethod
    def _validate_rule_items(cls, value: list[str]) -> list[str]:
        """Trim rule strings and reject blank entries."""

        result: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Expected rule entries must be non-empty strings.")
            result.append(item.strip())
        return result


class EvalCase(BaseModel):
    """JSONL case contract accepted by the first eval API version."""

    case_id: str = Field(min_length=1)
    user_id: str = Field(default="eval-user", min_length=1)
    session_id: str | None = Field(default=None)
    message: str = Field(min_length=1)
    timezone: str = Field(default="UTC", min_length=1)
    expected: EvalExpectedRules | None = None
    rubric: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("case_id", "user_id", "message", "timezone")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        """Trim required case fields and reject blanks."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("session_id", "rubric")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        """Trim optional case fields and reject blanks when present."""

        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @model_validator(mode="after")
    def _reject_future_contract_fields(self) -> EvalCase:
        """Keep the first JSONL contract single-turn and attachment-free."""

        return self


class EvalRunCreateRequest(BaseModel):
    """Request body for creating an asynchronous eval run."""

    dataset_id: str = Field(min_length=1)
    concurrency: int | None = Field(default=None, ge=1)
    tags: list[str] = Field(default_factory=list)

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        """Trim dataset IDs and reject blanks."""

        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty.")
        return value

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: list[str]) -> list[str]:
        """Trim eval tags and reject blank tag entries."""

        tags: list[str] = []
        for tag in value:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError("tags cannot contain blank values.")
            tags.append(tag.strip())
        return tags


@dataclass(frozen=True, slots=True)
class RuleJudgeResult:
    """Deterministic rule evaluation result for one case output."""

    passed: bool
    failures: list[str]


class EvalRuleJudge:
    """Evaluate deterministic contains and regex rules against Agent output."""

    def evaluate(self, expected: EvalExpectedRules | None, output: str) -> RuleJudgeResult:
        """Return pass/fail details for deterministic expected-output rules."""

        if expected is None:
            return RuleJudgeResult(passed=True, failures=[])
        failures: list[str] = []
        lowered_output = output.lower()
        contains_any_matched = any(
            item.lower() in lowered_output for item in expected.contains_any
        )
        if expected.contains_any and not contains_any_matched:
            failures.append("contains_any")
        for item in expected.contains_all:
            if item.lower() not in lowered_output:
                failures.append(f"contains_all:{item}")
        for item in expected.not_contains_any:
            if item.lower() in lowered_output:
                failures.append(f"not_contains_any:{item}")
        if expected.regex_any:
            matched = False
            for pattern in expected.regex_any:
                try:
                    if re.search(pattern, output, flags=re.IGNORECASE | re.MULTILINE):
                        matched = True
                        break
                except re.error:
                    failures.append(f"invalid_regex:{pattern}")
            has_invalid_regex = any(
                failure.startswith("invalid_regex:") for failure in failures
            )
            if not matched and not has_invalid_regex:
                failures.append("regex_any")
        return RuleJudgeResult(passed=not failures, failures=failures)


class MongoEvalStore:
    """Persist eval datasets, cases, runs, and per-case results in MongoDB."""

    def __init__(self, datasets: Any, cases: Any, runs: Any, results: Any) -> None:
        """Store Mongo collections and create best-effort indexes."""

        self._datasets = datasets
        self._cases = cases
        self._runs = runs
        self._results = results
        self._ensure_indexes()

    @classmethod
    def from_config(cls, config: Any) -> MongoEvalStore:
        """Build an eval store from Gateway Mongo configuration."""

        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("pymongo is required for Gateway evals.") from exc
        kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "authSource": config.auth_source,
            **config.client_timeout_kwargs(),
        }
        if config.username is not None:
            kwargs["username"] = config.username
        if config.password is not None:
            kwargs["password"] = config.password.get_secret_value()
        client = MongoClient(**kwargs)
        database = client[config.database]
        return cls(
            database[config.eval_datasets_collection],
            database[config.eval_cases_collection],
            database[config.eval_runs_collection],
            database[config.eval_case_results_collection],
        )

    def _ensure_indexes(self) -> None:
        """Create lookup indexes required by eval API queries."""

        for collection, specs in (
            (self._datasets, [([("dataset_id", 1)], True)]),
            (self._cases, [([("dataset_id", 1), ("case_id", 1)], True)]),
            (self._runs, [([("eval_run_id", 1)], True)]),
            (self._results, [([("eval_run_id", 1), ("case_id", 1)], True)]),
        ):
            create_index = getattr(collection, "create_index", None)
            if create_index is None:
                continue
            for keys, unique in specs:
                create_index(keys, unique=unique)

    def create_dataset(self, *, cases: list[EvalCase], filename: str = "") -> dict[str, Any]:
        """Persist a validated dataset and all of its cases."""

        dataset_id = f"dataset-{uuid4()}"
        now = utc_now()
        dataset = {
            "dataset_id": dataset_id,
            "filename": filename,
            "case_count": len(cases),
            "status": DATASET_STATUS_READY,
            "created_at": now,
            "updated_at": now,
        }
        self._datasets.insert_one(dataset)
        for case in cases:
            document = case.model_dump()
            if document["session_id"] is None:
                document["session_id"] = f"eval-{dataset_id}-{case.case_id}"
            document["dataset_id"] = dataset_id
            document["metadata"] = sanitize_metadata(document.get("metadata") or {})
            document["created_at"] = now
            self._cases.insert_one(document)
        return dict(dataset)

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        """Return one dataset document by ID."""

        document = self._datasets.find_one({"dataset_id": dataset_id})
        return dict(document) if document is not None else None

    def list_cases(self, dataset_id: str) -> list[dict[str, Any]]:
        """Return all cases for a dataset in stable case_id order."""

        cursor = self._cases.find({"dataset_id": dataset_id}).sort("case_id", 1)
        return [dict(item) for item in cursor]

    def create_run(
        self,
        *,
        dataset_id: str,
        case_count: int,
        concurrency: int,
        tags: list[str],
    ) -> dict[str, Any]:
        """Create a running eval run counter document."""

        now = utc_now()
        eval_run_id = f"eval-run-{uuid4()}"
        document = {
            "eval_run_id": eval_run_id,
            "dataset_id": dataset_id,
            "status": EVAL_RUN_STATUS_RUNNING,
            "case_count": case_count,
            "pending_count": case_count,
            "running_count": 0,
            "succeeded_count": 0,
            "failed_count": 0,
            "pass_count": 0,
            "fail_count": 0,
            "pass_rate": 0.0,
            "concurrency": concurrency,
            "tags": list(tags),
            "error_message": "",
            "started_at": now,
            "finished_at": None,
            "duration_ms": None,
            "updated_at": now,
        }
        self._runs.insert_one(document)
        return dict(document)

    def get_run(self, eval_run_id: str) -> dict[str, Any] | None:
        """Return one eval run document by ID."""

        document = self._runs.find_one({"eval_run_id": eval_run_id})
        return dict(document) if document is not None else None

    def mark_case_running(self, eval_run_id: str) -> None:
        """Move one case from pending to running counters."""

        self._runs.update_one(
            {"eval_run_id": eval_run_id},
            {"$inc": {"pending_count": -1, "running_count": 1}, "$set": {"updated_at": utc_now()}},
        )

    def mark_case_terminal(self, eval_run_id: str, result: dict[str, Any]) -> None:
        """Move one running case into succeeded or failed aggregate counters."""

        now = utc_now()
        passed = bool(result.get("passed"))
        succeeded = result.get("status") == CASE_STATUS_SUCCEEDED
        self._runs.update_one(
            {"eval_run_id": eval_run_id},
            {
                "$inc": {
                    "running_count": -1,
                    "succeeded_count": 1 if succeeded else 0,
                    "failed_count": 0 if succeeded else 1,
                    "pass_count": 1 if passed else 0,
                    "fail_count": 0 if passed else 1,
                },
                "$set": {"updated_at": now},
            },
        )
        self._refresh_pass_rate(eval_run_id)

    def store_case_result(self, eval_run_id: str, result: dict[str, Any]) -> None:
        """Upsert a case result and update aggregates only for the first write."""

        now = utc_now()
        result = dict(result)
        result["updated_at"] = now
        existing = self._results.find_one(
            {"eval_run_id": eval_run_id, "case_id": result["case_id"]}
        )
        update_result = self._results.update_one(
            {"eval_run_id": eval_run_id, "case_id": result["case_id"]},
            {"$set": result, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )
        inserted = getattr(update_result, "upserted_id", None) is not None
        if inserted or (update_result is None and existing is None):
            self.mark_case_terminal(eval_run_id, result)

    def finish_run(self, eval_run_id: str, *, status: str, error_message: str = "") -> None:
        """Mark an eval run terminal and fold unfinished cases into failed counters."""

        run = self.get_run(eval_run_id)
        started_at = run.get("started_at") if run else None
        duration_ms: int | None = None
        if isinstance(started_at, datetime):
            duration_ms = max(0, int((utc_now() - started_at).total_seconds() * 1000))
        incomplete_count = 0
        if status == EVAL_RUN_STATUS_FAILED and run is not None:
            incomplete_count = max(
                0,
                int(run.get("pending_count") or 0) + int(run.get("running_count") or 0),
            )
        pending_count = int(run.get("pending_count") or 0) if run is not None else 0
        running_count = int(run.get("running_count") or 0) if run is not None else 0
        self._runs.update_one(
            {"eval_run_id": eval_run_id},
            {
                "$inc": {
                    "failed_count": incomplete_count,
                    "fail_count": incomplete_count,
                },
                "$set": {
                    "status": status,
                    "error_message": preview_text(error_message, limit=1000),
                    "finished_at": utc_now(),
                    "duration_ms": duration_ms,
                    "pending_count": 0 if status == EVAL_RUN_STATUS_FAILED else pending_count,
                    "running_count": 0 if status == EVAL_RUN_STATUS_FAILED else running_count,
                    "updated_at": utc_now(),
                }
            },
        )
        self._refresh_pass_rate(eval_run_id)

    def list_results(self, eval_run_id: str, *, offset: int, limit: int) -> list[dict[str, Any]]:
        """Return a page of case results for one eval run."""

        cursor = (
            self._results.find({"eval_run_id": eval_run_id})
            .sort("case_id", 1)
            .skip(offset)
            .limit(limit)
        )
        return [dict(item) for item in cursor]

    def _refresh_pass_rate(self, eval_run_id: str) -> None:
        """Recompute pass rate from persisted aggregate pass/fail counters."""

        run = self.get_run(eval_run_id)
        if run is None:
            return
        completed = int(run.get("pass_count") or 0) + int(run.get("fail_count") or 0)
        pass_rate = (int(run.get("pass_count") or 0) / completed) if completed else 0.0
        self._runs.update_one({"eval_run_id": eval_run_id}, {"$set": {"pass_rate": pass_rate}})


def parse_jsonl_dataset(content: bytes) -> list[EvalCase]:
    """Parse and validate eval JSONL bytes into unique single-turn cases."""

    text = content.decode("utf-8")
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number} is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Line {line_number} must be a JSON object.")
        if "turns" in payload or "attachments" in payload:
            raise ValueError("Multi-turn and attachment eval cases are not supported yet.")
        try:
            case = EvalCase(**payload)
        except ValueError as exc:
            raise ValueError(f"Line {line_number} is invalid: {exc}") from exc
        if case.case_id in seen:
            raise ValueError(f"Duplicate case_id: {case.case_id}.")
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise ValueError("Dataset must contain at least one case.")
    return cases


async def run_eval_cases(
    *,
    store: MongoEvalStore,
    eval_run_id: str,
    agent_url: str,
    agent_streamer: AgentEventStreamer,
    cases: list[dict[str, Any]],
    concurrency: int,
    output_preview_chars: int,
    judge: EvalJudge | None = None,
) -> None:
    """Execute eval cases with bounded concurrency and thread-offloaded persistence."""

    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(case: dict[str, Any]) -> None:
        """Execute and judge a single eval case under the shared semaphore."""

        async with semaphore:
            started_at = time.perf_counter()
            await asyncio.to_thread(store.mark_case_running, eval_run_id)
            try:
                result = await execute_eval_case(
                    case=case,
                    eval_run_id=eval_run_id,
                    agent_url=agent_url,
                    agent_streamer=agent_streamer,
                    output_preview_chars=output_preview_chars,
                    judge=judge,
                )
            except Exception as exc:  # noqa: BLE001
                result = failed_eval_case_result(
                    case=case,
                    eval_run_id=eval_run_id,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    output_preview_chars=output_preview_chars,
                    started_at=started_at,
                )
            await asyncio.to_thread(store.store_case_result, eval_run_id, result)

    tasks = [asyncio.create_task(run_one(case)) for case in cases]
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.to_thread(
            store.finish_run,
            eval_run_id,
            status=EVAL_RUN_STATUS_FAILED,
            error_message="eval_run_canceled",
        )
        raise
    except Exception as exc:  # noqa: BLE001
        await asyncio.to_thread(
            store.finish_run,
            eval_run_id,
            status=EVAL_RUN_STATUS_FAILED,
            error_message=str(exc),
        )
        return
    failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        await asyncio.to_thread(
            store.finish_run,
            eval_run_id,
            status=EVAL_RUN_STATUS_FAILED,
            error_message=str(failures[0]),
        )
        return
    await asyncio.to_thread(store.finish_run, eval_run_id, status=EVAL_RUN_STATUS_SUCCEEDED)


def failed_eval_case_result(
    *,
    case: dict[str, Any],
    eval_run_id: str,
    error_type: str,
    error_message: str,
    output_preview_chars: int,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Build a failed result for unexpected case-level execution exceptions."""

    started_at = started_at if started_at is not None else time.perf_counter()
    trace_id = f"eval-{eval_run_id}-{safe_trace_id_part(case.get('case_id'))}"
    reason = f"agent_error:{error_type}"
    return {
        "eval_run_id": eval_run_id,
        "case_id": str(case.get("case_id") or ""),
        "trace_id": trace_id,
        "agent_run_id": "",
        "status": CASE_STATUS_FAILED,
        "passed": False,
        "score": 0.0,
        "output_preview": "",
        "rule_result": {"passed": False, "failures": [reason]},
        "judge_result": None,
        "failure_reason": reason,
        "agent_final_event": "error",
        "agent_error_message": preview_text(error_message, limit=output_preview_chars),
        "duration_ms": elapsed_ms(started_at),
    }


async def execute_eval_case(
    *,
    case: dict[str, Any],
    eval_run_id: str,
    agent_url: str,
    agent_streamer: AgentEventStreamer,
    output_preview_chars: int,
    judge: EvalJudge | None,
) -> dict[str, Any]:
    """Call Agent for one case, apply deterministic rules, then optional LLM judging."""

    started_at = time.perf_counter()
    trace_id = f"eval-{eval_run_id}-{safe_trace_id_part(case['case_id'])}"
    output_parts: list[str] = []
    final_event = ""
    error_message = ""
    try:
        async for event_name, data in agent_streamer(
            agent_url,
            {
                "session_id": case["session_id"],
                "user_id": case["user_id"],
                "message": case["message"],
                "timezone": case["timezone"],
                "trace_id": trace_id,
                "execution_id": trace_id,
                "source": "eval",
            },
        ):
            final_event = event_name
            if event_name == "delta":
                output_parts.append(str(data.get("content") or ""))
            if event_name in {"error", "canceled"}:
                error_message = str(data.get("message") or event_name)
                break
            if event_name in {"done", "ask"}:
                break
    except Exception as exc:  # noqa: BLE001
        final_event = "error"
        error_message = str(exc)
    output = "".join(output_parts)
    rule_result = EvalRuleJudge().evaluate(_expected_from_case(case), output)
    judge_result: dict[str, Any] | None = None
    passed = final_event == "done" and rule_result.passed
    failure_reason = "; ".join(rule_result.failures)
    if passed and case.get("rubric"):
        if judge is None:
            passed = False
            failure_reason = "judge_error:no_judge_configured"
            judge_result = {"judge_error": "no_judge_configured"}
        else:
            try:
                raw_judge = judge(case, output)
                if asyncio.iscoroutine(raw_judge):
                    raw_judge = await raw_judge
                judge_result = sanitize_metadata(dict(raw_judge))
                passed = bool(judge_result.get("passed"))
                if not passed:
                    failure_reason = preview_text(
                        str(judge_result.get("reason") or "judge_failed"),
                        limit=output_preview_chars,
                    )
            except Exception as exc:  # noqa: BLE001
                passed = False
                failure_reason = f"judge_error:{type(exc).__name__}"
                judge_result = {
                    "judge_error": preview_text(str(exc), limit=output_preview_chars)
                }
    if final_event != "done" and not failure_reason:
        failure_reason = preview_text(
            error_message or final_event or "agent_failed",
            limit=output_preview_chars,
        )
    safe_error_message = preview_text(error_message, limit=output_preview_chars)
    return {
        "eval_run_id": eval_run_id,
        "case_id": case["case_id"],
        "trace_id": trace_id,
        "agent_run_id": "",
        "status": CASE_STATUS_SUCCEEDED if final_event == "done" else CASE_STATUS_FAILED,
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "output_preview": preview_text(output, limit=output_preview_chars),
        "rule_result": {
            "passed": rule_result.passed,
            "failures": [
                preview_text(failure, limit=output_preview_chars)
                for failure in rule_result.failures
            ],
        },
        "judge_result": judge_result,
        "failure_reason": preview_text(failure_reason, limit=output_preview_chars),
        "agent_final_event": final_event,
        "agent_error_message": safe_error_message,
        "duration_ms": elapsed_ms(started_at),
    }


def _expected_from_case(case: dict[str, Any]) -> EvalExpectedRules | None:
    """Hydrate expected rules from a persisted case document."""

    expected = case.get("expected")
    if expected is None:
        return None
    if isinstance(expected, EvalExpectedRules):
        return expected
    if isinstance(expected, dict):
        return EvalExpectedRules(**expected)
    return None
