import asyncio
import json
import time
from collections.abc import Iterable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from orange_gateway import GatewayConfig, create_app
from orange_gateway.evals import (
    CASE_STATUS_SUCCEEDED,
    EVAL_RUN_STATUS_FAILED,
    MongoEvalStore,
    failed_eval_case_result,
    parse_jsonl_dataset,
    run_eval_cases,
)


class MemoryCursor:
    """Small cursor fake supporting sort, skip, limit, and iteration."""

    def __init__(self, documents: list[dict[str, object]]) -> None:
        """Store a copy of matched documents for cursor operations."""

        self._documents = [dict(document) for document in documents]

    def sort(self, key, direction=1):  # noqa: ANN001, ANN201
        """Sort documents by one field and return this cursor."""

        reverse = direction < 0
        self._documents.sort(key=lambda item: item.get(key, ""), reverse=reverse)
        return self

    def skip(self, count: int):  # noqa: ANN201
        """Drop the first count documents and return this cursor."""

        self._documents = self._documents[count:]
        return self

    def limit(self, count: int):  # noqa: ANN201
        """Keep at most count documents and return this cursor."""

        self._documents = self._documents[:count]
        return self

    def __iter__(self) -> Iterable[dict[str, object]]:
        """Iterate over cursor documents."""

        return iter(self._documents)


class MemoryCollection:
    """Tiny Mongo-like collection fake for eval API tests."""

    def __init__(self) -> None:
        """Initialize stored documents."""

        self.documents: list[dict[str, object]] = []

    def create_index(self, *args, **kwargs):  # noqa: ANN001, ANN003
        """Accept index creation without enforcing indexes."""

        return None

    def insert_one(self, document):  # noqa: ANN001
        """Append one document."""

        self.documents.append(dict(document))

    def find_one(self, filter):  # noqa: ANN001
        """Return the first document matching equality filters."""

        for document in self.documents:
            if self._matches(document, filter):
                return dict(document)
        return None

    def find(self, filter):  # noqa: ANN001
        """Return a cursor over documents matching equality filters."""

        return MemoryCursor(
            [document for document in self.documents if self._matches(document, filter)]
        )

    def update_one(self, filter, update, upsert=False):  # noqa: ANN001, ANN003
        """Apply simple Mongo-style updates to a matching document."""

        for document in self.documents:
            if self._matches(document, filter):
                document.update(update.get("$set", {}))
                for key, value in update.get("$setOnInsert", {}).items():
                    document.setdefault(key, value)
                for key, value in update.get("$inc", {}).items():
                    document[key] = int(document.get(key, 0)) + value
                return None
        if upsert:
            document = dict(filter)
            document.update(update.get("$setOnInsert", {}))
            document.update(update.get("$set", {}))
            for key, value in update.get("$inc", {}).items():
                document[key] = int(document.get(key, 0)) + value
            self.documents.append(document)
        return None

    def _matches(self, document: dict[str, object], filter: dict[str, object]) -> bool:
        """Return whether a document matches simple equality conditions."""

        return all(document.get(key) == value for key, value in filter.items())


async def _fake_agent_streamer(agent_url, payload):  # noqa: ANN001
    """Recordable Agent streamer fake that echoes a successful answer."""

    _ = agent_url
    assert payload["source"] == "eval"
    assert payload["trace_id"].startswith("eval-")
    yield "delta", {"content": f"answer for {payload['message']}"}
    yield "done", {"session_id": payload["session_id"]}


def _eval_store() -> MongoEvalStore:
    """Build an eval store backed by memory collections."""

    return MongoEvalStore(
        MemoryCollection(),
        MemoryCollection(),
        MemoryCollection(),
        MemoryCollection(),
    )


def test_smoke_eval_dataset_parses_and_documents_core_flows() -> None:
    """Verify the repository smoke eval JSONL follows the public dataset contract."""

    dataset_path = Path(__file__).resolve().parents[1] / "evals" / "smoke.jsonl"

    cases = parse_jsonl_dataset(dataset_path.read_bytes())

    assert [case.case_id for case in cases] == [
        "architecture-roles",
        "scheduled-task-worker",
        "eval-contract",
    ]
    assert all(case.user_id == "eval-smoke" for case in cases)
    assert cases[0].expected is not None
    assert "Agent" in cases[0].expected.contains_all
    assert "Gateway" in cases[0].expected.contains_all


def test_smoke_eval_dataset_runs_with_fake_agent_outputs() -> None:
    """Run the repository smoke eval dataset through the local eval executor."""

    dataset_path = Path(__file__).resolve().parents[1] / "evals" / "smoke.jsonl"
    cases = parse_jsonl_dataset(dataset_path.read_bytes())

    async def streamer(agent_url, payload):  # noqa: ANN001
        """Return deterministic smoke answers matching the sample expected rules."""

        _ = agent_url
        answers = {
            "architecture-roles": (
                "Agent 负责模型、工具、记忆和 workspace，Gateway 负责会话入口、审计、"
                "SSE 转发和任务 API。"
            ),
            "scheduled-task-worker": (
                "需要 orange-gateway-sw 这个 scheduler worker 常驻运行来扫描并触发任务。"
            ),
            "eval-contract": (
                "当前不支持多轮 turns，也不支持附件 attachments，只支持单轮文本 case。"
            ),
        }
        case_id = payload["trace_id"].rsplit("-", 1)[-1]
        if payload["trace_id"].endswith("architecture-roles"):
            case_id = "architecture-roles"
        elif payload["trace_id"].endswith("scheduled-task-worker"):
            case_id = "scheduled-task-worker"
        elif payload["trace_id"].endswith("eval-contract"):
            case_id = "eval-contract"
        yield "delta", {"content": answers[case_id]}
        yield "done", {"session_id": payload["session_id"]}

    async def run_test() -> dict[str, object]:
        """Create a run, execute all smoke cases, and return the final run document."""

        store = _eval_store()
        dataset = store.create_dataset(cases=cases, filename="smoke.jsonl")
        persisted_cases = store.list_cases(dataset["dataset_id"])
        run = store.create_run(
            dataset_id=dataset["dataset_id"],
            case_count=len(persisted_cases),
            concurrency=2,
            tags=["smoke"],
        )
        await run_eval_cases(
            store=store,
            eval_run_id=run["eval_run_id"],
            agent_url="http://agent.test",
            agent_streamer=streamer,
            cases=persisted_cases,
            concurrency=2,
            output_preview_chars=1000,
        )
        return {
            "run": store.get_run(run["eval_run_id"]),
            "results": store.list_results(run["eval_run_id"], offset=0, limit=10),
        }

    result = asyncio.run(run_test())

    run = result["run"]
    assert run["status"] == "succeeded"
    assert run["case_count"] == 3
    assert run["pass_count"] == 3
    assert run["fail_count"] == 0
    assert run["pass_rate"] == 1.0
    assert [item["case_id"] for item in result["results"]] == [
        "architecture-roles",
        "eval-contract",
        "scheduled-task-worker",
    ]


def _client(store: MongoEvalStore) -> TestClient:
    """Build a Gateway test client with evals using an in-memory store."""

    config = GatewayConfig(
        agent_url="http://agent.test",
        heartbeat={"enabled": False},
        scheduler={"notification": {"enabled": False}},
        evals={"default_concurrency": 1, "max_concurrency": 2},
    )
    return TestClient(
        create_app(
            config=config,
            eval_store=store,
            agent_streamer=_fake_agent_streamer,
            identity_initializer=lambda *_args, **_kwargs: None,
        )
    )


def test_parse_jsonl_dataset_rejects_duplicate_case_ids() -> None:
    """Verify JSONL upload validation catches duplicate case IDs."""

    content = b'{"case_id":"a","message":"one"}\n{"case_id":"a","message":"two"}\n'

    try:
        parse_jsonl_dataset(content)
    except ValueError as exc:
        assert "Duplicate case_id" in str(exc)
    else:
        raise AssertionError("duplicate case_id was accepted")


def test_parse_jsonl_dataset_rejects_future_contract_fields() -> None:
    """Verify unsupported turns and attachments fields return validation errors."""

    for content in (
        b'{"case_id":"a","message":"one","turns":[]}\n',
        b'{"case_id":"a","message":"one","attachments":[]}\n',
    ):
        try:
            parse_jsonl_dataset(content)
        except ValueError as exc:
            assert "not supported" in str(exc)
        else:
            raise AssertionError("unsupported future contract field was accepted")


def test_gateway_eval_upload_run_and_results() -> None:
    """Verify dataset upload, async run execution, and result pagination."""

    store = _eval_store()
    with _client(store) as client:
        body = "\n".join(
            [
                json.dumps(
                    {
                        "case_id": "case-1",
                        "message": "hello",
                        "expected": {"contains_all": ["answer", "hello"]},
                        "metadata": {"api_key": "secret"},
                    }
                ),
                json.dumps(
                    {
                        "case_id": "case-2",
                        "message": "bye",
                        "expected": {"contains_any": ["bye"]},
                    }
                ),
            ]
        )

        dataset_response = client.post("/v1/evals/datasets", content=body)
        assert dataset_response.status_code == 200
        dataset_id = dataset_response.json()["dataset_id"]
        assert dataset_response.json()["case_count"] == 2

        run_response = client.post(
            "/v1/evals/runs",
            json={"dataset_id": dataset_id, "concurrency": 1, "tags": ["smoke"]},
        )
        assert run_response.status_code == 200
        eval_run_id = run_response.json()["eval_run_id"]

        for _ in range(50):
            progress = client.get(f"/v1/evals/runs/{eval_run_id}").json()
            if progress["status"] == "succeeded":
                break
            time.sleep(0.02)
        assert progress["status"] == "succeeded"
        assert progress["pass_count"] == 2
        assert progress["pass_rate"] == 1.0

        results_response = client.get(f"/v1/evals/runs/{eval_run_id}/results?limit=10")
        assert results_response.status_code == 200
        results = results_response.json()["results"]
        assert [result["case_id"] for result in results] == ["case-1", "case-2"]
        assert results[0]["trace_id"] == f"eval-{eval_run_id}-case-1"
        assert results[0]["passed"] is True
        cases = store.list_cases(dataset_id)
        assert cases[0]["metadata"]["api_key"] == "[redacted]"


def test_gateway_eval_multipart_upload() -> None:
    """Verify dataset upload accepts a multipart file field named file."""

    store = _eval_store()
    client = _client(store)
    body = json.dumps({"case_id": "case-1", "message": "hello"})

    response = client.post(
        "/v1/evals/datasets",
        files={"file": ("cases.jsonl", body, "application/jsonl")},
    )

    assert response.status_code == 200
    dataset_id = response.json()["dataset_id"]
    assert store.get_dataset(dataset_id)["filename"] == "cases.jsonl"


def test_gateway_eval_raw_upload_rejects_invalid_and_empty_body() -> None:
    """Verify malformed and empty raw JSONL uploads return 422."""

    client = _client(_eval_store())

    invalid = client.post("/v1/evals/datasets", content="{not json}\n")
    empty = client.post("/v1/evals/datasets", content="\n")

    assert invalid.status_code == 422
    assert "not valid JSON" in invalid.json()["detail"]
    assert empty.status_code == 422
    assert "at least one case" in empty.json()["detail"]


def test_gateway_eval_llm_judge_failure_marks_case_failed() -> None:
    """Verify rubric judge failures are persisted without rerunning the Agent case."""

    store = _eval_store()

    async def judge(case, output):  # noqa: ANN001
        """Return a failing judge result for rubric-backed cases."""

        _ = (case, output)
        return {"passed": False, "score": 0.2, "reason": "rubric mismatch"}

    config = GatewayConfig(
        agent_url="http://agent.test",
        heartbeat={"enabled": False},
        scheduler={"notification": {"enabled": False}},
        evals={"default_concurrency": 1, "max_concurrency": 1},
    )
    with TestClient(
        create_app(
            config=config,
            eval_store=store,
            agent_streamer=_fake_agent_streamer,
            eval_judge=judge,
            identity_initializer=lambda *_args, **_kwargs: None,
        )
    ) as client:
        dataset = client.post(
            "/v1/evals/datasets",
            content=json.dumps({"case_id": "case-1", "message": "hello", "rubric": "strict"}),
        ).json()
        eval_run_id = client.post(
            "/v1/evals/runs", json={"dataset_id": dataset["dataset_id"]}
        ).json()["eval_run_id"]

        for _ in range(50):
            results = client.get(f"/v1/evals/runs/{eval_run_id}/results").json()["results"]
            if results:
                break
            time.sleep(0.02)

    assert results[0]["passed"] is False
    assert results[0]["failure_reason"] == "rubric mismatch"


def test_gateway_eval_rubric_without_judge_marks_case_failed() -> None:
    """Verify rubric-backed cases fail explicitly when no judge is configured."""

    store = _eval_store()
    with _client(store) as client:
        dataset = client.post(
            "/v1/evals/datasets",
            content=json.dumps({"case_id": "case-1", "message": "hello", "rubric": "strict"}),
        ).json()
        eval_run_id = client.post(
            "/v1/evals/runs", json={"dataset_id": dataset["dataset_id"]}
        ).json()["eval_run_id"]

        for _ in range(50):
            results = client.get(f"/v1/evals/runs/{eval_run_id}/results").json()["results"]
            if results:
                break
            time.sleep(0.02)

    assert results[0]["passed"] is False
    assert results[0]["failure_reason"] == "judge_error:no_judge_configured"
    assert results[0]["judge_result"] == {"judge_error": "no_judge_configured"}


def test_gateway_eval_rule_failure_skips_judge() -> None:
    """Verify deterministic rule failures prevent unnecessary judge calls."""

    store = _eval_store()
    judge_calls = []

    async def judge(case, output):  # noqa: ANN001
        """Record unexpected judge invocations."""

        judge_calls.append((case, output))
        return {"passed": True}

    config = GatewayConfig(
        agent_url="http://agent.test",
        heartbeat={"enabled": False},
        scheduler={"notification": {"enabled": False}},
        evals={"default_concurrency": 1, "max_concurrency": 1},
    )
    with TestClient(
        create_app(
            config=config,
            eval_store=store,
            agent_streamer=_fake_agent_streamer,
            eval_judge=judge,
            identity_initializer=lambda *_args, **_kwargs: None,
        )
    ) as client:
        dataset = client.post(
            "/v1/evals/datasets",
            content=json.dumps(
                {
                    "case_id": "case-1",
                    "message": "hello",
                    "expected": {"contains_all": ["missing"]},
                    "rubric": "strict",
                }
            ),
        ).json()
        eval_run_id = client.post(
            "/v1/evals/runs", json={"dataset_id": dataset["dataset_id"]}
        ).json()["eval_run_id"]

        for _ in range(50):
            results = client.get(f"/v1/evals/runs/{eval_run_id}/results").json()["results"]
            if results:
                break
            time.sleep(0.02)

    assert judge_calls == []
    assert results[0]["passed"] is False
    assert results[0]["failure_reason"] == "contains_all:missing"


def test_gateway_eval_case_agent_error_completes_run_with_failed_case() -> None:
    """Verify one Agent error fails only that case while the run reaches succeeded."""

    async def streamer(agent_url, payload):  # noqa: ANN001
        """Return one successful case and one failed Agent event."""

        _ = agent_url
        if payload["message"] == "bad":
            yield "error", {"message": "agent failed"}
            return
        yield "delta", {"content": "answer good"}
        yield "done", {"session_id": payload["session_id"]}

    store = _eval_store()
    config = GatewayConfig(
        agent_url="http://agent.test",
        heartbeat={"enabled": False},
        scheduler={"notification": {"enabled": False}},
        evals={"default_concurrency": 2, "max_concurrency": 2},
    )
    with TestClient(
        create_app(
            config=config,
            eval_store=store,
            agent_streamer=streamer,
            identity_initializer=lambda *_args, **_kwargs: None,
        )
    ) as client:
        dataset = client.post(
            "/v1/evals/datasets",
            content="\n".join(
                [
                    json.dumps({"case_id": "case-1", "message": "good"}),
                    json.dumps({"case_id": "case-2", "message": "bad"}),
                ]
            ),
        ).json()
        eval_run_id = client.post(
            "/v1/evals/runs",
            json={"dataset_id": dataset["dataset_id"], "concurrency": 2},
        ).json()["eval_run_id"]

        for _ in range(50):
            run = client.get(f"/v1/evals/runs/{eval_run_id}").json()
            if run["status"] == "succeeded":
                break
            time.sleep(0.02)

    assert run["status"] == "succeeded"
    assert run["pending_count"] == 0
    assert run["running_count"] == 0
    assert run["succeeded_count"] == 1
    assert run["failed_count"] == 1
    assert run["pass_count"] == 1
    assert run["fail_count"] == 1
    assert run["pass_rate"] == 0.5


def test_gateway_eval_duplicate_result_upsert_does_not_double_count() -> None:
    """Verify repeated result writes do not increment aggregate counters twice."""

    store = _eval_store()
    run = store.create_run(dataset_id="dataset-1", case_count=1, concurrency=1, tags=[])
    store.mark_case_running(run["eval_run_id"])
    result = {
        "eval_run_id": run["eval_run_id"],
        "case_id": "case-1",
        "trace_id": "trace-1",
        "agent_run_id": "",
        "status": CASE_STATUS_SUCCEEDED,
        "passed": True,
        "score": 1.0,
        "output_preview": "ok",
        "rule_result": {"passed": True, "failures": []},
        "judge_result": None,
        "failure_reason": "",
        "agent_final_event": "done",
        "agent_error_message": "",
        "duration_ms": 1,
    }

    store.store_case_result(run["eval_run_id"], result)
    store.store_case_result(run["eval_run_id"], result)

    updated = store.get_run(run["eval_run_id"])
    assert updated["running_count"] == 0
    assert updated["succeeded_count"] == 1
    assert updated["pass_count"] == 1
    assert updated["fail_count"] == 0


def test_gateway_eval_redacts_secret_values_in_results() -> None:
    """Verify output previews, errors, and metadata redact secret-shaped values."""

    async def streamer(agent_url, payload):  # noqa: ANN001
        """Emit secret-looking output and an error message for redaction checks."""

        _ = (agent_url, payload)
        yield "delta", {"content": "api_key=sk-abcdef1234567890 bearer abcdefghijklmnop"}
        yield "error", {"message": "token=sk-error1234567890"}

    store = _eval_store()
    config = GatewayConfig(
        agent_url="http://agent.test",
        heartbeat={"enabled": False},
        scheduler={"notification": {"enabled": False}},
        evals={"default_concurrency": 1, "max_concurrency": 1},
    )
    with TestClient(
        create_app(
            config=config,
            eval_store=store,
            agent_streamer=streamer,
            identity_initializer=lambda *_args, **_kwargs: None,
        )
    ) as client:
        dataset = client.post(
            "/v1/evals/datasets",
            content=json.dumps(
                {
                    "case_id": "case-1",
                    "message": "hello",
                    "metadata": {"note": "api_key=sk-meta1234567890"},
                }
            ),
        ).json()
        eval_run_id = client.post(
            "/v1/evals/runs", json={"dataset_id": dataset["dataset_id"]}
        ).json()["eval_run_id"]

        for _ in range(50):
            results = client.get(f"/v1/evals/runs/{eval_run_id}/results").json()["results"]
            if results:
                break
            time.sleep(0.02)

    rendered = json.dumps(
        {"results": results, "cases": store.list_cases(dataset["dataset_id"])},
        default=str,
    )
    assert "sk-" not in rendered
    assert "[redacted]" in rendered


def test_failed_eval_case_result_uses_case_start_time() -> None:
    """Verify unexpected case failures preserve elapsed execution duration."""

    result = failed_eval_case_result(
        case={"case_id": "case-1"},
        eval_run_id="eval-run-1",
        error_type="RuntimeError",
        error_message="failed",
        output_preview_chars=100,
        started_at=time.perf_counter() - 1.0,
    )

    assert result["duration_ms"] >= 900


def test_run_eval_cases_cancellation_marks_run_failed() -> None:
    """Verify canceled eval background tasks finish the run instead of staying running."""

    async def never_finishes(agent_url, payload):  # noqa: ANN001
        """Block forever so the test can cancel the eval task."""

        _ = (agent_url, payload)
        await asyncio.Event().wait()
        yield "done", {}

    async def run_test() -> None:
        """Start one eval run, cancel it, and assert terminal counters."""

        store = _eval_store()
        run = store.create_run(dataset_id="dataset-1", case_count=1, concurrency=1, tags=[])
        task = asyncio.create_task(
            run_eval_cases(
                store=store,
                eval_run_id=run["eval_run_id"],
                agent_url="http://agent.test",
                agent_streamer=never_finishes,
                cases=[
                    {
                        "case_id": "case-1",
                        "user_id": "eval-user",
                        "session_id": "session-1",
                        "message": "hello",
                        "timezone": "UTC",
                    }
                ],
                concurrency=1,
                output_preview_chars=100,
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        updated = store.get_run(run["eval_run_id"])
        assert updated["status"] == EVAL_RUN_STATUS_FAILED
        assert updated["pending_count"] == 0
        assert updated["running_count"] == 0
        assert updated["failed_count"] == 1
        assert updated["fail_count"] == 1

    asyncio.run(run_test())
