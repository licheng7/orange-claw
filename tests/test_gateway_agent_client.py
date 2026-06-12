import asyncio

from orange_gateway.agent_client import cancel_agent_session, stream_agent_events


def test_stream_agent_events_disables_read_timeout_for_long_agent_runs(monkeypatch) -> None:  # noqa: ANN001
    captured_timeout = None

    class FakeResponse:
        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args) -> None:  # noqa: ANN002
            return None

        def raise_for_status(self) -> None:
            return None

        async def aiter_text(self):  # noqa: ANN201
            yield 'event: done\ndata: {"session_id":"abc"}\n\n'

    class FakeClient:
        def __init__(self, *, timeout) -> None:  # noqa: ANN001
            nonlocal captured_timeout
            captured_timeout = timeout

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args) -> None:  # noqa: ANN002
            return None

        def stream(self, method, url, json):  # noqa: ANN001
            assert method == "POST"
            assert url == "http://agent.test/v1/chat/stream"
            assert json == {"session_id": "abc"}
            return FakeResponse()

    monkeypatch.setattr("orange_gateway.agent_client.httpx.AsyncClient", FakeClient)

    events = asyncio.run(
        async_collect(stream_agent_events("http://agent.test", {"session_id": "abc"}))
    )

    assert events == [("done", {"session_id": "abc"})]
    assert captured_timeout is not None
    assert captured_timeout.read is None
    assert captured_timeout.connect == 10.0


def test_cancel_agent_session_posts_cancel_payload(monkeypatch) -> None:  # noqa: ANN001
    calls = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "status": "canceled",
                "session_id": "abc",
                "canceled_count": 1,
                "trace_id": "trace-1",
            }

    class FakeClient:
        def __init__(self, *, timeout) -> None:  # noqa: ANN001
            calls.append(("timeout", timeout))

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args) -> None:  # noqa: ANN002
            return None

        async def post(self, url, json):  # noqa: ANN001
            calls.append(("post", url, json))
            return FakeResponse()

    monkeypatch.setattr("orange_gateway.agent_client.httpx.AsyncClient", FakeClient)

    response = asyncio.run(
        cancel_agent_session(
            "http://agent.test",
            {"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
        )
    )

    assert response == {
        "status": "canceled",
        "session_id": "abc",
        "canceled_count": 1,
        "trace_id": "trace-1",
    }
    assert calls[1] == (
        "post",
        "http://agent.test/v1/chat/cancel",
        {"session_id": "abc", "user_id": "user-1", "trace_id": "trace-1"},
    )


async def async_collect(aiter):  # noqa: ANN001, ANN201
    return [event async for event in aiter]
