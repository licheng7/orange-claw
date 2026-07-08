# ruff: noqa: I001,F403,F405
from tests.agent_fakes import *  # noqa: F403

import threading

import orange_agent.service.app as agent_service_app

def test_agent_health_endpoint() -> None:
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "orange-agent"}


def test_agent_ready_reports_disabled_cancel_bus() -> None:
    """Verify readiness exposes disabled optional cancel bus state."""

    config = AgentConfig(
        provider_name="gpt1",
        api_key="secret-key",
        base_url="https://example.test/v1",
        model="fake-model",
        cancel_bus={"enabled": False},
        memory={"post_turn_jobs": {"enabled": False}},
    )
    client = TestClient(create_app(config=config))

    response = client.get("/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["components"]["cancel_bus"]["status"] == "disabled"
    assert payload["components"]["post_turn_kafka"]["status"] == "disabled"


def test_lifespan_closes_cached_post_turn_publisher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify shutdown closes the cached Kafka publisher through the async cleanup path."""

    class FakeKafkaPublisher:
        """Kafka publisher fake that records stop calls."""

        def __init__(self, config) -> None:  # noqa: ANN001
            """Record construction state for the fake publisher."""

            self.config = config
            self.stopped = False

        async def stop(self) -> None:
            """Record that shutdown stopped the cached publisher."""

            self.stopped = True

    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            cancel_bus={"enabled": False},
            memory={"enabled": True, "post_turn_jobs": {"enabled": True, "kafka": {"enabled": True}}},
        ),
        runtime=FakeRuntime(),
    )
    monkeypatch.setattr(agent_service_app, "KafkaJsonProducer", FakeKafkaPublisher)
    app = create_app(agent=agent)

    publisher = agent_service_app._post_turn_publisher_for_app(app, agent.config)
    assert isinstance(publisher, FakeKafkaPublisher)

    asyncio.run(agent_service_app._close_post_turn_publisher(app))

    assert publisher.stopped is True
    assert getattr(app.state, "post_turn_publisher", None) is None



def test_onboarding_memory_endpoint_writes_user_identity() -> None:
    """Verify completed onboarding data is stored under the dedicated identity key."""

    store = FakeOnboardingMemoryStore()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {
                "assistant_name": "小橘子",
                "assistant_identity": "智能助手",
                "thinking_style": "严谨",
                "speaking_style": "简洁",
                "user_name": "李雷",
                "user_occupation": "工程师",
                "gender_preference": "男",
                "address_preference": "先生",
                "content_preferences": "测试优先",
                "user_address": "主人",
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    document = json.loads(value["content"])
    assert document["type"] == "user_identity"
    assert document["fields"] == {
        "assistant_name": "小橘子",
        "assistant_identity": "智能助手",
        "thinking_style": "严谨",
        "speaking_style": "简洁",
        "user_name": "李雷",
        "user_occupation": "工程师",
        "gender_preference": "男",
        "user_address": "主人",
    }
    assert tuple(document["fields"]) == IDENTITY_FIELD_KEYS
    assert document["onboarding_id"] == "onboarding:user-1"
    assert document["session_id"] == "session-1"
    assert document["source"] == "onboarding"
    assert "/memories/user_preferences.json" not in {
        key for _, key in store.items
    }



def test_onboarding_memory_endpoint_replays_same_execution_id_without_duplicate_write() -> None:
    """Verify identical onboarding retries return the existing durable write result."""

    store = FakeOnboardingMemoryStore()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))
    payload = {
        "user_id": "user-1",
        "session_id": "session-1",
        "onboarding_id": "onboarding:user-1",
        "execution_id": "exec-1",
        "onboarding_data": {"user_name": "李雷"},
    }

    first_response = client.post("/v1/memory/onboarding", json=payload)
    second_response = client.post("/v1/memory/onboarding", json=payload)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert len(store.put_calls) == 1
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    document = json.loads(value["content"])
    assert document["execution_id"] == "exec-1"
    assert document["fields"]["user_name"] == "李雷"



def test_onboarding_memory_endpoint_conflicts_same_execution_id_different_payload() -> None:
    """Verify execution IDs cannot be replayed with different onboarding content."""

    store = FakeOnboardingMemoryStore()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))

    first_response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "execution_id": "exec-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )
    second_response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "execution_id": "exec-1",
            "onboarding_data": {"user_name": "韩梅梅"},
        },
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 409
    assert len(store.put_calls) == 1



def test_onboarding_memory_endpoint_writes_normalized_preferences() -> None:
    """Verify onboarding memory uses cleaned LLM output when normalization succeeds."""

    store = FakeOnboardingMemoryStore()
    normalizer = FakeOnboardingNormalizerModel(
        json.dumps(
            {
                "user_occupation": "程序员",
                "speaking_style": "",
                "assistant_name": "小橘子",
                "unknown": "ignored",
            },
            ensure_ascii=False,
        )
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {
                "user_occupation": "程序元",
                "speaking_style": "随便吧",
                "content_preferences": "should not persist",
            },
        },
    )

    assert response.status_code == 200
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    fields = json.loads(value["content"])["fields"]
    assert fields["user_occupation"] == "程序员"
    assert fields["assistant_name"] == "小橘子"
    assert fields["speaking_style"] == ""
    assert tuple(fields) == IDENTITY_FIELD_KEYS
    assert normalizer.prompts



def test_onboarding_memory_endpoint_falls_back_when_normalization_returns_invalid_json() -> None:
    """Verify invalid model output does not block onboarding memory writes."""

    store = FakeOnboardingMemoryStore()
    normalizer = FakeOnboardingNormalizerModel("not-json")
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_occupation": "程序元", "user_name": "李雷"},
        },
    )

    assert response.status_code == 200
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    fields = json.loads(value["content"])["fields"]
    assert fields["user_occupation"] == "程序元"
    assert fields["user_name"] == "李雷"
    assert tuple(fields) == IDENTITY_FIELD_KEYS



def test_onboarding_normalize_endpoint_returns_cleaned_data_without_memory_write() -> None:
    """Verify normalize-only onboarding cleanup does not persist identity memory."""

    store = FakeOnboardingMemoryStore()
    normalizer = FakeOnboardingNormalizerModel(
        json.dumps(
            {
                "assistant_name": "橘橘橘",
                "user_name": "李雷",
                "content_preferences": "ignored",
            },
            ensure_ascii=False,
        )
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding/normalize",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {
                "assistant_name": "你叫橘橘橘",
                "user_name": "我的名字是李雷",
            },
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "onboarding_data": {"assistant_name": "橘橘橘", "user_name": "李雷"},
    }
    assert store.items == {}
    assert "你叫橘橘橘" in normalizer.prompts[0]



def test_onboarding_normalize_endpoint_rejects_disabled_normalization() -> None:
    """Verify normalize-only endpoint requires LLM normalization to be enabled."""

    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "onboarding_normalization": {"enabled": False}},
        ),
        runtime=None,
        memory_store=FakeOnboardingMemoryStore(),
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/onboarding/normalize",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Onboarding normalization is disabled."



def test_onboarding_normalize_endpoint_rejects_missing_model() -> None:
    """Verify normalize-only endpoint fails when no model adapter or config exists."""

    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "onboarding_normalization": {"enabled": True}},
        ),
        runtime=None,
        memory_store=FakeOnboardingMemoryStore(),
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/onboarding/normalize",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Onboarding normalization model is not configured."



def test_onboarding_normalize_endpoint_rejects_invalid_json() -> None:
    """Verify normalize-only endpoint fails instead of falling back on invalid JSON."""

    normalizer = FakeOnboardingNormalizerModel("not-json")
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=FakeOnboardingMemoryStore(),
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding/normalize",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Onboarding normalization returned invalid JSON."



def test_onboarding_normalize_endpoint_rejects_timeout() -> None:
    """Verify normalize-only endpoint reports timeout without fallback persistence."""

    normalizer = FakeOnboardingNormalizerModel(TimeoutError("slow model"))
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=FakeOnboardingMemoryStore(),
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding/normalize",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "slow model"



def test_onboarding_normalize_and_write_endpoint_persists_cleaned_data() -> None:
    """Verify strict normalize-and-write stores only LLM-cleaned identity data."""

    store = FakeOnboardingMemoryStore()
    normalizer = FakeOnboardingNormalizerModel(
        json.dumps(
            {
                "assistant_name": "橘橘橘",
                "user_name": "李雷",
                "content_preferences": "ignored",
            },
            ensure_ascii=False,
        )
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding/normalize-and-write",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {
                "assistant_name": "你叫橘橘橘",
                "user_name": "我的名字是李雷",
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["onboarding_data"] == {
        "assistant_name": "橘橘橘",
        "user_name": "李雷",
    }
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    fields = json.loads(value["content"])["fields"]
    assert fields["assistant_name"] == "橘橘橘"
    assert fields["user_name"] == "李雷"
    assert tuple(fields) == IDENTITY_FIELD_KEYS



def test_onboarding_normalize_and_write_endpoint_replays_without_renormalizing() -> None:
    """Verify normalize-and-write retries reuse the stored normalized result."""

    store = FakeOnboardingMemoryStore()
    normalizer = FakeOnboardingNormalizerModel(
        json.dumps({"user_name": "李雷"}, ensure_ascii=False)
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))
    payload = {
        "user_id": "user-1",
        "session_id": "session-1",
        "onboarding_id": "onboarding:user-1",
        "execution_id": "exec-normalize-1",
        "onboarding_data": {"user_name": "我的名字是李雷"},
    }

    first_response = client.post("/v1/memory/onboarding/normalize-and-write", json=payload)
    second_response = client.post("/v1/memory/onboarding/normalize-and-write", json=payload)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert second_response.json()["onboarding_data"] == {"user_name": "李雷"}
    assert len(normalizer.prompts) == 1
    assert len(store.put_calls) == 1



def test_onboarding_normalize_and_write_endpoint_rejects_invalid_json_without_write() -> None:
    """Verify strict normalize-and-write does not fallback or write on invalid JSON."""

    store = FakeOnboardingMemoryStore()
    normalizer = FakeOnboardingNormalizerModel("not-json")
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={
                "enabled": True,
                "onboarding_normalization": {
                    "enabled": True,
                    "model": "normalize-model",
                    "url": "https://normalize.example.test/v1",
                    "api_key": "normalize-key",
                    "timeout_seconds": 1,
                },
            },
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent, onboarding_normalizer_model=normalizer))

    response = client.post(
        "/v1/memory/onboarding/normalize-and-write",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Onboarding normalization returned invalid JSON."
    assert store.items == {}



def test_onboarding_memory_endpoint_updates_existing_onboarding_entries() -> None:
    """Verify repeated onboarding writes replace stable onboarding entries."""

    store = FakeOnboardingMemoryStore()
    initial_document = {
        "version": 1,
        "type": "user_identity",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "fields": {"assistant_name": "旧值", "user_name": "旧名"},
        "onboarding_id": "onboarding:user-1",
        "session_id": "session-1",
        "source": "onboarding",
    }
    store.put(
        ("orange-agent", "user-1", "filesystem"),
        "/memories/user_identity.json",
        {"content": json.dumps(initial_document), "encoding": "utf-8"},
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))

    for name in ("李雷", "韩梅梅"):
        response = client.post(
            "/v1/memory/onboarding",
            json={
                "user_id": "user-1",
                "session_id": "session-1",
                "onboarding_id": "onboarding:user-1",
                "onboarding_data": {"user_name": name},
            },
        )
        assert response.status_code == 200

    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    fields = json.loads(value["content"])["fields"]
    assert fields["assistant_name"] == "旧值"
    assert fields["user_name"] == "韩梅梅"
    assert tuple(fields) == IDENTITY_FIELD_KEYS



def test_user_identity_init_endpoint_creates_fixed_empty_fields() -> None:
    """Verify new users get a fixed-key identity document with empty string values."""

    store = FakeOnboardingMemoryStore()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/user-identity/init",
        json={"user_id": "user-1", "session_id": "session-1"},
    )

    assert response.status_code == 200
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    document = json.loads(value["content"])
    assert document["type"] == "user_identity"
    assert document["fields"] == {field: "" for field in IDENTITY_FIELD_KEYS}
    assert document["session_id"] == "session-1"
    assert document["source"] == "gateway_user_created"



def test_user_identity_init_endpoint_replays_same_execution_id_without_duplicate_write() -> None:
    """Verify identity initialization retries do not write the same execution twice."""

    store = FakeOnboardingMemoryStore()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))
    payload = {
        "user_id": "user-1",
        "session_id": "session-1",
        "execution_id": "exec-init-1",
    }

    first_response = client.post("/v1/memory/user-identity/init", json=payload)
    second_response = client.post("/v1/memory/user-identity/init", json=payload)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert len(store.put_calls) == 1
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    document = json.loads(value["content"])
    assert document["execution_id"] == "exec-init-1"



def test_user_identity_init_endpoint_conflicts_same_execution_id_different_payload() -> None:
    """Verify identity initialization execution IDs reject different replays."""

    store = FakeOnboardingMemoryStore()
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))

    first_response = client.post(
        "/v1/memory/user-identity/init",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "execution_id": "exec-init-1",
        },
    )
    second_response = client.post(
        "/v1/memory/user-identity/init",
        json={
            "user_id": "user-1",
            "session_id": "session-2",
            "execution_id": "exec-init-1",
        },
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 409
    assert len(store.put_calls) == 1



def test_user_identity_init_endpoint_repairs_without_overwriting_values() -> None:
    """Verify repeated identity initialization only restores fixed missing keys."""

    store = FakeOnboardingMemoryStore()
    store.put(
        ("orange-agent", "user-1", "filesystem"),
        "/memories/user_identity.json",
        {
            "content": json.dumps(
                {
                    "type": "user_identity",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "fields": {
                        "assistant_name": "旧值",
                        "unknown": "ignored",
                    },
                }
            ),
            "encoding": "utf-8",
        },
    )
    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True, "namespace_prefix": "orange-agent"},
        ),
        runtime=None,
        memory_store=store,
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/user-identity/init",
        json={"user_id": "user-1", "session_id": "session-2"},
    )

    assert response.status_code == 200
    value = store.items[
        (("orange-agent", "user-1", "filesystem"), "/memories/user_identity.json")
    ]
    fields = json.loads(value["content"])["fields"]
    assert fields["assistant_name"] == "旧值"
    assert fields["user_name"] == ""
    assert tuple(fields) == IDENTITY_FIELD_KEYS



def test_onboarding_memory_endpoint_rejects_disabled_memory() -> None:
    """Verify disabled long-term memory returns a clear failure instead of writing."""

    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": False},
        ),
        runtime=None,
        memory_store=FakeOnboardingMemoryStore(),
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Agent memory is disabled."



def test_onboarding_memory_endpoint_rejects_missing_memory_store() -> None:
    """Verify enabled memory without a store returns a clear failure."""

    agent = AgentHandle(
        config=AgentConfig(
            provider_name="gpt1",
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="fake-model",
            memory={"enabled": True},
        ),
        runtime=None,
        memory_store=None,
    )
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/v1/memory/onboarding",
        json={
            "user_id": "user-1",
            "session_id": "session-1",
            "onboarding_id": "onboarding:user-1",
            "onboarding_data": {"user_name": "李雷"},
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Agent memory store is not configured."
