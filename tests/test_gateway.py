"""Tests for the gateway: auth, routing, fallback, cache, streaming, accounting."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from models.utils import Router
from src.gateway.api import create_app
from src.gateway.backends import BackendError, Completion, HttpBackend, StubBackend, build_backend
from src.gateway.service import CircuitBreaker, GatewayService, NoTierAvailable
from src.gateway.store import AnswerCache, Store
from src.inference import RoutingEngine

ASK = [{"role": "user", "content": "easy question"}]
HARD = [{"role": "user", "content": "hard question"}]


class KeywordRouter(Router):
    """The small tier can only handle prompts that contain 'easy'."""

    def predict_success(self, prompts):
        return np.array([[0.9 if "easy" in p else 0.1, 0.95] for p in prompts])

    def predict_usage(self, prompts):
        return ["chat"], np.ones((len(prompts), 1))


@pytest.fixture
def service():
    config = {
        "tiers": [{"name": n, "backend": "stub", "price": p, "max_new_tokens": 50} for n, p in [("small", 1), ("large", 5)]],
        "gateway": {"cache_size": 8, "cache_ttl_seconds": 60, "failure_threshold": 2,
                    "cooldown_seconds": 60, "max_prompt_chars": 200},
    }
    engine = RoutingEngine(KeywordRouter(), ["small", "large"], 0.5)
    return GatewayService(config, engine=engine, store=Store(":memory:"))


@pytest.fixture
def api(service):
    client = TestClient(create_app(service))
    client.headers["Authorization"] = f"Bearer {service.store.create_key('alice')}"
    return client


def test_routes_by_difficulty(service):
    assert service.complete(ASK, "a").tier == "small"
    assert service.complete(HARD, "a").tier == "large"
    assert service.complete(ASK, "a", threshold=0.92).tier == "large"


def test_cache_is_private_to_each_client_and_free(service):
    first = service.complete(ASK, "a")
    again = service.complete(ASK, "a")
    assert not first.cached and again.cached and again.cost == 0 and again.text == first.text
    assert not service.complete(ASK, "b").cached
    assert not service.complete(ASK, "a", temperature=0.7).cached


def test_fallback_then_circuit_breaker(service):
    broken = service.backends["small"] = StubBackend("small", fail=True)
    for index in range(4):
        result = service.complete([{"role": "user", "content": f"easy {index}"}], "a")
        assert result.tier == "large" and result.fallbacks == ["small"]
    assert broken.calls == 2  # paused after two failures


def test_all_tiers_down_is_recorded(service):
    service.backends = {n: StubBackend(n, fail=True) for n in ("small", "large")}
    with pytest.raises(NoTierAvailable):
        service.complete(ASK, "a")
    assert service.store.summary("client")[0]["errors"] == 1


def test_pinned_model_never_falls_back(service):
    service.backends["small"] = StubBackend("small", fail=True)
    with pytest.raises(NoTierAvailable):
        service.complete(ASK, "a", model="small")


def test_no_fallback_after_partial_answer(service):
    class Half(StubBackend):
        def stream(self, *args):
            yield "partial"
            raise BackendError("cut")

    service.backends["small"] = Half()
    pieces = []
    with pytest.raises(NoTierAvailable):
        for item in service.stream(ASK, "a"):
            pieces.append(item)
    assert pieces == ["partial"] and service.backends["large"].calls == 0


def test_breaker_recovers():
    breaker = CircuitBreaker(1, cooldown=0)
    breaker.failure("x")
    assert breaker.available("x")


def test_cache_eviction_and_expiry():
    cache = AnswerCache(2, 60)
    for key in "abc":
        cache.put(key, key)
    assert cache.get("a") is None and cache.get("c") == "c"
    expired = AnswerCache(2, -1)
    expired.put("a", 1)
    assert expired.get("a") is None


def test_keys_are_hashed_and_revocable():
    store = Store(":memory:")
    key = store.create_key("bob")
    assert key not in str([tuple(r) for r in store._db.execute("SELECT * FROM api_keys")])
    assert store.client_for(key) == "bob"
    assert store.revoke_key("bob") and store.client_for(key) is None
    with pytest.raises(ValueError):
        store.summary("client; DROP TABLE requests")


def test_api_requires_a_valid_key(service):
    client = TestClient(create_app(service))
    body = {"messages": ASK}
    assert client.post("/v1/chat/completions", json=body).status_code == 401
    assert client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/health").json()["status"] == "ok"


def test_api_chat_usage_and_metrics(api):
    body = api.post("/v1/chat/completions", json={"messages": ASK}).json()
    assert body["choices"][0]["message"]["content"] == "[small] easy question"
    assert body["routing"]["tier"] == "small" and body["usage"]["total_tokens"] > 0
    assert api.get("/v1/usage").json()[0]["requests"] == 1
    assert 'aiguilleur_requests_total{status="ok",tier="small",usage="chat"} 1.0' in api.get("/metrics").text
    assert [m["id"] for m in api.get("/v1/models").json()["data"]] == ["auto", "small", "large"]


@pytest.mark.parametrize("change, status", [
    ({"model": "gpt-unknown"}, 400), ({"messages": []}, 422), ({"temperature": 9}, 422),
    ({"messages": [{"role": "user", "content": "  "}]}, 400),
    ({"messages": [{"role": "user", "content": "x" * 500}]}, 400),
])
def test_api_rejects_invalid_requests(api, change, status):
    assert api.post("/v1/chat/completions", json={"messages": ASK, **change}).status_code == status


def test_api_streaming(api):
    response = api.post("/v1/chat/completions", json={"messages": ASK, "stream": True})
    events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "[small] easy question"
    assert chunks[-1]["routing"]["tier"] == "small"


def test_truncated_answers_are_reported(api):
    for _ in range(2):  # the second answer comes from the cache
        body = api.post("/v1/chat/completions", json={"messages": ASK, "max_tokens": 2}).json()
        assert body["choices"][0]["finish_reason"] == "length"
    full = api.post("/v1/chat/completions", json={"messages": ASK}).json()
    assert full["choices"][0]["finish_reason"] == "stop"


def test_api_returns_503_when_everything_fails(api, service):
    service.backends = {n: StubBackend(n, fail=True) for n in ("small", "large")}
    assert api.post("/v1/chat/completions", json={"messages": ASK}).status_code == 503


def test_admin_is_closed_by_default(api, monkeypatch):
    monkeypatch.delenv("AIGUILLEUR_ADMIN_KEY", raising=False)
    assert api.get("/admin/usage").status_code == 403
    monkeypatch.setenv("AIGUILLEUR_ADMIN_KEY", "test-admin")
    assert api.get("/admin/usage").status_code == 403
    assert api.get("/admin/usage", headers={"Authorization": "Bearer test-admin"}).status_code == 200


def test_http_backend_parses_events_and_errors():
    sse = ('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
           'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\ndata: [DONE]\n\n')
    good = HttpBackend("m", "http://x/v1", transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse)))
    assert good.complete(ASK, 10, 0.0) == Completion("Hello", 7, 2)
    bad = HttpBackend("m", "http://x/v1", transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(BackendError):
        bad.complete(ASK, 10, 0.0)


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        build_backend({"name": "x", "backend": "magic"})
