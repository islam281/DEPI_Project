from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import pytest
from fastapi.testclient import TestClient

from src.backend.config import Settings
from src.backend.core.exceptions import BackendError, ProviderLimited
from src.backend.core.security import RateLimiter
from src.backend.main import create_app


@pytest.mark.parametrize("failure,status,code", [
    (BackendError(), 503, "agent_unavailable"), (ProviderLimited(), 429, "provider_rate_limited"),
    (RuntimeError("SECRET_KEY stack trace"), 500, "internal_error"),
])
def test_safe_failures_and_error_cors(client, fake, failure, status, code):
    fake.failure = failure
    response = client.post("/api/chat", json={"question": "سؤال"}, headers={"Origin": "http://localhost:5173"})
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert "SECRET" not in response.text and "trace" not in response.text
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.json()["request_id"] == response.headers["x-request-id"]


def test_timeout_does_not_release_worker_or_start_a_replacement(fake):
    fake.delay = .25
    app = create_app(agent=fake, settings=Settings(request_timeout_seconds=.04, rate_limit_requests=100))
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"question": "سؤال"})
        assert response.status_code == 504
        assert not fake.finished.is_set()
        second = client.post("/api/chat", json={"question": "بديل"})
        assert second.status_code == 503 and second.json()["error"]["code"] == "agent_busy"
        assert len(fake.calls) == 1
        assert client.get("/api/health").json()["agent_busy"] is True
    assert fake.finished.is_set() and fake.closed


def test_concurrent_call_is_bounded_and_health_stays_responsive(fake):
    fake.delay = .2
    with TestClient(create_app(agent=fake)) as client, ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(client.post, "/api/chat", json={"question": "أول"})
        assert fake.started.wait(2)
        started = perf_counter()
        assert client.get("/api/health").status_code == 200
        assert perf_counter() - started < .15
        assert client.post("/api/chat", json={"question": "ثانٍ"}).status_code == 503
        assert pending.result().status_code == 200
        assert len(fake.calls) == 1


def test_ip_limit_cannot_be_bypassed_by_changing_session_or_forwarded_header(fake):
    app = create_app(agent=fake, settings=Settings(rate_limit_requests=1))
    with TestClient(app) as client:
        assert client.post("/api/chat", json={"question": "سؤال", "session_id": "one"}).status_code == 200
        response = client.post("/api/chat", json={"question": "سؤال", "session_id": "two"}, headers={"X-Forwarded-For": "8.8.8.8"})
        assert response.status_code == 429 and int(response.headers["retry-after"]) > 0
        assert response.json()["error"]["code"] == "rate_limited"
        assert len(fake.calls) == 1


def test_rate_limit_cleanup_and_capacity():
    from src.backend.core.exceptions import RateLimited
    now = [0.0]
    limiter = RateLimiter(Settings(rate_limit_requests=1, rate_limit_max_clients=1, rate_limit_window_seconds=10), clock=lambda: now[0])
    limiter.check("one")
    with pytest.raises(RateLimited):
        limiter.check("two")
    now[0] = 11
    limiter.check("two")
    assert len(limiter._clients) == 1


def test_cors_is_explicit_and_docs_health_are_available(client, fake):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    for origin, allowed in [("http://localhost:5173", True), ("https://untrusted.example", False)]:
        response = client.options("/api/chat", headers={"Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})
        assert ("access-control-allow-origin" in response.headers) is allowed
    assert fake.calls == []
    assert client.get("/missing").json()["error"]["code"] == "http_error"


def test_settings_reject_wildcard_origins_and_invalid_limits(monkeypatch):
    from pydantic import ValidationError
    for value in ["*", "https://site.example/", "https://user:password@site.example"]:
        with pytest.raises(ValidationError):
            Settings(cors_origins=(value,))
    monkeypatch.setenv("NATEQ_BACKEND_CORS_ORIGINS", '["https://nateq.example"]')
    monkeypatch.setenv("NATEQ_BACKEND_MAX_SESSIONS", "10")
    assert Settings.from_env().cors_origins == ("https://nateq.example",)
    assert Settings.from_env().max_sessions == 10
