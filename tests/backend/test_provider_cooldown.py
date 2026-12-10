"""Actual service/adapter gates with synthetic HTTP responses and a virtual clock.

No model, PDF, index, graph build, credential, or external request is needed.
"""
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import src.agentic.service as agent_module
from src.agentic.service import AgentService, ProviderRateLimitError
from src.backend.adapters.agent_adapter import AgentAdapter
from src.backend.config import Settings
from src.backend.core.exceptions import ProviderLimited
from src.backend.main import create_app


def quota_response(unit="TPM", retry="2"):
    return httpx.Response(429, headers={"retry-after": retry},
        json={"error": {"message": f"Synthetic rate limit for {unit}; private-body-marker"}})


@pytest.mark.parametrize("unit,scope,retry,expected", [
    ("TPM", "minute", "2", 2), ("RPM", "minute", "1.2", 2),
    ("ITPM", "minute", "0", 1), ("OTPM", "minute", "3", 3),
    ("TPD", "daily", "2", None), ("RPD", "daily", "2", None),
    ("TPM and TPD", "daily", "2", None), ("unknown", "unknown", "2", None),
    ("TPM", "minute", "not-a-number", None), ("TPM", "minute", "-1", None),
    ("TPM", "minute", "nan", None), ("TPM", "minute", "inf", None),
])
def test_classifies_only_explicit_limit_and_valid_wait(unit, scope, retry, expected):
    error = agent_module._provider_limit(quota_response(unit, retry))
    assert error.scope == scope and error.retry_after == expected
    assert "private-body-marker" not in str(error)


def bound_service(monkeypatch, now):
    monkeypatch.setattr(agent_module, "monotonic", lambda: now[0])
    registry = SimpleNamespace(get_book=lambda book_id=None: {"book_id": book_id or "book_a", "title": "Test book"})
    manager = SimpleNamespace(registry=registry, list_books=lambda: [
        {"book_id": "book_a", "title": "Test book", "is_default": True},
        {"book_id": "book_b", "title": "Other test book", "is_default": False},
    ])
    service = AgentService(manager=manager)
    runtime = service.runtime_for("book_a")

    class Graph:
        def __init__(self):
            self.calls = []
            self.quota_on_next = None

        def invoke(self, state, config):
            self.calls.append(config["configurable"]["thread_id"])
            if self.quota_on_next is not None:
                response, self.quota_on_next = self.quota_on_next, None
                runtime._after_response(response)
                # A graph that attempts another node is still blocked in-flight.
                runtime._before_request(None)
            return {"final_answer": "اختبار محلي", "status": "conversational"}

    graph = Graph()
    runtime._module = SimpleNamespace(graph=graph)
    return service, runtime, graph


def test_second_question_recovers_after_trusted_wait_without_new_service_or_lost_session(monkeypatch):
    now = [100.0]
    service, runtime, graph = bound_service(monkeypatch, now)
    assert service.answer("first", book_id="book_a", session_id="guest")["status"] == "conversational"
    graph.quota_on_next = quota_response()
    with pytest.raises(ProviderRateLimitError) as initial:
        service.answer("second", book_id="book_a", session_id="guest")
    assert initial.value.scope == "minute" and initial.value.retry_after == 2
    with pytest.raises(ProviderRateLimitError):
        service.answer("too soon", book_id="book_b", session_id="guest")
    assert len(graph.calls) == 2 and "book_b" not in service._runtimes
    now[0] += 3
    # Moving time alone cannot send a model request.
    assert len(graph.calls) == 2
    assert service.answer("manual continuation", book_id="book_a", session_id="guest")["status"] == "conversational"
    assert service.runtime_for("book_a") is runtime
    assert runtime.namespace.graph is graph
    assert len(set(graph.calls)) == 1  # Same checkpoint thread and guest context.
    assert len(graph.calls) == 3
    service.close()


PROBE = agent_module.QUOTA_PROBE_INTERVAL_SECONDS


@pytest.mark.parametrize("unit,retry", [("TPD", "2"), ("unknown", "2"), ("TPM", "bad")])
def test_untrusted_wait_admits_one_manual_probe_only_after_interval(monkeypatch, unit, retry):
    now = [100.0]
    service, runtime, graph = bound_service(monkeypatch, now)
    graph.quota_on_next = quota_response(unit, retry)
    with pytest.raises(ProviderRateLimitError) as initial:
        service.answer("first", book_id="book_a", session_id="guest")
    assert initial.value.retry_after is None and not initial.value.preflight
    now[0] += PROBE - 1
    with pytest.raises(ProviderRateLimitError) as early:
        service.answer("too early", book_id="book_a", session_id="guest")
    assert early.value.preflight and early.value.retry_after is None
    assert len(graph.calls) == 1
    now[0] += 200000
    # Moving time alone never sends a model request.
    assert len(graph.calls) == 1
    assert service.answer("manual probe", book_id="book_a", session_id="guest")["status"] == "conversational"
    assert len(graph.calls) == 2 and len(set(graph.calls)) == 1
    assert not service._quota_blocked and not runtime._quota_blocked
    service.close()


def test_failed_probe_blocks_again_for_a_full_interval(monkeypatch):
    now = [100.0]
    service, _, graph = bound_service(monkeypatch, now)
    graph.quota_on_next = quota_response("TPD")
    with pytest.raises(ProviderRateLimitError):
        service.answer("first", book_id="book_a", session_id="guest")
    now[0] += PROBE
    graph.quota_on_next = quota_response("TPD")
    with pytest.raises(ProviderRateLimitError) as probe:
        service.answer("probe", book_id="book_a", session_id="guest")
    assert probe.value.scope == "daily" and not probe.value.preflight
    assert len(graph.calls) == 2
    now[0] += PROBE - 1
    with pytest.raises(ProviderRateLimitError):
        service.answer("still early", book_id="book_a", session_id="guest")
    assert len(graph.calls) == 2
    now[0] += 1
    assert service.answer("second probe", book_id="book_a", session_id="guest")["status"] == "conversational"
    assert len(graph.calls) == 3
    service.close()


def test_repeated_early_requests_do_not_postpone_the_probe(monkeypatch):
    now = [100.0]
    service, _, graph = bound_service(monkeypatch, now)
    graph.quota_on_next = quota_response("TPD")
    with pytest.raises(ProviderRateLimitError):
        service.answer("first", book_id="book_a", session_id="guest")
    for _ in range(5):
        now[0] += PROBE / 10
        with pytest.raises(ProviderRateLimitError):
            service.answer("early", book_id="book_a", session_id="guest")
    now[0] += PROBE / 2
    assert service.answer("probe", book_id="book_a", session_id="guest")["status"] == "conversational"
    service.close()


def test_manual_call_releases_other_books_shared_client_latch(monkeypatch):
    now = [100.0]
    service, runtime_a, graph = bound_service(monkeypatch, now)
    runtime_b = service.runtime_for("book_b")
    # Both runtimes hook the same shared provider client, so both observe one 429.
    for runtime in (runtime_a, runtime_b):
        runtime._after_response(quota_response())
    with pytest.raises(ProviderRateLimitError) as early:
        service.answer("too soon", book_id="book_a", session_id="guest")
    assert early.value.preflight and graph.calls == []
    now[0] += 3
    assert service.answer("manual", book_id="book_a", session_id="guest")["status"] == "conversational"
    assert not runtime_b._quota_blocked
    # An in-flight request through book_b's hook is no longer rejected by a stale latch.
    runtime_b._before_request(None)
    service.close()


@pytest.mark.parametrize("value", [0, 59, -1, float("nan"), float("inf"), 86401, True])
def test_probe_interval_rejects_unsafe_values(value):
    with pytest.raises(ValueError):
        agent_module._probe_seconds(value)
    with pytest.raises(ValueError):
        AgentAdapter(project_root="unused", service_factory=lambda: None, quota_probe_seconds=value)


def test_adapter_probe_and_preflight_rejections_keep_session_turns(monkeypatch):
    now = [100.0]
    service, runtime, graph = bound_service(monkeypatch, now)
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service, clock=lambda: now[0])
    settings = Settings(rate_limit_requests=100, max_turns_per_session=3, max_sessions=2)
    app = create_app(agent=adapter, settings=settings)
    with TestClient(app) as client:
        sessions = app.state.chat_service.sessions
        assert client.post("/api/chat", json={"question": "first", "session_id": "guest"}).status_code == 200
        graph.quota_on_next = quota_response("TPD")
        limited = client.post("/api/chat", json={"question": "second", "session_id": "guest"})
        assert limited.status_code == 429 and limited.json()["error"]["rate_limit"]["scope"] == "daily"
        assert "retry-after" not in limited.headers
        turns = sessions._sessions[("guest", "book_a")].turns
        assert turns == 2  # The graph ran, so this turn counts.
        for index in range(6):
            now[0] += 10
            blocked = client.post("/api/chat", json={"question": "again", "session_id": "guest"})
            assert blocked.status_code == 429
            assert blocked.json()["error"]["code"] == "provider_rate_limited"
            # New identifiers are rejected without creating sessions.
            other = client.post("/api/chat", json={"question": "new chat", "session_id": f"fresh-{index}"})
            assert other.status_code == 429
        assert sessions._sessions[("guest", "book_a")].turns == turns
        assert set(sessions._sessions) == {("guest", "book_a")}
        assert len(graph.calls) == 2
        now[0] += PROBE
        assert client.post("/api/chat", json={"question": "probe", "session_id": "guest"}).status_code == 200
        assert len(graph.calls) == 3 and len(set(graph.calls)) == 1
        assert sessions._sessions[("guest", "book_a")].turns == 3


def test_service_preflight_rejection_does_not_consume_turn(monkeypatch):
    """Even without the adapter latch, the agent's own preflight block refunds the turn."""
    now = [100.0]
    service, runtime, graph = bound_service(monkeypatch, now)
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service, clock=lambda: now[0])
    app = create_app(agent=adapter, settings=Settings(rate_limit_requests=100))
    with TestClient(app) as client:
        sessions = app.state.chat_service.sessions
        runtime._after_response(quota_response("TPD"))  # Agent latch only, adapter unaware.
        response = client.post("/api/chat", json={"question": "q", "session_id": "solo"})
        assert response.status_code == 429
        assert ("solo", "book_a") not in sessions._sessions
        assert graph.calls == []


def test_expired_minute_wait_does_not_resume_the_original_request(monkeypatch):
    now = [100.0]
    service, runtime, _ = bound_service(monkeypatch, now)
    runtime._after_response(quota_response())
    now[0] += 10
    with pytest.raises(ProviderRateLimitError):
        runtime._before_request(None)
    service.close()


def test_adapter_and_http_preserve_scope_wait_and_same_session(monkeypatch):
    now = [100.0]
    service, runtime, graph = bound_service(monkeypatch, now)
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service, clock=lambda: now[0])
    with TestClient(create_app(agent=adapter, settings=Settings(rate_limit_requests=100))) as client:
        assert client.post("/api/chat", json={"question": "first", "session_id": "guest"}).status_code == 200
        graph.quota_on_next = quota_response()
        limited = client.post("/api/chat", json={"question": "second", "session_id": "guest"})
        assert limited.status_code == 429 and limited.headers["retry-after"] == "2"
        assert limited.json()["error"]["rate_limit"]["scope"] == "minute"
        assert "private-body-marker" not in limited.text
        now[0] += 1
        pending = client.post("/api/chat", json={"question": "early", "session_id": "guest"})
        assert pending.status_code == 429 and pending.headers["retry-after"] == "1"
        assert len(graph.calls) == 2
        now[0] += 2
        assert len(graph.calls) == 2
        assert client.post("/api/chat", json={"question": "manual", "session_id": "guest"}).status_code == 200
        assert len(graph.calls) == 3 and len(set(graph.calls)) == 1
        assert adapter._service is service and service.runtime_for("book_a") is runtime


@pytest.mark.parametrize("scope", ["daily", "unknown"])
def test_adapter_does_not_invent_retry_after_for_nonminute_limits(scope):
    error = ProviderLimited(scope=scope, retry_after=2)
    assert error.retry_after is None


@pytest.mark.parametrize("reset,remaining,expected", [
    ("7.66s", "1200", 8), ("2m1.2s", "1200", 122),
    ("0s", "1200", None), ("bad", "1200", None),
    ("2s", "8000", None), ("2s", "-1", None),
])
def test_successful_response_pacing_uses_actual_tpm_headers_only(reset, remaining, expected):
    response = httpx.Response(200, headers={"x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": remaining, "x-ratelimit-reset-tokens": reset})
    assert agent_module._token_window_wait(response) == expected
    assert agent_module._token_window_wait(httpx.Response(200)) is None


def test_successful_answers_allow_immediate_followup_despite_token_refill_metadata(monkeypatch):
    now = [100.0]
    service, runtime, graph = bound_service(monkeypatch, now)
    original_invoke = graph.invoke
    def invoke(state, config):
        result = original_invoke(state, config)
        runtime._after_response(httpx.Response(200, headers={"x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "1000", "x-ratelimit-reset-tokens": "60s"}))
        return result
    graph.invoke = invoke
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service, clock=lambda: now[0])
    with TestClient(create_app(agent=adapter, settings=Settings(rate_limit_requests=100))) as client:
        assert client.get("/openapi.json").json()["info"]["version"] == "1.0.20"
        first = client.post("/api/chat", json={"question": "first", "session_id": "guest"})
        assert first.status_code == 200 and first.json()["next_request_after"] == 0
        assert service.next_request_after_seconds == 60  # Diagnostic metadata must not become a local gate.
        assert len(graph.calls) == 1
        second = client.post("/api/chat", json={"question": "manual second", "session_id": "guest"})
        assert second.status_code == 200 and second.json()["next_request_after"] == 0
        assert len(graph.calls) == 2 and len(set(graph.calls)) == 1
