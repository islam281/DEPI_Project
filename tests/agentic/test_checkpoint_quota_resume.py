"""Real graph/checkpoints and validators, scripted models, no provider requests."""
from collections import Counter
from types import SimpleNamespace
import re

import httpx
import pytest
from langchain_core.messages import HumanMessage

import src.agentic.service as service_module
from src.agentic.service import AgentService, ProviderRateLimitError
from src.agentic.schemas.outputs import RAGAnswer, RouterDecision, V12SpanAssessment, AnswerQualityAssessment
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401
from test_default_rag_parity import cases


def prepared_service(monkeypatch, fail_stage, *, failures=2, verdict="supported", unit="TPM"):
    now = [100.0]
    monkeypatch.setattr(service_module, "monotonic", lambda: now[0])
    question, payload, answer, reference = cases()[0]
    rag = SimpleNamespace(llm=OfflineModel())
    manager = SimpleNamespace(registry=SimpleNamespace(get_book=lambda book_id=None: {
        "book_id": book_id or "al_raheeq", "title": "Test book"}), get_rag=lambda book_id: rag)
    service = AgentService(manager=manager)
    runtime = service.runtime_for("al_raheeq")
    context = runtime.namespace
    calls = Counter()
    remaining = [failures]

    def observe(stage):
        calls[stage] += 1
        if stage == fail_stage and remaining[0]:
            remaining[0] -= 1
            runtime._after_response(httpx.Response(429, headers={"retry-after": "20"},
                json={"error": {"message": f"Synthetic {unit} limit"}}))
            # Exercise the existing nodes' error handling, including swallowed SDK errors.
            raise RuntimeError("Synthetic provider failure")

    def retrieve(query):
        calls["retrieval"] += 1
        return payload

    def route(messages):
        observe("router")
        return RouterDecision(intent="lesson", reason="offline")

    def generate(messages):
        observe("generation")
        return RAGAnswer(answer=answer, status="answered", citations=[reference])

    evidence, _ = context._v11_evidence_catalogue(
        {s["reference"]: s for s in payload["sources"]}, {reference})

    def judge(messages):
        observe("semantic")
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": verdict,
            "evidence_ids": [next(iter(evidence))] if verdict == "supported" else []}
            for aid in re.findall(r"\[(A\d+)\]", part)])

    def quality(messages):
        observe("quality")
        return AnswerQualityAssessment(relevance="relevant", completeness="complete", missing_aspects=[])

    rag.retrieve_context = retrieve
    context.router_llm = SimpleNamespace(invoke=route)
    context.structured_llm = SimpleNamespace(invoke=generate)
    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=quality)
    return service, runtime, context, calls, now, question


@pytest.mark.parametrize("stage", ["router", "generation", "semantic", "quality"])
def test_quota_resumes_only_the_failed_stage_without_duplicate_turns(monkeypatch, stage):
    service, runtime, context, calls, now, question = prepared_service(monkeypatch, stage)
    for _ in range(2):
        with pytest.raises(ProviderRateLimitError) as error:
            service.answer(question, book_id="al_raheeq", session_id="guest")
        assert error.value.scope == "minute" and error.value.retry_after == 20
        prior = calls.copy()
        with pytest.raises(ProviderRateLimitError):
            service.answer(question, book_id="al_raheeq", session_id="guest")
        assert calls == prior
        now[0] += 21

    result = service.answer(question, book_id="al_raheeq", session_id="guest")
    assert result["status"] == "answered"
    assert all(result["checks"].values())
    assert calls == Counter(router=3 if stage == "router" else 1,
        generation=3 if stage == "generation" else 1, retrieval=1,
        semantic=3 if stage == "semantic" else 1, quality=3 if stage == "quality" else 1)
    snapshot = context.graph.get_state({"configurable": {
        "thread_id": f"{runtime._thread_prefix}:guest"}})
    assert sum(isinstance(item, HumanMessage) for item in snapshot.values["messages"]) == 1
    assert snapshot.next == () and not runtime._pending_turns
    assert len([item for item in snapshot.values["node_metrics"] if item["node"] == "structured_answer"]) == 1
    service.close()


def test_new_session_does_not_resume_another_sessions_pending_answer(monkeypatch):
    service, _, _, calls, now, question = prepared_service(monkeypatch, "semantic", failures=1)
    with pytest.raises(ProviderRateLimitError):
        service.answer(question, book_id="al_raheeq", session_id="old")
    now[0] += 21
    result = service.answer(question, book_id="al_raheeq", session_id="new")
    assert result["status"] == "answered" and result["session_id"] == "new"
    assert calls["router"] == calls["generation"] == calls["retrieval"] == 2
    service.close()


def test_resuming_does_not_bypass_an_unsupported_semantic_verdict(monkeypatch):
    service, _, context, calls, now, question = prepared_service(monkeypatch, "semantic", failures=1, verdict="unsupported")
    context.GROUNDING_REPAIR_ENABLED = False
    with pytest.raises(ProviderRateLimitError):
        service.answer(question, book_id="al_raheeq", session_id="guest")
    now[0] += 21
    result = service.answer(question, book_id="al_raheeq", session_id="guest")
    assert result["status"] == "grounding_failed" and not result["checks"]["semantic"]
    assert not result["citations"] and calls["generation"] == 1 and calls["quality"] == 0
    service.close()


@pytest.mark.parametrize("stage", ["generation", "semantic", "quality"])
def test_daily_limit_resumes_failed_stage_only_after_manual_probe(monkeypatch, stage):
    service, runtime, context, calls, now, question = prepared_service(
        monkeypatch, stage, failures=1, unit="TPD")
    with pytest.raises(ProviderRateLimitError) as error:
        service.answer(question, book_id="al_raheeq", session_id="guest")
    assert error.value.scope == "daily" and error.value.retry_after is None
    prior = calls.copy()
    now[0] += service_module.QUOTA_PROBE_INTERVAL_SECONDS - 1
    with pytest.raises(ProviderRateLimitError) as early:
        service.answer(question, book_id="al_raheeq", session_id="guest")
    assert early.value.preflight and calls == prior
    now[0] += 1
    result = service.answer(question, book_id="al_raheeq", session_id="guest")
    assert result["status"] == "answered" and all(result["checks"].values())
    assert calls["generation"] == (2 if stage == "generation" else 1) and calls["retrieval"] == 1
    snapshot = context.graph.get_state({"configurable": {
        "thread_id": f"{runtime._thread_prefix}:guest"}})
    assert sum(isinstance(item, HumanMessage) for item in snapshot.values["messages"]) == 1
    assert snapshot.next == () and not runtime._pending_turns
    service.close()


def test_forget_session_drops_only_that_sessions_checkpoint(monkeypatch):
    service, runtime, context, _, _, question = prepared_service(monkeypatch, "none", failures=0)
    for session in ("old", "kept"):
        assert service.answer(question, book_id="al_raheeq", session_id=session)["status"] == "answered"
    config = lambda session: {"configurable": {"thread_id": f"{runtime._thread_prefix}:{session}"}}
    assert context.graph.get_state(config("old")).values
    assert service.forget_session("al_raheeq", "old") is True
    assert not context.graph.get_state(config("old")).values
    assert context.graph.get_state(config("kept")).values
    assert service.forget_session("other_book", "x") is True  # No runtime: nothing to drop.
    service.close()
