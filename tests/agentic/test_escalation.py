"""One-time escalation of answer generation; real graph and checkpoints, no provider requests."""
import logging
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agentic.schemas.outputs import RAGAnswer, V12SpanAssessment
from src.agentic.service import AgentRuntime, ProviderRateLimitError
from test_checkpoint_quota_resume import prepared_service
from test_default_rag_parity import cases
from test_identity_grounding import forbid_provider_requests  # noqa: F401


def with_escalation(monkeypatch, verdicts, *, fail_stage="none", failures=0):
    """Scripted judge verdicts in call order; an escalation model that counts its calls."""
    service, runtime, context, calls, now, question = prepared_service(
        monkeypatch, fail_stage, failures=failures)
    context.GROUNDING_REPAIR_ENABLED = False
    _, payload, answer, reference = cases()[0]
    evidence, _ = context._v11_evidence_catalogue(
        {s["reference"]: s for s in payload["sources"]}, {reference})
    order = iter(verdicts)

    def judge(messages):
        calls["semantic"] += 1
        verdict = next(order)
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": verdict,
            "evidence_ids": [next(iter(evidence))] if verdict == "supported" else []}
            for aid in re.findall(r"\[(A\d+)\]", part)])

    def escalate(messages):
        calls["escalation"] += 1
        return RAGAnswer(answer=answer, status="answered", citations=[reference])

    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    runtime._escalation_generator = SimpleNamespace(invoke=escalate)
    runtime._escalation_model = "strong-test-model"
    return service, runtime, context, calls, now, question


def shown(messages):
    """Final answers kept in memory (tool-call messages excluded)."""
    return [m.content for m in messages if isinstance(m, AIMessage) and not m.tool_calls]


def snapshot(context, runtime, session):
    return context.graph.get_state({"configurable": {"thread_id": f"{runtime._thread_prefix}:{session}"}})


def test_failed_first_answer_is_retried_once_with_the_escalation_model(monkeypatch, caplog):
    service, runtime, context, calls, _, question = with_escalation(monkeypatch, ["unsupported", "supported"])
    primary = context.structured_llm
    with caplog.at_level(logging.WARNING):
        result = service.answer(question, book_id="al_raheeq", session_id="s1")
    assert result["status"] == "answered" and all(result["checks"].values())
    assert calls["generation"] == 1 and calls["escalation"] == 1 and calls["semantic"] == 2
    assert context.structured_llm is primary  # Restored after the escalated attempt.
    state = snapshot(context, runtime, "s1")
    # The failed attempt is not kept: one question, one answer, nothing pending.
    assert sum(isinstance(m, HumanMessage) for m in state.values["messages"]) == 1
    assert shown(state.values["messages"]) == [result["answer"]]
    assert state.next == ()
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent_escalated from=" in text and "to=strong-test-model status=grounding_failed" in text
    assert "escalated=yes" in text and question.strip() not in text
    service.close()


def test_escalation_in_a_later_turn_keeps_only_the_shown_answers(monkeypatch):
    service, runtime, context, calls, _, question = with_escalation(
        monkeypatch, ["supported", "unsupported", "supported"])
    first = service.answer(question, book_id="al_raheeq", session_id="s2")
    second = service.answer(question, book_id="al_raheeq", session_id="s2")
    assert first["status"] == second["status"] == "answered"
    assert calls["escalation"] == 1
    messages = snapshot(context, runtime, "s2").values["messages"]
    assert sum(isinstance(m, HumanMessage) for m in messages) == 2
    assert shown(messages) == [first["answer"], second["answer"]]
    service.close()


def test_an_accepted_first_answer_is_not_escalated(monkeypatch, caplog):
    service, _, _, calls, _, question = with_escalation(monkeypatch, ["supported"])
    with caplog.at_level(logging.WARNING):
        assert service.answer(question, book_id="al_raheeq", session_id="s3")["status"] == "answered"
    assert calls["escalation"] == 0
    assert "escalated=no" in "\n".join(record.getMessage() for record in caplog.records)
    service.close()


def test_the_escalated_answer_still_faces_every_check(monkeypatch):
    service, _, _, calls, _, question = with_escalation(monkeypatch, ["unsupported", "unsupported"])
    result = service.answer(question, book_id="al_raheeq", session_id="s4")
    assert result["status"] == "grounding_failed" and not result["citations"]
    assert calls["escalation"] == 1  # Once only, never a loop.
    service.close()


def test_a_provider_limit_never_escalates(monkeypatch):
    service, _, _, calls, _, question = with_escalation(
        monkeypatch, ["supported"], fail_stage="generation", failures=1)
    with pytest.raises(ProviderRateLimitError):
        service.answer(question, book_id="al_raheeq", session_id="s5")
    assert calls["escalation"] == 0
    service.close()


@pytest.mark.parametrize("state, expected", [
    ({"status": "grounding_failed"}, True),
    ({"status": "partial_answer"}, True),
    ({"status": "answer_quality_failed"}, True),
    ({"status": "insufficient_evidence", "sources": [{"reference": "E1"}]}, True),
    ({"status": "insufficient_evidence", "sources": []}, False),  # Nothing retrieved.
    ({"status": "answered"}, False),
    ({"status": "validation_error"}, False),   # Technical failure, not a weak answer.
    ({"status": "quality_error"}, False),
    ({"status": "conversational"}, False),
    ({"status": "out_of_scope"}, False),
])
def test_only_weak_answers_escalate(state, expected):
    assert AgentRuntime._should_escalate(state) is expected
