"""Replay actual authorized judge responses without further provider requests."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agentic.schemas.outputs import V12SpanAssessment
from test_identity_context import context, native, mapped  # noqa: F401


@pytest.fixture
def judgments():
    path = Path(__file__).parent / "fixtures/recorded_identity_judgments.json"
    return json.loads(path.read_text(encoding="utf-8"))


def state_for(context, native, answer):
    state = {"question": "من هو العاضد؟", "standalone_question": "من هو العاضد؟",
             "answer": answer, "status": "answered", "citations": ["E1", "E2"],
             "sources": native[1]["sources"]}
    state.update(context.citation_validation_node(state))
    assert state["validation_passed"] is True
    return state


@pytest.mark.parametrize("index", [0, 1])
def test_actual_judge_decisions_reproduce_failure_and_success_offline(context, native, judgments, index):
    record = judgments[index]
    decision = V12SpanAssessment.model_validate(record["decisions"])
    context.v12_judge_llm = SimpleNamespace(invoke=lambda messages: decision)
    # The internal span validator replays the old judgment even though the
    # strengthened source-confinement check now also rejects the old wording.
    result = context._semantic_validation_answer_spans(state_for(context, native, record["answer"]))
    assert result["semantic_passed"] is record["semantic_passed"]
    audit = result["semantic_audit"]
    assert audit["schema_consistent"] is True
    assert audit["quote_anchor_consistent"] is True
    assert audit["actor_recipient_consistent"] is True
    assert audit["answer_span_coverage_complete"] is True


def test_rendered_candidate_matches_the_input_that_passed_the_real_judge(context, native, judgments):
    proposal = context._identity_prose_candidate("من هو العاضد؟", mapped(native[1]))
    assert proposal["answer"] == judgments[1]["answer"]
    decision = V12SpanAssessment.model_validate(judgments[1]["decisions"])
    context.v12_judge_llm = SimpleNamespace(invoke=lambda messages: decision)
    result = context.semantic_validation_node(state_for(context, native, proposal["answer"]))
    assert result["semantic_passed"] is True


def test_real_unsupported_decision_is_never_overridden_by_the_prose_template(context, native, judgments):
    decision = V12SpanAssessment.model_validate(judgments[0]["decisions"])
    context.v12_judge_llm = SimpleNamespace(invoke=lambda messages: decision)
    result = context.semantic_validation_node(state_for(context, native, judgments[1]["answer"]))
    assert result["semantic_passed"] is False
    assert result["semantic_audit"]["judge_verdict"] == "unsupported"
