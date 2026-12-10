"""Extract the observed accepted core; every resulting answer still needs fresh gates."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from agentic_eval.accepted_identity_core import accepted_identity_core
from src.agentic.context import AgentContext
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import RAGAnswer, RouterDecision, V12SpanAssessment, AnswerQualityAssessment
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def context():
    return AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=OfflineModel(), book_id="al_raheeq")


@pytest.fixture
def payload():
    return json.loads((FIXTURES / "amr_identity_retrieval.json").read_text(encoding="utf-8"))


@pytest.fixture
def recorded():
    return json.loads((FIXTURES / "amr_live_review.json").read_text(encoding="utf-8"))


def reviewed_state(context, payload, recorded):
    catalogue, _ = context._v15_answer_catalogue(recorded["candidate"])
    assert len(catalogue) == len(recorded["semantic"]["claim_verdicts"])
    audit = {**recorded["semantic"], "verification_method": "llm_as_judge_with_deterministic_guards",
        "claims": [{"answer_quote": part["quote"], "verdict": verdict,
                    "evidence_refs": ["E1"] if verdict == "supported" else []}
            for part, verdict in zip(catalogue.values(), recorded["semantic"]["claim_verdicts"])]}
    # Verdict labels are real. E1 is a test reference choice for fresh validation,
    # not a claim about original model mappings, which were not recorded.
    return {"question": recorded["question"], "standalone_question": recorded["question"],
        "answer": recorded["candidate"], "status": "answered", "sources": payload["sources"],
        "citations": ["E1", "E2"], "validation_passed": True, "semantic_passed": False,
        "quality_passed": False, "semantic_audit": audit, "repair_attempts": 0}


def test_actual_record_has_two_supported_and_three_rejected_spans(context, payload, recorded):
    state = reviewed_state(context, payload, recorded)
    labels = [c["verdict"] for c in state["semantic_audit"]["claims"]]
    assert labels.count("supported") == 2 and labels.count("unsupported") == 3


def test_core_keeps_only_actual_supported_clauses_without_another_generation(context, payload, recorded):
    state = reviewed_state(context, payload, recorded)
    result = context.repair_answer_node(state)  # OfflineModel.invoke would fail if called.
    assert result["repair_attempts"] == 1 and result["repair_audit"]["llm_generation_calls"] == 0
    assert result["repair_audit"]["mode"] == "accepted_identity_core_once"
    assert result["answer"].startswith("عمرو بن العاص: كان رسول الله")
    assert "أحد صحابة" not in result["answer"] and "وقد رضي" not in result["answer"]
    assert "بعد غزوة بدر" not in result["answer"]
    assert result["citations"] == ["E1"]
    for claim in state["semantic_audit"]["claims"]:
        if claim["verdict"] == "supported":
            assert claim["answer_quote"].rstrip(" ،.") in result["answer"]
    assert not any(result[key] for key in ("validation_passed", "semantic_passed", "quality_passed"))
    assert context.route_after_repair({**state, **result}) == "citation_validation"


@pytest.mark.parametrize("change", ["attempt_used", "disabled", "judge_error", "no_supported", "mapping_failed", "actor_failed"])
def test_core_is_not_built_without_an_eligible_completed_review(context, payload, recorded, change):
    state = reviewed_state(context, payload, recorded)
    if change == "attempt_used": state["repair_attempts"] = 1
    if change == "disabled": context.GROUNDING_REPAIR_ENABLED = False
    if change == "judge_error": state["semantic_audit"]["reason"] = "judge_error"
    if change == "no_supported":
        for claim in state["semantic_audit"]["claims"]: claim["verdict"] = "unsupported"
    if change == "mapping_failed": state["semantic_audit"]["schema_consistent"] = False
    if change == "actor_failed": state["semantic_audit"]["actor_recipient_consistent"] = False
    assert context._rewrite_reviewed_identity(state, context._v14_source_map(state)) is None


def test_core_never_truncates_a_claim_to_fit_the_budget(context, payload, recorded):
    state = reviewed_state(context, payload, recorded)
    context.V14_MAX_REPAIR_CHARS = 30
    result = context._rewrite_reviewed_identity(state, context._v14_source_map(state))
    assert result["repair_attempts"] == 1 and result["repair_audit"]["result"] == "bounded_repair_rejected"
    assert "answer" not in result


@pytest.mark.parametrize("change", ["unknown_reference", "wrong_book"])
def test_core_cannot_reuse_unavailable_or_other_book_sources(context, payload, recorded, change):
    state = reviewed_state(context, payload, recorded)
    sources = deepcopy(context._v14_source_map(state))
    if change == "unknown_reference":
        for claim in state["semantic_audit"]["claims"]:
            if claim["verdict"] == "supported": claim["evidence_refs"] = ["E99"]
    else:
        for source in sources.values(): source["metadata"]["document_id"] = "salah_al_din"
    assert context._rewrite_reviewed_identity(state, sources) is None


def test_core_does_not_cut_inside_source_quotations(context, payload, recorded):
    state = reviewed_state(context, payload, recorded)
    quoted = "«" + state["answer"] + "»"
    catalogue, _ = context._v15_answer_catalogue(quoted)
    claims = [{"answer_quote": part["quote"], "verdict": "supported" if i else "unsupported"}
              for i, part in enumerate(catalogue.values())]
    assert accepted_identity_core(state["question"], quoted, catalogue, claims) is None


@pytest.mark.parametrize("after_semantic,quality,expected", [
    ("supported", "complete", "answered"),
    ("unsupported", "complete", "grounding_failed"),
    ("supported", "uncertain", "answered"),
])
def test_graph_revalidates_the_core_and_never_retries_a_failed_repair(
        context, payload, recorded, after_semantic, quality, expected):
    context.rag.retrieve_context = lambda query: payload
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    calls = {"generation": 0, "semantic": 0, "quality": 0}
    def generate(messages):
        calls["generation"] += 1
        return RAGAnswer(answer=recorded["candidate"], status="answered", citations=["E1"])
    evidence, _ = context._v11_evidence_catalogue({s["reference"]: s for s in payload["sources"]}, {"E1"})
    evidence_id = next(iter(evidence))
    def judge(messages):
        calls["semantic"] += 1
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        ids = re.findall(r"\[(A\d+)\]", part)
        labels = recorded["semantic"]["claim_verdicts"] if calls["semantic"] == 1 else [after_semantic] * len(ids)
        if calls["semantic"] == 2:
            assert "أحد صحابة" not in part and "بعد غزوة بدر" not in part
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": label,
            "evidence_ids": [evidence_id] if label == "supported" else []} for aid, label in zip(ids, labels)])
    def grade(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality, missing_aspects=[])
    context.structured_llm = SimpleNamespace(invoke=generate)
    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=grade)
    state = build_graph(context).invoke({"messages": [HumanMessage(content=recorded["question"])]},
                                       {"configurable": {"thread_id": "accepted-core-repair"}})
    assert state["status"] == expected
    assert calls == {"generation": 1, "semantic": 2, "quality": 0}
    assert state["repair_attempts"] == 1
    if expected == "answered":
        assert state["final_answer"].startswith("عمرو بن العاص: كان رسول الله")
    else:
        assert state["citations"] == [] and state["cited_sources"] == []
