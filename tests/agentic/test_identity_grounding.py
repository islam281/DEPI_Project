"""Explicit legacy quote-confinement regressions; not the default runtime policy."""

import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace

import httpx
import pytest

from src.agentic.config import AgenticConfig
from src.agentic.context import AgentContext
from src.agentic.nodes.final_response import _log_withheld_answer
from agentic_eval.identity_quote_policy import named_identity_quote_problem
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import (
    AnswerQualityAssessment, RAGAnswer, RouterDecision, V12SpanAssessment,
)
from langchain_core.messages import HumanMessage


BAD_IDENTITY_ANSWER = (
    "العاضد هو الإمام العاضد، أحد الخلفاء الأربعة عشر الذين تولوا الخلافة "
    "بعد صلاح الدين الأيوبي، وقد توفي في يوم الاثنين العاشر من المحرم "
    "سنة سبع وستين (خمسمائة وستة وستين)."
)


class OfflineModel:
    def model_copy(self, **kwargs):
        return self

    def with_structured_output(self, *args, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        raise AssertionError("A model response must be explicitly scripted in this test")


@pytest.fixture(autouse=True)
def forbid_provider_requests(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network requests are forbidden in grounding regressions")
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)


@pytest.fixture
def context():
    return AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(),
                        llm=OfflineModel(), book_id="salah_al_din",
                        config=AgenticConfig(identity_quote_confinement=True))


@pytest.fixture
def source():
    path = Path(__file__).resolve().parents[2] / "data/books/salah_al_din/extracted.json"
    pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
    page = next(row for row in pages if row["metadata"]["page_number"] == 193)
    return {"reference": "E1", "page_number": 193, "content": page["page_content"],
            "metadata": page["metadata"], "title": "سيرة صلاح الدين الأيوبي"}


def rejected_state(source):
    return {"question": "من هو العاضد؟", "standalone_question": "من هو العاضد؟",
            "answer": "العاضد شخصية ورد ذكرها في الكتاب. [E1]", "status": "answered",
            "citations": ["E1"], "sources": [source], "validation_passed": True,
            "semantic_passed": False, "quality_passed": False, "repair_attempts": 0,
            "semantic_audit": {"verdict": "uncertain", "reason": "span_level_review_failed",
                               "verification_method": "llm_as_judge_with_deterministic_guards"}}


def test_short_identity_repairs_from_actual_book_without_approving_it(context, source):
    state = rejected_state(source)
    assert context.route_after_semantic_validation(state) == "repair_answer"
    proposal = context.repair_answer_node(state)
    assert proposal["repair_audit"]["result"] == "candidate_generated"
    assert proposal["repair_attempts"] == 1
    assert proposal["citations"] == ["E1"]
    quotes = proposal["repair_audit"].get("selected_quotes", [])
    assert len(quotes) == 1
    assert quotes[0]["quote"] in source["content"]
    plain = context._normalize_anchor_text(quotes[0]["quote"])
    assert plain == "الإمام العاضد لدين الله أمير المؤمنين"
    assert all(proposal[key] is False for key in
               ("validation_passed", "semantic_passed", "quality_passed"))
    merged = {**state, **proposal}
    assert context.route_after_repair(merged) == "citation_validation"
    assert context.final_response_node(merged)["status"] == "grounding_failed"


@pytest.mark.parametrize("text", [
    "ذكر الكتاب العاضد، ثم ذكر الإمام رجلًا آخر.",
    "الإمام العاضدية لدين الله أمير المؤمنين.",
    "لم يكن الإمام العاضد لدين الله أمير المؤمنين.",
    "ليس الإمام العاضد لدين الله أمير المؤمنين.",
])
def test_repair_requires_explicit_same_person_office(context, text):
    source = {"reference": "E1", "page_number": 1, "content": text}
    proposal = context.repair_answer_node(rejected_state(source))
    assert proposal["repair_audit"]["result"] != "candidate_generated"


def test_unavailable_or_uncited_passages_cannot_supply_identity(context, source):
    for refs in [set(), {"E99"}]:
        assert context._verbatim_identity_quotes("من هو العاضد؟", {"E1": source}, refs) == []
    unrelated = {"reference": "E2", "page_number": 1, "content": "العاضد مذكور هنا."}
    state = rejected_state(unrelated)
    state["citations"] = ["E2"]
    state["sources"] = [unrelated, source]
    assert context.repair_answer_node(state)["repair_audit"]["result"] != "candidate_generated"


def test_repair_limit_and_structural_failure_still_close_path(context, source):
    state = rejected_state(source)
    state["repair_attempts"] = 1
    assert context.route_after_semantic_validation(state) == "final_response"
    state["repair_attempts"] = 0
    state["validation_passed"] = False
    assert context.route_after_semantic_validation(state) == "final_response"
    assert context.route_after_structural_validation(state) == "final_response"


def test_quality_and_semantic_gates_still_required_after_repair(context, source):
    state = rejected_state(source)
    proposal = context.repair_answer_node(state)
    assert proposal["repair_audit"]["result"] == "candidate_generated"
    state.update(proposal)
    state.update(context.citation_validation_node(state))
    assert state["validation_passed"] is True
    # Scripted pass/fail outcomes verify gate behavior; no live model is invoked.
    for semantic, quality in [(False, True), (True, False), (False, False)]:
        trial = {**state, "semantic_passed": semantic, "quality_passed": quality,
                 "quality_verdict": "adequate" if quality else "uncertain"}
        result = context.final_response_node(trial)
        assert result["status"] not in {"answered", "partial_answer"}
        assert result["citations"] == []
        assert result["cited_sources"] == []
    approved = {**state, "semantic_passed": True, "quality_passed": True,
                "quality_verdict": "adequate"}
    # The repaired text is a quote-only fallback: shown as partial, never as complete.
    assert context.final_response_node(approved)["status"] == "partial_answer"


def test_legacy_identity_action_quote_is_preserved(context):
    text = "فقدمه الملك العادل نور الدين محمود بن زنكي وقربه وخصصه."
    quotes = context._verbatim_identity_quotes(
        "من هو نور الدين محمود بن زنكي؟", {"E4": {"content": text}}, {"E4"})
    assert len(quotes) == 1
    assert quotes[0]["selection"] == "identity_title_plus_documented_action"
    assert quotes[0]["quote"] in text


def test_repair_clears_preexisting_quality_approval(context, source):
    state = rejected_state(source)
    state.update(quality_passed=True, quality_verdict="adequate", quality_audit={"stale": True})
    proposal = context.repair_answer_node(state)
    assert proposal["quality_passed"] is False
    assert proposal["quality_verdict"] == "not_run"
    assert proposal["quality_audit"] == {}


def test_withheld_diagnostic_contains_categories_only(context, source, caplog):
    state = rejected_state(source)
    state.update(context.repair_answer_node(state))
    state.update(context.citation_validation_node(state))
    state["semantic_audit"] = {"reason": "span_level_review_failed", "private_text": "PRIVATE_SENTINEL"}
    with caplog.at_level(logging.WARNING):
        result = context.final_response_node(state)
    assert result["status"] == "grounding_failed"
    assert "semantic_reason=span_level_review_failed" in caplog.text
    assert "repair_result=candidate_generated" in caplog.text
    assert "structural=True semantic=False quality=False" in caplog.text
    assert "PRIVATE_SENTINEL" not in caplog.text
    assert state["question"] not in caplog.text
    assert source["content"] not in caplog.text


def test_diagnostic_never_logs_unknown_audit_strings(caplog):
    state = {"semantic_audit": {"reason": "PRIVATE_SENTINEL\nspoofed_log"},
             "repair_audit": {"result": "PRIVATE_SENTINEL"},
             "citation_audit": {"errors": ["PRIVATE_SENTINEL"]}}
    with caplog.at_level(logging.WARNING):
        _log_withheld_answer(state, "grounding_failed")
    assert "PRIVATE_SENTINEL" not in caplog.text
    assert "semantic_reason=other repair_result=other structural_error_count=1" in caplog.text


@pytest.mark.parametrize("question", ["من هو العاضد؟", "من هو نور الدين؟"])
def test_named_identity_policy_also_rejects_short_unquoted_biographies(question, source):
    assert named_identity_quote_problem(question, BAD_IDENTITY_ANSWER, {"E1": source}) is not None


def test_short_identity_allows_only_literal_quote_and_no_added_timeline(context, source):
    quote = context._verbatim_identity_quotes("من هو العاضد؟", {"E1": source}, {"E1"})[0]["quote"]
    answer = f"ورد في المصادر:\n«{quote}» [E1]"
    assert named_identity_quote_problem("من هو العاضد؟", answer, {"E1": source}) is None
    assert named_identity_quote_problem(
        "من هو العاضد؟", answer + " وقد تولى الخلافة بعد صلاح الدين.", {"E1": source}) is not None
    assert named_identity_quote_problem(
        "من هو العاضد؟", "«العاضد تولى الخلافة بعد صلاح الدين». [E1]", {"E1": source}) is not None


@pytest.mark.parametrize("question", ["من هو هذا؟", "من هي تلك؟", "من هو والد صلاح الدين؟"])
def test_short_identity_policy_does_not_capture_unresolved_or_kinship_questions(question):
    assert named_identity_quote_problem(question, "إجابة مرشحة", {}) is None


def test_rewriter_cannot_remove_original_identity_quote_requirement(context, source):
    state = rejected_state(source)
    state["answer"] = BAD_IDENTITY_ANSWER
    state["standalone_question"] = "عرّف العاضد واذكر تاريخ وفاته."
    result = context.semantic_validation_node(state)
    assert result["semantic_passed"] is False
    assert result["semantic_audit"]["reason"] == "named_identity_quote_required"
    assert result["semantic_audit"]["judge_calls"] == 0


def test_book_page_does_not_assert_the_screenshot_timeline():
    path = Path(__file__).resolve().parents[2] / "data/books/salah_al_din/extracted.json"
    pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
    text = next(row["page_content"] for row in pages if row["metadata"]["page_number"] == 197)
    assert "بعد صلاح الدين" not in text
    assert "سبع وستين وخمسمائة" in text
    assert "خمسمائة وستة وستين" not in text


def test_real_graph_withholds_bad_identity_when_current_sources_lack_a_literal_title(context):
    path = Path(__file__).resolve().parents[2] / "data/books/salah_al_din/extracted.json"
    page = next(row for row in json.loads(path.read_text(encoding="utf-8"))["pages"]
                if row["metadata"]["page_number"] == 197)
    source = {"reference": "E1", "page_number": 197, "content": page["page_content"],
              "metadata": page["metadata"], "title": "سيرة صلاح الدين الأيوبي"}
    context.rag.retrieve_context = lambda query: {
        "status": "retrieved", "context": source["content"], "sources": [source],
    }
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(
        intent="lesson", reason="offline_regression"))
    context.structured_llm = SimpleNamespace(invoke=lambda messages: RAGAnswer(
        answer=BAD_IDENTITY_ANSWER, status="answered", citations=["E1"]))
    state = build_graph(context).invoke(
        {"messages": [HumanMessage(content="من هو العاضد؟")]},
        {"configurable": {"thread_id": "offline-no-title"}})
    assert state["status"] == "grounding_failed"
    assert state["semantic_audit"]["reason"] == "named_identity_quote_required"
    assert state["semantic_audit"]["judge_calls"] == 0
    assert state["repair_attempts"] == 1
    assert state["repair_audit"]["result"] == "no_question_relevant_verified_quotes"
    assert state["citations"] == [] and state["cited_sources"] == []
    assert "بعد صلاح الدين" not in state["final_answer"]


@pytest.mark.parametrize("initial_answer", [BAD_IDENTITY_ANSWER, "العاضد شخصية ورد ذكرها في الكتاب. [E1]"])
@pytest.mark.parametrize("semantic_verdict,quality,expected", [
    # The literal repair is a quote-only fallback: never shown as complete.
    ("supported", "complete", "partial_answer"),
    ("uncertain", "complete", "grounding_failed"),
    ("bad_evidence", "complete", "grounding_failed"),
    ("supported", "uncertain", "answer_quality_failed"),
    ("supported", "partial", "partial_answer"),
])
def test_real_graph_revalidates_literal_repair_with_scripted_models(
        context, source, semantic_verdict, quality, expected, initial_answer):
    """Run real nodes/edges, with a book-page retrieval fixture and no paid calls."""
    question = "من هو العاضد؟"
    context.rag.retrieve_context = lambda query: {
        "status": "retrieved", "context": source["content"], "sources": [source],
    }
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(
        intent="lesson", reason="offline_regression"))
    context.structured_llm = SimpleNamespace(invoke=lambda messages: RAGAnswer(
        answer=initial_answer, status="answered", citations=["E1"]))
    evidence, _ = context._v11_evidence_catalogue({"E1": source}, {"E1"})
    evidence_id = next(key for key, value in evidence.items()
                       if "الإمام العاضد لدين الله أمير المؤمنين"
                       in context._normalize_anchor_text(value["quote"]))
    calls = {"semantic": 0, "quality": 0}

    def scripted_judge(messages):
        calls["semantic"] += 1
        answer_part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        literal_repair = "الإمام العاضد لدين الله أمير المؤمنين" in context._normalize_anchor_text(answer_part)
        verdict = semantic_verdict if literal_repair else "uncertain"
        ids = [evidence_id] if verdict == "supported" else []
        if verdict == "bad_evidence":
            verdict, ids = "supported", ["E99:S999"]
        return V12SpanAssessment(spans=[
            {"answer_span_id": aid, "verdict": verdict, "evidence_ids": ids}
            for aid in re.findall(r"\[(A\d+)\]", answer_part)
        ])

    def scripted_quality(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality,
                                       missing_aspects=[] if quality == "complete" else ["سياق إضافي"])

    context.v12_judge_llm = SimpleNamespace(invoke=scripted_judge)
    context.quality_llm = SimpleNamespace(invoke=scripted_quality)
    semantic_reviews = []
    validate = context.semantic_validation_node

    def recorded_semantic(state):
        result = validate(state)
        semantic_reviews.append(result["semantic_audit"])
        return result

    context.semantic_validation_node = recorded_semantic
    graph = build_graph(context)
    state = graph.invoke({"messages": [HumanMessage(content=question)]},
                         {"configurable": {"thread_id": "offline-identity"}})
    assert state["status"] == expected
    assert state["repair_attempts"] == 1
    assert state["validation_passed"] is True
    assert semantic_reviews[0]["reason"] == "named_identity_quote_required"
    assert semantic_reviews[0]["judge_calls"] == 0  # Unsafe prose is rejected before model review.
    assert calls["semantic"] >= 1  # A fresh model review is still required after literal repair.
    assert "بعد صلاح الدين" not in state["final_answer"]
    assert "خمسمائة وستة وستين" not in state["final_answer"]
    nodes = [entry["node"] for entry in state["node_metrics"]]
    repair_at = nodes.index("repair_answer")
    assert nodes[repair_at + 1:repair_at + 3] == ["citation_validation", "semantic_validation"]
    if semantic_verdict == "supported":
        assert calls["quality"] == 1
    else:
        assert calls["quality"] == 0
    if expected in {"answered", "partial_answer"}:
        assert state["cited_sources"][0]["page_number"] == 193
        assert state["citations"] == ["E1"]
    else:
        assert state["cited_sources"] == []
        assert state["citations"] == []


def test_model_prose_answer_still_answered_when_quality_adequate(context, source):
    state = {**rejected_state(source), "answer": "العاضد هو الإمام العاضد لدين الله. [E1]",
             "semantic_passed": True, "quality_passed": True, "quality_verdict": "adequate"}
    assert context.final_response_node(state)["status"] == "answered"
