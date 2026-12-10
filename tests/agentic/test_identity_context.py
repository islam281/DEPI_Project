"""Real local retrieval snapshots, scripted judgments, and unchanged acceptance gates."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from agentic_eval.identity_quote_policy import named_identity_quote_problem
from agentic_eval.identity_retrieval import recover_identity_context
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RAGAnswer, RouterDecision, V12SpanAssessment
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401


QUESTION = "من هو العاضد؟"
VARIANT = "العاضد اسمه ولقبه ومنصبه ودوره"


@pytest.fixture
def native():
    path = Path(__file__).parent / "fixtures/identity_context_retrieval.json"
    return json.loads(path.read_text(encoding="utf-8"))


def mapped(payload):
    return {source["reference"]: source for source in payload["sources"]}


def test_actual_focused_window_explains_why_a_title_alone_was_selected(context, native):
    primary, alternative = native
    assert [s["page_number"] for s in primary["sources"]] == [193, 197, 32, 99, 13]
    assert context._complementary_identity_candidate(QUESTION, mapped(primary)) is None
    proposal = context._complementary_identity_candidate(QUESTION, mapped(alternative))
    assert proposal is not None
    assert proposal["citations"] == ["E1", "E2"]
    assert {q["selection"] for q in proposal["selected_quotes"]} == {
        "explicit_office_identity_title", "explicit_office_action"}
    assert "فأرسل العاضد أحضر صلاح الدين وولاه الوزارة" in proposal["answer"]
    assert "بعد صلاح الدين" not in proposal["answer"]
    assert named_identity_quote_problem(QUESTION, proposal["answer"], mapped(alternative)) is None
    for quote in proposal["selected_quotes"]:
        assert quote["quote"] in mapped(alternative)[quote["reference"]]["content"]
    assert context._v14_candidate_is_bounded(proposal["answer"])


def test_optional_lookup_selects_one_native_payload_without_merging(context, native):
    primary, alternative = native
    calls = []
    def retrieve(query):
        calls.append(query)
        return alternative
    result = recover_identity_context(QUESTION, primary, retrieve, context._has_identity_context)
    assert calls == [VARIANT]
    assert result["sources"] is alternative["sources"]
    assert result["context"] == alternative["context"]
    assert result["diagnostics"]["agentic_identity_context"]["used"] is True


def test_rich_primary_evidence_needs_no_second_search(context, native):
    def forbidden(query):
        raise AssertionError("No extra retrieval is needed")
    assert recover_identity_context(QUESTION, native[1], forbidden, context._has_identity_context) is native[1]


@pytest.mark.parametrize("kind", ["no_evidence", "unhelpful", "other_book", "exception"])
def test_failed_optional_lookup_keeps_available_primary_evidence(context, native, kind):
    primary, alternative = native
    calls = []
    def retrieve(query):
        calls.append(query)
        if kind == "exception":
            raise RuntimeError("Private retrieval failure")
        if kind == "no_evidence":
            return {"status": "no_evidence", "sources": []}
        if kind == "unhelpful":
            return primary
        changed = deepcopy(alternative)
        for source in changed["sources"]:
            source["metadata"]["document_id"] = "other_book"
        return changed
    assert recover_identity_context(QUESTION, primary, retrieve, context._has_identity_context) is primary
    assert calls == [VARIANT]


@pytest.mark.parametrize("question", ["من هو هذا؟", "من هو والد صلاح الدين؟", "ما صفات صلاح الدين؟"])
def test_other_question_categories_do_not_trigger_identity_lookup(context, native, question):
    calls = []
    result = recover_identity_context(question, native[0], lambda query: calls.append(query), context._has_identity_context)
    assert result is native[0] and calls == []


def test_current_source_context_can_supply_a_new_citation_but_never_approval(context, native):
    state = {"question": QUESTION, "standalone_question": QUESTION, "sources": native[1]["sources"],
             "answer": "إجابة غير مقتبسة", "citations": ["E1"], "status": "answered",
             "validation_passed": True, "repair_attempts": 0,
             "semantic_audit": {"reason": "named_identity_quote_required", "verdict": "uncertain"}}
    proposal = context.repair_answer_node(state)
    assert proposal["repair_audit"]["mode"] == "source_bound_identity_prose_no_llm"
    assert proposal["repair_audit"]["newly_cited_retrieved_refs"] == ["E2"]
    assert all(proposal[key] is False for key in ("validation_passed", "semantic_passed", "quality_passed"))
    assert context.route_after_repair({**state, **proposal}) == "citation_validation"


def test_budget_rejects_whole_context_instead_of_cutting_a_quote(context, native):
    context.V14_MAX_REPAIR_CHARS = 65
    assert context._complementary_identity_candidate(QUESTION, mapped(native[1])) is None


def test_detail_packing_does_not_mutate_or_relabel_native_sources(context, native):
    before = deepcopy(native)
    context._complementary_identity_candidate(QUESTION, mapped(native[1]))
    assert native == before


def test_disabled_repair_policy_keeps_existing_generation_path(context, native):
    context.GROUNDING_REPAIR_ENABLED = False
    calls = []
    def generate(messages):
        calls.append(messages)
        return RAGAnswer(answer="مرشح النموذج [E1]", status="answered", citations=["E1"])
    context.structured_llm = SimpleNamespace(invoke=generate)
    result = context.structured_answer_node({
        "question": QUESTION, "repair_attempts": 0,
        "messages": [ToolMessage(content=json.dumps(native[1]), name="search_lesson_material", tool_call_id="offline")],
    })
    assert len(calls) == 1
    assert result["answer"] == "مرشح النموذج [E1]"


def test_explicit_personal_name_clause_is_preserved_with_its_adjacent_context(context, native):
    path = Path(__file__).resolve().parents[2] / "data/books/salah_al_din/extracted.json"
    row = next(p for p in json.loads(path.read_text(encoding="utf-8"))["pages"]
               if p["metadata"]["page_number"] == 32)
    sources = mapped(native[1])
    sources["E6"] = {"reference": "E6", "page_number": 32, "content": row["page_content"],
                     "metadata": row["metadata"]}
    proposal = context._complementary_identity_candidate(QUESTION, sources)
    names = [q for q in proposal["selected_quotes"] if q["selection"] == "explicit_name_context"]
    assert len(names) == 1
    assert "العاضد أبو محمد عبد الله" in names[0]["quote"]
    assert "وبه ختم أمر المصريين" in context._normalize_anchor_text(names[0]["quote"])
    assert names[0]["quote"] in row["page_content"]


@pytest.mark.parametrize("semantic,quality,status", [
    ("supported", "complete", "answered"),
    ("supported", "partial", "partial_answer"),
    ("supported", "uncertain", "answer_quality_failed"),
    ("uncertain", "complete", "grounding_failed"),
])
def test_real_graph_uses_complementary_evidence_then_all_acceptance_gates(context, native, semantic, quality, status):
    calls = {"retrieval": [], "semantic": 0, "quality": 0}
    def retrieve(query):
        calls["retrieval"].append(query)
        return native[0] if query == QUESTION else native[1]
    context.rag.retrieve_context = retrieve
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    # Source-bound prose must be audited as displayed, without a paid model call.
    proposal = context._identity_prose_candidate(QUESTION, mapped(native[1]))
    answers, _ = context._v15_answer_catalogue(proposal["answer"])
    evidence, _ = context._v11_evidence_catalogue(mapped(native[1]), set(proposal["citations"]))
    decisions = {}
    for aid, item in answers.items():
        witness = proposal["witnesses"][0 if "الإمام" in item["quote"] else 1]
        decisions[aid] = next(eid for eid, span in evidence.items()
                              if span["reference"] == witness["reference"]
                              and context._normalize_anchor_text(witness["quote"])
                              in context._normalize_anchor_text(span["quote"]))
    def judge(messages):
        calls["semantic"] += 1
        answer_part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        assert "ورد في المصادر" not in answer_part
        assert "العاضد هو الإمام" in answer_part
        return V12SpanAssessment(spans=[{
            "answer_span_id": aid, "verdict": semantic,
            "evidence_ids": [decisions[aid]] if semantic == "supported" else [],
        } for aid in re.findall(r"\[(A\d+)\]", answer_part)])
    def assess_quality(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality,
                                       missing_aspects=[] if quality == "complete" else ["تفاصيل إضافية"])
    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=assess_quality)
    state = build_graph(context).invoke({"messages": [HumanMessage(content=QUESTION)]},
                                       {"configurable": {"thread_id": "identity-context-offline"}})
    assert state["status"] == status
    assert calls["retrieval"] == [QUESTION, VARIANT]
    assert calls["semantic"] == 1
    assert calls["quality"] == (1 if semantic == "supported" else 0)
    assert state["standalone_question"] == QUESTION
    assert state["repair_attempts"] == 1
    assert state["repair_audit"]["mode"] == "source_bound_identity_prose_no_llm"
    assert state["repair_audit"]["llm_generation_calls"] == 0
    assert state["validation_passed"] is True
    nodes = [entry["node"] for entry in state["node_metrics"]]
    at = nodes.index("structured_answer")
    assert nodes[at + 1:at + 3] == ["citation_validation", "semantic_validation"]
    assert ("answer_quality" in nodes) == (semantic == "supported")
    assert "repair_answer" not in nodes
    if status in {"answered", "partial_answer"}:
        assert state["final_answer"].startswith("العاضد هو الإمام")
        assert "وقد ولّى العاضد صلاح الدين الوزارة" in state["final_answer"]
        assert [s["page_number"] for s in state["cited_sources"]] == [193, 195]
        assert state["citations"] == ["E1", "E2"]
    else:
        assert state["citations"] == [] and state["cited_sources"] == []
    assert "بعد صلاح الدين" not in state["final_answer"]
    assert "خمسمائة وستة وستين" not in state["final_answer"]
