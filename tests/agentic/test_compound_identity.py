"""Preserve both requested facts; a compound request is not a person's name."""

import json
from pathlib import Path
from types import SimpleNamespace
import re

import pytest
from langchain_core.messages import HumanMessage

from agentic_eval.identity_quote_policy import named_identity_subject, named_identity_quote_problem
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import RAGAnswer, RouterDecision, V12SpanAssessment, AnswerQualityAssessment
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401


QUESTION = "من هو صلاح الدين وأين ولد؟"
ANSWER = ("صلاح الدين هو يوسف بن أيوب. [E1]\n"
          "وقد تولّى الوزارة ولُقّب بالملك الناصر. [E2]\n"
          "وُلد في قلعة تكريت. [E3]")


@pytest.mark.parametrize("question", [
    QUESTION,
    "من هو صلاح الدين واين ولد؟",
    "من هو صلاح الدين و أين ولد؟",
    "من هو صلاح الدين وأين؟",
    "من هو صلاح الدين،وأين ولد؟",
    "من هو صلاح الدين ومتى ولد؟",
    "من هو صلاح الدين وما صفاته؟",
    "من هو صلاح الدين ومن والده؟",
    "من هو صلاح الدين وكيف نشأ؟",
    "من هي الخنساء وأين عاشت؟",
    "من هو نور الدين واذكر دوره؟",
    "من هو صلاح الدين الذي حارب الصليبيين؟",
])
def test_additional_request_is_never_part_of_a_person_name(context, question):
    assert named_identity_subject(question) is None
    assert named_identity_quote_problem(question, "مرشح يحتاج فحصًا دلاليًا", {}) is None
    assert context._repair_question_kind(question) == "general"


@pytest.mark.parametrize("question,expected", [
    ("من هو العاضد؟", "العاضد"),
    ("من هو نور الدين محمود بن زنكي؟", "نور الدين محمود بن زنكي"),
    ("من هو وليد بن عبد الملك؟", "وليد بن عبد الملك"),
    ("من هو أبو أيوب؟", "ابو ايوب"),
    ("من هي الخنساء؟", "الخنساء"),
])
def test_simple_names_and_legitimate_waw_prefixes_keep_existing_scope(context, question, expected):
    assert named_identity_subject(question) == expected
    assert context._repair_question_kind(question) == "identity"


@pytest.fixture
def compound_sources():
    root = Path(__file__).resolve().parents[2]
    pages = json.loads((root / "data/books/salah_al_din/extracted.json").read_text(encoding="utf-8"))["pages"]
    by_page = {row["metadata"]["page_number"]: row for row in pages}
    return [{"reference": f"E{i}", "page_number": page, "content": by_page[page]["page_content"],
             "metadata": by_page[page]["metadata"], "title": "سيرة صلاح الدين الأيوبي"}
            for i, page in enumerate([191, 195, 9], 1)]


def test_compound_guard_reaches_semantic_review_and_preserves_a_model_veto(context, compound_sources):
    calls = []
    def deny(messages):
        calls.append(messages)
        ids = re.findall(r"\[(A\d+)\]", messages[-1].content.split("CITED SOURCE SPANS", 1)[0])
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": "unsupported", "evidence_ids": []}
                                       for aid in ids])
    context.v12_judge_llm = SimpleNamespace(invoke=deny)
    state = {"question": QUESTION, "standalone_question": QUESTION, "answer": ANSWER,
             "status": "answered", "sources": compound_sources, "citations": ["E1", "E2", "E3"]}
    state.update(context.citation_validation_node(state))
    result = context.semantic_validation_node(state)
    assert len(calls) == 1
    assert result["semantic_passed"] is False
    assert result["semantic_audit"]["reason"] == "span_level_review_failed"


@pytest.mark.parametrize("complete", [True, False])
def test_real_graph_keeps_both_parts_and_checks_completeness(context, compound_sources, complete):
    calls = {"retrieval": [], "generation": [], "semantic": 0, "quality": 0}
    def retrieve(query):
        calls["retrieval"].append(query)
        return {"status": "retrieved", "context": "\n".join(s["content"] for s in compound_sources),
                "sources": compound_sources}
    context.rag.retrieve_context = retrieve
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    answer = ANSWER if complete else "صلاح الدين هو يوسف بن أيوب. [E1]"
    citations = ["E1", "E2", "E3"] if complete else ["E1"]
    def generate(messages):
        calls["generation"].append(messages)
        assert f"Question:\n{QUESTION}\n" in messages[-1].content
        return RAGAnswer(answer=answer, status="answered", citations=citations)
    context.structured_llm = SimpleNamespace(invoke=generate)
    answers, _ = context._v15_answer_catalogue(answer)
    source_map = {s["reference"]: s for s in compound_sources}
    evidence, _ = context._v11_evidence_catalogue(source_map, set(citations))
    witnesses = {"E1": "صلاح الدين يوسف بن أيوب", "E2": "ولاه الوزارة", "E3": "بقلعة تكريت"}
    selected = {}
    for aid, item in answers.items():
        reference = "E3" if "تكريت" in item["quote"] else "E2" if (
            "الوزارة" in item["quote"] or "الناصر" in item["quote"]) else "E1"
        selected[aid] = next(eid for eid, span in evidence.items() if span["reference"] == reference
                             and context._normalize_anchor_text(witnesses[reference])
                             in context._normalize_anchor_text(span["quote"]))
    def judge(messages):
        calls["semantic"] += 1
        ids = re.findall(r"\[(A\d+)\]", messages[-1].content.split("CITED SOURCE SPANS", 1)[0])
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": "supported",
                                        "evidence_ids": [selected[aid]]} for aid in ids])
    def quality(messages):
        calls["quality"] += 1
        assert QUESTION in messages[-1].content
        return AnswerQualityAssessment(relevance="relevant", completeness="complete" if complete else "partial",
                                       missing_aspects=[] if complete else ["مكان الولادة المطلوب"])
    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=quality)
    state = build_graph(context).invoke({"messages": [HumanMessage(content=QUESTION)]},
                                       {"configurable": {"thread_id": "compound-question-offline"}})
    assert calls["retrieval"] == [QUESTION]
    assert len(calls["generation"]) == calls["semantic"] == calls["quality"] == 1
    assert state["standalone_question"] == QUESTION
    assert state["status"] == ("answered" if complete else "partial_answer")
    assert "يوسف بن أيوب" in state["final_answer"]
    if complete:
        assert "وُلد في قلعة تكريت" in state["final_answer"]
    else:
        assert state["quality_passed"] is False
