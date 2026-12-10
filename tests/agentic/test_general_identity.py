"""General identity contract and native Umar retrieval, with explicitly scripted judges."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from agentic_eval.identity_quote_policy import named_identity_quote_problem
from agentic_eval.identity_quotes import identity_quote_candidates
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RAGAnswer, RouterDecision, V12SpanAssessment
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401

QUESTION = "من هو عمر بن الخطاب؟"


@pytest.fixture
def native():
    path = Path(__file__).parent / "fixtures/general_identity_retrieval.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def raheeq(context):
    context.SELECTED_BOOK_ID = "al_raheeq"
    return context


def mapped(payload):
    return {source["reference"]: source for source in payload["sources"]}


@pytest.mark.parametrize("index", range(4))
def test_generation_contract_matches_the_existing_guard_for_different_people(raheeq, native, index):
    payload = native[index]
    seen = []
    def generate(messages):
        seen.append(messages[0].content)
        return RAGAnswer(answer="لم نجد تعريفًا كافيًا.", status="insufficient_evidence", citations=[])
    raheeq.structured_llm = SimpleNamespace(invoke=generate)
    result = raheeq.structured_answer_node({
        "question": payload["query"], "messages": [ToolMessage(
            content=json.dumps(payload), name="search_lesson_material", tool_call_id="offline")],
    })
    assert len(seen) == 1
    assert "VERBATIM quotations" in seen[0] and "actual [E#]" in seen[0]
    assert "Do not add an unquoted biography" in seen[0]
    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []


def test_compound_request_keeps_ordinary_generation_instead_of_identity_only(raheeq, native):
    prompts = []
    raheeq.structured_llm = SimpleNamespace(invoke=lambda messages: (
        prompts.append(messages[0].content) or RAGAnswer(
            answer="مرشح [E1]", status="answered", citations=["E1"])))
    raheeq.structured_answer_node({"question": "من هو عمر بن الخطاب وأين ولد؟", "messages": [
        ToolMessage(content=json.dumps(native[0]), name="search_lesson_material", tool_call_id="offline")]})
    assert "VERBATIM quotations" not in prompts[0]


def test_native_umar_candidate_is_a_whole_current_source_sentence(raheeq, native):
    sources = mapped(native[0])
    proposal = raheeq._identity_quote_candidate(QUESTION, sources)
    assert proposal is not None and proposal["citations"] == ["E1"]
    assert sources["E1"]["page_number"] == 98
    assert "أسلم في ذى الحجـة" in proposal["answer"]
    assert "ثاني الخلفاء" not in proposal["answer"]
    assert named_identity_quote_problem(QUESTION, proposal["answer"], sources) is None
    assert raheeq._v14_candidate_is_bounded(proposal["answer"])
    assert proposal["selected_quotes"][0]["quote"] in sources["E1"]["content"]


@pytest.mark.parametrize("name", ["زيد بن سالم", "ميساء بنت سالم", "ريم بنت هاشم"])
def test_unknown_names_use_source_grammar_without_name_specific_facts(raheeq, name):
    # Invented grammar examples; no historical assertions or model calls.
    text = f"{name} هو اسم مستعار لشخصية تكتب في مجلة المدرسة."
    sources = {"E8": {"content": text, "book_id": "al_raheeq"}}
    proposal = raheeq._identity_quote_candidate(f"من هو {name}؟", sources)
    assert proposal["answer"] == f"ورد في المصادر:\n«{text}» [E8]"


@pytest.mark.parametrize("text", [
    "عمر بن الخطاب مذكور هنا.",
    "كان خالد بن الوليد قائد الفرسان.",
    "عمر بن الخطابية هو شخص آخر.",
    "عمر بن الخطاب هو نص مقطوع في آخر النافذة",
])
def test_missing_definition_other_name_and_incomplete_window_produce_no_candidate(text):
    assert identity_quote_candidates(QUESTION, {"E1": {"content": text}}) == []


def test_a_persons_name_cannot_supply_its_own_role_witness():
    assert identity_quote_candidates("من هو أبو بكر الصديق؟", {
        "E1": {"content": "وأوذى أبو بكر الصديق رضي الله عنه أيضًا."}}) == []


def test_quotes_keep_negation_and_conditions_instead_of_rewriting_them(raheeq):
    text = "لم يكن زيد بن سالم هو القائد، وإنما خالد بن هاشم هو القائد إذا غاب مدير المدرسة."
    proposal = raheeq._identity_quote_candidate("من هو زيد بن سالم؟", {"E1": {"content": text}})
    assert proposal["selected_quotes"][0]["quote"] == text
    assert "لم يكن" in proposal["answer"] and "إذا غاب" in proposal["answer"]


@pytest.mark.parametrize("field", ["book_id", "document_id", "metadata.book_id", "metadata.document_id"])
def test_generic_repair_cannot_import_another_books_evidence(raheeq, native, field):
    sources = deepcopy(mapped(native[0]))
    for source in sources.values():
        if field.startswith("metadata."):
            source.setdefault("metadata", {})[field.split(".")[1]] = "salah_al_din"
        else:
            source[field] = "salah_al_din"
    assert raheeq._identity_quote_candidate(QUESTION, sources) is None


def test_quote_budget_never_truncates_source_text(raheeq, native):
    raheeq.V14_MAX_REPAIR_CHARS = 60
    assert raheeq._identity_quote_candidate(QUESTION, mapped(native[0])) is None
    raheeq.V14_MAX_REPAIR_CHARS = 460
    raheeq.MAX_REPAIR_QUOTES = 0
    assert raheeq._identity_quote_candidate(QUESTION, mapped(native[0])) is None


@pytest.mark.parametrize("generated", ["quoted", "unquoted"])
@pytest.mark.parametrize("semantic,quality,expected", [
    ("supported", "complete", "answered"),
    ("supported", "partial", "partial_answer"),
    ("uncertain", "complete", "grounding_failed"),
    ("bad_evidence", "complete", "grounding_failed"),
    ("supported", "uncertain", "answer_quality_failed"),
])
def test_actual_graph_revalidates_generation_and_generic_repair(
        raheeq, native, generated, semantic, quality, expected):
    payload = native[0]
    sources = mapped(payload)
    proposal = raheeq._identity_quote_candidate(QUESTION, sources)
    calls = {"generation": 0, "semantic": 0, "quality": 0}
    raheeq.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    raheeq.rag.retrieve_context = lambda query: payload
    evidence, _ = raheeq._v11_evidence_catalogue(sources, {"E1"})
    # Explicitly scripted decisions exercise gates; they are not a live judgment.
    answers, _ = raheeq._v15_answer_catalogue(proposal["answer"])
    mapping = {}
    for aid, span in answers.items():
        literal = raheeq._normalize_anchor_text(span["quote"].strip("«»"))
        ids = [eid for eid, item in evidence.items()
               if literal in raheeq._normalize_anchor_text(item["quote"])]
        mapping[aid] = ids or list(evidence)[:2]

    def generate(messages):
        calls["generation"] += 1
        assert "VERBATIM quotations" in messages[0].content
        answer = proposal["answer"] if generated == "quoted" else "عمر بن الخطاب هو ثاني الخلفاء الراشدين. [E1]"
        return RAGAnswer(answer=answer, status="answered", citations=["E1"])

    def judge(messages):
        calls["semantic"] += 1
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        assert "ثاني الخلفاء" not in part
        return V12SpanAssessment(spans=[{
            "answer_span_id": aid,
            "verdict": "supported" if semantic == "bad_evidence" else semantic,
            "evidence_ids": ["E99:S999"] if semantic == "bad_evidence" else (
                mapping[aid] if semantic == "supported" else []),
        } for aid in re.findall(r"\[(A\d+)\]", part)])

    def judge_quality(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality,
                                       missing_aspects=[] if quality == "complete" else ["تعريف أشمل"])

    raheeq.structured_llm = SimpleNamespace(invoke=generate)
    raheeq.v12_judge_llm = SimpleNamespace(invoke=judge)
    raheeq.quality_llm = SimpleNamespace(invoke=judge_quality)
    state = build_graph(raheeq).invoke({"messages": [HumanMessage(content=QUESTION)]},
                                     {"configurable": {"thread_id": "general-identity-offline"}})
    assert state["status"] == expected
    assert calls["generation"] == 1 and calls["semantic"] >= 1
    assert calls["quality"] == (1 if semantic == "supported" else 0)
    assert state["repair_attempts"] <= 1
    if generated == "unquoted":
        assert state["repair_attempts"] == 1
        assert state["repair_audit"]["mode"] == "complete_named_source_sentence_repair_no_llm"
    if expected in {"answered", "partial_answer"}:
        assert state["citations"] == ["E1"]
        assert state["cited_sources"][0]["page_number"] == 98
    else:
        assert state["citations"] == [] and state["cited_sources"] == []
    assert "ثاني الخلفاء" not in state["final_answer"]
