"""Real definition retrieval and concise source-only prose, without fabricated biographies."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from agentic_eval.identity_roles import attested_office_query, source_bound_office_identity
from agentic_eval.identity_quote_policy import named_identity_quote_problem
from agentic_eval.identity_retrieval import recover_identity_context
from src.application.rag_service_provider import RAGService
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RouterDecision, V12SpanAssessment
from src.ingestion.book_registry import BookRegistry
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401

QUESTION = "من هو عمر بن الخطاب؟"
ANSWER = "عمر بن الخطاب هو أمير المؤمنين. [E1]"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def native():
    return json.loads((Path(__file__).parent / "fixtures/office_identity_retrieval.json").read_text(encoding="utf-8"))


@pytest.fixture
def primary():
    return json.loads((Path(__file__).parent / "fixtures/general_identity_retrieval.json").read_text(encoding="utf-8"))[0]


def test_role_hint_is_attested_in_selected_book_and_never_corrects_spelling():
    registry = BookRegistry(ROOT / "data")
    assert attested_office_query(QUESTION, registry, "al_raheeq") == "امير المؤمنين عمر بن الخطاب"
    assert attested_office_query(QUESTION, registry, "salah_al_din") is None
    assert attested_office_query("من هو عمرو بن الخطاب؟", registry, "al_raheeq") is None
    assert attested_office_query("من هو عمر بن الخطاب وأين ولد؟", registry, "al_raheeq") is None


def test_actual_parent_produces_concise_definition_with_page_and_literal_witness(context, native):
    context.SELECTED_BOOK_ID = "al_raheeq"
    sources = {s["reference"]: s for s in native["sources"]}
    proposal = context._identity_prose_candidate(QUESTION, sources)
    assert proposal["answer"] == ANSWER and sources["E1"]["page_number"] == 26
    assert proposal["witnesses"][0]["quote"] in sources["E1"]["content"]
    assert named_identity_quote_problem(QUESTION, ANSWER, sources) is None
    assert named_identity_quote_problem(QUESTION, ANSWER + " وهو ثاني الخلفاء الراشدين.", sources) is not None
    assert "أسلم" not in proposal["answer"] and "«" not in proposal["answer"]


@pytest.mark.parametrize("prefix", ["ليس", "لم يكن", "لو كان", "قيل إن"])
def test_uncertain_or_negative_role_never_becomes_a_positive_definition(prefix):
    assert source_bound_office_identity("زيد بن سالم", {
        "E1": {"content": f"{prefix} أمير المؤمنين زيد بن سالم."}}) is None


@pytest.mark.parametrize("name", ["زيد بن سالم", "عادل بن هاشم"])
def test_office_and_name_come_from_the_source_instead_of_a_named_person_rule(name):
    result = source_bound_office_identity(name, {"E7": {"content": f"في عهد أمير المؤمنين {name}."}})
    assert result["answer"] == f"{name} هو أمير المؤمنين. [E7]"


def test_literal_lookup_uses_intact_parents_metadata_and_same_formatter(native):
    source = native["sources"][0]
    doc = Document(page_content=source["content"], metadata=source["metadata"])
    rag = object.__new__(RAGService)
    rag.parents = {"actual": doc, "other": Document(page_content="نص من دون العبارة.", metadata={})}
    rag.settings = SimpleNamespace(focus_budget_chars=4500)
    result = rag.retrieve_literal_context("امير المؤمنين عمر بن الخطاب")
    assert result["sources"][0]["content"] == source["content"]
    assert result["sources"][0]["page_number"] == 26
    assert result["sources"][0]["metadata"]["document_id"] == "al_raheeq"
    assert result["context"] == rag.format_context([doc])
    assert rag.retrieve_literal_context("امير المؤمنين عمرو بن الخطاب")["status"] == "no_evidence"
    rag.settings.focus_budget_chars = 10
    assert rag.retrieve_literal_context("امير المؤمنين عمر بن الخطاب")["status"] == "no_evidence"


def test_literal_lookup_rejects_name_prefixes_and_does_not_mutate_documents():
    rag = object.__new__(RAGService)
    doc = Document(page_content="أمير المؤمنين عمر بن الخطابية.", metadata={"page_number": 1})
    rag.parents, rag.settings = {"p": doc}, SimpleNamespace(focus_budget_chars=4500)
    before = deepcopy(doc)
    assert rag.retrieve_literal_context("أمير المؤمنين عمر بن الخطاب")["status"] == "no_evidence"
    assert doc == before


def test_production_tool_selects_one_literal_payload_without_merging(context, native, primary):
    context.SELECTED_BOOK_ID = "al_raheeq"
    context.manager = SimpleNamespace(registry=BookRegistry(ROOT / "data"))
    calls = []
    context.rag.retrieve_context = lambda query: calls.append(("hybrid", query)) or primary
    context.rag.retrieve_literal_context = lambda query: calls.append(("literal", query)) or native
    result = json.loads(context.search_lesson_material.invoke({"query": QUESTION}))
    assert calls == [("hybrid", QUESTION), ("literal", "امير المؤمنين عمر بن الخطاب")]
    assert result["sources"] == native["sources"]
    assert result["context"] == native["context"]
    assert result["diagnostics"]["agentic_identity_context"]["used"] is True


def test_unhelpful_hint_result_preserves_the_native_primary_payload(primary):
    calls = []
    result = recover_identity_context(QUESTION, primary,
        lambda query: calls.append(query) or {"status": "no_evidence", "sources": []},
        lambda question, sources: False, query_hint=lambda question: "لفظ موجود في الكتاب")
    assert result is primary and calls == ["لفظ موجود في الكتاب"]


@pytest.mark.parametrize("semantic,quality,expected", [
    ("supported", "complete", "answered"),
    ("uncertain", "complete", "grounding_failed"),
    ("supported", "uncertain", "answer_quality_failed"),
    ("supported", "partial", "partial_answer"),
])
def test_definition_is_still_reviewed_by_both_real_graph_gates(
        context, native, primary, semantic, quality, expected):
    context.SELECTED_BOOK_ID = "al_raheeq"
    context.manager = SimpleNamespace(registry=BookRegistry(ROOT / "data"))
    context.rag.retrieve_context = lambda query: primary
    context.rag.retrieve_literal_context = lambda query: native
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    sources = {s["reference"]: s for s in native["sources"]}
    evidence, _ = context._v11_evidence_catalogue(sources, {"E1"})
    witness = next(key for key, value in evidence.items()
                   if "أمير المؤمنين عمر بن الخطاب" in value["quote"])
    calls = {"semantic": 0, "quality": 0}

    def judge(messages):
        calls["semantic"] += 1
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        assert "هو أمير المؤمنين" in part and "أسلم" not in part
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": semantic,
            "evidence_ids": [witness] if semantic == "supported" else []}
            for aid in re.findall(r"\[(A\d+)\]", part)])

    def quality_judge(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality,
                                       missing_aspects=[] if quality == "complete" else ["تعريف أشمل"])

    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=quality_judge)
    state = build_graph(context).invoke({"messages": [HumanMessage(content=QUESTION)]},
                                       {"configurable": {"thread_id": "office-definition-offline"}})
    assert state["status"] == expected and calls["semantic"] == 1
    assert calls["quality"] == (1 if semantic == "supported" else 0)
    assert state["repair_attempts"] == 1
    if expected in {"answered", "partial_answer"}:
        assert state["final_answer"].startswith(ANSWER)
        assert state["cited_sources"][0]["page_number"] == 26
    else:
        assert state["cited_sources"] == [] and state["citations"] == []
