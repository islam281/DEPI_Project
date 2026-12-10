"""Companion definitions require an explicit antecedent, not a detached roster."""
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from agentic_eval.identity_companions import companion_witness, source_bound_companion_identity
from agentic_eval.identity_quote_policy import named_identity_quote_problem
from agentic_eval.identity_roles import attested_office_query
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RouterDecision, V12SpanAssessment
from src.ingestion.book_registry import BookRegistry
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
ANSWER = "أبو بكر الصديق هو رفيق النبي. [E1]"


@pytest.fixture
def native():
    return json.loads((Path(__file__).parent / "fixtures/companion_identity_retrieval.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["أبو بكر الصديق", "أبي بكر الصديق", "أبا بكر الصديق", "ابي بكر الصديق"])
def test_grammatical_case_uses_the_attested_name_without_changing_the_person(context, native, name):
    context.SELECTED_BOOK_ID = "al_raheeq"
    sources = {s["reference"]: s for s in native["sources"]}
    proposal = context._identity_prose_candidate(f"من هو {name}؟", sources)
    assert proposal["answer"] == ANSWER
    assert sources["E1"]["page_number"] == 116
    assert proposal["witnesses"][0]["quote"] in sources["E1"]["content"]
    assert named_identity_quote_problem(f"من هو {name}؟", ANSWER, sources) is None
    assert named_identity_quote_problem(f"من هو {name}؟", ANSWER + " وهو أول الخلفاء الراشدين.", sources) is not None
    assert "علي بن أبي طالب" not in proposal["answer"] and "«" not in proposal["answer"]


@pytest.mark.parametrize("prefix", ["ليس", "لم يكن", "لو كان", "قيل إن"])
def test_negated_or_uncertain_owner_context_cannot_supply_a_positive_definition(prefix):
    assert companion_witness("زيد بن سالم", f"{prefix} النبي حتى خرج رفيقه زيد بن سالم.") is None


@pytest.mark.parametrize("text", [
    "وابن عمه علي بن أبي طالب وصديقه الحميم أبو بكر الصديق.",
    "ذكر النبي زيدًا، ثم ذكر عمر رفيقه أبا بكر الصديق.",
    "حتى خرج رفيقه أبو بكر الصديق.",
    "النبي حتى خرج رفيق عمر أبو بكر الصديق.",
    "النبي حتى خرج رفيقه أبو بكر الصديقي.",
    "النبي حتى خرج رفيقه أبو بكر بن سالم.",
])
def test_unresolved_antecedents_rosters_and_different_names_remain_rejected(text):
    assert companion_witness("أبو بكر الصديق", text) is None


@pytest.mark.parametrize("name,relation,owner", [
    ("زيد بن سالم", "رفيق", "النبي"),
    ("عادل بن هاشم", "صديق", "الرسول"),
    ("أبو سالم", "صاحب", "رسول الله"),
])
def test_definition_copies_names_relations_and_owner_from_input(name, relation, owner):
    text = f"اشتدت الظروف على {owner} حتى خرج {relation}ه {name}."
    result = source_bound_companion_identity(name, {"E8": {"content": text}})
    assert result["answer"] == f"{name} هو {relation} {owner}. [E8]"
    assert result["witnesses"][0]["quote"] in text


def test_real_book_hint_retrieves_the_owner_context_and_preserves_book_scope():
    registry = BookRegistry(ROOT / "data")
    hint = attested_office_query("من هو أبي بكر الصديق؟", registry, "al_raheeq")
    assert hint.startswith("النبي") and "رفيقه ابو بكر الصديق" in hint
    assert attested_office_query("من هو أبي بكر الصديق؟", registry, "salah_al_din") is None
    assert attested_office_query("من هو أبي بكر الصديق وأين ولد؟", registry, "al_raheeq") is None
    assert attested_office_query("من هو أبي بكر الصديقي؟", registry, "al_raheeq") is None


@pytest.mark.parametrize("semantic,quality,status", [
    ("supported", "complete", "answered"),
    ("uncertain", "complete", "grounding_failed"),
    ("supported", "uncertain", "answer_quality_failed"),
])
def test_production_graph_still_requires_both_model_gates(context, native, semantic, quality, status):
    context.SELECTED_BOOK_ID = "al_raheeq"
    context.manager = SimpleNamespace(registry=BookRegistry(ROOT / "data"))
    payloads = json.loads((Path(__file__).parent / "fixtures/general_identity_retrieval.json").read_text(encoding="utf-8"))
    primary = next(row for row in payloads if row["query"] == "من هو أبو بكر الصديق؟")
    calls = {"hybrid": [], "literal": [], "semantic": 0, "quality": 0}
    context.rag.retrieve_context = lambda query: calls["hybrid"].append(query) or primary
    context.rag.retrieve_literal_context = lambda query: calls["literal"].append(query) or native
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    evidence, _ = context._v11_evidence_catalogue({s["reference"]: s for s in native["sources"]}, {"E1"})
    evidence_id = next(key for key, item in evidence.items() if "حتى التجأ رفيقه أبو" in item["quote"])

    def judge(messages):
        calls["semantic"] += 1
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        assert "هو رفيق النبي" in part and "علي بن أبي طالب" not in part
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": semantic,
            "evidence_ids": [evidence_id] if semantic == "supported" else []}
            for aid in re.findall(r"\[(A\d+)\]", part)])

    def quality_judge(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality, missing_aspects=[])

    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=quality_judge)
    state = build_graph(context).invoke({"messages": [HumanMessage(content="من هو أبي بكر الصديق؟")]},
                                       {"configurable": {"thread_id": "companion-definition-offline"}})
    assert state["status"] == status and calls["semantic"] == 1
    assert len(calls["hybrid"]) == len(calls["literal"]) == 1
    assert calls["quality"] == (1 if semantic == "supported" else 0)
    assert state["repair_attempts"] == 1
    if status == "answered":
        assert state["final_answer"].startswith(ANSWER)
        assert state["cited_sources"][0]["page_number"] == 116
    else:
        assert state["citations"] == [] and state["cited_sources"] == []
