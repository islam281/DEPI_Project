"""Book-switch regression from native Raheeq retrieval, with offline judges."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from agentic_eval.identity_prose import source_bound_identity_prose
from agentic_eval.identity_quote_policy import named_identity_quote_problem
from agentic_eval.attested_identity_scope import attested_identity_scope
from src.ingestion.book_registry import BookRegistry
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RouterDecision, V12SpanAssessment
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401

QUESTION = "من هو النبي محمد؟"


@pytest.fixture
def native():
    return json.loads((Path(__file__).parent / "fixtures/raheeq_identity_retrieval.json").read_text(encoding="utf-8"))


@pytest.fixture
def raheeq(context):
    context.SELECTED_BOOK_ID = "al_raheeq"
    return context


def mapped(payload):
    return {source["reference"]: source for source in payload["sources"]}


@pytest.fixture
def registry():
    return BookRegistry(Path(__file__).resolve().parents[2] / "data")


@pytest.mark.parametrize("question", [QUESTION, "من هو محمد؟", "من هو الرسول محمد؟"])
def test_actual_book_attests_title_variants_for_scope_only(registry, question):
    result = attested_identity_scope(question, registry, "al_raheeq")
    assert result["book_id"] == "al_raheeq"
    assert result["page_number"] == (2 if question == "من هو محمد؟" else 7)
    assert "answer" not in result and "citations" not in result


@pytest.mark.parametrize("question", ["من هو النبي زيد؟", "من هو هذا؟", "من هو النبي محمد وأين ولد؟"])
def test_scope_recovery_does_not_guess_other_names_or_additional_requests(registry, question):
    assert attested_identity_scope(question, registry, "al_raheeq") is None


def test_router_uses_selected_title_and_corrects_recorded_out_of_scope_route(raheeq, registry):
    prompts = []
    raheeq.manager = SimpleNamespace(registry=registry)
    def route(messages):
        prompts.append(messages[0].content)
        return RouterDecision(intent="out_of_scope", reason="recorded_live_route")
    raheeq.router_llm = SimpleNamespace(invoke=route)
    state = raheeq.intent_router_node({"messages": [HumanMessage(content=QUESTION)]})
    assert "الرحيق المختوم" in prompts[0] and "al_raheeq" in prompts[0]
    assert "Salah al-Din" not in prompts[0]
    assert state["intent"] == "lesson"
    assert state["router_reason"] == "attested_identity_in_selected_source:7"
    assert state["validation_passed"] is False and state["semantic_passed"] is False
    # Switching to the other book changes the exact context sent to the router.
    raheeq.SELECTED_BOOK_ID = "salah_al_din"
    raheeq.intent_router_node({"messages": [HumanMessage(content="أين ولد صلاح الدين؟")]})
    assert "سيرة صلاح الدين الأيوبي" in prompts[1]
    assert "الرحيق المختوم" not in prompts[1]


def test_original_book_evidence_supports_a_readable_definition(raheeq, native):
    sources = mapped(native)
    candidate = raheeq._identity_prose_candidate(QUESTION, sources)
    assert candidate["answer"] == "النبي محمد هو خاتم الأنبياء والرسل أجمعين. [E2]"
    assert candidate["citations"] == ["E2"]
    assert sources["E2"]["page_number"] == 7
    for witness in candidate["witnesses"]:
        assert witness["quote"] in sources[witness["reference"]]["content"]
    assert named_identity_quote_problem(QUESTION, candidate["answer"], sources) is None
    assert raheeq._has_identity_context(QUESTION, native["sources"])
    # Current native retrieval is sufficient; no optional second search is needed.
    calls = []
    raheeq.rag.retrieve_context = lambda query: calls.append(query) or native
    result = json.loads(raheeq.search_lesson_material.invoke({"query": QUESTION}))
    assert calls == [QUESTION]
    assert result["sources"] == native["sources"]


@pytest.mark.parametrize("subject", ["محمد", "النبي محمد", "الرسول محمد"])
def test_title_prefix_and_plain_name_use_only_attested_predicates(native, subject):
    result = source_bound_identity_prose(subject, mapped(native))
    assert result is not None
    assert named_identity_quote_problem(f"من هو {subject}؟", result["answer"], mapped(native)) is None


@pytest.mark.parametrize("text", [
    "ليس محمد خاتم الأنبياء والرسل أجمعين.",
    "قيل محمد خاتم الأنبياء والرسل أجمعين.",
    "لو كان محمد خاتم الأنبياء والرسل أجمعين.",
    "محمد خاتم الأنبياء والرسل أجمعين إلا إن ثبت غير ذلك.",
    "محمد خاتم الأنبياء والرسل أجمعين إذا تحقق الشرط.",
    "محمدان خاتم الأنبياء والرسل أجمعين.",
    "محمد بن زيد خاتم الأنبياء والرسل أجمعين.",
    "أحمد خاتم الأنبياء والرسل أجمعين.",
    "محمد مذكور هنا، وخاتم الأنبياء والرسل أجمعين هناك.",
])
def test_missing_negated_uncertain_or_other_person_evidence_stays_rejected(text):
    assert source_bound_identity_prose("النبي محمد", {"E1": {"content": text}}) is None


@pytest.mark.parametrize("change", [
    lambda value: value + " وقد ولد سنة 571 ميلادية.",
    lambda value: value.replace("خاتم", "أول"),
    lambda value: value.replace("[E2]", "[E99]"),
])
def test_added_biography_or_changed_predicate_is_still_blocked(native, change):
    sources = mapped(native)
    candidate = source_bound_identity_prose("النبي محمد", sources)
    assert named_identity_quote_problem(QUESTION, change(candidate["answer"]), sources) is not None


@pytest.mark.parametrize("location", ["book_id", "document_id", "metadata.book_id", "metadata.document_id"])
def test_switch_never_uses_another_books_identity(raheeq, native, location):
    sources = deepcopy(mapped(native))
    for source in sources.values():
        if location.startswith("metadata."):
            source.setdefault("metadata", {})[location.split(".")[1]] = "salah_al_din"
        else:
            source[location] = "salah_al_din"
    assert raheeq._identity_prose_candidate(QUESTION, sources) is None


def test_short_answer_still_obeys_existing_candidate_budget(raheeq, native):
    raheeq.V14_MAX_REPAIR_CHARS = 20
    assert raheeq._identity_prose_candidate(QUESTION, mapped(native)) is None


def test_compound_question_keeps_all_requested_facts(raheeq, native):
    assert raheeq._identity_prose_candidate("من هو النبي محمد وأين ولد؟", mapped(native)) is None


@pytest.mark.parametrize("semantic,quality,expected", [
    ("supported", "complete", "answered"),
    ("uncertain", "complete", "grounding_failed"),
    ("supported", "uncertain", "answer_quality_failed"),
])
@pytest.mark.parametrize("router_intent", ["lesson", "out_of_scope"])
def test_real_graph_runs_every_gate_on_the_displayed_candidate(raheeq, native, registry, semantic, quality, expected, router_intent):
    calls = {"retrieval": [], "semantic": 0, "quality": 0}
    sources = mapped(native)
    candidate = raheeq._identity_prose_candidate(QUESTION, sources)
    evidence, _ = raheeq._v11_evidence_catalogue(sources, {"E2"})
    witness = candidate["witnesses"][0]["quote"]
    evidence_id = next(key for key, span in evidence.items()
                       if raheeq._normalize_anchor_text(witness)
                       in raheeq._normalize_anchor_text(span["quote"]))
    raheeq.rag.retrieve_context = lambda query: calls["retrieval"].append(query) or native
    raheeq.manager = SimpleNamespace(registry=registry)
    raheeq.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent=router_intent, reason="offline"))

    def judge(messages):
        calls["semantic"] += 1
        answer_part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        assert "خاتم الأنبياء والرسل أجمعين" in answer_part
        return V12SpanAssessment(spans=[{
            "answer_span_id": aid, "verdict": semantic,
            "evidence_ids": [evidence_id] if semantic == "supported" else [],
        } for aid in re.findall(r"\[(A\d+)\]", answer_part)])

    def quality_judge(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness=quality, missing_aspects=[])

    raheeq.v12_judge_llm = SimpleNamespace(invoke=judge)
    raheeq.quality_llm = SimpleNamespace(invoke=quality_judge)
    state = build_graph(raheeq).invoke({"messages": [HumanMessage(content=QUESTION)]},
                                     {"configurable": {"thread_id": "raheeq-identity-offline"}})
    assert state["status"] == expected
    assert calls == {"retrieval": [QUESTION], "semantic": 1,
                     "quality": 1 if semantic == "supported" else 0}
    assert state["repair_attempts"] == 1
    assert state["validation_passed"] is True
    if expected == "answered":
        assert state["final_answer"].startswith(candidate["answer"])
        assert state["citations"] == ["E2"]
        assert [s["page_number"] for s in state["cited_sources"]] == [7]
    else:
        assert state["citations"] == [] and state["cited_sources"] == []
