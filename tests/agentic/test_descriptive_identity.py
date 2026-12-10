"""Descriptions identify an unknown person; they are not names to copy literally."""
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import httpx
from langchain_core.messages import HumanMessage

from agentic_eval.identity_quote_policy import (
    descriptive_identity_question, named_identity_subject, named_identity_quote_problem, _plain,
)
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RAGAnswer, RouterDecision, V12SpanAssessment
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401
from src.agentic.nodes.final_response import _log_withheld_answer
from scripts.verify_identity_description import QuestionBudget, prepare

QUESTION = "من هو خاتم الأنبياء والمرسلين؟"
ANSWER = "محمد هو خاتم الأنبياء والرسل أجمعين. [E1]"


def test_diagnostic_preparation_sends_no_provider_requests():
    report = prepare()
    assert report["provider_requests"] == 0 and report["retrieved_pages"][0] == 7


def test_diagnostic_has_one_question_request_budget_and_an_explicit_destination():
    budget = QuestionBudget()
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    for _ in range(6):
        budget.before(request)
    with pytest.raises(RuntimeError):
        budget.before(request)
    assert budget.sent == 6 and budget.blocked == 1
    foreign = QuestionBudget()
    with pytest.raises(RuntimeError):
        foreign.before(httpx.Request("POST", "https://example.org/other"))
    assert foreign.sent == 0


def test_model_error_categories_are_logged_without_raw_details(caplog):
    _log_withheld_answer({"semantic_audit": {
        "reason": "judge_error", "error_type": "BadRequestError", "error_status_code": 400,
        "error_message_excerpt": "PRIVATE_SENTINEL"}}, "validation_error")
    assert "semantic_error_type=BadRequestError semantic_error_status=400" in caplog.text
    assert "PRIVATE_SENTINEL" not in caplog.text


def test_unknown_error_categories_and_status_cannot_leak_to_logs(caplog):
    _log_withheld_answer({"semantic_audit": {
        "error_type": "PRIVATE_TYPE", "error_status_code": "PRIVATE_STATUS"}}, "validation_error")
    assert "semantic_error_type=other semantic_error_status=None" in caplog.text
    assert "PRIVATE_" not in caplog.text


@pytest.fixture
def native():
    return json.loads((Path(__file__).parent / "fixtures/descriptive_identity_retrieval.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("question", [
    QUESTION, "من هو خاتم الأنبياء؟", "من هو مؤسس الدولة؟", "من هي مؤلفة الكتاب؟",
    "من هو أول الخلفاء الراشدين؟", "من هو ثاني الخلفاء الراشدين؟", "من هو قائد الجيش؟",
])
def test_role_description_is_not_a_proper_name(context, question):
    assert descriptive_identity_question(question)
    assert named_identity_subject(question) is None
    assert named_identity_quote_problem(question, "مرشح لا يزال يحتاج تحققًا.", {}) is None
    assert context._repair_question_kind(question) == "general"


@pytest.mark.parametrize("question", [
    "من هو عمر بن الخطاب؟", "من هو عمرو بن الخطاب؟", "من هو نور الدين؟",
    "من هو الإمام العاضد؟", "من هو النبي محمد؟", "من هي الخنساء؟",
])
def test_real_names_keep_the_source_confinement_guard(question):
    assert not descriptive_identity_question(question)
    assert named_identity_subject(question) is not None
    assert named_identity_quote_problem(question, "سيرة غير مقتبسة.", {}) is not None


def test_native_retrieval_reaches_explicit_role_evidence(native):
    first = native[0]["sources"][0]
    assert first["page_number"] == 7 and first["reference"] == "E1"
    assert "محمد خاتم الانبياء والرسل اجمعين" in _plain(first["content"])
    assert "خاتم الانبياء والمرسلين" not in _plain(first["content"])


def test_the_two_spellings_remain_distinct_and_no_identity_is_silently_changed(context, native):
    assert named_identity_subject("من هو عمرو بن الخطاب؟") == "عمرو بن الخطاب"
    assert named_identity_subject("من هو عمر بن الخطاب؟") == "عمر بن الخطاب"
    sources = {s["reference"]: s for s in native[1]["sources"]}
    text = " ".join(_plain(s["content"]) for s in sources.values())
    assert "عمر بن الخطاب" in text and "عمرو بن الخطاب" not in text
    answer = "«عمر بن الخطاب، أسلم في ذي الحجة.» [E1]"
    assert named_identity_quote_problem("من هو عمرو بن الخطاب؟", answer, sources) is not None
    context.SELECTED_BOOK_ID = "al_raheeq"
    assert context._identity_quote_candidate("من هو عمرو بن الخطاب؟", sources) is None


@pytest.mark.parametrize("semantic,quality,expected", [
    ("supported", "complete", "answered"),
    ("uncertain", "complete", "grounding_failed"),
    ("bad_reference", "complete", "grounding_failed"),
    ("supported", "uncertain", "answer_quality_failed"),
])
def test_actual_graph_reviews_role_answer_without_requiring_the_description_as_a_name(
        context, native, semantic, quality, expected):
    context.SELECTED_BOOK_ID = "al_raheeq"
    payload = native[0]
    sources = {s["reference"]: s for s in payload["sources"]}
    evidence, _ = context._v11_evidence_catalogue(sources, {"E1"})
    evidence_id = next(key for key, value in evidence.items()
                       if "خاتم الانبياء والرسل اجمعين" in _plain(value["quote"]))
    calls = {"retrieval": [], "generation": 0, "semantic": 0, "quality": 0}
    context.rag.retrieve_context = lambda query: calls["retrieval"].append(query) or payload
    context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))

    def generate(messages):
        calls["generation"] += 1
        assert "which PERSON has a given role" in messages[0].content
        assert "VERBATIM quotations" not in messages[0].content
        return RAGAnswer(answer=ANSWER, status="answered", citations=["E1"])

    def judge(messages):
        calls["semantic"] += 1
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        return V12SpanAssessment(spans=[{
            "answer_span_id": aid,
            "verdict": "supported" if semantic == "bad_reference" else semantic,
            "evidence_ids": ["E99:S999"] if semantic == "bad_reference" else (
                [evidence_id] if semantic == "supported" else []),
        } for aid in re.findall(r"\[(A\d+)\]", part)])

    def quality_judge(messages):
        calls["quality"] += 1
        assert "WHO holds a specified role" in messages[0].content
        return AnswerQualityAssessment(relevance="relevant", completeness=quality, missing_aspects=[])

    context.structured_llm = SimpleNamespace(invoke=generate)
    context.v12_judge_llm = SimpleNamespace(invoke=judge)
    context.quality_llm = SimpleNamespace(invoke=quality_judge)
    state = build_graph(context).invoke({"messages": [HumanMessage(content=QUESTION)]},
                                       {"configurable": {"thread_id": "role-lookup-offline"}})
    assert state["status"] == expected
    assert calls["retrieval"] == [QUESTION] and calls["generation"] == 1
    assert calls["semantic"] >= 1 and calls["quality"] == (1 if semantic == "supported" else 0)
    if expected == "answered":
        assert state["final_answer"].startswith(ANSWER)
        assert state["citations"] == ["E1"]
    else:
        assert state["citations"] == [] and state["cited_sources"] == []
