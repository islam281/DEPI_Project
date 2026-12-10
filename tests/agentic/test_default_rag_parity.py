"""Default runtime: ordinary RAG generation, followed by actual validation nodes.

Source fixtures are real native retrieval; judge decisions here are explicitly
scripted to test routing/gates, not evidence of live model accuracy.
"""
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from agentic_eval.identity_quote_policy import named_identity_quote_problem
from src.agentic.config import AgenticConfig
from src.agentic.context import AgentContext
from src.agentic.graph import build_graph
from src.agentic.schemas.outputs import AnswerQualityAssessment, RAGAnswer, RouterDecision, V12SpanAssessment
from src.generation.prompt import get_rag_prompt, get_rag_system_instructions
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def default_context():
    return AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=OfflineModel(), book_id="al_raheeq")


def cases():
    general = json.loads((FIXTURES / "general_identity_retrieval.json").read_text(encoding="utf-8"))
    amr = json.loads((FIXTURES / "amr_identity_retrieval.json").read_text(encoding="utf-8"))
    return [
        ("من هو عمرو بن العاص؟", amr, "أرسل الرسول عمرو بن العاص في ثلاثمائة من المهاجرين والأنصار.", "E1"),
        (general[0]["query"], general[0], "أسلم عمر بن الخطاب في ذي الحجة سنة ست من النبوة.", "E1"),
        (general[1]["query"], general[1], "نشط أبو بكر الصديق في الدعوة إلى الإسلام.", "E1"),
        (general[2]["query"], general[2], "تولى خالد بن الوليد قيادة الفرسان.", "E5"),
        (general[3]["query"], general[3], "كان علي بن أبي طالب يعيش في كفالة الرسول.", "E3"),
    ]


def forbidden(*args, **kwargs):
    raise AssertionError("The default path must not invoke legacy identity templates or literal lookups")


def test_default_policy_and_generation_prompt_match_normal_rag(default_context):
    assert AgenticConfig().identity_quote_confinement is False
    assert default_context.IDENTITY_QUOTE_CONFINEMENT is False
    assert default_context.GENERATION_PROMPT == get_rag_system_instructions()
    assert get_rag_prompt().format_messages(context="source", question="question")[0].content == default_context.GENERATION_PROMPT
    with pytest.raises(ValueError):
        AgenticConfig(identity_quote_confinement="false")


@pytest.mark.parametrize("index", range(5))
def test_new_names_receive_the_exact_normal_rag_context_and_messages(default_context, index):
    question, payload, answer, reference = cases()[index]
    calls = []
    default_context.rag.retrieve_context = lambda query: calls.append(query) or payload
    default_context.rag.retrieve_literal_context = forbidden
    default_context._identity_query_hint = forbidden
    default_context._identity_prose_candidate = forbidden
    selected = json.loads(default_context.search_lesson_material.invoke({"query": question}))
    assert calls == [question] and selected["sources"] == payload["sources"]
    assert selected["context"] == payload["context"]
    expected_messages = get_rag_prompt().format_messages(context=payload["context"], question=question)

    def generate(messages):
        assert messages == expected_messages
        assert "VERBATIM quotations" not in messages[0].content
        return RAGAnswer(answer=answer, status="answered", citations=[reference])

    default_context.structured_llm = SimpleNamespace(invoke=generate)
    result = default_context.structured_answer_node({"question": question, "messages": [
        ToolMessage(content=json.dumps(selected), name="search_lesson_material", tool_call_id="offline")]})
    assert result["answer"] == answer and result["citations"] == [reference]
    assert not result.get("repair_attempts")


@pytest.mark.parametrize("index", range(5))
def test_unquoted_identity_prose_reaches_semantic_and_quality_review(default_context, index):
    question, payload, answer, reference = cases()[index]
    assert named_identity_quote_problem(question, answer,
        {s["reference"]: s for s in payload["sources"]}) is not None  # The old policy rejected this.
    calls = {"retrieval": [], "generation": 0, "semantic": 0, "quality": 0}
    default_context.rag.retrieve_context = lambda query: calls["retrieval"].append(query) or payload
    default_context.rag.retrieve_literal_context = forbidden
    default_context._identity_prose_candidate = forbidden
    default_context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))

    def generate(messages):
        calls["generation"] += 1
        return RAGAnswer(answer=answer, status="answered", citations=[reference])

    evidence, _ = default_context._v11_evidence_catalogue(
        {s["reference"]: s for s in payload["sources"]}, {reference})
    evidence_id = next(iter(evidence))

    def judge(messages):
        calls["semantic"] += 1
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": "supported",
            "evidence_ids": [evidence_id]} for aid in re.findall(r"\[(A\d+)\]", part)])

    def quality(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness="complete", missing_aspects=[])

    default_context.structured_llm = SimpleNamespace(invoke=generate)
    default_context.v12_judge_llm = SimpleNamespace(invoke=judge)
    default_context.quality_llm = SimpleNamespace(invoke=quality)
    state = build_graph(default_context).invoke({"messages": [HumanMessage(content=question)]},
        {"configurable": {"thread_id": "default-plain-identity"}})
    assert state["status"] == "answered" and state["answer"] == answer
    assert calls == {"retrieval": [question], "generation": 1, "semantic": 1, "quality": 1}
    assert state["repair_attempts"] == 0
    assert state["validation_passed"] and state["semantic_passed"] and state["quality_passed"]
    assert "repair_answer" not in [item["node"] for item in state["node_metrics"]]


@pytest.mark.parametrize("failure", ["unsupported", "quality", "bad_reference", "judge_error", "abstain"])
def test_default_runtime_never_promotes_a_rejection_to_a_valid_answer(default_context, failure):
    question, payload, answer, reference = cases()[0]
    default_context.rag.retrieve_context = lambda query: payload
    default_context.router_llm = SimpleNamespace(invoke=lambda messages: RouterDecision(intent="lesson", reason="offline"))
    default_context.structured_llm = SimpleNamespace(invoke=lambda messages: RAGAnswer(
        answer=answer, status="insufficient_evidence" if failure == "abstain" else "answered",
        citations=[] if failure == "abstain" else ["E99" if failure == "bad_reference" else reference]))
    evidence, _ = default_context._v11_evidence_catalogue(
        {s["reference"]: s for s in payload["sources"]}, {reference})
    evidence_id = next(iter(evidence))
    calls = {"semantic": 0, "quality": 0}

    def judge(messages):
        calls["semantic"] += 1
        if failure == "judge_error":
            raise RuntimeError("PRIVATE_PROVIDER_MESSAGE")
        part = messages[-1].content.split("CITED SOURCE SPANS", 1)[0]
        verdict = "unsupported" if failure == "unsupported" else "supported"
        return V12SpanAssessment(spans=[{"answer_span_id": aid, "verdict": verdict,
            "evidence_ids": [evidence_id] if verdict == "supported" else []}
            for aid in re.findall(r"\[(A\d+)\]", part)])

    def quality(messages):
        calls["quality"] += 1
        return AnswerQualityAssessment(relevance="relevant", completeness="uncertain", missing_aspects=[])

    default_context.v12_judge_llm = SimpleNamespace(invoke=judge)
    default_context.quality_llm = SimpleNamespace(invoke=quality)
    state = build_graph(default_context).invoke({"messages": [HumanMessage(content=question)]},
        {"configurable": {"thread_id": "default-veto-identity"}})
    assert state["status"] not in {"answered", "partial_answer"}
    assert state["cited_sources"] == [] and state["citations"] == []
    assert state["repair_attempts"] <= 1
    assert "PRIVATE_PROVIDER_MESSAGE" not in state["final_answer"]
    if failure in {"bad_reference", "abstain"}:
        assert calls["semantic"] == calls["quality"] == 0
    if failure in {"unsupported", "judge_error"}:
        assert calls["semantic"] >= 1 and calls["quality"] == 0


def test_default_keeps_calendar_scope_guard_before_judging(default_context):
    question, payload, _, _ = cases()[0]
    state = {"question": question, "standalone_question": question, "status": "answered",
        "answer": "ولد عمرو بن العاص سنة 571 م. [E1]", "sources": payload["sources"], "citations": ["E1"]}
    state.update(default_context.citation_validation_node(state))
    result = default_context.semantic_validation_node(state)
    assert result["semantic_passed"] is False
    assert result["semantic_audit"]["reason"] == "unsupported_calendar_label"
