"""Per-node token accounting: counts only, no provider requests, no question text in logs."""
from types import SimpleNamespace
from typing import TypedDict
import logging

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph import END, START, StateGraph

from src.agentic.config import AgenticConfig
from src.agentic.context import AgentContext
from src.agentic.token_usage import TokenUsageCallback
from test_checkpoint_quota_resume import prepared_service
from test_identity_grounding import forbid_provider_requests  # noqa: F401


class UsageModel(BaseChatModel):
    """Offline chat model that reports fixed provider-style usage."""

    model_name: str = "fake-model"
    fail: bool = False

    @property
    def _llm_type(self):
        return "usage-test"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail:
            raise RuntimeError("synthetic provider failure")
        message = AIMessage(content="ok", usage_metadata={
            "input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
            "input_token_details": {"cache_read": 3},
            "output_token_details": {"reasoning": 2}})
        return ChatResult(generations=[ChatGeneration(message=message)])


class S(TypedDict):
    x: int


def run_graph(main, judge):
    def generate(state):
        main.invoke("q")
        return {"x": 1}

    def judge_node(state):
        judge.invoke("q")
        judge.invoke("q")
        return {"x": 2}

    graph = StateGraph(S)
    graph.add_node("generate", generate)
    graph.add_node("judge_node", judge_node)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "judge_node")
    graph.add_edge("judge_node", END)
    usage = TokenUsageCallback()
    graph.compile().invoke({"x": 0}, {"callbacks": [usage]})
    return usage


def test_usage_is_grouped_by_node_and_role():
    main = UsageModel()
    judge = main.model_copy(update={"tags": ["nateq:quality"]})
    rows = run_graph(main, judge).rows()
    one = {"calls": 1, "errors": 0, "input": 10, "cached": 3, "output": 4, "reasoning": 2}
    two = {name: value * 2 for name, value in one.items()}
    assert rows == [("generate", "main", "fake-model", one),
                    ("judge_node", "quality", "fake-model", two)]


def test_failed_call_is_counted_as_an_error_without_breaking_accounting():
    usage = TokenUsageCallback()
    with pytest.raises(RuntimeError):
        UsageModel(fail=True).invoke("q", {"callbacks": [usage]})
    [(node, role, model, counts)] = usage.rows()
    assert (node, role, counts["calls"], counts["errors"], counts["input"]) == (
        "outside_graph", "main", 1, 1, 0)


class TagRecorder:
    """Judge double that records the updates each binding was copied with."""

    tags = ["existing"]

    def __init__(self):
        self.updates = []

    def model_copy(self, update=None, **kwargs):
        self.updates.append(dict(update or {}))
        return self

    def with_structured_output(self, *args, **kwargs):
        return SimpleNamespace()


def test_every_judge_binding_carries_its_role_tag():
    judge = TagRecorder()
    main = TagRecorder()
    AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=main,
                 book_id="salah_al_din", config=AgenticConfig(), judge_llm=judge)
    roles = sorted(update["tags"][-1] for update in judge.updates if "tags" in update)
    assert roles == sorted("nateq:" + role for role in (
        "semantic_primary", "semantic_rescue", "v11_primary", "v11_recovery",
        "v12_primary", "v12_recovery", "quality"))
    assert all(update["tags"][0] == "existing" for update in judge.updates if "tags" in update)
    # Generation/router bindings stay untagged ("main").
    assert not any("tags" in update for update in main.updates)


def test_ask_logs_counts_without_question_text(monkeypatch, caplog):
    service, runtime, context, calls, now, question = prepared_service(monkeypatch, "none", failures=0)
    with caplog.at_level(logging.WARNING, logger="src.agentic.token_usage"):
        service.answer(question, book_id="al_raheeq", session_id="s1")
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "agent_token_total book=al_raheeq" in text
    assert question.strip() not in text
    service.close()
