"""Only "who is X" questions take the entity-focused path; no models, no network."""
import json
from types import SimpleNamespace

import pytest

import agentic_eval.entity_retrieval as entity_module
from src.agentic.config import AgenticConfig
from src.agentic.context import AgentContext
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401

NORMAL = {"status": "retrieved", "context": "normal", "diagnostics": {},
          "sources": [{"reference": "E1", "content": "نص عادي", "page_number": 1}]}
ENTITY = {"status": "retrieved", "context": "entity", "diagnostics": {"mode": "entity_focused"},
          "sources": [{"reference": "E1", "content": "نص عن الشخص", "page_number": 2}]}


def tool_for(monkeypatch, *, enabled=True, entity=ENTITY, rag_parts=True):
    calls = []

    def fake_entity(rag, question, **kwargs):
        calls.append(question)
        if isinstance(entity, Exception):
            raise entity
        return entity
    monkeypatch.setattr(entity_module, "entity_focused_retrieval", fake_entity)
    parts = dict(children=[], parents={}, retrieval=lambda q: [], rerank=lambda q, c: c) if rag_parts else {}
    rag = SimpleNamespace(retrieve_context=lambda q: NORMAL, **parts)
    context = AgentContext(manager=SimpleNamespace(), rag=rag, llm=OfflineModel(), book_id="al_raheeq",
                           config=AgenticConfig(entity_retrieval=enabled))
    search = lambda q: json.loads(context.search_lesson_material.invoke({"query": q}))["context"]
    return search, calls


def test_who_is_question_uses_entity_sources(monkeypatch):
    search, calls = tool_for(monkeypatch)
    assert search("من هو عمرو بن العاص") == "entity"
    assert calls == ["من هو عمرو بن العاص"]


@pytest.mark.parametrize("kwargs", [
    {"enabled": False},                        # NATEQ_ENTITY_RETRIEVAL=0
    {"entity": None},                          # subject named in too few children / not "who is"
    {"entity": RuntimeError("local failure")},  # never blocks an answer
    {"rag_parts": False},                      # retrieval object without local index parts
])
def test_otherwise_the_unchanged_retrieval_is_used(monkeypatch, kwargs):
    search, _ = tool_for(monkeypatch, **kwargs)
    assert search("من هو عمرو بن العاص") == "normal"


def test_environment_switch(monkeypatch):
    monkeypatch.setenv("NATEQ_ENTITY_RETRIEVAL", "0")
    assert AgenticConfig().entity_retrieval is False
    monkeypatch.setenv("NATEQ_ENTITY_RETRIEVAL", "1")
    assert AgenticConfig().entity_retrieval is True
    monkeypatch.delenv("NATEQ_ENTITY_RETRIEVAL")
    assert AgenticConfig().entity_retrieval is True
