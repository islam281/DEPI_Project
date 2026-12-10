"""Chapter-scoped questions: retrieval stays inside the chapter's pages, no provider requests."""
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.agentic.service import _validate_pages
from src.agentic.tools.rag_adapter import PageScopedRag, RagAdapterNodes
from src.application.rag_service_provider import RAGService
from test_answer_cache import attach
from test_checkpoint_quota_resume import prepared_service
from test_identity_grounding import forbid_provider_requests  # noqa: F401


def child(page, text):
    return Document(page_content=text, metadata={"page_number": page, "child_id": f"c{page}-{text}"})


def scoped_rag(children, dense=None, dense_error=None):
    rag = RAGService.__new__(RAGService)  # No index, models or files.
    rag.settings = SimpleNamespace(dense_k=2, arabic_quota=1, focus_budget_chars=4500)
    rag.children = children
    seen = {}

    def similarity_search(question, k, filter):
        seen["filter"] = filter
        if dense_error:
            raise dense_error
        return (dense or [])[:k]
    rag.vector_store = SimpleNamespace(similarity_search=similarity_search)
    rag.bm25 = SimpleNamespace(invoke=lambda question, k: list(reversed(children))[:k])
    return rag, seen


def test_scoped_candidates_come_only_from_the_pages():
    children = [child(page, f"نص {page}") for page in range(1, 11)]
    rag, seen = scoped_rag(children, dense=[children[3], children[8], children[4]])
    picked = rag.retrieval("سؤال", pages=(4, 6))
    assert seen["filter"] == {"$and": [{"page_number": {"$gte": 4}}, {"page_number": {"$lte": 6}}]}
    # Dense first (page 9 is dropped even if a store ignored the filter), then BM25 in its own order.
    assert [doc.metadata["page_number"] for doc in picked] == [4, 6, 5]


def test_a_failing_index_filter_falls_back_to_lexical_candidates():
    children = [child(page, f"نص {page}") for page in range(1, 6)]
    rag, _ = scoped_rag(children, dense_error=RuntimeError("no filter support"))
    assert [doc.metadata["page_number"] for doc in rag.retrieval("سؤال", pages=(2, 3))] == [3, 2]


def test_literal_lookup_respects_the_pages():
    rag, _ = scoped_rag([])
    rag.parents = {"a": Document(page_content="ولقب الفاروق", metadata={"page_number": 2}),
                   "b": Document(page_content="ولقب الفاروق", metadata={"page_number": 9})}
    assert [s["page_number"] for s in rag.retrieve_literal_context("الفاروق", pages=(8, 10))["sources"]] == [9]
    assert rag.retrieve_literal_context("الفاروق", pages=(3, 4))["status"] == "no_evidence"


@pytest.mark.parametrize("pages", [(0, 3), (5, 4), ("1", 2), (True, 2), (1,), None])
def test_page_ranges_are_validated(pages):
    if pages is None:
        assert _validate_pages(None) is None
    else:
        with pytest.raises(ValueError):
            _validate_pages(pages)


class Adapter(RagAdapterNodes):
    ENTITY_RETRIEVAL = True
    ENTITY_BOOK_TOPIC = True
    IDENTITY_QUOTE_CONFINEMENT = False
    SELECTED_BOOK_ID = "book"

    def __init__(self):
        self.calls = []
        payload = {"status": "retrieved", "context": "", "sources": [], "diagnostics": {}}
        self.rag = SimpleNamespace(
            retrieve_context=lambda query, pages=None: self.calls.append(pages) or payload,
            children=[], parents={}, retrieval=None, rerank=None)


def test_the_tool_uses_the_scope_and_skips_the_whole_book_name_search(monkeypatch):
    import agentic_eval.entity_retrieval as entity
    monkeypatch.setattr(entity, "entity_focused_retrieval",
                        lambda *args, **kwargs: pytest.fail("name search must not run for a chapter"))
    adapter = Adapter()
    adapter.PAGE_SCOPE = (4, 6)
    adapter.search_lesson_material("من هو أبو بكر؟")
    assert adapter.calls and set(adapter.calls) == {(4, 6)}
    assert isinstance(adapter._active_rag(), PageScopedRag)
    adapter.PAGE_SCOPE = None
    assert adapter._active_rag() is adapter.rag


def test_runtime_scopes_one_question_and_never_mixes_the_cache(monkeypatch, tmp_path):
    service, runtime, context, calls, _, question = prepared_service(monkeypatch, "none", failures=0)
    attach(runtime, tmp_path)
    original = context.rag.retrieve_context
    scopes = []

    def retrieve(query, pages=None):
        scopes.append(pages)
        return original(query)
    context.rag.retrieve_context = retrieve

    scoped = service.answer(question, book_id="al_raheeq", session_id="s1", pages=(3, 5))
    assert scoped["status"] == "answered" and scopes[-1] == (3, 5)
    assert context.PAGE_SCOPE is None  # Reset after the question.
    # A scoped answer is not stored: a whole-book question still asks the model.
    generated = calls["generation"]
    whole = service.answer(question, book_id="al_raheeq", session_id="s2")
    assert calls["generation"] == generated + 1 and scopes[-1] is None
    # And a stored whole-book answer is not served to a chapter question.
    assert whole["status"] == "answered"
    generated = calls["generation"]
    service.answer(question, book_id="al_raheeq", session_id="s3", pages=(3, 5))
    assert calls["generation"] == generated + 1 and scopes[-1] == (3, 5)
    service.close()
