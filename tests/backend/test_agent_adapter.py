from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from src.backend.adapters.agent_adapter import AgentAdapter
from src.backend.core.exceptions import AgentTimedOut, BackendError, InvalidAgentResult, ProviderLimited, UnknownBook
from src.agentic.service import ProviderRateLimitError


def raw_result():
    return {"book_id": "salah_al_din", "book_title": "عنوان حقيقي من بيانات اختبار",
            "question": "سؤال", "session_id": "internal", "answer": "إجابة", "answer_with_sources": "إجابة [E1]",
            "status": "partial_answer", "citations": ["E1"],
            "cited_sources": [{"reference": "E1", "title": "المصدر", "page_number": 9,
                               "file_name": "C:\\private\\book.pdf", "book_id": "salah_al_din",
                               "document_id": "salah_al_din", "content": "النص", "excerpt": "النص", "internal_prompt": "SECRET"}],
            "checks": {"structural": True, "semantic": True, "quality": False, "private": True},
            "raw_graph": "SECRET"}


class PublicService:
    def __init__(self):
        self.manager = SimpleNamespace(list_books=lambda: [{"book_id": "salah_al_din", "title": "عنوان", "is_default": True}])
        self.raw = raw_result()
        self.failure = None
        self.calls = 0
        self.closed = False

    def answer(self, question, *, book_id, session_id):
        self.calls += 1
        if self.failure:
            raise self.failure
        return deepcopy(self.raw)

    def close(self):
        self.closed = True


def test_adapter_initializes_once_and_preserves_safe_metadata():
    service, factories = PublicService(), []
    def factory():
        factories.append(True)
        return service
    adapter = AgentAdapter(project_root="unused", service_factory=factory)
    assert not adapter.initialized and factories == []
    assert adapter.list_books()[0].title == "عنوان"
    result = adapter.answer("سؤال", book_id="salah_al_din", session_id="internal")
    assert factories == [True]
    assert result.citations == ["E1"] and result.status == "partial_answer"
    assert result.sources[0].page_number == 9
    assert result.sources[0].file_name == "book.pdf"
    assert "SECRET" not in result.model_dump_json() and "private" not in result.checks
    adapter.close()
    assert service.closed


@pytest.mark.parametrize("failure,expected", [(ProviderRateLimitError("SECRET"), ProviderLimited),
    (TimeoutError("SECRET"), AgentTimedOut), (httpx.ReadTimeout("SECRET"), AgentTimedOut),
    (KeyError("SECRET"), UnknownBook), (RuntimeError("SECRET"), BackendError)])
def test_maps_known_failures_without_leaking_exception_text(failure, expected):
    service = PublicService()
    service.failure = failure
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service)
    with pytest.raises(expected) as error:
        adapter.answer("سؤال", book_id="salah_al_din", session_id="internal")
    assert "SECRET" not in str(error.value)


def test_unavailable_diagnostic_logs_category_only(caplog):
    service = PublicService()
    service.failure = RuntimeError("SECRET path and response body")
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service)
    with pytest.raises(BackendError):
        adapter.answer("PRIVATE_QUESTION", book_id="salah_al_din", session_id="PRIVATE_SESSION")
    assert "agent_backend_failure stage=answer kind=RuntimeError status_code=None" in caplog.text
    assert "SECRET" not in caplog.text and "PRIVATE_" not in caplog.text


def test_unavailable_diagnostic_hides_unknown_class_and_invalid_status(caplog):
    private_type = type("PRIVATE_CLASS", (Exception,), {"status_code": "PRIVATE_STATUS"})
    AgentAdapter._translate(private_type("SECRET"))
    assert "kind=other status_code=None" in caplog.text
    assert "PRIVATE_" not in caplog.text and "SECRET" not in caplog.text


def test_provider_429_latches_across_requests_and_books():
    service = PublicService()
    failure = RuntimeError("SECRET")
    failure.status_code = 429
    service.failure = failure
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service)
    for book in ["salah_al_din", "al_raheeq"]:
        with pytest.raises(ProviderLimited):
            adapter.answer("سؤال", book_id=book, session_id="internal")
    assert service.calls == 1
    assert adapter.list_books()


@pytest.mark.parametrize("change", [
    lambda raw: raw.update(book_id="other"),
    lambda raw: raw.update(session_id="other"),
    lambda raw: raw.update(citations=["E2"]),
    lambda raw: raw["cited_sources"][0].update(book_id="other"),
    lambda raw: raw.update(answer=None),
    lambda raw: raw.update(citations="E1"),
])
def test_invalid_or_cross_book_agent_result_is_not_published(change):
    service = PublicService()
    change(service.raw)
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service)
    with pytest.raises(InvalidAgentResult):
        adapter.answer("سؤال", book_id="salah_al_din", session_id="internal")


def test_unknown_page_remains_unknown_and_unrelated_sources_are_removed():
    service = PublicService()
    service.raw["cited_sources"][0]["page_number"] = None
    service.raw["cited_sources"].append({"reference": "E9", "content": "UNRELATED"})
    service.raw["cited_sources"].append(deepcopy(service.raw["cited_sources"][0]))
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service)
    result = adapter.answer("سؤال", book_id="salah_al_din", session_id="internal")
    assert len(result.sources) == 1 and result.sources[0].page_number is None
    assert "UNRELATED" not in result.model_dump_json()


def test_book_list_is_cached_and_forget_session_is_safe():
    service, reads = PublicService(), []
    books = service.manager.list_books
    service.manager = SimpleNamespace(list_books=lambda: reads.append(1) or books())
    adapter = AgentAdapter(project_root="unused", service_factory=lambda: service)
    assert adapter.forget_session("salah_al_din", "x") is True  # No agent yet: nothing to drop.
    assert adapter.list_books() == adapter.list_books() and reads == [1]
    # A service without forget_session cannot confirm release, so the slot is kept.
    assert adapter.forget_session("salah_al_din", "x") is False
    service.forget_session = lambda book_id, session_id: True
    assert adapter.forget_session("salah_al_din", "x") is True
    service.forget_session = lambda book_id, session_id: 1 / 0
    assert adapter.forget_session("salah_al_din", "x") is False
