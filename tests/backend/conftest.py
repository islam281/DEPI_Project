"""All backend unit/HTTP fixtures use a model-free AgentPort."""
import sys
from pathlib import Path
from threading import Event
from time import sleep

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.config import Settings
from src.backend.main import create_app
from src.backend.schemas.chat import AgentAnswer, Book, Source


class FakeAgent:
    def __init__(self):
        self.calls = []
        self.delay = 0
        self.started = Event()
        self.finished = Event()
        self.failure = None
        self.status = "answered"
        self.closed = False
        self.books = [Book(book_id="salah_al_din", title="كتاب اختبار أول", is_default=True),
                      Book(book_id="al_raheeq", title="كتاب اختبار ثانٍ")]

    def list_books(self):
        return self.books

    def answer(self, question, *, book_id, session_id):
        self.calls.append((question, book_id, session_id))
        self.started.set()
        try:
            sleep(self.delay)
            if self.failure is not None:
                raise self.failure
            source = Source(reference="E1", title=next(book.title for book in self.books if book.book_id == book_id),
                            book_id=book_id, document_id=book_id, page_number=13,
                            file_name="book.pdf", excerpt="مقطع اختبار", content="مقطع اختبار موثّق ضمن بيانات الاختبار فقط.")
            return AgentAnswer(book_id=book_id, book_title=source.title, question=question,
                               session_id=session_id, answer="إجابة اختبار عربية.",
                               answer_with_sources="إجابة اختبار عربية. [E1]", status=self.status,
                               citations=["E1"] if self.status in {"answered", "partial_answer"} else [],
                               sources=[source] if self.status in {"answered", "partial_answer"} else [],
                               checks={"structural": True, "semantic": True, "quality": self.status == "answered"})
        finally:
            self.finished.set()

    def close(self):
        assert not self.started.is_set() or self.finished.is_set()
        self.closed = True


@pytest.fixture
def fake():
    return FakeAgent()


@pytest.fixture
def settings():
    return Settings(rate_limit_requests=1000, request_timeout_seconds=2)


@pytest.fixture
def app(fake, settings):
    return create_app(agent=fake, settings=settings)


@pytest.fixture
def client(app):
    with TestClient(app, raise_server_exceptions=False) as connection:
        yield connection
