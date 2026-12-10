"""Asking within a chapter over HTTP: the server resolves pages; no models."""
from fastapi.testclient import TestClient

from src.backend.config import Settings
from src.backend.core.exceptions import UnknownChapter
from src.backend.main import create_app


class ScopedAgent:
    """Wraps the model-free FakeAgent and records the pages it was asked with."""

    def __init__(self, fake):
        self.fake, self.pages = fake, []

    def list_books(self):
        return self.fake.list_books()

    def answer(self, question, *, book_id, session_id, pages=None):
        self.pages.append(pages)
        return self.fake.answer(question, book_id=book_id, session_id=session_id)

    def close(self):
        self.fake.close()


class Reader:
    available = True

    def chapter_scope(self, book_id, index):
        if index != 2:
            raise UnknownChapter()
        return {"index": 2, "title": "ذكر طرف من كرمه", "start_page": 15, "end_page": 16}


def client_for(agent, reader=None):
    app = create_app(agent=agent, settings=Settings(rate_limit_requests=1000, request_timeout_seconds=2),
                     reader=reader)
    return TestClient(app, raise_server_exceptions=False)


def test_a_chapter_question_is_scoped_to_its_pages(fake):
    agent = ScopedAgent(fake)
    with client_for(agent, Reader()) as client:
        response = client.post("/api/chat", json={"question": "كم ترك في خزانته؟", "chapter": 2})
        assert response.status_code == 200
        assert response.json()["scope"] == {"index": 2, "title": "ذكر طرف من كرمه", "start_page": 15, "end_page": 16}
        plain = client.post("/api/chat", json={"question": "سؤال عن الكتاب كله"})
        assert plain.status_code == 200 and plain.json()["scope"] is None
    assert agent.pages == [(15, 16), None]


def test_clients_cannot_send_pages_or_bad_chapters(fake):
    agent = ScopedAgent(fake)
    with client_for(agent, Reader()) as client:
        assert client.post("/api/chat", json={"question": "س", "chapter": 9}).json()["error"]["code"] == "unknown_chapter"
        assert client.post("/api/chat", json={"question": "س", "pages": [1, 999]}).status_code == 422
        assert client.post("/api/chat", json={"question": "س", "chapter": -1}).status_code == 422
        assert client.post("/api/chat", json={"question": "س", "chapter": "2"}).status_code == 422
    assert agent.pages == []


def test_without_a_reader_chapter_questions_are_unavailable(fake):
    with client_for(ScopedAgent(fake)) as client:  # FakeAgent has no registry.
        response = client.post("/api/chat", json={"question": "س", "chapter": 2})
        assert response.json()["error"]["code"] == "reader_unavailable"
