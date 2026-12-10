"""Processing books stay hidden, build reports progress, and failed uploads are removed.

Uses a temporary catalog and a fake RAG factory: no models and no real indexes.
"""
import json
from pathlib import Path

import pytest

from src.application.book_manager import BookManager
from src.Config.settings import NateqSettings
from src.ingestion.book_registry import BookRegistry


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    (folder / "books" / "first").mkdir(parents=True)
    (folder / "books" / "first" / "extracted.json").write_text(
        json.dumps({"pages": [{"page_content": "نص", "metadata": {"page_number": 1}}]}), encoding="utf-8")
    (folder / "books.json").write_text(json.dumps({"default_book": "first", "books": {"first": {
        "title": "الكتاب الأول", "pdf": None, "json": "books/first/extracted.json",
        "text_mode": "provided_json"}}}, ensure_ascii=False), encoding="utf-8")
    return folder


@pytest.fixture
def prepared(tmp_path):
    path = tmp_path / "upload.json"
    path.write_text(json.dumps({"pages": [
        {"page_content": "الصفحة الأولى من الكتاب المرفوع", "metadata": {"page_number": 1}},
        {"page_content": "الصفحة الثانية", "metadata": {"page_number": 2}}]}, ensure_ascii=False), encoding="utf-8")
    return path


def test_processing_book_is_hidden_until_ready(data_dir, prepared):
    registry = BookRegistry(data_dir)
    registry.register_book(book_id="book_1234abcd", title="كتاب جديد", json_path=prepared, processing=True)
    assert [book["book_id"] for book in registry.list_books()] == ["first"]
    assert registry.book_count() == 2 and registry.has_title("كتاب  جديد")
    with pytest.raises(KeyError):
        registry.get_book("book_1234abcd")  # chat cannot reach it
    assert registry.get_book("book_1234abcd", include_processing=True)["status"] == "processing"
    registry.mark_ready("book_1234abcd")
    assert {book["book_id"] for book in registry.list_books()} == {"first", "book_1234abcd"}
    assert "status" not in registry.get_book("book_1234abcd")


def test_only_processing_books_can_be_removed(data_dir, prepared):
    registry = BookRegistry(data_dir)
    registry.register_book(book_id="book_aaaa1111", title="كتاب فاشل", json_path=prepared, processing=True)
    registry.remove_processing_book("book_aaaa1111")
    assert registry.book_count() == 1
    assert not (data_dir / "books" / "book_aaaa1111").exists()
    with pytest.raises(ValueError):
        registry.remove_processing_book("first")
    assert (data_dir / "books" / "first" / "extracted.json").exists()
    with pytest.raises(ValueError):
        registry.remove_processing_book("../first")


class FakeRag:
    def __init__(self, docs, *, settings, embedding_model, llm, cross_encoder, progress=None):
        self.docs, self.settings, self._cross_encoder = docs, settings, cross_encoder
        if progress:
            progress("indexing", 0, len(docs))
            Path(settings.index_root).mkdir(parents=True, exist_ok=True)
            progress("indexing", len(docs), len(docs))


def manager(data_dir, tmp_path, monkeypatch):
    import src.retrival.embedding as embedding
    import src.generation.LLM as llm
    monkeypatch.setattr(embedding, "make_embeddings", lambda settings: "embedding")
    monkeypatch.setattr(llm, "make_llm", lambda settings: "llm")
    settings = NateqSettings()
    from dataclasses import replace
    settings = replace(settings, index_root=str(tmp_path / "indexes"))
    return BookManager(data_dir=data_dir, settings=settings, service_factory=FakeRag)


def test_build_reports_progress_and_discard_cleans_up(data_dir, prepared, tmp_path, monkeypatch):
    books = manager(data_dir, tmp_path, monkeypatch)
    books.registry.register_book(book_id="book_bbbb2222", title="كتاب", json_path=prepared, processing=True)
    events = []
    service = books.build_book("book_bbbb2222", progress=lambda *event: events.append(event))
    assert [stage for stage, *_ in events] == ["preparing", "indexing", "indexing"]
    assert len(service.docs) == 2
    assert (tmp_path / "indexes" / "book_bbbb2222").exists()
    with pytest.raises(KeyError):
        books.get_rag("book_bbbb2222")  # not ready: not reachable through the chat path
    books.discard_book("book_bbbb2222")
    assert not (tmp_path / "indexes" / "book_bbbb2222").exists()
    assert books.registry.book_count() == 1


def test_existing_books_still_load_without_progress(data_dir, tmp_path, monkeypatch):
    books = manager(data_dir, tmp_path, monkeypatch)
    assert books.get_rag().docs[0].page_content == "نص"
    assert books.get_rag("first") is books.get_rag()
