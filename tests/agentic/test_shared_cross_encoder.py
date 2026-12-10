"""Books share one Cross-Encoder instance; no model is loaded in these tests."""
from pathlib import Path
from types import SimpleNamespace

from src.application.book_manager import BookManager


class FakeService:
    def __init__(self, docs, *, settings, embedding_model, llm, cross_encoder):
        self._cross_encoder = cross_encoder

    def load_cross_encoder(self, model):
        # Stands in for RAGService.cross_encoder loading on the first retrieval.
        if self._cross_encoder is None:
            self._cross_encoder = model
        return self._cross_encoder


def manager(tmp_path):
    prepared = tmp_path / "prepared.json"
    prepared.write_text("{}", encoding="utf-8")
    # The real catalogue is only read here; its registry is then replaced by a stub.
    books = BookManager(data_dir=Path(__file__).resolve().parents[2] / "data", service_factory=FakeService)
    books.registry = SimpleNamespace(
        default_book_id=lambda: "a",
        # Mirrors BookRegistry: every book here is ready, so visibility checks pass.
        get_book=lambda key, include_processing=False: {"book_id": key},
        load_documents=lambda key, include_processing=False, progress=None: ({"book_id": key}, ["page"], prepared))
    books._embedding, books._llm = object(), object()  # Skip real model construction.
    return books


def test_second_book_reuses_the_cross_encoder_the_first_book_loaded(tmp_path):
    books, model = manager(tmp_path), object()
    first = books.get_rag("a")
    first.load_cross_encoder(model)
    assert books.get_rag("b")._cross_encoder is model


def test_book_created_before_the_first_load_is_given_the_shared_model(tmp_path):
    books, model = manager(tmp_path), object()
    first, second = books.get_rag("a"), books.get_rag("b")
    second.load_cross_encoder(model)
    assert books.get_rag("a") is first
    assert first._cross_encoder is model


def test_nothing_is_shared_before_any_book_loads_the_model(tmp_path):
    books = manager(tmp_path)
    assert books.get_rag("a")._cross_encoder is None
    assert books.get_rag("b")._cross_encoder is None
