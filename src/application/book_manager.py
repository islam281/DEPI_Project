"""Switch between independent book-specific RAG services without mixing evidence."""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from dataclasses import replace
from pathlib import Path

from src.Config.settings import NateqSettings
from src.application.rag_service_provider import RAGService
from src.ingestion.book_registry import BookRegistry


class BookManager:
    """Keep one retriever and one Chroma index per selected book.

    The embedding model, Cross-Encoder, and Groq client may be shared in memory.
    Chroma, BM25, parents, children, and citations are book-isolated.
    """

    def __init__(
        self,
        *,
        data_dir: str | Path = "data",
        settings: NateqSettings | None = None,
        service_factory=None,
    ) -> None:
        self.registry = BookRegistry(data_dir)
        self.settings = settings or NateqSettings()
        self._services = {}
        self._embedding = None
        self._cross_encoder = None
        self._llm = None
        self._factory = service_factory or RAGService
        # Guards shared model initialization and the service map. Indexing a new
        # book runs outside this lock so chat on other books is not blocked.
        self._lock = threading.RLock()

    def list_books(self) -> list[dict]:
        return self.registry.list_books()

    def add_book(self, **kwargs) -> dict:
        return self.registry.register_book(**kwargs)

    def set_default_book(self, book_id: str) -> None:
        self.registry.set_default_book(book_id)

    def _versioned_index_root(self, book_id: str, prepared_json: Path) -> Path:
        """Build a unique path for this book and its current indexing settings."""
        fingerprint = {
            "text_sha256": hashlib.sha256(prepared_json.read_bytes()).hexdigest(),
            "parent_size": self.settings.parent_size,
            "parent_overlap": self.settings.parent_overlap,
            "child_size": self.settings.child_size,
            "child_overlap": self.settings.child_overlap,
            "embedding": self.settings.embedding_name,
        }
        version = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:14]
        return Path(self.settings.index_root).resolve() / book_id / version

    def get_rag(self, book_id: str | None = None):
        """Load or reuse a per-book service. Switching never reuses another book's evidence."""
        key = book_id or self.registry.default_book_id()
        return self._load_service(key)

    def build_book(self, book_id: str, *, progress=None):
        """Extract and index one uploaded (still processing) book.

        ``progress(stage, done, total)`` reports "extracting", "preparing" and
        "indexing"; a callback may raise to abort the build.
        """
        return self._load_service(book_id, include_processing=True, progress=progress)

    def discard_book(self, book_id: str) -> None:
        """Remove a failed upload: its service, registry entry, files and index."""
        with self._lock:
            self._services.pop(book_id, None)
        self.registry.remove_processing_book(book_id)
        root = Path(self.settings.index_root).resolve()
        folder = (root / book_id).resolve()
        if folder.parent == root:
            # A Chroma file still open on Windows may survive; the ID is never reused.
            shutil.rmtree(folder, ignore_errors=True)

    def _load_service(self, key: str, *, include_processing: bool = False, progress=None):
        # A built but unpublished upload is cached too; the registry decides visibility.
        self.registry.get_book(key, include_processing=include_processing)
        self._adopt_loaded_cross_encoder()
        with self._lock:
            if key in self._services:
                return self._services[key]

        extract = (lambda done, total: progress("extracting", done, total)) if progress else None
        book, docs, prepared = self.registry.load_documents(
            key, include_processing=include_processing, progress=extract)
        book_settings = replace(
            self.settings,
            index_root=str(self._versioned_index_root(key, prepared)),
        )
        if progress:
            progress("preparing", 0, 0)
        # Keep already downloaded and initialized models shared across books.
        from src.retrival.embedding import make_embeddings
        from src.generation.LLM import make_llm

        with self._lock:
            if self._embedding is None:
                self._embedding = make_embeddings(book_settings)
            if self._llm is None:
                self._llm = make_llm(book_settings)
            embedding, llm, cross_encoder = self._embedding, self._llm, self._cross_encoder

        extra = {"progress": progress} if progress else {}
        service = self._factory(
            docs,
            settings=book_settings,
            embedding_model=embedding,
            llm=llm,
            cross_encoder=cross_encoder,
            **extra,
        )
        with self._lock:
            return self._services.setdefault(key, service)

    def _adopt_loaded_cross_encoder(self) -> None:
        """Share the one Cross-Encoder a book service already loaded with every book.

        Services load it lazily on their first retrieval. The agent path never calls
        ask(), so without this each book loaded its own copy of the same model.
        All books use the same reranker settings; only index_root differs per book.
        """
        services = list(self._services.values())  # Snapshot: another thread may add a book.
        if self._cross_encoder is None:
            self._cross_encoder = next(
                (service._cross_encoder for service in services
                 if getattr(service, "_cross_encoder", None) is not None), None)
        if self._cross_encoder is None:
            return
        for service in services:
            if hasattr(service, "_cross_encoder") and service._cross_encoder is None:
                service._cross_encoder = self._cross_encoder

    def ask(self, question: str, *, book_id: str | None = None) -> dict:
        """Answer from the requested book, not from a merged multi-book index."""
        selected_book = book_id or self.registry.default_book_id()
        rag = self.get_rag(selected_book)
        result = rag.ask(question)
        if getattr(rag, "_cross_encoder", None) is not None:
            self._cross_encoder = rag._cross_encoder
        result["book_id"] = selected_book
        result["book_title"] = self.registry.get_book(selected_book)["title"]
        return result
