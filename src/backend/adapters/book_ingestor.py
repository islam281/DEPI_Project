"""Connect the upload service to the existing book catalog and index builder."""
from __future__ import annotations

from pathlib import Path


class ManagerBookIngestor:
    """Register, build, publish or discard uploaded books through BookManager.

    ``manager_source`` returns the shared BookManager lazily, so creating the
    app still loads no model. Indexing reuses the already loaded embedding model.
    """

    def __init__(self, manager_source, *, on_published=None) -> None:
        self._manager_source = manager_source
        self._on_published = on_published

    @property
    def _manager(self):
        return self._manager_source()

    def book_count(self) -> int:
        return self._manager.registry.book_count()

    def has_title(self, title: str) -> bool:
        return self._manager.registry.has_title(title)

    def register(self, *, book_id: str, title: str, pdf_path: Path | None = None,
                 json_path: Path | None = None) -> None:
        self._manager.registry.register_book(book_id=book_id, title=title, pdf_path=pdf_path,
                                             json_path=json_path, processing=True)

    def build(self, book_id: str, progress) -> None:
        self._manager.build_book(book_id, progress=progress)

    def publish(self, book_id: str) -> None:
        self._manager.registry.mark_ready(book_id)
        if self._on_published is not None:
            self._on_published()

    def discard(self, book_id: str) -> None:
        self._manager.discard_book(book_id)
