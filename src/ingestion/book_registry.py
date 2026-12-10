"""Book catalog for registering, listing, and loading independent sources."""
from __future__ import annotations

import json
import re
import shutil
import threading
from pathlib import Path

from src.ingestion.pdf_loader import extract_pdf_to_json, load_source_docs_from_json

BOOK_ID = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
# An uploaded book is registered as "processing" and stays hidden from listing
# and chat until its index is built and it is marked ready.
PROCESSING = "processing"
# Read-modify-write of books.json from the upload worker and the CLI in one process.
_WRITE_LOCK = threading.RLock()


def _is_ready(entry: dict) -> bool:
    return entry.get("status", "ready") == "ready"


class BookRegistry:
    """Manage a portable data/books.json registry with per-book files."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir).resolve()
        self.registry_file = self.data_dir / "books.json"
        if not self.registry_file.exists():
            raise FileNotFoundError(f"Missing book catalog: {self.registry_file}")
        self._read()  # Validate on construction.

    def _read(self) -> dict:
        data = json.loads(self.registry_file.read_text(encoding="utf8"))
        if not isinstance(data.get("books"), dict):
            raise ValueError("books.json must contain a books dictionary")
        return data

    def _write(self, data: dict) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temp = self.registry_file.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        temp.replace(self.registry_file)

    def list_books(self) -> list[dict]:
        """Return available books, including the configured default selection."""
        data = self._read()
        return [{"book_id": key, "title": entry["title"],
                 "is_default": key == data.get("default_book")}
                for key, entry in sorted(data["books"].items()) if _is_ready(entry)]

    def book_count(self) -> int:
        """Count every registered book, including books still processing."""
        return len(self._read()["books"])

    def has_title(self, title: str) -> bool:
        wanted = " ".join(title.split()).casefold()
        return any(" ".join(entry["title"].split()).casefold() == wanted
                   for entry in self._read()["books"].values())

    def default_book_id(self) -> str:
        data = self._read()
        key = data.get("default_book")
        if key not in data["books"]:
            raise ValueError("Default book is not registered")
        return key

    def get_book(self, book_id: str | None = None, *, include_processing: bool = False) -> dict:
        data = self._read()
        book_id = book_id or self.default_book_id()
        entry = data["books"].get(book_id)
        if entry is None or (not include_processing and not _is_ready(entry)):
            raise KeyError(f"Unknown book '{book_id}'. Run --list-books first.")
        return {"book_id": book_id, **entry}

    def set_default_book(self, book_id: str) -> None:
        with _WRITE_LOCK:
            data = self._read()
            if book_id not in data["books"] or not _is_ready(data["books"][book_id]):
                raise KeyError(f"Unknown book: {book_id}")
            data["default_book"] = book_id
            self._write(data)

    def mark_ready(self, book_id: str) -> None:
        """Publish a processed book so it appears in listings and chat."""
        with _WRITE_LOCK:
            data = self._read()
            entry = data["books"].get(book_id)
            if entry is None:
                raise KeyError(f"Unknown book: {book_id}")
            entry.pop("status", None)
            self._write(data)

    def remove_processing_book(self, book_id: str) -> None:
        """Remove a book that never finished processing, with its copied files.

        Ready books are never removed here: this only cleans up a failed upload.
        """
        if not BOOK_ID.fullmatch(book_id):
            raise ValueError("Invalid book_id")
        with _WRITE_LOCK:
            data = self._read()
            entry = data["books"].get(book_id)
            if entry is not None and entry.get("status") != PROCESSING:
                raise ValueError("Only books that are still processing can be removed")
            if entry is not None:
                del data["books"][book_id]
                self._write(data)
        folder = (self.data_dir / "books" / book_id).resolve()
        if folder.parent == (self.data_dir / "books").resolve():
            shutil.rmtree(folder, ignore_errors=True)

    def register_book(
        self, *, book_id: str, title: str,
        pdf_path: str | Path | None = None,
        json_path: str | Path | None = None,
        processing: bool = False,
    ) -> dict:
        """Copy source files into a portable isolated book folder.

        At least one of PDF and pre-extracted JSON is required. Explicit book
        IDs prevent collisions, and existing books are never overwritten.
        """
        if not BOOK_ID.fullmatch(book_id):
            raise ValueError("book_id must use lowercase ASCII letters, digits, - or _")
        if not title.strip():
            raise ValueError("A nonempty book title is required")
        if pdf_path is None and json_path is None:
            raise ValueError("Provide --pdf or --json when registering a book")
        with _WRITE_LOCK:
            return self._register(book_id, title, pdf_path, json_path, processing)

    def _register(self, book_id, title, pdf_path, json_path, processing) -> dict:
        data = self._read()
        if book_id in data["books"]:
            raise ValueError(f"Book '{book_id}' already exists. Use another ID.")

        dest = self.data_dir / "books" / book_id
        if dest.exists():
            raise ValueError(f"Book folder already exists: {dest}")
        pdf = Path(pdf_path).resolve() if pdf_path else None
        prepared = Path(json_path).resolve() if json_path else None
        for source in (pdf, prepared):
            if source and not source.is_file():
                raise FileNotFoundError(source)
        dest.mkdir(parents=True)
        try:
            if pdf:
                shutil.copy2(pdf, dest / "book.pdf")
            if prepared:
                shutil.copy2(prepared, dest / "extracted.json")
            entry = {
                "title": title.strip(),
                "pdf": f"books/{book_id}/book.pdf" if pdf else None,
                "json": f"books/{book_id}/extracted.json",
                "text_mode": "provided_json" if prepared else "auto_pdf",
            }
            if processing:
                entry["status"] = PROCESSING
            data["books"][book_id] = entry
            self._write(data)
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        return self.get_book(book_id, include_processing=True)

    def load_documents(self, book_id: str | None = None, *, include_processing: bool = False,
                       progress=None) -> tuple[dict, list, Path]:
        """Read the selected book; automatically prepare uncached PDFs once.

        ``progress(done, total)`` reports PDF page extraction when it runs.
        """
        book = self.get_book(book_id, include_processing=include_processing)
        prepared = self.data_dir / book["json"]
        # For automatically extracted PDFs, always check the source hash. The
        # extractor returns the cached JSON immediately when nothing changed.
        if book.get("text_mode") == "auto_pdf":
            extract_pdf_to_json(
                self.data_dir / book["pdf"], prepared,
                book_id=book["book_id"], title=book["title"],
                source_label=book["pdf"], progress=progress,
            )
        elif not prepared.exists():
            raise FileNotFoundError(f"Missing prepared JSON: {prepared}")
        # User-prepared JSON remains authoritative: never overwrite it.
        source_label = book.get("pdf") or book["json"]
        documents = load_source_docs_from_json(
            prepared, book_id=book["book_id"], title=book["title"],
            source_label=source_label,
        )
        return book, documents, prepared
