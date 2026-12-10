"""Read a book chapter by chapter, in its original extracted text.

No model is called. Chapters are detected once per book (PDF layout, prepared
JSON chapters, or page windows) and cached next to the book as chapters.json,
keyed by the extracted text's hash and the detector version. Only ready books
in the registry can be read; the book text is served as indexed, never edited.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from src.backend.core.exceptions import (
    BookTextMissing, ReaderUnavailable, UnknownBook, UnknownChapter,
)
from src.ingestion.chapters import DETECTOR_VERSION, chapter_pages, detect_chapters, read_pdf_lines

log = logging.getLogger(__name__)

BOOK_ID = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
CACHE_NAME = "chapters.json"
MAX_CACHED_BOOKS = 3


def _readable(rows: list) -> list[dict]:
    pages = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        number = metadata.get("page_number", row.get("page_number"))
        if not isinstance(number, int) or isinstance(number, bool):
            continue
        if metadata.get("quality_status", "ok") != "ok" or not str(row.get("page_content") or "").strip():
            continue
        pages.append({"page_content": str(row["page_content"]), "metadata": {"page_number": number}})
    return sorted(pages, key=lambda page: page["metadata"]["page_number"])


def _provided_chapters(payload) -> list[dict] | None:
    rows = payload.get("chapters") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return None
    chapters = [{"title": row["title"], "page": row["page"]} for row in rows
                if isinstance(row, dict) and isinstance(row.get("title"), str) and row["title"].strip()
                and isinstance(row.get("page"), int) and not isinstance(row.get("page"), bool)]
    return chapters or None


class ReaderService:
    """Serve chapter lists and chapter texts for ready books."""

    def __init__(self, registry_source: Callable[[], Any] | None) -> None:
        self._registry_source = registry_source
        self._lock = threading.Lock()
        self._book_locks: dict[str, threading.Lock] = {}
        self._books: OrderedDict[str, tuple[str, list[dict], dict]] = OrderedDict()

    @property
    def available(self) -> bool:
        return self._registry_source is not None

    def _book(self, book_id: str) -> tuple[dict, Path]:
        if self._registry_source is None:
            raise ReaderUnavailable()
        if not isinstance(book_id, str) or not BOOK_ID.fullmatch(book_id):
            raise UnknownBook()
        registry = self._registry_source()
        try:
            book = registry.get_book(book_id)  # Ready books only.
        except KeyError:
            raise UnknownBook() from None
        return book, Path(registry.data_dir)

    def _load(self, book_id: str) -> tuple[dict, list[dict], dict]:
        book, data_dir = self._book(book_id)
        json_path = (data_dir / book["json"]).resolve()
        if not json_path.is_file():
            raise BookTextMissing()
        raw = json_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        with self._lock:
            cached = self._books.get(book_id)
            if cached and cached[0] == digest:
                self._books.move_to_end(book_id)
                return book, cached[1], cached[2]
            book_lock = self._book_locks.setdefault(book_id, threading.Lock())
        # One detection per book at a time; other books are not blocked.
        with book_lock:
            with self._lock:
                cached = self._books.get(book_id)
                if cached and cached[0] == digest:
                    return book, cached[1], cached[2]
            payload = json.loads(raw.decode("utf-8-sig"))
            rows = payload.get("pages") if isinstance(payload, dict) else payload
            pages = _readable(rows if isinstance(rows, list) else [])
            if not pages:
                raise BookTextMissing()
            result = self._cached_or_detect(book, data_dir, json_path.parent / CACHE_NAME, digest, pages, payload)
            with self._lock:
                self._books[book_id] = (digest, pages, result)
                while len(self._books) > MAX_CACHED_BOOKS:
                    self._books.popitem(last=False)
        return book, pages, result

    def _cached_or_detect(self, book, data_dir, cache_path, digest, pages, payload) -> dict:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("version") == DETECTOR_VERSION and cached.get("source_sha256") == digest:
                return cached
        except (OSError, ValueError):
            pass
        provided = _provided_chapters(payload)
        pdf_lines = None
        pdf = book.get("pdf")
        if not provided and pdf:
            pdf_path = (data_dir / pdf).resolve()
            if pdf_path.is_file():
                try:
                    pdf_lines = read_pdf_lines(pdf_path)
                except Exception as error:  # noqa: BLE001 - fall back to page windows
                    log.warning("chapter_pdf_layout_failed book=%s error_type=%s",
                                book["book_id"], type(error).__name__)
        result = detect_chapters(pages, pdf_lines=pdf_lines, provided=provided)
        result = {"version": DETECTOR_VERSION, "source_sha256": digest, **result}
        log.info("chapters_detected book=%s method=%s chapters=%d",
                 book["book_id"], result["method"], len(result["chapters"]))
        temporary = cache_path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, cache_path)
        except OSError as error:
            log.warning("chapter_cache_write_failed book=%s error_type=%s", book["book_id"], type(error).__name__)
        return result

    @staticmethod
    def _summary(chapter: dict) -> dict:
        return {"index": chapter["index"], "title": chapter["title"], "part": chapter.get("part"),
                "start_page": chapter["start"][0], "end_page": chapter["end"][0]}

    def chapters(self, book_id: str) -> dict:
        book, _, result = self._load(book_id)
        return {"book_id": book_id, "title": book["title"], "method": result["method"],
                "chapters": [self._summary(chapter) for chapter in result["chapters"]]}

    def book_title(self, book_id: str) -> str:
        """Title of a ready book (no chapter detection)."""
        book, _ = self._book(book_id)
        return book["title"]

    def chapter_scope(self, book_id: str, index: int) -> dict:
        """The page range of one chapter, for a chapter-scoped question."""
        _, _, result = self._load(book_id)
        chapters = result["chapters"]
        if not isinstance(index, int) or not 0 <= index < len(chapters):
            raise UnknownChapter()
        chapter = chapters[index]
        return {"index": index, "title": chapter["title"],
                "start_page": chapter["start"][0], "end_page": chapter["end"][0]}

    def chapter(self, book_id: str, index: int) -> dict:
        book, pages, result = self._load(book_id)
        chapters = result["chapters"]
        if not isinstance(index, int) or not 0 <= index < len(chapters):
            raise UnknownChapter()
        chapter = chapters[index]
        return {"book_id": book_id, "book_title": book["title"], "method": result["method"],
                **self._summary(chapter), "chapter_count": len(chapters),
                "previous": index - 1 if index > 0 else None,
                "next": index + 1 if index + 1 < len(chapters) else None,
                "pages": chapter_pages(pages, {**chapter, "start": tuple(chapter["start"]),
                                               "end": tuple(chapter["end"])}, result.get("edges", []))}
