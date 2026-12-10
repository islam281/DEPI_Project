"""Upload one book at a time and report its processing progress.

The HTTP layer only streams the file here. This service validates it, saves it
to a private temporary folder, then registers, extracts and indexes the book on
one background worker. A book stays hidden from listing and chat until it is
ready; a failed book is removed again. Clients only ever see authored error
codes and messages, never exception text, file content or server paths.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Protocol
from uuid import uuid4

from src.backend.core.exceptions import (
    BackendError, BookLimitReached, DuplicateTitle, InvalidBookJson, InvalidTitle, MissingFile,
    TooManyPages, UnknownJob, UnsupportedFile, UploadBusy, UploadTooLarge, UploadUnavailable,
)

log = logging.getLogger(__name__)

JOB_ID = re.compile(r"^[0-9a-f]{32}$")
TITLE_MIN, TITLE_MAX = 2, 120
MAX_CHAPTERS, CHAPTER_TITLE_MAX = 2000, 200
CHUNK_BYTES = 1024 * 1024
MAX_FINISHED_JOBS = 50
FINISHED_JOB_TTL_SECONDS = 3600

# Percent range of each stage, per file kind. Extraction only exists for PDFs.
STAGE_RANGES = {
    "pdf": {"saving": (0, 2), "queued": (2, 2), "registering": (2, 3), "extracting": (3, 40),
            "preparing": (40, 45), "indexing": (45, 98), "finalizing": (98, 99)},
    "json": {"saving": (0, 3), "queued": (3, 3), "registering": (3, 5),
             "preparing": (5, 10), "indexing": (10, 98), "finalizing": (98, 99)},
}

FAILURE_MESSAGES = {
    "no_text_layer": "الملف لا يحتوي على نص قابل للقراءة (قد يكون PDF مصوّرًا). ارفع PDF نصيًا أو ملف JSON مجهّزًا.",
    "invalid_pdf": "تعذّر قراءة ملف PDF. قد يكون تالفًا أو محميًا بكلمة مرور.",
    "too_many_pages": TooManyPages.message,
    "cancelled": "توقف تجهيز الكتاب لأن الخادم أُغلق. ارفع الكتاب مرة أخرى.",
    "processing_failed": "تعذّر تجهيز الكتاب. حاول مرة أخرى لاحقًا.",
}


class BookIngestor(Protocol):
    """What the upload service needs from the book catalog and indexer."""

    def book_count(self) -> int: ...
    def has_title(self, title: str) -> bool: ...
    def register(self, *, book_id: str, title: str, pdf_path: Path | None = None,
                 json_path: Path | None = None) -> None: ...
    def build(self, book_id: str, progress: Callable[[str, int, int], None]) -> None: ...
    def publish(self, book_id: str) -> None: ...
    def discard(self, book_id: str) -> None: ...


class _Cancelled(Exception):
    """The service closed while a book was processing."""


@dataclass
class _Job:
    job_id: str
    book_id: str
    title: str
    kind: str = "pdf"
    state: str = "running"
    stage: str = "saving"
    done: int = 0
    total: int = 0
    percent: int = 0
    error: str | None = None
    finished_at: float | None = None
    path: Path | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        error = None if self.error is None else {"code": self.error, "message": FAILURE_MESSAGES[self.error]}
        return {"job_id": self.job_id, "book_id": self.book_id, "title": self.title, "state": self.state,
                "stage": self.stage, "done": self.done, "total": self.total, "percent": self.percent,
                "error": error}


def clean_title(raw: object) -> str:
    """Collapse whitespace and reject control characters and bad lengths."""
    if not isinstance(raw, str):
        raise InvalidTitle()
    title = " ".join(raw.split())
    if not TITLE_MIN <= len(title) <= TITLE_MAX or any(ord(char) < 32 or ord(char) == 127 for char in title):
        raise InvalidTitle()
    return title


def _sniff(head: bytes) -> str:
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] in {b"{", b"["}:
        return "json"
    raise UnsupportedFile()


def _page_number(value: object) -> int:
    if isinstance(value, bool):
        raise InvalidBookJson()
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isdecimal():
        number = int(value.strip())
    else:
        raise InvalidBookJson()
    if number < 1:
        raise InvalidBookJson()
    return number


def canonical_book_json(raw: bytes, *, max_pages: int) -> dict:
    """Validate a prepared page JSON and keep only the fields the loader uses.

    Accepted: a list of pages or {"pages": [...]}, each page with a string
    "page_content" and a page number in "metadata.page_number" or "page_number".
    An object may also list reading chapters: "chapters": [{"title", "page"}].
    """
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise InvalidBookJson() from None
    rows = payload.get("pages") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise InvalidBookJson()
    if len(rows) > max_pages:
        raise TooManyPages()
    pages, seen, readable = [], set(), 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("page_content"), str):
            raise InvalidBookJson()
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        number = _page_number(metadata.get("page_number", row.get("page_number")))
        if number in seen:
            raise InvalidBookJson()
        seen.add(number)
        text = row["page_content"]
        readable += bool(text.strip())
        kept = {"page_number": number}
        if metadata.get("quality_status") in {"ok", "review", "low_text"}:
            kept["quality_status"] = metadata["quality_status"]
        pages.append({"page_content": text, "metadata": kept})
    if not readable:
        raise InvalidBookJson()
    book = {"pages": pages}
    chapters = payload.get("chapters") if isinstance(payload, dict) else None
    if chapters is not None:
        book["chapters"] = _canonical_chapters(chapters, seen)
    return book


def _canonical_chapters(rows: object, pages: set[int]) -> list[dict]:
    if not isinstance(rows, list) or len(rows) > MAX_CHAPTERS:
        raise InvalidBookJson()
    chapters = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("title"), str):
            raise InvalidBookJson()
        title = " ".join(row["title"].split())
        page = _page_number(row.get("page"))
        if not 1 <= len(title) <= CHAPTER_TITLE_MAX or page not in pages \
                or any(ord(char) < 32 for char in title):
            raise InvalidBookJson()
        chapters.append({"title": title, "page": page})
    return chapters


def _failure_code(error: BaseException) -> str:
    if isinstance(error, _Cancelled):
        return "cancelled"
    if isinstance(error, TooManyPages):
        return "too_many_pages"
    try:
        from src.ingestion.pdf_loader import UnreadablePdfError
    except Exception:  # pragma: no cover - only when the ingestion package is absent
        UnreadablePdfError = ()  # noqa: N806
    if UnreadablePdfError and isinstance(error, UnreadablePdfError):
        return "no_text_layer"
    module = type(error).__module__ or ""
    if module.startswith(("pdfminer", "pdfplumber", "pypdfium2")):
        return "invalid_pdf"
    return "processing_failed"


def _start_thread(target: Callable[[], None]) -> None:
    threading.Thread(target=target, name="nateq-book-ingestion", daemon=True).start()


class IngestionService:
    """Accept uploads, run one book at a time, and keep recent job states in memory."""

    def __init__(self, ingestor: BookIngestor | None, settings, *, upload_dir: Path,
                 runner: Callable[[Callable[[], None]], None] = _start_thread,
                 clock: Callable[[], float] = time.time) -> None:
        self._ingestor = ingestor
        self._settings = settings
        self._dir = Path(upload_dir)
        self._runner = runner
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._active: str | None = None
        self._closed = False
        self._remove_stale_uploads()

    @property
    def available(self) -> bool:
        return self._ingestor is not None and self._settings.uploads_enabled and not self._closed

    def _remove_stale_uploads(self) -> None:
        # Only this service's own temporary names are removed (a crashed earlier run).
        if not self._dir.is_dir():
            return
        for path in self._dir.iterdir():
            if path.is_file() and JOB_ID.fullmatch(path.name.split(".", 1)[0]):
                path.unlink(missing_ok=True)

    # ---- upload -------------------------------------------------------------

    def submit(self, *, title: object, source: BinaryIO | None) -> dict[str, Any]:
        """Validate and save one upload, then queue it. Returns the job state."""
        if not self.available:
            raise UploadUnavailable()
        title = clean_title(title)
        if source is None:
            raise MissingFile()
        job = _Job(job_id=uuid4().hex, book_id="book_" + uuid4().hex[:8], title=title)
        with self._lock:
            if self._closed:
                raise UploadUnavailable()
            if self._active is not None:
                raise UploadBusy()
            self._prune()
            self._active = job.job_id
            self._jobs[job.job_id] = job
        try:
            if self._ingestor.book_count() >= self._settings.max_books:
                raise BookLimitReached()
            if self._ingestor.has_title(title):
                raise DuplicateTitle()
            job.kind, job.path = self._save(job.job_id, source)
            with self._lock:
                self._set_stage(job, "queued")
        except BaseException:
            with self._lock:
                self._jobs.pop(job.job_id, None)
                self._active = None
            if job.path is not None:
                job.path.unlink(missing_ok=True)
            raise
        public = job.public()
        self._runner(lambda: self._run(job))
        return public

    def _save(self, job_id: str, source: BinaryIO) -> tuple[str, Path]:
        """Stream the file to disk with a size limit; canonicalize prepared JSON."""
        self._dir.mkdir(parents=True, exist_ok=True)
        raw_path = self._dir / f"{job_id}.upload"
        limit, size, kind = self._settings.max_upload_bytes, 0, None
        try:
            with raw_path.open("wb") as out:
                while chunk := source.read(CHUNK_BYTES):
                    if kind is None:
                        kind = _sniff(chunk[:16])
                    size += len(chunk)
                    if size > limit:
                        raise UploadTooLarge()
                    out.write(chunk)
            if kind is None:
                raise MissingFile()
            if kind == "pdf":
                path = raw_path.with_suffix(".pdf")
                raw_path.replace(path)
                return kind, path
            book = canonical_book_json(raw_path.read_bytes(), max_pages=self._settings.max_upload_pages)
            path = raw_path.with_suffix(".json")
            path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
            raw_path.unlink(missing_ok=True)
            return kind, path
        except BaseException:
            raw_path.unlink(missing_ok=True)
            raise

    # ---- worker -------------------------------------------------------------

    def _run(self, job: _Job) -> None:
        registered = False
        try:
            self._update(job, "registering")
            source = {"pdf_path": job.path} if job.kind == "pdf" else {"json_path": job.path}
            self._ingestor.register(book_id=job.book_id, title=job.title, **source)
            registered = True
            self._ingestor.build(job.book_id, self._progress(job))
            self._update(job, "finalizing")
            if self._closed:
                raise _Cancelled()
            self._ingestor.publish(job.book_id)
            with self._lock:
                job.state, job.stage, job.percent = "ready", "ready", 100
                job.finished_at = self._clock()
            log.info("book_ingestion_ready book=%s kind=%s", job.book_id, job.kind)
        except BaseException as error:  # noqa: BLE001 - the worker must always record an outcome
            code = _failure_code(error)
            # Only the category is logged: never exception text, file content or paths.
            log.warning("book_ingestion_failed book=%s kind=%s stage=%s code=%s error_type=%s",
                        job.book_id, job.kind, job.stage, code, type(error).__name__)
            if registered:
                try:
                    self._ingestor.discard(job.book_id)
                except Exception as cleanup:  # noqa: BLE001
                    log.warning("book_ingestion_cleanup_failed book=%s error_type=%s",
                                job.book_id, type(cleanup).__name__)
            with self._lock:
                job.state, job.stage, job.error = "failed", "failed", code
                job.finished_at = self._clock()
            if not isinstance(error, Exception):
                raise
        finally:
            if job.path is not None:
                job.path.unlink(missing_ok=True)
            with self._lock:
                if self._active == job.job_id:
                    self._active = None

    def _progress(self, job: _Job) -> Callable[[str, int, int], None]:
        def report(stage: str, done: int, total: int) -> None:
            if self._closed:
                raise _Cancelled()
            if stage == "extracting" and total > self._settings.max_upload_pages:
                raise TooManyPages()
            self._update(job, stage if stage in STAGE_RANGES[job.kind] else "preparing", done, total)
        return report

    def _update(self, job: _Job, stage: str, done: int = 0, total: int = 0) -> None:
        with self._lock:
            self._set_stage(job, stage, done, total)

    @staticmethod
    def _set_stage(job: _Job, stage: str, done: int = 0, total: int = 0) -> None:
        start, end = STAGE_RANGES[job.kind].get(stage, (job.percent, job.percent))
        fraction = min(max(done / total, 0.0), 1.0) if total > 0 else 0.0
        job.stage, job.done, job.total = stage, max(done, 0), max(total, 0)
        # Percent never moves backwards, even if a stage restarts its counter.
        job.percent = max(job.percent, int(start + (end - start) * fraction))

    # ---- status -------------------------------------------------------------

    def status(self, job_id: str) -> dict[str, Any]:
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise UnknownJob()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise UnknownJob()
            return job.public()

    def _prune(self) -> None:
        now = self._clock()
        finished = [job for job in self._jobs.values() if job.finished_at is not None]
        for job in finished:
            if now - job.finished_at > FINISHED_JOB_TTL_SECONDS:
                self._jobs.pop(job.job_id, None)
        finished = sorted((job for job in self._jobs.values() if job.finished_at is not None),
                          key=lambda job: job.finished_at)
        for job in finished[:max(0, len(finished) - MAX_FINISHED_JOBS)]:
            self._jobs.pop(job.job_id, None)

    def close(self) -> None:
        """Stop accepting uploads; a running build stops at its next progress report."""
        with self._lock:
            self._closed = True


__all__ = ["BookIngestor", "IngestionService", "canonical_book_json", "clean_title"]
