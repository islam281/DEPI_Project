"""Upload service rules with a fake catalog: no models, no real books, no network."""
import io
import json
from threading import Event

import pytest

from src.backend.config import Settings
from src.backend.core.exceptions import (
    BookLimitReached, DuplicateTitle, InvalidBookJson, InvalidTitle, MissingFile, TooManyPages,
    UnknownJob, UnsupportedFile, UploadBusy, UploadTooLarge, UploadUnavailable,
)
from src.backend.services.ingestion_service import IngestionService, canonical_book_json, clean_title
from upload_fakes import PAGES, PDF, FakeIngestor  # noqa: E402


def make(tmp_path, ingestor=None, *, runner=None, **settings):
    deferred = []
    service = IngestionService(
        FakeIngestor() if ingestor is None else ingestor,
        Settings(project_root=tmp_path, **settings), upload_dir=tmp_path / "uploads_tmp",
        runner=runner or (lambda job: job()))
    return service, deferred


def test_pdf_upload_runs_all_stages_and_publishes(tmp_path):
    ingestor = FakeIngestor()
    service, _ = make(tmp_path, ingestor)
    queued = service.submit(title="  كتاب   تجريبي ", source=io.BytesIO(PDF))
    assert queued["state"] == "running" and queued["stage"] == "queued"
    assert queued["book_id"].startswith("book_") and queued["title"] == "كتاب تجريبي"
    final = service.status(queued["job_id"])
    assert final["state"] == "ready" and final["percent"] == 100 and final["error"] is None
    assert ingestor.registered == [(queued["book_id"], "كتاب تجريبي", "pdf")]
    assert ingestor.saved_bytes == PDF
    assert ingestor.published == [queued["book_id"]] and ingestor.discarded == []
    assert list((tmp_path / "uploads_tmp").iterdir()) == []  # temporary file removed


def test_progress_is_monotonic_and_reports_stage_counts(tmp_path):
    seen = []
    ingestor = FakeIngestor()
    service, _ = make(tmp_path, ingestor)
    original = ingestor.build

    def build(book_id, progress):
        def spy(stage, done, total):
            progress(stage, done, total)
            seen.append(service.status(job_id)["percent"])
        original(book_id, spy)
    ingestor.build = build
    job_id = None
    holder = {}

    def runner(job):
        holder["job"] = job
    service._runner = runner
    job_id = service.submit(title="كتاب", source=io.BytesIO(PDF))["job_id"]
    holder["job"]()
    assert seen == sorted(seen) and seen[-1] >= 45
    assert service.status(job_id)["percent"] == 100


def test_prepared_json_is_canonicalized(tmp_path):
    ingestor = FakeIngestor()
    service, _ = make(tmp_path, ingestor)
    body = json.dumps({**PAGES, "secret": "x"}, ensure_ascii=False).encode("utf-8-sig")
    job = service.submit(title="كتاب JSON", source=io.BytesIO(body))
    assert service.status(job["job_id"])["state"] == "ready"
    saved = json.loads(ingestor.saved_bytes)
    assert saved == {"pages": [{"page_content": "نص الصفحة الأولى", "metadata": {"page_number": 1}},
                               {"page_content": "نص الصفحة الثانية", "metadata": {"page_number": 2}}]}


@pytest.mark.parametrize("body", [
    b"{not json", b"[]", b'{"pages": {}}', b'[{"page_content": 1, "page_number": 1}]',
    b'[{"page_content": "x"}]', b'[{"page_content": "x", "page_number": 0}]',
    b'[{"page_content": "x", "page_number": true}]',
    b'[{"page_content": "a", "page_number": 1}, {"page_content": "b", "page_number": 1}]',
    b'[{"page_content": "  ", "page_number": 1}]',
])
def test_invalid_json_is_rejected_before_any_registration(tmp_path, body):
    ingestor = FakeIngestor()
    service, _ = make(tmp_path, ingestor)
    with pytest.raises(InvalidBookJson):
        service.submit(title="كتاب", source=io.BytesIO(body))
    assert ingestor.registered == []
    assert list((tmp_path / "uploads_tmp").iterdir()) == []


def test_json_page_limit(tmp_path):
    rows = [{"page_content": "نص", "page_number": n} for n in range(1, 6)]
    with pytest.raises(TooManyPages):
        canonical_book_json(json.dumps(rows).encode(), max_pages=4)


@pytest.mark.parametrize("body", [b"PK\x03\x04zip", b"<html>", b"\x89PNG"])
def test_unsupported_types(tmp_path, body):
    service, _ = make(tmp_path)
    with pytest.raises(UnsupportedFile):
        service.submit(title="كتاب", source=io.BytesIO(body))


def test_empty_or_missing_file(tmp_path):
    service, _ = make(tmp_path)
    with pytest.raises(MissingFile):
        service.submit(title="كتاب", source=None)
    with pytest.raises(MissingFile):
        service.submit(title="كتاب", source=io.BytesIO(b""))


def test_size_limit_while_streaming(tmp_path):
    service, _ = make(tmp_path, max_upload_bytes=1024 * 1024)
    with pytest.raises(UploadTooLarge):
        service.submit(title="كتاب", source=io.BytesIO(b"%PDF-" + b"0" * (1024 * 1024)))
    assert list((tmp_path / "uploads_tmp").iterdir()) == []


@pytest.mark.parametrize("title", ["", " ", "a", "x" * 121, "عنوان\x00", None, 5])
def test_invalid_titles(title):
    with pytest.raises(InvalidTitle):
        clean_title(title)


def test_book_limit_and_duplicate_title(tmp_path):
    ingestor = FakeIngestor()
    ingestor.books = 2
    service, _ = make(tmp_path, ingestor, max_books=2)
    with pytest.raises(BookLimitReached):
        service.submit(title="كتاب", source=io.BytesIO(PDF))
    ingestor.books, ingestor.titles = 0, {"كتاب مكرر"}
    with pytest.raises(DuplicateTitle):
        service.submit(title="كتاب  مكرر", source=io.BytesIO(PDF))


def test_only_one_book_processes_at_a_time(tmp_path):
    jobs = []
    service, _ = make(tmp_path, runner=jobs.append)
    first = service.submit(title="الأول", source=io.BytesIO(PDF))
    with pytest.raises(UploadBusy):
        service.submit(title="الثاني", source=io.BytesIO(PDF))
    jobs.pop()()
    assert service.status(first["job_id"])["state"] == "ready"
    assert service.submit(title="الثاني", source=io.BytesIO(PDF))["state"] == "running"


def test_rejected_upload_releases_the_worker(tmp_path):
    service, _ = make(tmp_path)
    with pytest.raises(UnsupportedFile):
        service.submit(title="كتاب", source=io.BytesIO(b"nope"))
    assert service.submit(title="كتاب", source=io.BytesIO(PDF))["state"] == "running"


def test_failure_discards_book_and_hides_exception_text(tmp_path):
    ingestor = FakeIngestor()
    ingestor.failure = RuntimeError("secret path D:\\private\\book.pdf")
    service, _ = make(tmp_path, ingestor)
    job = service.submit(title="كتاب", source=io.BytesIO(PDF))
    status = service.status(job["job_id"])
    assert status["state"] == "failed" and status["error"]["code"] == "processing_failed"
    assert "secret" not in json.dumps(status, ensure_ascii=False)
    assert ingestor.discarded == [job["book_id"]] and ingestor.published == []


def test_scanned_pdf_reports_no_text_layer(tmp_path):
    from src.ingestion.pdf_loader import UnreadablePdfError
    ingestor = FakeIngestor()
    ingestor.failure = UnreadablePdfError("no text")
    service, _ = make(tmp_path, ingestor)
    job = service.submit(title="كتاب مصور", source=io.BytesIO(PDF))
    assert service.status(job["job_id"])["error"]["code"] == "no_text_layer"
    assert ingestor.discarded == [job["book_id"]]


def test_pdf_page_limit_stops_extraction(tmp_path):
    ingestor = FakeIngestor()
    ingestor.pages = 11
    service, _ = make(tmp_path, ingestor, max_upload_pages=10)
    job = service.submit(title="كتاب طويل", source=io.BytesIO(PDF))
    status = service.status(job["job_id"])
    assert status["error"]["code"] == "too_many_pages"
    assert ingestor.discarded == [job["book_id"]]


def test_close_cancels_running_build(tmp_path):
    ingestor = FakeIngestor()
    started = Event()
    original = ingestor.build

    def build(book_id, progress):
        started.set()
        service.close()
        original(book_id, progress)
    ingestor.build = build
    service, _ = make(tmp_path, ingestor)
    job = service.submit(title="كتاب", source=io.BytesIO(PDF))
    assert service.status(job["job_id"])["error"]["code"] == "cancelled"
    with pytest.raises(UploadUnavailable):
        service.submit(title="آخر", source=io.BytesIO(PDF))


def test_unavailable_without_ingestor_or_when_disabled(tmp_path):
    service = IngestionService(None, Settings(project_root=tmp_path), upload_dir=tmp_path / "u")
    with pytest.raises(UploadUnavailable):
        service.submit(title="كتاب", source=io.BytesIO(PDF))
    service, _ = make(tmp_path, uploads_enabled=False)
    with pytest.raises(UploadUnavailable):
        service.submit(title="كتاب", source=io.BytesIO(PDF))


@pytest.mark.parametrize("job_id", ["", "../x", "A" * 32, "0" * 31, "0" * 32])
def test_unknown_jobs(tmp_path, job_id):
    service, _ = make(tmp_path)
    with pytest.raises(UnknownJob):
        service.status(job_id)


def test_stale_temporary_uploads_are_removed_on_start(tmp_path):
    folder = tmp_path / "uploads_tmp"
    folder.mkdir()
    (folder / ("a" * 32 + ".pdf")).write_bytes(b"old")
    (folder / "keep.txt").write_text("not ours")
    make(tmp_path)
    assert sorted(path.name for path in folder.iterdir()) == ["keep.txt"]
