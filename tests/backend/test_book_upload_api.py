"""HTTP contract for book upload: no models, a fake catalog and a synchronous worker."""
import pytest
from fastapi.testclient import TestClient

from src.backend.config import Settings
from src.backend.main import create_app
from upload_fakes import PDF, FakeIngestor


def client_for(fake, tmp_path, ingestor=None, **overrides):
    settings = Settings(rate_limit_requests=1000, request_timeout_seconds=2, project_root=tmp_path, **overrides)
    app = create_app(agent=fake, settings=settings, ingestor=ingestor, ingestion_runner=lambda job: job())
    return TestClient(app, raise_server_exceptions=False)


def upload(client, body=PDF, title="كتاب تجريبي", name="book.pdf"):
    return client.post("/api/books/upload", data={"title": title},
                       files={"file": (name, body, "application/octet-stream")})


def test_upload_then_poll_until_ready(fake, tmp_path):
    ingestor = FakeIngestor()
    with client_for(fake, tmp_path, ingestor) as client:
        response = upload(client)
        assert response.status_code == 202
        job = response.json()
        assert job["state"] == "running" and job["book_id"].startswith("book_")
        status = client.get(f"/api/books/jobs/{job['job_id']}")
        assert status.status_code == 200
        assert status.json()["state"] == "ready" and status.json()["percent"] == 100
    assert ingestor.published == [job["book_id"]]


def test_upload_errors_use_authored_codes(fake, tmp_path):
    # Every attempt counts against the upload limit (default 3), and this test makes four.
    with client_for(fake, tmp_path, FakeIngestor(), upload_rate_limit_requests=10) as client:
        assert upload(client, body=b"PK\x03\x04").json()["error"]["code"] == "unsupported_file"
        assert upload(client, title="x").json()["error"]["code"] == "invalid_title"
        bad = upload(client, body=b"{secret json")
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_json"
        assert "secret" not in bad.text
        missing = client.post("/api/books/upload", data={"title": "كتاب"})
        assert missing.json()["error"]["code"] == "missing_file"


def test_declared_size_over_limit_is_rejected_before_parsing(fake, tmp_path):
    ingestor = FakeIngestor()
    with client_for(fake, tmp_path, ingestor, max_upload_bytes=1024 * 1024) as client:
        response = upload(client, body=PDF + b"0" * (1024 * 1024 + 70 * 1024))
        assert response.status_code == 413 and response.json()["error"]["code"] == "upload_too_large"
    assert ingestor.registered == []


def test_upload_rate_limit_is_separate_from_chat(fake, tmp_path):
    with client_for(fake, tmp_path, FakeIngestor(), upload_rate_limit_requests=2) as client:
        assert upload(client, title="الأول").status_code == 202
        assert upload(client, title="الثاني").status_code == 202
        limited = upload(client, title="الثالث")
        assert limited.status_code == 429 and limited.json()["error"]["code"] == "upload_rate_limited"
        assert limited.headers.get("Retry-After")
        assert client.post("/api/chat", json={"question": "سؤال"}).status_code == 200


def test_unavailable_without_catalog_or_when_disabled(fake, tmp_path):
    with client_for(fake, tmp_path) as client:  # FakeAgent has no book_ingestor
        response = upload(client)
        assert response.status_code == 503 and response.json()["error"]["code"] == "upload_unavailable"
        assert client.get("/api/books/upload/limits").json()["enabled"] is False
    with client_for(fake, tmp_path, FakeIngestor(), uploads_enabled=False) as client:
        assert upload(client).json()["error"]["code"] == "upload_unavailable"


@pytest.mark.parametrize("job_id", ["0" * 32, "not-a-job", "..%2F..%2Fdata"])
def test_unknown_job(fake, tmp_path, job_id):
    with client_for(fake, tmp_path, FakeIngestor()) as client:
        response = client.get(f"/api/books/jobs/{job_id}")
        assert response.status_code == 404


def test_limits_endpoint(fake, tmp_path):
    with client_for(fake, tmp_path, FakeIngestor(), max_upload_pages=500) as client:
        limits = client.get("/api/books/upload/limits").json()
        assert limits == {"enabled": True, "max_bytes": 50 * 1024 * 1024, "max_pages": 500, "types": ["pdf", "json"]}
