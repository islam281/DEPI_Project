"""The backend can serve the built interface on its own port (phone/tablet use)."""
import pytest
from fastapi.testclient import TestClient

from src.backend.config import Settings
from src.backend.main import create_app


@pytest.fixture
def dist(tmp_path):
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><title>ناطق</title>", encoding="utf-8")
    (root / "assets" / "app-123.js").write_text("console.log(1)", encoding="utf-8")
    (root / "nateq-mark.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for the web", encoding="utf-8")
    return root


def test_off_by_default(fake):
    with TestClient(create_app(agent=fake, settings=Settings())) as client:
        assert client.get("/").status_code == 404


def test_serves_the_built_interface_next_to_the_api(fake, dist):
    app = create_app(agent=fake, settings=Settings(serve_frontend=True, frontend_dist=dist))
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200 and "ناطق" in page.text and page.headers["cache-control"] == "no-cache"
        asset = client.get("/assets/app-123.js")
        assert asset.status_code == 200 and "immutable" in asset.headers["cache-control"]
        assert client.get("/nateq-mark.svg").text == "<svg/>"
        assert "ناطق" in client.get("/some/page").text  # the app's own routes fall back to the page
        assert client.get("/api/books").status_code == 200
        missing = client.get("/api/nothing-here")
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "http_error"
        escaped = client.get("/%2e%2e/secret.txt")
        assert "not for the web" not in escaped.text


def test_missing_build_is_reported_at_start(fake, tmp_path):
    with pytest.raises(RuntimeError, match="npm run build"):
        create_app(agent=fake, settings=Settings(serve_frontend=True, frontend_dist=tmp_path))
