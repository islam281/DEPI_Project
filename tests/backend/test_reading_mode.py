"""Chapter detection and the reading API, with synthetic layouts: no PDF parsing, no model."""
import json

import pytest

from src.backend.core.exceptions import UnknownBook, UnknownChapter
from src.backend.services.ingestion_service import canonical_book_json
from src.backend.services.reader_service import CACHE_NAME, ReaderService
from src.ingestion.book_registry import BookRegistry
from src.ingestion.chapters import (
    FRONT_MATTER_TITLE, StyledLine, chapter_pages, detect_chapters, pick_heading_styles,
)
from src.backend.core.exceptions import InvalidBookJson

BODY = (14.0, "Body", False)
HEAD = (14.0, "Body", True)
PART = (20.0, "Display", False)
HEADER_TEXT = "كتاب التجربة"


def page(number, lines):
    return {"page_content": "\n".join(lines), "metadata": {"page_number": number}}


def styled(page_number, top, style, text):
    size, font, bold = style
    return StyledLine(page_number, top, size, font, bold, len(text.replace(" ", "")), 1.0, text)


def book():
    """Six pages: a running header, a part title, three chapters with body text."""
    texts = {
        1: [HEADER_TEXT, "صفحة العنوان وبيانات النشر"],
        2: [HEADER_TEXT, "القسم الأول", "ذكر المولد", "ولد في مدينة كذا سنة كذا.", "ونشأ في بيت علم."],
        3: [HEADER_TEXT, "وتعلم القراءة صغيرا.", "ذكر الرحلة الأولى", "خرج إلى الشام مع عمه."],
        4: [HEADER_TEXT, "وعاد بعد سنة.", "وفيها تزوج."],
        5: [HEADER_TEXT, "ذكر الوفاة", "توفي في رمضان."],
        6: [HEADER_TEXT, "وكانت جنازته عظيمة."],
    }
    pages = [page(number, lines) for number, lines in texts.items()]
    lines = []
    for number, rows in texts.items():
        for top, text in enumerate(rows):
            style = HEAD if text.startswith("ذكر") else PART if text == "القسم الأول" else BODY
            # PDF glyph text is often reversed: the detector must still anchor it.
            raw = text[::-1] if style != BODY else text
            lines.append(styled(number, 40.0 + 30 * top, style, raw))
    return pages, lines


def test_heading_styles_are_found_and_header_ignored():
    pages, lines = book()
    chapter, parts = pick_heading_styles(lines, 6)
    assert chapter == HEAD and parts == [PART]


def test_chapters_start_at_heading_lines_and_take_titles_from_text():
    pages, lines = book()
    result = detect_chapters(pages, pdf_lines=lines)
    assert result["method"] == "headings"
    titles = [chapter["title"] for chapter in result["chapters"]]
    assert titles == [FRONT_MATTER_TITLE, "ذكر المولد", "ذكر الرحلة الأولى", "ذكر الوفاة"]
    birth = result["chapters"][1]
    # The part title has no text of its own: it labels the chapter and stays on top of it.
    assert birth["part"] == "القسم الأول" and birth["start"] == (2, 1)
    text = chapter_pages(pages, birth, result["edges"])
    assert [item["page_number"] for item in text] == [2, 3]
    assert text[0]["text"].startswith("القسم الأول\nذكر المولد") and HEADER_TEXT not in text[0]["text"]
    assert text[-1]["text"] == "وتعلم القراءة صغيرا."  # stops before the next heading
    trip = chapter_pages(pages, result["chapters"][2], result["edges"])
    assert [item["page_number"] for item in trip] == [3, 4]


def test_every_line_belongs_to_exactly_one_chapter():
    pages, lines = book()
    result = detect_chapters(pages, pdf_lines=lines)
    shown = [line for chapter in result["chapters"]
             for item in chapter_pages(pages, chapter, result["edges"]) for line in item["text"].split("\n")]
    original = [line for item in pages for line in item["page_content"].split("\n") if line != HEADER_TEXT]
    assert shown == original


def test_uniform_layout_falls_back_to_page_windows():
    pages = [page(number, [f"نص الصفحة {number}"]) for number in range(1, 24)]
    lines = [styled(number, 40, BODY, f"نص الصفحة {number}") for number in range(1, 24)]
    result = detect_chapters(pages, pdf_lines=lines)
    assert result["method"] == "pages"
    assert [chapter["title"] for chapter in result["chapters"]] == ["الصفحات 1–10", "الصفحات 11–20", "الصفحات 21–23"]


def test_provided_chapters_win():
    pages, lines = book()
    result = detect_chapters(pages, pdf_lines=lines, provided=[{"title": "الحياة", "page": 2},
                                                               {"title": "الوفاة", "page": 5}])
    assert result["method"] == "provided"
    assert [(c["title"], c["start"][0], c["end"][0]) for c in result["chapters"]] == [
        (FRONT_MATTER_TITLE, 1, 1), ("الحياة", 2, 4), ("الوفاة", 5, 6)]


def test_a_cover_title_alone_is_not_a_chapter_style():
    pages = [page(number, [f"نص الصفحة {number}"]) for number in range(1, 30)]
    lines = [styled(1, 40, PART, "عنوان الغلاف"), styled(1, 90, PART, "اسم المؤلف")]
    lines += [styled(number, 40, BODY, f"نص الصفحة {number}") for number in range(1, 30)]
    assert detect_chapters(pages, pdf_lines=lines)["method"] == "pages"


def test_long_chapters_are_split():
    pages = [page(number, [f"سطر {number}"]) for number in range(1, 41)]
    result = detect_chapters(pages, provided=[{"title": "فصل طويل", "page": 1}])
    assert [c["title"] for c in result["chapters"]] == ["فصل طويل (1)", "فصل طويل (2)", "فصل طويل (3)"]


def test_long_chapters_are_split_into_equal_parts():
    pages = [page(number, [f"سطر {number}"]) for number in range(1, 32)]
    result = detect_chapters(pages, provided=[{"title": "فصل", "page": 1}])
    assert [(c["start"][0], c["end"][0]) for c in result["chapters"]] == [(1, 10), (11, 20), (21, 31)]


def test_centered_titles_mark_chapters_when_fonts_are_uniform():
    """One font everywhere: titles are short lines centered at the top of a page."""
    body = "هذا سطر طويل من نص الكتاب يملأ عرض العمود كله من اليمين إلى اليسار"
    titles = {3: "الحالة السياسية", 6: "ديانات العرب", 9: "غزوة بدر", 11: "وذلك في أبيات ."}
    pages, lines = [], []
    for number in range(1, 13):
        unique = "ب" * number  # normalize() drops digits; repeated lines would look like running headers.
        rows = ([titles[number]] if number in titles else []) + [f"{body} {unique}", f"{body} {unique} ثانيا"]
        pages.append(page(number, rows))
        for top, text in enumerate(rows):
            centered = number in titles and top == 0
            x0, x1 = (250.0, 350.0) if centered else (80.0, 520.0)
            lines.append(StyledLine(number, 62.0 + 25 * top, 16.0, "Body", True,
                                    len(text.replace(" ", "")), 1.0, text, x0, x1))
    result = detect_chapters(pages, pdf_lines=lines)
    assert result["method"] == "headings"
    assert [(c["title"], c["start"][0], c["end"][0]) for c in result["chapters"]] == [
        (FRONT_MATTER_TITLE, 1, 2), ("الحالة السياسية", 3, 5), ("ديانات العرب", 6, 8), ("غزوة بدر", 9, 12)]


def test_prepared_json_keeps_valid_chapters_only():
    rows = [{"page_content": "نص", "page_number": n} for n in (1, 2)]
    book_json = canonical_book_json(json.dumps({"pages": rows, "chapters": [{"title": " الأول ", "page": 2}]}).encode(),
                                    max_pages=10)
    assert book_json["chapters"] == [{"title": "الأول", "page": 2}]
    for bad in ([{"title": "x", "page": 9}], [{"title": "", "page": 1}], {"title": "x"}, [{"page": 1}]):
        with pytest.raises(InvalidBookJson):
            canonical_book_json(json.dumps({"pages": rows, "chapters": bad}).encode(), max_pages=10)


@pytest.fixture
def registry(tmp_path):
    data = tmp_path / "data"
    folder = data / "books" / "demo"
    folder.mkdir(parents=True)
    pages, _ = book()
    (folder / "extracted.json").write_text(json.dumps({
        "pages": pages + [{"page_content": "", "metadata": {"page_number": 7, "quality_status": "low_text"}}],
        "chapters": [{"title": "الحياة", "page": 2}, {"title": "الوفاة", "page": 5}]}, ensure_ascii=False), encoding="utf-8")
    (data / "books.json").write_text(json.dumps({"default_book": "demo", "books": {
        "demo": {"title": "كتاب تجريبي", "pdf": None, "json": "books/demo/extracted.json", "text_mode": "provided_json"},
        "book_hidden1": {"title": "قيد التجهيز", "pdf": None, "json": "books/demo/extracted.json",
                         "text_mode": "provided_json", "status": "processing"}}}, ensure_ascii=False), encoding="utf-8")
    return BookRegistry(data)


def test_reader_lists_and_serves_chapters_and_caches(registry):
    reader = ReaderService(lambda: registry)
    listing = reader.chapters("demo")
    assert listing["method"] == "provided" and listing["title"] == "كتاب تجريبي"
    assert [c["title"] for c in listing["chapters"]] == [FRONT_MATTER_TITLE, "الحياة", "الوفاة"]
    chapter = reader.chapter("demo", 2)
    assert chapter["previous"] == 1 and chapter["next"] is None and chapter["chapter_count"] == 3
    assert [p["page_number"] for p in chapter["pages"]] == [5, 6]
    cache = registry.data_dir / "books" / "demo" / CACHE_NAME
    assert json.loads(cache.read_text(encoding="utf-8"))["method"] == "provided"


def test_reader_refuses_unknown_processing_and_bad_ids(registry):
    reader = ReaderService(lambda: registry)
    for book_id in ("missing", "book_hidden1", "../demo", "DEMO"):
        with pytest.raises(UnknownBook):
            reader.chapters(book_id)
    for index in (-1, 3, 99):
        with pytest.raises(UnknownChapter):
            reader.chapter("demo", index)


def test_reading_api(tmp_path, registry, fake):
    from fastapi.testclient import TestClient
    from src.backend.config import Settings
    from src.backend.main import create_app

    app = create_app(agent=fake, settings=Settings(project_root=tmp_path), reader=ReaderService(lambda: registry))
    with TestClient(app, raise_server_exceptions=False) as client:
        listing = client.get("/api/books/demo/chapters")
        assert listing.status_code == 200 and len(listing.json()["chapters"]) == 3
        chapter = client.get("/api/books/demo/chapters/1").json()
        assert chapter["title"] == "الحياة" and chapter["pages"][0]["page_number"] == 2
        assert client.get("/api/books/demo/chapters/9").json()["error"]["code"] == "unknown_chapter"
        assert client.get("/api/books/missing/chapters").json()["error"]["code"] == "unknown_book"
        assert client.get("/api/books/demo/chapters/x").status_code == 422
    app = create_app(agent=fake, settings=Settings(project_root=tmp_path))
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/books/demo/chapters").json()["error"]["code"] == "reader_unavailable"
