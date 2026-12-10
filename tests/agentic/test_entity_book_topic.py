"""Running headers and a book's own subject in entity retrieval (offline, no models).

All text here is placeholder text, not taken from any book.
"""
from types import SimpleNamespace

from agentic_eval.entity_retrieval import (
    entity_focused_retrieval, mentions, running_headers, subject_patterns)
from src.agentic.config import AgenticConfig

HEADER = "سيرة فلان الكبير"
PLACES = ["الشمال", "الجنوب", "الشرق", "الغرب", "الساحل", "الجبل", "الوادي", "النهر", "السهل", "البحر"]
SUBJECT = "من هو فلان الكبير؟"


def doc(text, parent_id, child_id=None):
    return SimpleNamespace(page_content=text, metadata={"parent_id": parent_id, "child_id": child_id or parent_id})


def test_repeated_short_lines_are_headers_and_page_numbers_do_not_matter():
    pages = [f"{HEADER}\n{word} في هذه الصفحة\n{index}" for index, word in enumerate(PLACES)]
    pages += ["صفحة بلا عنوان"] * 2  # 2 of 12 pages: below the 30% share
    assert running_headers(pages) == {"سيرة فلان الكبير"}
    assert running_headers(["سطر واحد طويل " * 5] * 10) == set()  # too long to be a header


def test_a_header_is_not_a_mention():
    patterns = subject_patterns("فلان الكبير")
    page = f"{HEADER}\nوصل الجيش إلى المدينة"
    assert mentions(patterns, page) == 1
    assert mentions(patterns, page, running_headers([page] * 5)) == 0


class FakeRag:
    """Parents are pages; retrieval returns pages that share a word with the query."""

    def __init__(self, pages):
        self.parents = {pid: doc(text, pid) for pid, text in pages.items()}
        self.children = {pid: doc(text, pid) for pid, text in pages.items()}
        self.settings = SimpleNamespace(final_k=3, focus_budget_chars=4500, max_parent_context_chars=2000,
                                        focus_min_per_parent=200, before_ratio=0.3)
        self.queries = []

    def retrieval(self, query):
        self.queries.append(query)
        words = set(query.split())
        return [child for child in self.children.values() if words & set(child.page_content.split())]

    def rerank(self, query, pool):
        return list(pool)

    def _context_payload(self, question, focused, diagnostics):
        return {"status": "retrieved", "parents": [p.metadata["parent_id"] for p in focused],
                "diagnostics": diagnostics}


def book():
    pages = {f"event{index}": f"{HEADER}\nفلان الكبير سار نحو {place} ثم عاد إلى بلده بعد مدة طويلة مع جيشه"
             for index, place in enumerate(PLACES[:6])}
    pages["intro"] = "القسم الأول\nكان مولده في قلعة بعيدة ونشأ في بيت أبيه"  # no name, no header
    pages["other"] = f"{HEADER}\nوصل رسول من بلد آخر"                     # header only
    return FakeRag(pages)


def run(rag, **kwargs):
    import src.retrival.focused_parent as focused
    original = focused._to_parents, focused.select_focused_parents
    focused._to_parents = lambda ranked, parents, max_parents, max_context_chars: [
        parents[c.metadata["parent_id"]] for c in ranked][:max_parents]
    focused.select_focused_parents = lambda ranked, parents, **kw: (parents, [])
    try:
        return entity_focused_retrieval(rag, SUBJECT, **kwargs)
    finally:
        focused._to_parents, focused.select_focused_parents = original


def test_the_book_subject_gets_its_introduction_first():
    rag = book()
    payload = run(rag)
    assert payload["diagnostics"]["book_subject"] is True
    assert payload["parents"][0] == "intro"
    assert "other" not in payload["parents"]  # a header-only page is not about the subject
    assert any("مولده" in query for query in rag.queries)


def test_a_contextual_source_line_on_every_child_is_also_a_header():
    # Recorded index shape: children start with "المصدر: <book title>"; parents do not.
    rag = book()
    for key, child in rag.children.items():
        child.page_content = f"المصدر: {HEADER}\n" + child.page_content.replace(f"{HEADER}\n", "")
    payload = run(rag)
    assert payload["diagnostics"]["named_children"] == 6   # not every child
    assert payload["diagnostics"]["book_subject"] is True
    assert payload["parents"][0] == "intro"


def test_without_book_topic_the_old_behaviour_is_kept():
    rag = book()
    payload = run(rag, book_topic=False)
    assert "intro" not in payload["parents"]
    assert not any("مولده" in query for query in rag.queries)


def test_other_people_get_no_introduction_search():
    rag = book()
    rag.parents["p"] = rag.children["p"] = doc("قال فلان الصغير وفلان الصغير خرج", "p")
    for index, place in enumerate(PLACES[6:9]):
        key = f"s{index}"
        rag.parents[key] = rag.children[key] = doc(f"فلان الصغير سافر إلى {place} وأقام هناك زمنا", key)
    import src.retrival.focused_parent as focused
    original = focused._to_parents, focused.select_focused_parents
    focused._to_parents = lambda ranked, parents, max_parents, max_context_chars: [
        parents[c.metadata["parent_id"]] for c in ranked][:max_parents]
    focused.select_focused_parents = lambda ranked, parents, **kw: (parents, [])
    try:
        entity_focused_retrieval_payload = entity_focused_retrieval(rag, "من هو فلان الصغير؟")
    finally:
        focused._to_parents, focused.select_focused_parents = original
    assert entity_focused_retrieval_payload["diagnostics"]["book_subject"] is False
    assert not any("مولده" in query for query in rag.queries)


def test_environment_switch(monkeypatch):
    monkeypatch.setenv("NATEQ_ENTITY_BOOK_TOPIC", "0")
    assert AgenticConfig().entity_book_topic is False
    monkeypatch.delenv("NATEQ_ENTITY_BOOK_TOPIC")
    assert AgenticConfig().entity_book_topic is True
