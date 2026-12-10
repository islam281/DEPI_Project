"""Measure chapter-scoped retrieval against whole-book retrieval (retrieval only).

No answer model and no judge are called: this loads the local embedding and
reranker models and reads the existing indexes, so it costs nothing. For each
case it prints the pages each mode retrieved, whether every scoped page lies
inside the chapter, and whether the index-side page filter worked.

Usage:
    python -B scripts/measure_chapter_scope.py
    python -B scripts/measure_chapter_scope.py --output docs/retrieval-measure/chapter_scope.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# (book, words that identify the chapter title, question, words expected in a retrieved page)
CASES = [
    ("salah_al_din", "كرمه", "كم ترك في خزانته من الفضة والذهب عند موته؟", "سبعة وأربعون"),
    ("salah_al_din", "شجاعته", "ماذا روي في فضل الشجاعة؟", "الشجاعة"),
    ("book_d2136451", "حليمة", "ماذا رأت حليمة من الخير؟", "حليمة"),
    ("al_raheeq", "بدر الكبرى", "كم كان عدد المسلمين؟", "بدر"),
    ("al_raheeq", "الإسراء", "إلى أين أسري برسول الله؟", "المقدس"),
]


def chapter_for(reader, book, words):
    from src.ingestion.chapters import normalize
    # Titles keep the book's tatweel and diacritics ("الإســراء"); compare letters only.
    for item in reader.chapters(book)["chapters"]:
        if normalize(words) in normalize(item["title"]):
            return reader.chapter_scope(book, item["index"])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/retrieval-measure/chapter_scope.json")
    args = parser.parse_args()

    from src.application.book_manager import BookManager
    from src.backend.services.reader_service import ReaderService

    manager = BookManager(data_dir=ROOT / "data")
    reader = ReaderService(lambda: manager.registry)
    rows = []
    for book, words, question, expected in CASES:
        try:
            scope = chapter_for(reader, book, words)
        except Exception as error:  # noqa: BLE001
            rows.append({"book": book, "chapter": words, "error": type(error).__name__})
            continue
        if scope is None:
            rows.append({"book": book, "chapter": words, "error": "chapter_not_found"})
            continue
        pages = (scope["start_page"], scope["end_page"])
        rag = manager.get_rag(book)
        whole = rag.retrieve_context(question)
        scoped = rag.retrieve_context(question, pages=pages)
        try:
            dense = rag.vector_store.similarity_search(question, k=5, filter={"$and": [
                {"page_number": {"$gte": pages[0]}}, {"page_number": {"$lte": pages[1]}}]})
            dense_filter = {"ok": True, "results": len(dense),
                            "inside": all(pages[0] <= doc.metadata.get("page_number", 0) <= pages[1] for doc in dense)}
        except Exception as error:  # noqa: BLE001
            dense_filter = {"ok": False, "error_type": type(error).__name__}
        page_list = lambda result: [source["page_number"] for source in result["sources"]]  # noqa: E731
        found = lambda result: any(expected in source["content"] for source in result["sources"])  # noqa: E731
        row = {
            "book": book, "chapter": scope["title"], "pages": list(pages), "question": question,
            "whole_book_pages": page_list(whole), "whole_book_has_expected": found(whole),
            "chapter_pages": page_list(scoped), "chapter_has_expected": found(scoped),
            "chapter_all_inside": all(pages[0] <= page <= pages[1] for page in page_list(scoped)),
            "chapter_status": scoped["status"], "dense_filter": dense_filter,
        }
        rows.append(row)
        print(f"{book} | {scope['title'][:40]} p{pages[0]}-{pages[1]}")
        print(f"  whole book: {row['whole_book_pages']} expected={row['whole_book_has_expected']}")
        print(f"  chapter:    {row['chapter_pages']} expected={row['chapter_has_expected']} "
              f"inside={row['chapter_all_inside']} dense_filter={dense_filter}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", args.output)


if __name__ == "__main__":
    main()
