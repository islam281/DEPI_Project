"""Detect and cache reading chapters for registered books (no model, no network).

The web app does this on the first "قراءة" request per book; running it ahead of
time avoids the first reader waiting while the PDF layout is read.

Usage:
    python -B scripts/build_chapters.py              # every ready book
    python -B scripts/build_chapters.py --book salah_al_din
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", action="append", help="book_id (repeatable); default: all ready books")
    args = parser.parse_args()

    from src.backend.services.reader_service import ReaderService
    from src.ingestion.book_registry import BookRegistry

    registry = BookRegistry(ROOT / "data")
    reader = ReaderService(lambda: registry)
    books = args.book or [book["book_id"] for book in registry.list_books()]
    for book_id in books:
        started = time.perf_counter()
        result = reader.chapters(book_id)
        print(f"{book_id}: method={result['method']} chapters={len(result['chapters'])} "
              f"({time.perf_counter() - started:.1f}s)")


if __name__ == "__main__":
    main()
