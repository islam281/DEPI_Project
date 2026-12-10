"""Independent CLI for the existing NATEQ v15 Agentic graph.

Help and book listing are offline. Asking a lesson question uses the configured
Groq account. This entry leaves run.py and all protected RAG files unchanged.
"""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    """Validate input and reserve stdout for the final text or JSON response.

    Existing dependencies may print during construction, inference or cleanup.
    Route those notices to stderr without changing their implementations.
    """
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="NATEQ v15 Agentic assistant")
    parser.add_argument("--data-dir", type=Path, default=root / "data", help="Existing book catalog folder")
    parser.add_argument("--book", help="Registered book ID; defaults to the catalog selection")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list-books", action="store_true", help="List books without loading models")
    action.add_argument("--question", help="Arabic question for the existing v15 graph")
    parser.add_argument("--json", action="store_true", help="Print the final response as JSON")
    args = parser.parse_args(argv)
    if args.question is not None and not args.question.strip():
        parser.error("--question must not be empty")

    from src.ingestion.book_registry import BookRegistry

    try:
        registry = BookRegistry(args.data_dir)
        selected = registry.get_book(args.book)
    except (KeyError, ValueError, OSError, TypeError):
        print("تعذر قراءة كتالوج الكتب أو العثور على الكتاب المختار.", file=sys.stderr)
        return 2
    if args.list_books:
        books = registry.list_books()
        if args.json:
            print(json.dumps(books, ensure_ascii=False))
        else:
            for book in books:
                marker = " (default)" if book["is_default"] else ""
                print(f"{book['book_id']}: {book['title']}{marker}")
        return 0

    from agentic_eval.runtime import AgenticRuntime, ProviderRateLimitError

    try:
        with redirect_stdout(sys.stderr):
            with AgenticRuntime(
                book_id=selected["book_id"], data_dir=args.data_dir, project_root=root,
            ) as runtime:
                result = runtime.ask(args.question)
    except ProviderRateLimitError:
        print("توقف التشغيل عند حد استخدام المزود؛ لم تُرسل إعادة تلقائية.", file=sys.stderr)
        return 1
    except Exception:
        # Provider errors can carry request details; never print raw exceptions.
        print("تعذر إكمال تشغيل الوكيل. تحقق من إعدادات المشروع والاتصال.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["answer_with_sources"])
    return 0 if result["status"] in {"answered", "partial_answer", "conversational", "out_of_scope"} else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
