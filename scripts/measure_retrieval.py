"""Which pages does retrieval return for each question? (local only, no provider calls)

Runs the agent's own retrieval tool (search_lesson_material: dense + Arabic BM25,
Cross-Encoder rerank, identity fallback) with the question as typed. The live
agent may search a rewritten question instead; that step needs a model and is
not run here. Any attempt to call a chat model raises immediately.

Usage:
    python -B scripts/measure_retrieval.py --label retrieval_baseline
    python -B scripts/measure_retrieval.py --label entity_k5 --mode entity_topic
    python -B scripts/measure_retrieval.py --label entity_k8 --mode entity_topic --final-k 8 --focus-budget 7200

    python -B scripts/measure_retrieval.py --label salah_self --mode entity_topic \
        --book salah_al_din --question "من هو صلاح الدين؟" --subject "صلاح الدين"

--mode baseline turns the server's entity path off (NATEQ_ENTITY_RETRIEVAL=0), so it
measures plain retrieval. --book/--question/--subject run one ad-hoc question instead
of the fixed list and print the first characters of every returned passage.
--mode entity / entity_topic changes only "who is X" questions (agentic_eval.entity_retrieval);
every other question uses the unchanged retrieval tool. --final-k / --focus-budget apply only
to that entity path, inside this script; server settings are never changed.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Pages that answer "who is X" beyond a single fact (checked by hand on 2026-11-25).
QUESTIONS = [
    ("salah_al_din", "من هو العاضد؟", "العاضد", [195, 197]),
    ("salah_al_din", "من هو نور الدين محمود؟", "نور الدين", []),
    ("salah_al_din", "أين ولد صلاح الدين؟", "صلاح الدين", [229]),
    ("salah_al_din", "من هو شاور؟", "شاور", []),
    ("salah_al_din", "كيف أصبح صلاح الدين وزيرا في مصر؟", "صلاح الدين", [195]),
    ("al_raheeq", "من هو عمر بن الخطاب", "عمر بن الخطاب", [98, 101, 102]),
    ("al_raheeq", "من هو عمرو بن العاص", "عمرو بن العاص", [94, 335, 346, 376]),
    ("al_raheeq", "من هو أبو بكر الصديق", "أبو بكر", [70, 160, 442]),
    ("al_raheeq", "ماذا حدث في غزوة بدر؟", "بدر", []),
    ("al_raheeq", "من هو حمزة بن عبد المطلب", "حمزة", []),
]


class NoModel:
    """Stands in for every chat model; retrieval must never call one."""

    def model_copy(self, **kwargs):
        return self

    def with_structured_output(self, *args, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        raise AssertionError("measure_retrieval must not call a chat model")


def book_pages(book: str, term: str) -> list[int]:
    data = json.loads((ROOT / "data" / "books" / book / "extracted.json").read_text(encoding="utf-8"))
    return sorted(row["metadata"]["page_number"] for row in data["pages"]
                  if re.search(re.escape(term), row["page_content"]))


def header_report(rag):
    """Counts and line shapes only; prints at most 40 characters of a repeated line."""
    from collections import Counter
    from agentic_eval.entity_retrieval import _line_key, _book_headers
    for name in ("parents", "children"):
        items = getattr(rag, name, {})
        docs = list(items.values()) if isinstance(items, dict) else list(items)
        with_breaks = sum("\n" in (doc.page_content or "") for doc in docs)
        keys = Counter(key for doc in docs for key in {_line_key(line) for line in
                       (doc.page_content or "").splitlines()} if key and len(key.split()) <= 8)
        pages = {doc.metadata.get("page_number", doc.metadata.get("page")) for doc in docs}
        print(f"  {name}: {len(docs)} docs, {with_breaks} with line breaks, {len(pages)} distinct pages, "
              f"metadata keys {sorted(docs[0].metadata) if docs else []}")
        for key, count in keys.most_common(3):
            print(f"    repeated line ({count}/{len(docs)}): {key[:40]}")
    print(f"  detected running headers: {len(_book_headers(rag))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", choices=["baseline", "entity", "entity_topic"], default="baseline")
    parser.add_argument("--final-k", type=int, default=None)
    parser.add_argument("--focus-budget", type=int, default=None)
    parser.add_argument("--no-book-topic", action="store_true",
                        help="entity modes without the running-header filter and introduction search")
    parser.add_argument("--debug-headers", action="store_true",
                        help="with --question: print how page headers look in the loaded index")
    parser.add_argument("--book")
    parser.add_argument("--question")
    parser.add_argument("--subject")
    args = parser.parse_args()
    if args.mode == "baseline":
        # The server tool itself runs the entity path when this flag is on (the default),
        # which would make "baseline" identical to the entity modes.
        import os
        os.environ["NATEQ_ENTITY_RETRIEVAL"] = "0"
    adhoc = [args.book, args.question, args.subject]
    if any(adhoc) and not all(adhoc):
        parser.error("--book, --question and --subject go together")
    questions = [(args.book, args.question, args.subject, [])] if all(adhoc) else QUESTIONS

    from src.agentic.service import AgentRuntime, _default_manager

    manager = _default_manager(ROOT, None)
    runtimes, rows = {}, []
    try:
        for book, question, subject, important in questions:
            if book not in runtimes:
                runtimes[book] = AgentRuntime(book_id=book, project_root=ROOT, manager=manager,
                                              llm=NoModel(), judge_llm=NoModel())
            context = runtimes[book].namespace
            payload = None
            if args.mode != "baseline":
                from agentic_eval.entity_retrieval import entity_focused_retrieval
                payload = entity_focused_retrieval(
                    context.rag, question, final_k=args.final_k, focus_budget=args.focus_budget,
                    topic_first=args.mode == "entity_topic", book_topic=not args.no_book_topic)
            path = "entity" if payload is not None else "normal"
            if payload is None:
                payload = json.loads(context.search_lesson_material.invoke({"query": question}))
            pages = [source.get("page_number") for source in payload.get("sources", [])]
            mentioned = book_pages(book, subject)
            from agentic_eval.entity_retrieval import mentions, subject_patterns
            from agentic_eval.identity_quote_policy import named_identity_subject
            asked = named_identity_subject(question)
            unrelated = ([source.get("page_number") for source in payload.get("sources", [])
                          if not mentions(subject_patterns(asked), source.get("content") or "")]
                         if asked else [])
            row = {
                "book": book, "question": question, "path": path, "status": payload.get("status"),
                "unrelated_pages": unrelated,
                "pages_returned": pages,
                "important_pages": important,
                "important_found": [p for p in important if p in pages],
                "important_missing": [p for p in important if p not in pages],
                "subject": subject, "pages_mentioning_subject": len(mentioned),
                "identity_fallback_used": bool((payload.get("diagnostics") or {})
                                               .get("agentic_identity_context", {}).get("used")),
                "context_chars": len(payload.get("context") or ""),
                "entity_diagnostics": {name: value for name, value in (payload.get("diagnostics") or {}).items()
                                       if name in {"named_children", "pool", "running_headers",
                                                   "book_subject", "introduction_passages"}},
            }
            rows.append(row)
            print(f'{question} [{path}]: returned {pages} | important missing {row["important_missing"]} '
                  f'| unrelated {unrelated} | subject on {row["pages_mentioning_subject"]} pages')
            if all(adhoc):
                print(f'  entity diagnostics: {row["entity_diagnostics"]}')
                if args.debug_headers:
                    header_report(context.rag)
                for source in payload.get("sources", []):
                    text = " ".join(str(source.get("content") or "").split())
                    print(f'  p.{source.get("page_number")}: {text[:160]}')
    finally:
        for runtime in runtimes.values():
            runtime.close()
    settings = asdict(manager.get_rag(questions[0][0]).settings) if hasattr(
        manager.get_rag(questions[0][0]), "settings") else {}
    out = ROOT / "docs" / "retrieval-measure" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode, "book_topic": not args.no_book_topic, "final_k_override": args.final_k, "focus_budget_override": args.focus_budget,
        "retrieval_settings": {key: settings.get(key) for key in (
            "dense_k", "arabic_quota", "final_k", "retrieval_weight", "ce_weight",
            "max_parent_context_chars", "focus_budget_chars")},
        "results": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()
