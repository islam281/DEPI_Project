"""Compare answer generation models on the same real questions (live, opt-in).

Runs every question through the full agent twice, each in a fresh session:
  A) generation on the server's default model (from .env), judge = --judge
  B) generation on --model, judge = --judge
--judge defaults to --model. Token usage per question is recorded (counts only).
Book text goes to Groq and OpenAI exactly as in normal use. Keys are read from
the private .env and never written. Results stay local in docs/generation-compare/.

Usage:
    python -B scripts/compare_generation.py --label terra_vs_gptoss
    python -B scripts/compare_generation.py --label x --only A --repeat 2
    python -B scripts/compare_generation.py --label terra_vs_luna --model gpt-6-luna --judge gpt-6-luna
    python -B scripts/compare_generation.py --label terra_vs_haiku --set all \
        --provider anthropic --model claude-haiku-5-5 --judge gpt-6-luna
--provider chooses arm B's generation provider; the judge is always an OpenAI model.
"""
from __future__ import annotations

import argparse
import json
import os
import logging
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import monotonic, sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUESTIONS = [
    ("salah_al_din", "من هو العاضد؟"),
    ("salah_al_din", "من هو نور الدين محمود؟"),
    ("salah_al_din", "أين ولد صلاح الدين؟"),
    ("salah_al_din", "من هو شاور؟"),
    ("salah_al_din", "كيف أصبح صلاح الدين وزيرا في مصر؟"),
    ("al_raheeq", "من هو عمر بن الخطاب"),
    ("al_raheeq", "من هو عمرو بن العاص"),
    ("al_raheeq", "من هو أبو بكر الصديق"),
    ("al_raheeq", "ماذا حدث في غزوة بدر؟"),
    ("al_raheeq", "من هو حمزة بن عبد المطلب"),
]

# Non-identity questions (why / how / when / what happened), for a mixed set.
OTHER_QUESTIONS = [
    ("salah_al_din", "ماذا حدث في معركة حطين؟"),
    ("salah_al_din", "لماذا سقطت الدولة الفاطمية؟"),
    ("salah_al_din", "ماذا فعل صلاح الدين بعد وفاة نور الدين؟"),
    ("al_raheeq", "لماذا هاجر المسلمون إلى الحبشة؟"),
    ("al_raheeq", "متى كانت غزوة أحد؟"),
    ("al_raheeq", "ماذا حدث في غزوة الخندق؟"),
    ("al_raheeq", "لماذا خرج المسلمون إلى بدر؟"),
]
QUESTION_SETS = {"identity": QUESTIONS, "other": OTHER_QUESTIONS,
                 "all": QUESTIONS + OTHER_QUESTIONS}


def rounds(context, config):
    """Answers the validator saw, with the safe rejection codes (oldest first)."""
    from agentic_eval.generic_claim_guards import rejection_categories
    seen, out = None, []
    for snapshot in reversed(list(context.graph.get_state_history(config))):
        values = snapshot.values or {}
        audit = values.get("semantic_audit")
        if audit and audit != seen:
            seen = audit
            out.append({"answer": values.get("answer"), "rejected_by": rejection_categories(audit)})
    return out


class _UsageCapture(logging.Handler):
    """Keep integer token counts per model from agent_token_usage records (no text)."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.last = {}

    def emit(self, record):
        if record.msg.startswith("agent_token_usage") and len(record.args) == 10:
            model = str(record.args[3])
            counts = self.last.setdefault(model, dict.fromkeys(
                ("calls", "input", "cached", "output", "reasoning"), 0))
            for name, value in zip(("calls", "input", "cached", "output", "reasoning"),
                                   (record.args[4],) + record.args[6:]):
                counts[name] += value


USAGE = _UsageCapture()
logging.getLogger("src.agentic.token_usage").addHandler(USAGE)


def run_one(runtime, question):
    session = uuid4().hex
    USAGE.last = {}
    started = monotonic()
    try:
        result = runtime.ask(question, session_id=session)
        error = None
    except Exception as exc:  # Category only; provider bodies are never stored.
        result, error = {}, type(exc).__name__
    seconds = round(monotonic() - started, 1)
    context = runtime.namespace
    config = {"configurable": {"thread_id": f"{runtime._thread_prefix}:{session}"}}
    history = list(context.graph.get_state_history(config))
    final = history[0].values if history else {}
    return {
        "status": result.get("status"), "error": error, "seconds": seconds,
        "answer": result.get("answer"),
        # Cited sources of the shown answer.
        "pages": sorted({s.get("page_number") for s in (result.get("cited_sources") or result.get("sources") or [])
                         if isinstance(s, dict) and s.get("page_number") is not None}),
        "semantic_rounds": rounds(context, config),
        "repair_mode": (final.get("repair_audit") or {}).get("mode"),
        "quality": final.get("quality_verdict"),
        "tokens": dict(USAGE.last),
    }


def _sum_tokens(rows):
    """Total token counts per model over all rows of one arm."""
    total = {}
    for row in rows:
        for model, counts in (row["tokens"] or {}).items():
            into = total.setdefault(model, dict.fromkeys(counts, 0))
            for name, value in counts.items():
                into[name] += value
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", default="gpt-6.1-terra", help="generation model for arm B")
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic"],
                        help="provider of the arm B generation model (default: openai)")
    parser.add_argument("--judge", help="OpenAI judge model for both arms (default: --model)")
    parser.add_argument("--only", choices=["A", "B"], help="Run one arm only")
    parser.add_argument("--set", default="identity", choices=sorted(QUESTION_SETS),
                        help="question set (default: identity)")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 4))
    parser.add_argument("--pause", type=float, default=2.0)
    args = parser.parse_args()
    # Measure real generation: never read or fill the server's accepted-answer cache.
    os.environ["NATEQ_ANSWER_CACHE"] = "0"

    from scripts.judge_factories import claude as claude_model, openai as openai_model
    from src.agentic.service import AgentRuntime, _default_manager

    if args.provider != "openai" and not args.judge:
        parser.error("--judge is required when --provider is not openai")
    judge_model = args.judge or args.model
    judge = openai_model(judge_model)
    writer = claude_model if args.provider == "anthropic" else openai_model
    arms = {"A": {"generation": "server default (.env)", "llm": None},
            "B": {"generation": f"{args.provider}:{args.model}", "llm": writer(args.model)}}
    report = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "judge_model": judge_model, "question_set": args.set, "arms": {}}
    runtimes = {}
    manager = _default_manager(ROOT, None)  # One catalogue and one set of local models for both arms.
    try:
        for arm, spec in arms.items():
            if args.only and arm != args.only:
                continue
            rows = []
            for book, question in QUESTION_SETS[args.set]:
                key = (arm, book)
                if key not in runtimes:
                    runtimes[key] = AgentRuntime(book_id=book, project_root=ROOT, manager=manager,
                                                 llm=spec["llm"], judge_llm=judge)
                for attempt in range(args.repeat):
                    row = {"book": book, "question": question, "attempt": attempt + 1,
                           **run_one(runtimes[key], question)}
                    rows.append(row)
                    print(arm, book, question, "->", row["status"] or row["error"],
                          [r["rejected_by"] for r in row["semantic_rounds"]], f'{row["seconds"]}s')
                    sleep(args.pause)
            shown = [r for r in rows if r["status"] in ("answered", "partial_answer")]
            report["arms"][arm] = {
                "generation": spec["generation"], "results": rows,
                "summary": {"questions": len(rows),
                            "answered": sum(r["status"] == "answered" for r in rows),
                            "partial": sum(r["status"] == "partial_answer" for r in rows),
                            "withheld_or_error": len(rows) - len(shown),
                            "first_answer_rejected": sum(bool(r["semantic_rounds"]) and
                                r["semantic_rounds"][0]["rejected_by"] != ["accepted"] for r in rows),
                            "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
                            "tokens": _sum_tokens(rows)}}
            print(arm, report["arms"][arm]["summary"])
    finally:
        for runtime in runtimes.values():
            runtime.close()
    out = ROOT / "docs" / "generation-compare" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()
