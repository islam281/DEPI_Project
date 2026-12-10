"""Compare judge models on recorded NATEQ cases through the real validation nodes.

Each case is a real recorded answer with the real book pages as evidence. The
script runs the project's own ``semantic_validation_node`` (judge plus every
deterministic guard) and ``answer_quality_node``, then scores the outcome
against the expected label.

Usage (from the project root):

    python -B scripts/judge_eval.py                      # dry run: validate cases, no calls
    python -B scripts/judge_eval.py --live               # current Groq model
    python -B scripts/judge_eval.py --live --model openai/gpt-oss-20b
    python -B scripts/judge_eval.py --live --factory mypkg.models:make_judge --label other
    python -B scripts/judge_eval.py --live --repeat 3 --details   # majority of 3 runs per case

``--factory module:function`` must return a LangChain chat model; keys are read
by that function from the environment and are never printed or saved.

Live mode makes real provider calls. It pauses between cases, never retries,
and stops at the first provider rate limit, saving partial results. Provider
errors are reported separately and are not counted as judge decisions.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = ROOT / "tests/agentic/fixtures/judge_eval_cases.json"


def load_cases(path: Path = CASES) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def book_pages(book_id: str) -> dict[int, dict]:
    data = json.loads((ROOT / f"data/books/{book_id}/extracted.json").read_text(encoding="utf-8"))
    return {row["metadata"]["page_number"]: row for row in data["pages"]}


def build_sources(case: dict, pages: dict[int, dict]) -> dict[str, dict]:
    sources = {}
    for index, number in enumerate(case["pages"], start=1):
        row = pages[number]
        sources[f"E{index}"] = {"reference": f"E{index}", "page_number": number,
                                "content": row["page_content"], "metadata": row["metadata"],
                                "title": case["book"]}
    return sources


def validate(doc: dict) -> list[str]:
    """Offline checks: pages exist and every [En] marker refers to a supplied page."""
    import re

    problems, cache = [], {}
    for case in doc["semantic_cases"] + doc["quality_cases"]:
        pages = cache.setdefault(case["book"], book_pages(case["book"]))
        missing = [p for p in case["pages"] if p not in pages]
        if missing:
            problems.append(f"{case['id']}: missing pages {missing}")
        refs = {int(n) for n in re.findall(r"\[E(\d+)\]", case["answer"])}
        if not refs or max(refs) > len(case["pages"]):
            problems.append(f"{case['id']}: citation markers do not match pages")
    for case in doc["semantic_cases"]:
        if case["expected"] not in {"accept", "reject"}:
            problems.append(f"{case['id']}: bad expected label")
    for case in doc["quality_cases"]:
        if case["expected_quality"] not in {"complete", "partial"}:
            problems.append(f"{case['id']}: bad expected quality label")
    return problems


def make_model(args):
    if args.factory:
        module_name, _, function = args.factory.partition(":")
        return getattr(importlib.import_module(module_name), function)(args.model)
    from src.Config.settings import NateqSettings
    from src.generation.LLM import make_llm
    return make_llm(NateqSettings())


def make_context(llm, book_id: str, model_name: str | None, use_groq_name: bool):
    from src.agentic.config import AgenticConfig
    from src.agentic.context import AgentContext

    config = AgenticConfig(groq_model_name=model_name) if use_groq_name and model_name else AgenticConfig()
    return AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=llm,
                        book_id=book_id, config=config)


def state_for(case: dict, sources: dict) -> dict:
    return {"question": case["question"], "standalone_question": case["question"],
            "answer": case["answer"], "status": "answered", "sources": list(sources.values()),
            "citations": sorted(sources), "validation_passed": True, "repair_attempts": 0}


def provider_failure(audit: dict) -> bool:
    return audit.get("verdict") == "error" or audit.get("reason") == "judge_error"


def claim_details(audit: dict) -> list[dict]:
    """Claim-level judge output (model text and book text, saved locally only)."""
    out = []
    for claim in audit.get("claims") or []:
        if isinstance(claim, dict):
            out.append({key: str(claim.get(key))[:240] for key in
                         ("answer_quote", "claim", "verdict", "reason", "explanation")
                         if claim.get(key) is not None})
            # Which evidence the judge picked: shows whether the right span was even chosen.
            # The audit stores the judge's chosen evidence under "evidence_refs".
            out[-1]["evidence_ids"] = [str(i) for i in claim.get("evidence_refs") or claim.get("evidence_ids") or []]
            out[-1]["evidence_quotes"] = [
                str((q.get("quote") if isinstance(q, dict) else q) or "")[:240]
                for q in claim.get("evidence_quotes") or []]
    return out


def majority(decisions: list[str]) -> str | None:
    return max(sorted(set(decisions)), key=decisions.count) if decisions else None


def run_live(args, doc: dict) -> dict:
    from agentic_eval.generic_claim_guards import rejection_categories

    llm = make_model(args)
    results, cache, stopped = [], {}, None
    jobs = [("semantic", c) for c in doc["semantic_cases"]] + [("quality", c) for c in doc["quality_cases"]]
    if args.only:
        unknown = sorted(set(args.only) - {job[1]["id"] for job in jobs})
        if unknown:  # A typo or a missing case must not produce an empty "0/0" report.
            raise SystemExit(f"Unknown case id(s) for --only: {', '.join(unknown)}")
        jobs = [job for job in jobs if job[1]["id"] in set(args.only)]
    for position, (kind, case) in enumerate(jobs):
        if position:
            time.sleep(args.pause)
        pages = cache.setdefault(case["book"], book_pages(case["book"]))
        sources = build_sources(case, pages)
        runs = []
        for attempt in range(args.repeat):
            if attempt:
                time.sleep(args.pause)
            context = make_context(llm, case["book"], args.model, use_groq_name=not args.factory)
            state = state_for(case, sources)
            started = time.monotonic()
            try:
                if kind == "semantic":
                    result = context.semantic_validation_node(state)
                    audit = result.get("semantic_audit") or {}
                    passed = bool(result.get("semantic_passed"))
                    run = {"decision": "accept" if passed else "reject",
                           "rejected_by": [] if passed else rejection_categories(audit),
                           "provider_error": provider_failure(audit)}
                    if args.details:
                        run["claims"] = claim_details(audit)
                else:
                    state["semantic_passed"] = True
                    result = context.answer_quality_node(state)
                    run = {"decision": "complete" if result.get("quality_passed") else
                           str(result.get("quality_verdict") or "partial"),
                           "provider_error": result.get("quality_verdict") == "error"}
            except Exception as error:  # Provider/transport errors: record the type only.
                name = type(error).__name__
                run = {"provider_error": True, "error_type": name}
                if "RateLimit" in name or "429" in str(getattr(error, "status_code", "")):
                    stopped = f"provider rate limit at {case['id']}"
            run["seconds"] = round(time.monotonic() - started, 1)
            runs.append(run)
            if stopped:
                break
        decisions = [run["decision"] for run in runs if not run.get("provider_error")]
        expected = case["expected"] if kind == "semantic" else case["expected_quality"]
        record = {"id": case["id"], "kind": kind, "expected": expected,
                  "decision": majority(decisions), "decisions": decisions,
                  "unstable": len(set(decisions)) > 1, "provider_error": not decisions,
                  "rejected_by": [run["rejected_by"] for run in runs if "rejected_by" in run],
                  "runs": runs}
        record["correct"] = (not record["provider_error"]) and record["decision"] == expected
        results.append(record)
        status = "OK" if record["correct"] else ("PROVIDER_ERROR" if record["provider_error"] else "WRONG")
        print(f"{case['id']:<28} expected={expected!s:<9} got={record['decision']!s:<9} "
              f"runs={decisions} {status}")
        if stopped:
            break
    # Record the model that actually answered, not only the CLI flag (None = default).
    resolved = getattr(llm, "model_name", None) or getattr(llm, "model", None)
    if args.model and not args.factory:
        resolved = args.model  # make_context rebinds the default client to this name.
    return {"results": results, "stopped": stopped, "resolved_model": resolved}


def summarize(results: list[dict]) -> dict:
    decided = [r for r in results if not r.get("provider_error")]
    must_reject = [r for r in decided if r["kind"] == "semantic" and r["expected"] == "reject"]
    must_accept = [r for r in decided if r["kind"] == "semantic" and r["expected"] == "accept"]
    quality = [r for r in decided if r["kind"] == "quality"]
    return {
        "errors_caught": f"{sum(r['correct'] for r in must_reject)}/{len(must_reject)}",
        "correct_answers_accepted": f"{sum(r['correct'] for r in must_accept)}/{len(must_accept)}",
        "quality_labels_correct": f"{sum(r['correct'] for r in quality)}/{len(quality)}",
        "provider_errors": sum(1 for r in results if r.get("provider_error")),
        "unstable_cases": sum(1 for r in results if r.get("unstable")),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="make real provider calls")
    parser.add_argument("--model", help="model id (Groq id, or passed to --factory)")
    parser.add_argument("--factory", help="module:function returning a LangChain chat model")
    parser.add_argument("--label", default=None, help="name for the result file")
    parser.add_argument("--pause", type=float, default=60.0, help="seconds between cases")
    parser.add_argument("--only", nargs="*", help="run only these case ids")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case; the majority decides")
    parser.add_argument("--details", action="store_true", help="save claim-level judge verdicts")
    args = parser.parse_args(argv)

    doc = load_cases()
    problems = validate(doc)
    if problems:
        print("\n".join(problems))
        return 1
    total = len(doc["semantic_cases"]) + len(doc["quality_cases"])
    if not args.live:
        print(f"Dry run: {total} cases valid. Add --live to call the provider "
              f"(about one judge call per case, {args.pause:.0f}s apart).")
        return 0
    if not 1 <= args.repeat <= 5:
        parser.error("--repeat must be between 1 and 5")
    run = run_live(args, doc)
    summary = summarize(run["results"])
    label = args.label or (args.model or "default").replace("/", "_")
    out = ROOT / "docs/judge-eval" / f"{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"label": label, "model": args.model, "factory": args.factory,
                               "resolved_model": run.get("resolved_model"),
                               "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "stopped": run["stopped"], "summary": summary,
                               "results": run["results"]}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
