"""Run ONE question through the real agent and save why its first answer was rejected.

Live by design: one full question costs about 4-7 provider requests (router,
rewrite, generation, judge, quality, possible repair). The model's rejected
answer and the guard problems are written to a LOCAL file only
(docs/debug/rejected_answer.json); nothing is printed to the console except
category codes. Credentials and raw provider errors are never written.

Usage:
    python -B scripts/debug_rejected_answer.py --book salah_al_din --question "من هو العاضد؟"
    python -B scripts/debug_rejected_answer.py --book salah_al_din --question "من هو شاور؟" \
        --model gpt-6-luna --output docs/debug/shawar_luna.json
--model makes an OpenAI model write the answer; the judge still comes from .env.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Audit keys that describe WHY an answer was rejected (no provider bodies).
AUDIT_KEYS = ("reason", "verdict", "judge_verdict", "calendar_label_problems",
              "generic_claim_problems", "quote_anchor_problems", "actor_recipient_problems",
              "source_scope_problem", "claims")
REPAIR_KEYS = ("mode", "result", "initial_answer", "revised_answer", "attempts")


def pick(mapping, keys):
    mapping = mapping or {}
    return {key: mapping[key] for key in keys if key in mapping}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", help="OpenAI generation model (default: the server's .env model)")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/debug/rejected_answer.json")
    args = parser.parse_args()

    from src.agentic.service import AgentRuntime
    from agentic_eval.generic_claim_guards import rejection_categories

    session = uuid4().hex
    models = {}
    if args.model:
        from scripts.judge_factories import openai as openai_model
        from src.generation.LLM import make_judge_llm
        # An injected model skips the .env judge lookup, so pass the judge explicitly.
        models = {"llm": openai_model(args.model), "judge_llm": make_judge_llm()}
    with AgentRuntime(book_id=args.book, project_root=ROOT, **models) as runtime:
        result = runtime.ask(args.question, session_id=session)
        context = runtime.namespace
        config = {"configurable": {"thread_id": f"{runtime._thread_prefix}:{session}"}}
        # Walk the checkpoint history: the first semantic audit is the one that rejected.
        history = list(context.graph.get_state_history(config))
        audits = []
        for snapshot in reversed(history):
            values = snapshot.values or {}
            audit = values.get("semantic_audit")
            if audit and (not audits or audits[-1]["audit"] != audit):
                audits.append({"answer": values.get("answer"), "audit": audit})
        final_state = history[0].values if history else {}

    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "book": args.book, "question": args.question, "generation_model": (getattr(context.llm, "model_name", None)
                             or getattr(context.llm, "model", None) or args.model or ".env"),
        "judge_model": (getattr(getattr(context, "judge_llm", None), "model_name", None)
                        or getattr(getattr(context, "judge_llm", None), "model", None)),
        "final_status": result.get("status"), "final_answer": result.get("answer"),
        "semantic_rounds": [{"answer": item["answer"],
                             "rejected_by": rejection_categories(item["audit"]),
                             "audit": pick(item["audit"], AUDIT_KEYS)} for item in audits],
        "repair": pick(final_state.get("repair_audit"), REPAIR_KEYS),
        "quality_verdict": final_state.get("quality_verdict"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")
    print("status:", report["final_status"])
    print("rounds:", [r["rejected_by"] for r in report["semantic_rounds"]])
    print("saved:", args.output)


if __name__ == "__main__":
    main()
