"""Offline preparation by default; one isolated public-book question with --live-once."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
QUESTION = "من هو عمرو بن العاص؟"
FOLDER = ROOT / "docs/identity-baseline"


def prepare():
    from src.agentic.config import AgenticConfig
    payload = json.loads((ROOT / "tests/agentic/fixtures/amr_identity_retrieval.json").read_text(encoding="utf-8"))
    return {"mode": "offline_preparation", "question": QUESTION, "book_id": "al_raheeq",
        "source_pages": [s["page_number"] for s in payload["sources"]],
        "context_sha256": hashlib.sha256(payload["context"].encode()).hexdigest(),
        "identity_quote_confinement": AgenticConfig().identity_quote_confinement,
        "provider_requests": 0, "maximum_provider_requests_with_live_flag": 6}


def live_once():
    # Resolve model weights from the existing cache only. The sole external
    # destination permitted by the budget hook is the configured Groq endpoint.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from src.agentic.service import AgentRuntime
    from src.generation.prompt import get_rag_system_instructions
    from scripts.diagnose_grounding import safe_audit
    from scripts.verify_identity_description import QuestionBudget

    budget = QuestionBudget(maximum=6)
    runtime = AgentRuntime(book_id="al_raheeq", project_root=ROOT)
    context = runtime.namespace
    http = runtime._http
    if http is None:
        runtime.close()
        raise RuntimeError("Cannot enforce request budget")
    assert not runtime.config.identity_quote_confinement
    assert context.GENERATION_PROMPT == get_rag_system_instructions()
    http.event_hooks["request"].append(budget.before)
    http.event_hooks["response"].append(budget.after)
    report = {"mode": "one_isolated_live_question", "question": QUESTION, "book_id": "al_raheeq",
              "same_rag_generation_instructions": True, "identity_quote_confinement": False}
    try:
        response = runtime.ask(QUESTION, session_id="plain-person-verification")
        values = context.graph.get_state({"configurable": {
            "thread_id": f"{runtime._thread_prefix}:plain-person-verification"}}).values
        quality = values.get("quality_audit") or {}
        report.update(status=response["status"], checks=response["checks"],
            candidate=values.get("answer"), citations=response["citations"],
            source_pages=[s.get("page_number") for s in values.get("sources", [])],
            cited_pages=[s.get("page_number") for s in response["cited_sources"]],
            semantic=safe_audit({"semantic_passed": values.get("semantic_passed"),
                                 "semantic_audit": values.get("semantic_audit")}),
            quality={key: quality[key] for key in ("verdict", "relevance", "completeness")
                if quality.get(key) in {"adequate", "relevant", "irrelevant", "uncertain", "partial", "complete", "error"}},
            repair_attempts=values.get("repair_attempts", 0),
            nodes=[item["node"] for item in values.get("node_metrics", [])])
    except Exception as error:
        report.update(status="verification_error", error_type=type(error).__name__)
        if getattr(error, "scope", None) in {"minute", "daily", "unknown"}:
            report["rate_limit_scope"] = error.scope
    finally:
        report.update(provider_requests=budget.sent, blocked_extra_requests=budget.blocked,
                      provider_http_statuses=budget.statuses)
        http.event_hooks["request"].remove(budget.before)
        http.event_hooks["response"].remove(budget.after)
        runtime.close()
        http.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-once", action="store_true")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    prepared = prepare()
    (FOLDER / "prepared.json").write_text(json.dumps(prepared, ensure_ascii=False, indent=2), encoding="utf-8")
    report = live_once() if args.live_once else prepared
    if args.live_once:
        (FOLDER / "live-result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
