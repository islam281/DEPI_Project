"""Prepare the actual accepted core locally; --live-once permits two verification calls only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDER = ROOT / "docs/identity-baseline"


def prepared_case():
    from agentic_eval.accepted_identity_core import accepted_identity_core
    from src.agentic.context import AgentContext
    from scripts.diagnose_grounding import OfflineModel
    old = json.loads((FOLDER / "live-result.json").read_text(encoding="utf-8"))
    payload = json.loads((ROOT / "tests/agentic/fixtures/amr_identity_retrieval.json").read_text(encoding="utf-8"))
    if old["question"] != "من هو عمرو بن العاص؟" or old["book_id"] != "al_raheeq":
        raise ValueError("Unexpected saved case")
    context = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=OfflineModel(), book_id="al_raheeq")
    catalogue, _ = context._v15_answer_catalogue(old["candidate"])
    verdicts = old["semantic"]["claim_verdicts"]
    if len(catalogue) != len(verdicts):
        raise ValueError("Saved review differs from the span catalogue")
    claims = [{"answer_quote": part["quote"], "verdict": verdict}
              for part, verdict in zip(catalogue.values(), verdicts)]
    candidate = accepted_identity_core(old["question"], old["candidate"], catalogue, claims)
    if candidate is None:
        raise ValueError("No accepted core")
    # E1 is a fresh source choice from native retrieval for this experiment,
    # not a reconstructed original judge mapping. Both gates review it anew.
    report = {"question": old["question"], "candidate": candidate, "fresh_citations": ["E1"],
              "new_generation_calls": 0, "maximum_new_provider_requests": 2,
              "source_mapping": "fresh_source_choice_not_original_judge_mapping"}
    return report, payload


def live_once(semantic_only=False):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from src.agentic.service import AgentRuntime
    from scripts.verify_identity_description import QuestionBudget
    from scripts.diagnose_grounding import safe_audit
    prepared, payload = prepared_case()
    if semantic_only:
        prior = json.loads((FOLDER / "saved-rewrite-result.json").read_text(encoding="utf-8"))
        if prior.get("question") != prepared["question"] or prior.get("new_provider_requests") != 2:
            raise ValueError("The approved three-call experiment has no verified remaining call")
    started_name = "accepted-core-semantic-started.json" if semantic_only else "accepted-core-started.json"
    with (FOLDER / started_name).open("x", encoding="utf-8") as file:
        json.dump(prepared, file, ensure_ascii=False)
    runtime = AgentRuntime(book_id="al_raheeq", project_root=ROOT)
    context = runtime.namespace
    http = runtime._http
    if http is None:
        runtime.close()
        raise RuntimeError("Cannot enforce request budget")
    budget = QuestionBudget(maximum=1 if semantic_only else 2)
    http.event_hooks["request"].append(budget.before)
    http.event_hooks["response"].append(budget.after)
    report = {**prepared, "mode": "remaining_approved_semantic_check" if semantic_only else "fresh_semantic_and_quality_review_of_accepted_core"}
    if semantic_only:
        report.update(maximum_new_provider_requests=1, prior_experiment_provider_requests=2,
                      authorized_experiment_total_limit=3)
    try:
        state = {"question": prepared["question"], "standalone_question": prepared["question"],
            "answer": prepared["candidate"], "sources": payload["sources"],
            "citations": prepared["fresh_citations"], "status": "answered", "repair_attempts": 1,
            "repair_audit": {"result": "candidate_generated", "question_relevance_passed": True,
                             "mode": "accepted_identity_core_once", "llm_generation_calls": 0},
            "semantic_passed": False, "quality_passed": False}
        state.update(context.citation_validation_node(state))
        if state.get("validation_passed"):
            state.update(context.semantic_validation_node(state))
        if state.get("semantic_passed") and not semantic_only:
            state.update(context.answer_quality_node(state))
        if not semantic_only:
            state.update(context.final_response_node(state))
        else:
            state["status"] = "semantic_passed_quality_pending" if state.get("semantic_passed") else "semantic_failed"
        quality = state.get("quality_audit") or {}
        report.update(status=state["status"],
            checks={"structural": state.get("validation_passed") is True,
                    "semantic": state.get("semantic_passed") is True,
                    "quality": state.get("quality_passed") is True},
            citations=state.get("citations"), cited_pages=[s.get("page_number") for s in state.get("cited_sources", [])],
            semantic=safe_audit({"semantic_passed": state.get("semantic_passed"), "semantic_audit": state.get("semantic_audit")}),
            quality={key: quality[key] for key in ("verdict", "relevance", "completeness")
                     if quality.get(key) in {"adequate", "relevant", "irrelevant", "uncertain", "partial", "complete", "error"}})
    except Exception as error:
        report.update(status="verification_error", error_type=type(error).__name__)
    finally:
        report.update(new_provider_requests=budget.sent, blocked_extra_requests=budget.blocked,
                      provider_http_statuses=budget.statuses)
        http.event_hooks["request"].remove(budget.before)
        http.event_hooks["response"].remove(budget.after)
        runtime.close()
        http.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-once", action="store_true")
    parser.add_argument("--remaining-semantic-only", action="store_true")
    args = parser.parse_args()
    prepared, _ = prepared_case()
    report = live_once(args.remaining_semantic_only) if args.live_once else {**prepared, "mode": "offline_preparation", "new_provider_requests": 0}
    name = ("accepted-core-semantic-result.json" if args.remaining_semantic_only else "accepted-core-result.json") if args.live_once else "accepted-core-prepared.json"
    (FOLDER / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
