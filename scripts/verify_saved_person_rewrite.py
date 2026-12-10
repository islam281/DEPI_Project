"""New repair experiment on the saved public answer; at most three calls, no new question generation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDER = ROOT / "docs/identity-baseline"
QUESTION = "من هو عمرو بن العاص؟"


def saved_case():
    report = json.loads((FOLDER / "live-result.json").read_text(encoding="utf-8"))
    payload = json.loads((ROOT / "tests/agentic/fixtures/amr_identity_retrieval.json").read_text(encoding="utf-8"))
    if (report["question"] != QUESTION or report["book_id"] != "al_raheeq"
            or report["status"] != "grounding_failed" or report["provider_requests"] != 3):
        raise ValueError("Saved case differs from the reviewed public diagnostic")
    return report, payload


def prepare():
    report, payload = saved_case()
    return {"mode": "saved_answer_repair_preparation", "question": QUESTION,
        "candidate_sha256": hashlib.sha256(report["candidate"].encode()).hexdigest(),
        "source_pages": [s["page_number"] for s in payload["sources"]],
        "previous_question_requests_completed": 1, "maximum_new_provider_requests": 3,
        "new_router_or_initial_generation_calls": 0, "new_provider_requests": 0}


def live_once():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from src.agentic.service import AgentRuntime
    from scripts.verify_identity_description import QuestionBudget
    from scripts.diagnose_grounding import safe_audit
    old, payload = saved_case()
    # One new, separately authorized experiment; never rerun the completed ask.
    with (FOLDER / "saved-rewrite-started.json").open("x", encoding="utf-8") as file:
        json.dump(prepare(), file)
    runtime = AgentRuntime(book_id="al_raheeq", project_root=ROOT)
    context = runtime.namespace
    http = runtime._http
    if http is None:
        runtime.close()
        raise RuntimeError("Cannot enforce request budget")
    budget = QuestionBudget(maximum=3)
    http.event_hooks["request"].append(budget.before)
    http.event_hooks["response"].append(budget.after)
    result = {"mode": "new_repair_experiment_on_saved_answer", "question": QUESTION,
        "new_router_or_initial_generation_calls": 0,
        "prior_citation_ids_and_evidence_mappings_recorded": False}
    try:
        catalogue, _ = context._v15_answer_catalogue(old["candidate"])
        verdicts = old["semantic"]["claim_verdicts"]
        if len(catalogue) != len(verdicts):
            raise ValueError("Recorded span catalogue differs")
        audit = {**old["semantic"], "verification_method": "llm_as_judge_with_deterministic_guards",
            "claims": [{"answer_quote": span["quote"], "verdict": verdict}
                for span, verdict in zip(catalogue.values(), verdicts)]}
        # This is a fresh evaluation of the new repair stage, not a resumed
        # production checkpointer turn. Original citation IDs were not stored;
        # the newly generated candidate must obtain and validate fresh ones.
        state = {"question": QUESTION, "standalone_question": QUESTION, "answer": old["candidate"],
            "sources": payload["sources"], "citations": [], "status": "answered",
            "validation_passed": True, "semantic_passed": False, "quality_passed": False,
            "semantic_audit": audit, "repair_attempts": 0}
        state.update(context.repair_answer_node(state))
        if (state.get("repair_audit") or {}).get("result") == "candidate_generated":
            state.update(context.citation_validation_node(state))
            if state.get("validation_passed"):
                state.update(context.semantic_validation_node(state))
            if state.get("semantic_passed"):
                state.update(context.answer_quality_node(state))
        state.update(context.final_response_node(state))
        quality = state.get("quality_audit") or {}
        result.update(status=state["status"], candidate=state.get("answer"),
            checks={"structural": state.get("validation_passed") is True,
                    "semantic": state.get("semantic_passed") is True,
                    "quality": state.get("quality_passed") is True},
            citations=state.get("citations"), cited_pages=[s.get("page_number") for s in state.get("cited_sources", [])],
            semantic=safe_audit({"semantic_passed": state.get("semantic_passed"), "semantic_audit": state.get("semantic_audit")}),
            quality={key: quality[key] for key in ("verdict", "relevance", "completeness")
                if quality.get(key) in {"adequate", "relevant", "irrelevant", "uncertain", "partial", "complete", "error"}},
            repair_attempts=state.get("repair_attempts"))
    except Exception as error:
        result.update(status="verification_error", error_type=type(error).__name__)
    finally:
        result.update(new_provider_requests=budget.sent, blocked_extra_requests=budget.blocked,
                      provider_http_statuses=budget.statuses)
        http.event_hooks["request"].remove(budget.before)
        http.event_hooks["response"].remove(budget.after)
        runtime.close()
        http.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-once", action="store_true")
    args = parser.parse_args()
    report = live_once() if args.live_once else prepare()
    name = "saved-rewrite-result.json" if args.live_once else "saved-rewrite-prepared.json"
    (FOLDER / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
