"""One quality-only request for the exact candidate whose fresh semantic check passed."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDER = ROOT / "docs/identity-baseline"


def prepared_case():
    from scripts.verify_accepted_person_core import prepared_case as core_case
    core, payload = core_case()
    semantic = json.loads((FOLDER / "accepted-core-semantic-result.json").read_text(encoding="utf-8"))
    original = json.loads((FOLDER / "prepared.json").read_text(encoding="utf-8"))
    context_sha = hashlib.sha256(payload["context"].encode()).hexdigest()
    if (semantic.get("status") != "semantic_passed_quality_pending"
            or semantic.get("candidate") != core["candidate"]
            or semantic.get("question") != core["question"]
            or semantic.get("citations") != core["fresh_citations"]
            or semantic.get("checks", {}).get("semantic") is not True
            or semantic.get("checks", {}).get("structural") is not True
            or original.get("context_sha256") != context_sha):
        raise ValueError("Candidate or sources differ from the verified semantic input")
    return {"question": core["question"], "candidate": core["candidate"],
        "citations": core["fresh_citations"], "source_context_sha256": context_sha,
        "candidate_sha256": hashlib.sha256(core["candidate"].encode()).hexdigest(),
        "semantic_already_verified": True, "maximum_new_provider_requests": 1,
        "new_generation_or_semantic_calls": 0}, payload, semantic


def live_once():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from src.agentic.service import AgentRuntime
    from scripts.verify_identity_description import QuestionBudget
    prepared, payload, semantic = prepared_case()
    with (FOLDER / "accepted-core-quality-started.json").open("x", encoding="utf-8") as file:
        json.dump(prepared, file, ensure_ascii=False)
    runtime = AgentRuntime(book_id="al_raheeq", project_root=ROOT)
    context = runtime.namespace
    http = runtime._http
    if http is None:
        runtime.close()
        raise RuntimeError("Cannot enforce request budget")
    budget = QuestionBudget(maximum=1)
    http.event_hooks["request"].append(budget.before)
    http.event_hooks["response"].append(budget.after)
    report = {**prepared, "mode": "quality_only_on_semantically_verified_core"}
    try:
        state = {"question": prepared["question"], "standalone_question": prepared["question"],
            "answer": prepared["candidate"], "citations": prepared["citations"], "sources": payload["sources"],
            "status": "answered", "validation_passed": True, "semantic_passed": True,
            "quality_passed": False, "repair_attempts": 1,
            "repair_audit": {"mode": "accepted_identity_core_once", "result": "candidate_generated",
                             "question_relevance_passed": True, "llm_generation_calls": 0}}
        state.update(context.answer_quality_node(state))
        state.update(context.final_response_node(state))
        quality = state.get("quality_audit") or {}
        report.update(status=state["status"],
            checks={"structural": True, "semantic": True, "quality": state.get("quality_passed") is True},
            cited_pages=[s.get("page_number") for s in state.get("cited_sources", [])],
            quality={key: quality[key] for key in ("verdict", "relevance", "completeness")
                if quality.get(key) in {"adequate", "relevant", "irrelevant", "uncertain", "partial", "complete", "error"}},
            missing_aspects=(quality.get("missing_aspects") or [])[:2])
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


def local_rubric():
    """Replay the genuine semantic pass against the new local completeness rubric."""
    from src.agentic.context import AgentContext
    from scripts.diagnose_grounding import OfflineModel
    prepared, payload, recorded = prepared_case()
    context = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=OfflineModel(), book_id="al_raheeq")
    catalogue, _ = context._v15_answer_catalogue(prepared["candidate"])
    verdicts = recorded["semantic"]["claim_verdicts"]
    if len(catalogue) != len(verdicts) or any(v != "supported" for v in verdicts):
        raise ValueError("Recorded semantic approval does not cover the unchanged candidate")
    audit = {**recorded["semantic"], "reviewed_answer_sha256": prepared["candidate_sha256"],
        "claims": [{"answer_quote": part["quote"], "verdict": verdict}
                   for part, verdict in zip(catalogue.values(), verdicts)]}
    state = {"question": prepared["question"], "standalone_question": prepared["question"],
        "answer": prepared["candidate"], "sources": payload["sources"], "citations": prepared["citations"],
        "status": "answered", "semantic_passed": True, "semantic_audit": audit,
        "quality_passed": False, "repair_attempts": 1,
        "repair_audit": {"mode": "accepted_identity_core_once", "question_relevance_passed": True}}
    state.update(context.citation_validation_node(state))
    state.update(context.answer_quality_node(state))
    state.update(context.final_response_node(state))
    return {**prepared, "mode": "local_quality_rubric_on_actual_semantic_pass", "status": state["status"],
        "checks": {"structural": state.get("validation_passed") is True,
                   "semantic": state.get("semantic_passed") is True,
                   "quality": state.get("quality_passed") is True},
        "quality_method": (state.get("quality_audit") or {}).get("method"),
        "quality_judge_called": (state.get("quality_audit") or {}).get("quality_judge_called"),
        "cited_pages": [s.get("page_number") for s in state.get("cited_sources", [])],
        "new_provider_requests": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-once", action="store_true")
    parser.add_argument("--local-rubric", action="store_true")
    args = parser.parse_args()
    prepared, _, _ = prepared_case()
    if args.live_once and args.local_rubric:
        raise ValueError("Choose either the bounded live test or the offline rubric replay")
    report = local_rubric() if args.local_rubric else live_once() if args.live_once else {**prepared, "mode": "offline_preparation", "new_provider_requests": 0}
    name = "accepted-core-quality-rubric.json" if args.local_rubric else "accepted-core-quality-result.json" if args.live_once else "accepted-core-quality-prepared.json"
    (FOLDER / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
