"""Prepare offline; --live-once runs one isolated question with at most six provider requests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
QUESTION = "من هو خاتم الأنبياء والمرسلين؟"


class QuestionBudget:
    def __init__(self, maximum=6):
        self.maximum = maximum
        self.sent = 0
        self.blocked = 0
        self.statuses = []

    def before(self, request):
        if (request.method != "POST" or request.url.host != "api.groq.com"
                or request.url.path != "/openai/v1/chat/completions"):
            self.blocked += 1
            raise RuntimeError("Unexpected verification destination")
        if self.sent >= self.maximum:
            self.blocked += 1
            raise RuntimeError("Verification request budget exhausted")
        self.sent += 1

    def after(self, response):
        self.statuses.append(response.status_code)


def prepare():
    from agentic_eval.identity_quote_policy import named_identity_subject
    payload = json.loads((ROOT / "tests/agentic/fixtures/descriptive_identity_retrieval.json").read_text(encoding="utf-8"))[0]
    assert named_identity_subject(QUESTION) is None
    return {"mode": "offline_preparation", "question": QUESTION, "book_id": "al_raheeq",
            "retrieved_pages": [s["page_number"] for s in payload["sources"]],
            "provider_requests": 0, "maximum_provider_requests_with_live_flag": 6,
            "live_result": "not_run"}


def live_once():
    from src.agentic.service import AgentRuntime
    from scripts.diagnose_grounding import safe_audit
    budget = QuestionBudget()
    runtime = AgentRuntime(book_id="al_raheeq", project_root=ROOT)
    context = runtime.namespace
    http = runtime._http
    if http is None:
        runtime.close()
        raise RuntimeError("Cannot enforce provider request budget")
    http.event_hooks["request"].append(budget.before)
    http.event_hooks["response"].append(budget.after)
    report = {"mode": "one_isolated_live_question", "question": QUESTION, "book_id": "al_raheeq"}
    try:
        response = runtime.ask(QUESTION, session_id="description-verification")
        values = context.graph.get_state({"configurable": {
            "thread_id": f"{runtime._thread_prefix}:description-verification"}}).values
        quality = values.get("quality_audit") or {}
        report.update(
            status=response["status"], checks=response["checks"],
            candidate=values.get("answer"), citations=response["citations"],
            cited_pages=[s.get("page_number") for s in response["cited_sources"]],
            semantic=safe_audit({"semantic_passed": values.get("semantic_passed"),
                                 "semantic_audit": values.get("semantic_audit")}),
            quality={key: quality[key] for key in ("verdict", "relevance", "completeness")
                     if quality.get(key) in {"adequate", "relevant", "irrelevant", "uncertain", "partial", "complete", "error"}},
            nodes=[entry["node"] for entry in values.get("node_metrics", [])],
        )
    except Exception as error:
        # No raw exception messages, provider bodies, credentials or reasoning.
        report.update(status="verification_error", error_type=type(error).__name__)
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
    folder = ROOT / "docs/identity-descriptions"
    folder.mkdir(parents=True, exist_ok=True)
    prepared = prepare()
    (folder / "prepared.json").write_text(json.dumps(prepared, ensure_ascii=False, indent=2), encoding="utf-8")
    result = live_once() if args.live_once else prepared
    if args.live_once:
        (folder / "live-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
