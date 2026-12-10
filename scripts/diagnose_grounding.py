"""Offline by default. --live-once permits exactly one semantic provider request.

No retrieval, routing, generation or quality requests are sent. Credentials and
provider reasoning/message bodies are never written to the diagnostic report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic.context import AgentContext
from src.agentic.schemas.outputs import V12SpanAssessment


class RequestBudgetExceeded(RuntimeError):
    pass


class OfflineModel:
    def model_copy(self, **kwargs):
        return self

    def with_structured_output(self, *args, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        raise RuntimeError("Provider calls are disabled in offline preparation")


class OneRequestBudget:
    def __init__(self, expected_payload_digest=None):
        self.expected_payload_digest = expected_payload_digest
        self.sent = 0
        self.blocked_extra_attempts = 0
        self.http_status = None
        self.assessment = None
        self.usage = {}

    def before(self, request):
        if (request.method != "POST" or request.url.host != "api.groq.com"
                or request.url.path != "/openai/v1/chat/completions"):
            raise RequestBudgetExceeded("Unexpected diagnostic destination")
        if self.sent >= 1:
            self.blocked_extra_attempts += 1
            raise RequestBudgetExceeded("One-request diagnostic budget exhausted")
        if self.expected_payload_digest is not None:
            body = json.loads(request.content)
            if payload_digest(body) != self.expected_payload_digest:
                raise RequestBudgetExceeded("Request differs from the reviewed historical payload")
        self.sent += 1

    def after(self, response):
        self.http_status = response.status_code
        if not 200 <= response.status_code < 300:
            return
        try:
            response.read()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            self.assessment = V12SpanAssessment.model_validate_json(content)
            usage = payload.get("usage") or {}
            self.usage = {key: usage[key] for key in (
                "prompt_tokens", "completion_tokens", "total_tokens")
                if type(usage.get(key)) is int and 0 <= usage[key] <= 10_000_000}
        except Exception:
            # Never print or persist the raw response, exception or credentials.
            return

    def safe_decisions(self):
        if self.assessment is None:
            return None
        return {"spans": [{
            "answer_span_id": span.answer_span_id if re.fullmatch(r"A\d+", span.answer_span_id) else "invalid_id",
            "verdict": span.verdict,
            "evidence_ids": [value if re.fullmatch(r"E\d+(?::S\d+)?", value) else "invalid_id"
                             for value in span.evidence_ids],
        } for span in self.assessment.spans]}


def payload_digest(body):
    serialized = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def safe_audit(result):
    raw = result.get("semantic_audit") or {}
    audit = {"semantic_passed": result.get("semantic_passed") is True}
    for key in ("reason", "verdict", "judge_verdict", "failure_kind", "error_type"):
        value = raw.get(key)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_]{1,100}", value):
            audit[key] = value
    for key in ("schema_consistent", "answer_anchor_consistent", "quote_anchor_consistent",
                "actor_recipient_consistent", "answer_span_coverage_complete", "mapping_recheck_attempted"):
        if type(raw.get(key)) is bool:
            audit[key] = raw[key]
    for key in ("evidence_id_problems", "quote_anchor_problems", "actor_recipient_problems",
                "claim_extraction_problems", "answer_span_missing"):
        if isinstance(raw.get(key), list):
            audit[key] = [value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_:,.-]{1,180}", value)
                          else "unlisted_problem" for value in raw[key]][:30]
    audit["claim_verdicts"] = [claim["verdict"] for claim in raw.get("claims", [])
                               if isinstance(claim, dict) and claim.get("verdict")
                               in {"supported", "unsupported", "uncertain"}]
    return audit


def prepare():
    payload = json.loads((ROOT / "tests/agentic/fixtures/identity_context_retrieval.json").read_text(encoding="utf-8"))[1]
    context = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(),
                           llm=OfflineModel(), book_id="salah_al_din")
    question = "من هو العاضد؟"
    candidate = context._identity_prose_candidate(question, {s["reference"]: s for s in payload["sources"]})
    if candidate is None:
        raise RuntimeError("No source-bound diagnostic candidate")
    state = {"question": question, "standalone_question": question,
             "answer": candidate["answer"], "status": "answered",
             "citations": candidate["citations"], "sources": payload["sources"],
             "repair_attempts": 1, "repair_audit": {"question_relevance_passed": True}}
    state.update(context.citation_validation_node(state))
    if not state["validation_passed"]:
        raise RuntimeError("Diagnostic source references failed structural checks")
    answers, _ = context._v15_answer_catalogue(state["answer"])
    evidence, _ = context._v11_evidence_catalogue(
        {s["reference"]: s for s in state["sources"]}, set(state["citations"]))
    report = {"mode": "offline_preparation", "provider_requests": 0,
              "structural_passed": True, "answer": state["answer"],
              "answer_spans": {key: value["quote"] for key, value in answers.items()},
              "evidence_spans": {key: {"reference": value["reference"], "page": value["page_number"]}
                                 for key, value in evidence.items()},
              "maximum_requests_with_live_flag": 1}
    return state, report


def run_live_once(state):
    # Construct the real client only after the explicit CLI opt-in.
    from src.Config.settings import NateqSettings
    from src.generation.LLM import make_llm
    llm = make_llm(NateqSettings())
    sdk = getattr(getattr(llm, "client", None), "_client", None)
    http = getattr(sdk, "_client", None)
    if (llm.max_retries != 0 or getattr(sdk, "max_retries", None) != 0
            or not isinstance(getattr(http, "event_hooks", None), dict)):
        raise RuntimeError("Cannot enforce diagnostic request budget")
    reviewed = json.loads((ROOT / "docs/grounding-diagnostic/payload-review/request-body.json").read_text(encoding="utf-8"))
    budget = OneRequestBudget(expected_payload_digest=payload_digest(reviewed))
    http.event_hooks.setdefault("request", []).append(budget.before)
    http.event_hooks.setdefault("response", []).append(budget.after)
    try:
        context = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=llm, book_id="salah_al_din")
        live = safe_audit(context.semantic_validation_node(state))
        report = {"mode": "one_live_semantic_request", "provider_requests": budget.sent,
                  "blocked_extra_attempts": budget.blocked_extra_attempts,
                  "http_status": budget.http_status, "usage": budget.usage,
                  "live_audit": live, "decisions": budget.safe_decisions()}
        if budget.assessment is not None:
            replay = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(),
                                  llm=OfflineModel(), book_id="salah_al_din")
            replay.v12_judge_llm = SimpleNamespace(invoke=lambda messages: budget.assessment)
            report["offline_replay_audit"] = safe_audit(replay.semantic_validation_node(state))
        return report
    finally:
        http.event_hooks["request"].remove(budget.before)
        http.event_hooks["response"].remove(budget.after)
        http.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-once", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/grounding-diagnostic")
    args = parser.parse_args()
    state, report = prepare()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "prepared.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.live_once:
        report = run_live_once(state)
        (args.output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key in {
        "mode", "provider_requests", "http_status", "blocked_extra_attempts",
        "usage", "live_audit", "offline_replay_audit"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
