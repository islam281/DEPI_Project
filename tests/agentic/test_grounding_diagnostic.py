"""Offline safety tests for the opt-in, strictly capped diagnostic tool."""
import json

import httpx
import pytest

from scripts.diagnose_grounding import OneRequestBudget, RequestBudgetExceeded, prepare, safe_audit, payload_digest


def test_default_preparation_never_sends_http(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No HTTP is allowed during diagnostic preparation")
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    state, report = prepare()
    assert report["provider_requests"] == 0
    assert state["validation_passed"] is True
    assert len(report["answer_spans"]) >= 2


def test_only_one_completion_request_is_permitted():
    budget = OneRequestBudget()
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    budget.before(request)
    with pytest.raises(RequestBudgetExceeded):
        budget.before(request)
    assert budget.sent == 1 and budget.blocked_extra_attempts == 1


def test_other_destinations_are_rejected_without_spending_budget():
    budget = OneRequestBudget()
    with pytest.raises(RequestBudgetExceeded):
        budget.before(httpx.Request("POST", "https://example.org/openai/v1/chat/completions"))
    assert budget.sent == 0


def test_live_request_must_match_the_reviewed_historical_payload():
    body = {"messages": [{"role": "user", "content": "Historical question"}], "model": "test"}
    budget = OneRequestBudget(expected_payload_digest=payload_digest(body))
    changed = {**body, "messages": [{"role": "user", "content": "Unreviewed private text"}]}
    with pytest.raises(RequestBudgetExceeded):
        budget.before(httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions", json=changed))
    assert budget.sent == 0
    budget.before(httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions", json=body))
    assert budget.sent == 1


def test_response_capture_excludes_reasoning_secrets_and_unknown_ids():
    budget = OneRequestBudget()
    content = json.dumps({"spans": [{"answer_span_id": "A001", "verdict": "supported",
                                     "evidence_ids": ["E1:S002", "PRIVATE_SENTINEL"]}]})
    budget.after(httpx.Response(200, json={"choices": [{"message": {
        "content": content, "reasoning": "PRIVATE_REASONING"}}],
        "usage": {"total_tokens": 250, "private": "PRIVATE_TOKEN"}}))
    exported = json.dumps({"decisions": budget.safe_decisions(), "usage": budget.usage})
    assert "PRIVATE" not in exported
    assert "invalid_id" in exported and "E1:S002" in exported
    assert budget.usage == {"total_tokens": 250}


def test_sanitized_audit_excludes_answer_and_evidence_text():
    audit = safe_audit({"semantic_passed": False, "semantic_audit": {
        "reason": "span_level_review_failed", "schema_consistent": False,
        "claims": [{"verdict": "uncertain", "claim": "PRIVATE_SENTINEL"}],
        "quote_anchor_problems": ["claim_0_missing_quote_or_reference", "PRIVATE MESSAGE"]}})
    assert "PRIVATE" not in json.dumps(audit)
    assert audit["claim_verdicts"] == ["uncertain"]
