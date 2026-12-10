"""Source-bounded identity completeness cannot invent outside biographical requirements."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_eval.identity_quality import grounded_identity_minimum
from src.agentic.context import AgentContext
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401


def audit_for(answer, claims):
    return {"verdict": "supported", "reason": "all_spans_supported",
        "reviewed_answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
        "schema_consistent": True, "answer_anchor_consistent": True,
        "quote_anchor_consistent": True, "actor_recipient_consistent": True,
        "answer_span_coverage_complete": True,
        "claims": [{"answer_quote": quote, "verdict": "supported"} for quote in claims]}


@pytest.mark.parametrize("name", ["زيد بن سالم", "عادل بن هاشم", "أبو سالم"])
def test_verified_role_and_documented_assignment_satisfy_a_simple_identity(name):
    answer = f"{name} هو قائد سرية كلفه المسؤول بالمهمة."
    result = grounded_identity_minimum(f"من هو {name}؟", answer, audit_for(answer, [answer]))
    assert result["verdict"] == "adequate" and result["missing_aspects"] == []
    assert result["quality_judge_called"] is False


@pytest.mark.parametrize("question,answer", [
    ("من هو زيد بن سالم؟", "زيد بن سالم هو قائد."),
    ("من هو زيد بن سالم؟", "أرسل المسؤول زيد بن سالم إلى القرية."),
    ("من هو زيد بن سالم وأين ولد؟", "زيد بن سالم هو قائد سرية كلفه المسؤول بالمهمة."),
    ("من هو شخص آخر؟", "زيد بن سالم هو قائد سرية كلفه المسؤول بالمهمة."),
    ("من هو زيد بن سالم؟", "زيد بن سالم ليس قائدًا وقد أرسله المسؤول بالمهمة."),
    ("من هو زيد بن سالم؟", "زيد بن سالم هو قائد لو أرسله المسؤول بالمهمة."),
    ("من هو زيد بن سالم؟", "زيد بن سالم هو شاعر، خالد أرسل رجالًا إلى القرية."),
])
def test_missing_context_explicit_extra_requests_negation_and_other_actors_defer_to_review(question, answer):
    assert grounded_identity_minimum(question, answer, audit_for(answer, [answer])) is None


@pytest.mark.parametrize("field", ["schema_consistent", "quote_anchor_consistent", "actor_recipient_consistent", "answer_span_coverage_complete"])
def test_incomplete_semantic_proof_cannot_satisfy_minimum(field):
    answer = "زيد بن سالم هو قائد سرية كلفه المسؤول بالمهمة."
    audit = audit_for(answer, [answer])
    audit[field] = False
    assert grounded_identity_minimum("من هو زيد بن سالم؟", answer, audit) is None


def test_rejected_claims_and_stale_answer_hash_cannot_pass():
    answer = "زيد بن سالم هو قائد سرية كلفه المسؤول بالمهمة."
    audit = audit_for(answer, [answer])
    bad = deepcopy(audit)
    bad["claims"][0]["verdict"] = "unsupported"
    assert grounded_identity_minimum("من هو زيد بن سالم؟", answer, bad) is None
    assert grounded_identity_minimum("من هو زيد بن سالم؟", answer + " وفتح بلادًا أخرى.", audit) is None


def test_actual_core_uses_recorded_semantic_pass_with_the_exact_unchanged_answer():
    folder = Path(__file__).parent / "fixtures"
    prepared = json.loads((folder / "amr_verified_core.json").read_text(encoding="utf-8"))
    payload = json.loads((folder / "amr_identity_retrieval.json").read_text(encoding="utf-8"))
    recorded_review = prepared["semantic_review"]
    assert prepared["model_quality_review"]["verdict"] == "partial"
    assert any("مصر" in aspect for aspect in prepared["model_missing_aspects"])
    assert hashlib.sha256(prepared["candidate"].encode()).hexdigest() == prepared["candidate_sha256"]
    assert hashlib.sha256(payload["context"].encode()).hexdigest() == prepared["source_context_sha256"]
    context = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=OfflineModel(), book_id="al_raheeq")
    catalogue, _ = context._v15_answer_catalogue(prepared["candidate"])
    assert recorded_review["claim_verdicts"] == ["supported"] * len(catalogue)
    audit = {**recorded_review,
        "reviewed_answer_sha256": prepared["candidate_sha256"],
        "claims": [{"answer_quote": part["quote"], "verdict": label}
                   for part, label in zip(catalogue.values(), recorded_review["claim_verdicts"])]}
    state = {"question": prepared["question"], "standalone_question": prepared["question"],
        "answer": prepared["candidate"], "sources": payload["sources"], "citations": ["E1"],
        "status": "answered", "validation_passed": True, "semantic_passed": True,
        "semantic_audit": audit}
    result = context.answer_quality_node(state)  # OfflineModel forbids an extra model request.
    assert result["quality_passed"] is True
    assert result["quality_audit"]["method"] == "grounded_named_identity_minimum"
    assert result["quality_audit"]["missing_aspects"] == []
