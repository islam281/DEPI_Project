"""Offline validation of the recorded judge-evaluation cases (no provider calls)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("judge_eval", ROOT / "scripts/judge_eval.py")
judge_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge_eval)


def test_cases_reference_real_pages_and_valid_labels():
    doc = judge_eval.load_cases()
    assert judge_eval.validate(doc) == []
    expected = {case["expected"] for case in doc["semantic_cases"]}
    assert expected == {"accept", "reject"}


def test_dry_run_makes_no_provider_call(capsys):
    assert judge_eval.main([]) == 0
    assert "Dry run" in capsys.readouterr().out


def test_summary_excludes_provider_errors_from_decisions():
    results = [
        {"kind": "semantic", "expected": "reject", "decision": "reject", "correct": True},
        {"kind": "semantic", "expected": "accept", "decision": "reject", "correct": False},
        {"kind": "semantic", "expected": "reject", "provider_error": True, "correct": False},
    ]
    assert judge_eval.summarize(results) == {
        "errors_caught": "1/1", "correct_answers_accepted": "0/1",
        "quality_labels_correct": "0/0", "provider_errors": 1, "unstable_cases": 0}


def test_majority_decision_and_instability():
    assert judge_eval.majority(["reject", "accept", "reject"]) == "reject"
    assert judge_eval.majority([]) is None
