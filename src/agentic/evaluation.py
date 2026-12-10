"""Explicit evaluation helpers; production answers never expose these diagnostics."""

import json
from pathlib import Path
import time

from agentic_eval.evaluation_checkpoints import encode_evaluation_state
from src.agentic.service import ProviderRateLimitError


def load_cases(path, case_ids):
    """Select original JSONL questions in the requested order without editing them."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    indexed = {row["case_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate evaluation case IDs")
    return [indexed[case_id] for case_id in case_ids]


def evaluate_case(service, case, *, book_id=None):
    """Execute one real service call without retry and classify observed outcomes.

    Report model support as its gate result, not independent factual accuracy.
    Retrieval provenance must additionally be checked against original pages by
    integration callers. Encoded state belongs in test reports, not API output.
    """
    started = time.perf_counter()
    response, error, runtime = None, None, None
    session = case["conversation_id"]
    try:
        runtime = service.runtime_for(book_id)
        response = service.answer(case["question"], book_id=book_id, session_id=session)
    except ProviderRateLimitError:
        error = "API_QUOTA"
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        error = "ENVIRONMENT_FAILURE"
    except Exception as exc:
        error = "ENVIRONMENT_FAILURE" if type(exc).__name__ in {"APIConnectionError", "ConnectError", "APITimeoutError"} else "APPLICATION_EXCEPTION"
    state = {}
    if runtime is not None and runtime._module is not None:
        config = {"configurable": {"thread_id": runtime._thread_prefix + ":" + session}}
        state = runtime.namespace.graph.get_state(config).values or {}
    status = state.get("status")
    expected = case["expected_intent"]
    actual = state.get("intent")
    tools = [m for m in state.get("messages", []) if getattr(m, "type", None) == "tool"]
    if error:
        outcome = error
    elif actual != expected:
        outcome = "FAIL_ROUTE"
    elif expected != "lesson":
        outcome = "PASS" if status == expected and not tools else "FAIL_TOOL_POLICY"
    elif not state.get("sources"):
        outcome = "RETRIEVAL_FAILURE"
    elif status == "partial_answer":
        outcome = "PARTIAL"
    elif status == "answered" and all(state.get(key) for key in ("validation_passed", "semantic_passed", "quality_passed")):
        outcome = "PASS"
    else:
        outcome = "VALIDATION_REJECTION"
    metrics = list(state.get("node_metrics") or [])
    stages = {}
    for metric in metrics:
        stages[metric["node"]] = round(stages.get(metric["node"], 0) + metric["latency_ms"], 2)
    return {
        "case_id": case["case_id"], "question": case["question"],
        "expected_intent": expected, "actual_intent": actual,
        "outcome": outcome, "execution_complete": error is None,
        "status": status, "response": response,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "stage_latency_ms": stages,
        "reported_tokens": sum(int(m.get("total_tokens") or 0) for m in metrics),
        "node_metrics": metrics, "state": encode_evaluation_state(state),
    }
