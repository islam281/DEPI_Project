"""Extracted v15 behavior; no notebook execution or client initialization."""

import logging

from langchain_core.messages import AIMessage
from src.application.source_display import build_cited_sources, format_answer_with_sources
from src.agentic.state import State
from agentic_eval.generic_claim_guards import is_quote_only_answer, rejection_categories


def _log_withheld_answer(state: State, status: str):
    """Record categorical failure metadata only, never questions or model text."""
    semantic_reason = (state.get("semantic_audit") or {}).get("reason")
    if semantic_reason not in {
        "structural_validation_failed", "missing_cited_source", "empty_answer",
        "empty_cited_evidence", "no_answer_spans", "no_evidence_spans",
        "judge_error", "repair_error", "claim_level_review_failed",
        "span_level_review_failed", "atomic_span_limit_exceeded",
        "unsupported_temporal_detail", "ambiguous_father_son_grant",
        "source_scope_problem", "unsupported_calendar_label",
        "named_identity_quote_required", "unsupported_upbringing_location_scope",
    }:
        semantic_reason = "other"
    repair_result = (state.get("repair_audit") or {}).get("result")
    if repair_result not in {
        "candidate_generated", "no_valid_citations", "no_question_relevant_verified_quotes",
        "bounded_repair_rejected", "no_verified_father_son_witness",
    }:
        repair_result = "other"
    errors = (state.get("citation_audit") or {}).get("errors")
    semantic_audit = state.get("semantic_audit") or {}
    error_type = semantic_audit.get("error_type")
    if error_type not in {
        "BadRequestError", "RateLimitError", "ProviderRateLimitError", "APITimeoutError",
        "APIConnectionError", "AuthenticationError", "ValidationError", "OutputParserException",
    }:
        error_type = "other"
    error_status = semantic_audit.get("error_status_code")
    if type(error_status) is not int or not 100 <= error_status <= 599:
        error_status = None
    logging.getLogger(__name__).warning(
        "agent_answer_withheld status=%s structural=%s semantic=%s quality=%s "
        "semantic_reason=%s repair_result=%s structural_error_count=%d "
        "semantic_error_type=%s semantic_error_status=%s rejected_by=%s",
        status, bool(state.get("validation_passed")), bool(state.get("semantic_passed")),
        bool(state.get("quality_passed")), semantic_reason, repair_result,
        len(errors) if isinstance(errors, list) else 0,
        error_type, error_status,
        ",".join(rejection_categories(semantic_audit)),
    )


class FinalResponseNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def final_response_node(self, state: State):
        """Expose only approved answers, with no unresolved single-event date guesses.

    Partial coverage can carry a notice. Alternative birth/death dates are
    material uncertainty rather than missing coverage, so they are withheld.
    This does not repair the semantic judge's actor/date attribution errors.
    """
        grounded = bool(state.get("validation_passed") and state.get("semantic_passed"))
        repaired = int(state.get("repair_attempts") or 0) > 0
        if repaired:
            grounded = grounded and bool((state.get("repair_audit") or {}).get("question_relevance_passed"))

        quality = state.get("quality_verdict") or "not_run"
        quality_relevance = str((state.get("quality_audit") or {}).get("relevance") or "")
        from agentic_eval.date_answer_safety import unresolved_single_event_dates
        unresolved_dates = unresolved_single_event_dates(
            str(state.get("standalone_question") or state.get("question") or ""),
            str(state.get("answer") or ""),
        )
        # A quote-only fallback (built after the model answer failed) is never shown as complete.
        # Legacy identity quote confinement keeps its original line-by-line detection,
        # where complete multi-line source sentences are the intended answer format.
        quote_only = is_quote_only_answer(str(state.get("answer") or ""),
                                          multiline=not self.IDENTITY_QUOTE_CONFINEMENT)
        downgraded = quote_only and quality == "adequate" and bool(state.get("quality_passed"))
        allow_partial = (self.QUALITY_ALLOW_PARTIAL_WITH_NOTICE and not unresolved_dates
                         and ((quality == "partial" and quality_relevance == "relevant")
                              or downgraded))

        quality_approved = (bool(state.get("quality_passed")) and quality == "adequate"
                            and not unresolved_dates and not quote_only)
        explicitly_unchecked = (self.QUALITY_CHECK_SCOPE == "repair_or_open" and quality == "not_checked" and not unresolved_dates)
        if grounded and (quality_approved or explicitly_unchecked):
            cited_sources = build_cited_sources(state["citations"], state["sources"])
            final_answer = format_answer_with_sources(state["answer"], cited_sources)
            result_status = "answered"  # Unchecked answers require explicit fast-path policy.
        elif grounded and allow_partial:
            cited_sources = build_cited_sources(state["citations"], state["sources"])
            limited_text = state["answer"] + (
                "\n\nملاحظة: هذه إجابة جزئية فقط من المعلومات الموثقة المتاحة؛ "
                "لم يُستكمل المطلوب في السؤال."
            )
            final_answer = format_answer_with_sources(limited_text, cited_sources)
            result_status = "partial_answer"
        else:
            cited_sources = []
            sem = state.get("semantic_audit") or {}
            quality_audit = state.get("quality_audit") or {}
            if state.get("status") == "insufficient_evidence":
                final_answer = "المصادر المسترجعة لا تحتوي على معلومات كافية للإجابة بشكل موثوق."
                result_status = "insufficient_evidence"
            elif (state.get("status") == "validation_error"
                  or sem.get("reason") in {"judge_error", "repair_error"}):
                final_answer = "تعذر إكمال التحقق من الإجابة بسبب مشكلة تقنية مؤقتة."
                result_status = "validation_error"
            elif quality_audit.get("verdict") == "error":
                final_answer = "تعذر إكمال مراجعة جودة الإجابة بسبب مشكلة تقنية مؤقتة."
                result_status = "quality_error"
            elif grounded:
                final_answer = "المعلومات المتاحة لا تكفي لصياغة إجابة تجيب عن سؤالك بشكل واضح وكامل."
                result_status = "answer_quality_failed"
            else:
                final_answer = "تعذر التحقق من أن الإجابة مدعومة بالكامل بالمصادر المعتمدة. لا يمكنني تأكيدها حاليًا."
                result_status = "grounding_failed"

        result = {
            "final_answer": final_answer,
            "cited_sources": cited_sources,
            "status": result_status,
            "messages": [AIMessage(content=final_answer)],
        }
        if unresolved_dates:
            result["quality_passed"] = False
            result["quality_verdict"] = "uncertain"
            result["quality_audit"] = {
                "verdict": "uncertain",
                "reason": "unresolved_single_event_date_alternatives",
                "method": "deterministic_date_display_safety",
                "original_quality_audit": state.get("quality_audit") or {},
            }
        if result_status not in {"answered", "partial_answer"}:
            _log_withheld_answer(state, result_status)
            result["rejected_citations"] = list(state.get("citations") or [])
            result["citations"] = []  # Do not expose sources for a rejected answer.
        return result

    def _terminal_response(self, state: State, answer: str, status: str):
        'Preserve the existing v15 terminal response behavior.'
        return {
            "answer": answer,
            "status": status,
            "final_answer": answer,
            "citations": [],
            "sources": [],
            "cited_sources": [],
            "repair_attempts": 0,
            "repair_audit": {"attempted": False, "reason": "no_retrieval_required"},
            "rejected_citations": [],
            "validation_passed": False,
            "semantic_passed": False,
            "semantic_audit": {"verdict": "skipped", "reason": "no_retrieval_required"},
            "quality_passed": False,
            "quality_audit": {"verdict": "skipped", "reason": "no_retrieval_required"},
            "quality_verdict": "skipped",
            "citation_audit": {"valid": False, "reason": "no_retrieval_required"},
            "messages": [AIMessage(content=answer)],
        }

    def conversational_response_node(self, state: State):
        """Return a clarification request or the existing conversational response."""
        if state.get("router_reason") == "clarification_required_unresolved_initial_reference":
            return self._terminal_response(state, "تقصد مين، وأي مكان أو موقف؟", "conversational")
        question = state["question"]
        answer = self._fast_conversational_reply(question)
        if answer is None:
            # A conservative fallback for conversational questions classified by LLM.
            normalized = self._normalize_fast_text(question)
            if normalized in {"مين انت", "من انت"}:
                answer = "أنا ناطق (NATEQ)، مساعد تعليمي بجيب عن أسئلة الدرس من المصادر المعتمدة."
            else:
                answer = "أهلًا! تقدر تسألني أي سؤال عن الدرس الحالي."
        return self._terminal_response(state, answer, "conversational")

    def out_of_scope_node(self, state: State):
        'Preserve the existing v15 out of scope node behavior.'
        return self._terminal_response(
            state,
            "السؤال ده خارج نطاق الدرس الحالي. أقدر أساعدك في أسئلة الدرس المعتمد فقط.",
            "out_of_scope",
        )
