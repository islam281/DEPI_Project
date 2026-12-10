"""Extracted v15 behavior; no notebook execution or client initialization."""

from langchain_core.messages import SystemMessage, HumanMessage
import hashlib
import logging
from agentic_eval.generic_claim_guards import (
    group_membership_problems, named_person_anchor_problems, numeric_consistency_problems,
    purpose_problems, rejection_categories, speaker_attribution_problems,
)
from agentic_eval.source_claim_guards import unsupported_calendar_labels
from src.agentic.state import State


class SemanticValidatorNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _semantic_validation_legacy_claims(self, state: State):
        """Check grounding using ONLY passages actually cited by the generated answer.

    This is a conservative model judgment, not formal proof of factual correctness.
    Any judge error, missing reference, or uncertain claim fails closed.
    """
        if not state.get("validation_passed") or state.get("status") != "answered":
            return {
                "semantic_passed": False,
                "semantic_audit": {"verdict": "skipped", "reason": "structural_validation_failed"},
            }

        cited_refs = set(state.get("citations") or [])
        source_by_ref = {
            src["reference"]: src
            for src in (state.get("sources") or [])
            if isinstance(src, dict) and isinstance(src.get("reference"), str)
        }

        if not cited_refs or not cited_refs.issubset(source_by_ref):
            return {
                "semantic_passed": False,
                "semantic_audit": {"verdict": "uncertain", "reason": "missing_cited_source"},
            }

        answer = state.get("answer") or ""
        if not answer.strip():
            return {
                "semantic_passed": False,
                "semantic_audit": {"verdict": "uncertain", "reason": "empty_answer"},
            }

        # The generation / retrieval pipeline is untouched. Compact ONLY the
        # evidence shown to the optional semantic judge.
        selected_passages = []
        full_passages = []
        original_chars = 0
        sent_chars = 0
        compacted_any = False
        mode = self.SEMANTIC_EVIDENCE_MODE
        if mode not in {"full", "compact"}:
            raise ValueError("SEMANTIC_EVIDENCE_MODE must be 'full' or 'compact'")

        question_for_grounding = state.get("standalone_question") or state.get("question", "")
        for ref in sorted(cited_refs, key=lambda x: (int(x[1:]) if x[1:].isdigit() else 99999, x)):
            source = source_by_ref[ref]
            content = source.get("content") or ""
            if not isinstance(content, str) or not content.strip():
                return {
                    "semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": f"empty_source_content_{ref}"},
                }
            compact, compacted = (
                self._compact_cited_passage(content, question_for_grounding, answer,
                                       self.SEMANTIC_COMPACT_CHARS_PER_SOURCE)
                if mode == "compact" else (content, False)
            )
            original_chars += len(content)
            sent_chars += len(compact)
            compacted_any = compacted_any or compacted
            header = f"<cited_evidence>\nreference: {ref}\npage: {source.get('page_number', 'unknown')}\ncontent:\n"
            full_passages.append(f"{header}{content}\n</cited_evidence>")
            selected_passages.append(f"{header}{compact}\n</cited_evidence>")

        retry_stats = {
            "judge_attempts": 0,
            "judge_calls_completed": 0,
            "rate_limit_retries": 0,
            "retry_wait_seconds": 0.0,
            "retry_wait_sources": [],
            "retry_aborted_long_wait": False,
        }

        def _ask_semantic_judge(passages, *, correction=None):
            """Invoke the configured semantic judge on the current cited evidence."""
            messages = [
                SystemMessage(content=self.SEMANTIC_VALIDATION_PROMPT + (
                    "\nRECHECK CLAIM EXTRACTION: Copy each answer_quote exactly from ANSWER. "
                    "Do not manufacture claims from the question or sources. "
                    "Check birth versus upbringing and correct the prior extraction. "
                    + str(correction or "") if correction else ""
                )),
                HumanMessage(content=(
                    f"LATEST USER QUESTION:\n{question_for_grounding}\n\n"
                    f"CANDIDATE ANSWER:\n{answer}\n\n"
                    f"CITED SOURCES ONLY:\n{chr(10).join(passages)}"
                )),
            ]
            return self._invoke_semantic_with_rate_retries(messages, retry_stats)

        fallback_to_full = False
        try:
            assessment = _ask_semantic_judge(selected_passages)
            if (mode == "compact" and compacted_any and self.SEMANTIC_FALLBACK_TO_FULL
                    and not self._semantic_fully_supported(assessment, source_by_ref, cited_refs)):
                fallback_to_full = True
                assessment = _ask_semantic_judge(full_passages)
                sent_chars = original_chars
            # A model can invent an atomic claim while checking the answer.
            # Retry ONLY the judge, not retrieval/generation or the whole Graph.
            answer_anchors_ok, initial_claim_problems = self._v10_claim_answer_anchors(
                assessment, answer
            )
            claim_extraction_retry_attempted = False
            if not answer_anchors_ok and self.SEMANTIC_CLAIM_EXTRACTION_RETRIES:
                claim_extraction_retry_attempted = True
                assessment = _ask_semantic_judge(
                    full_passages,
                    correction="Previously detected extraction errors: "
                               + ", ".join(initial_claim_problems[:6]),
                )
                sent_chars = original_chars
            answer_anchors_ok, claim_extraction_problems = self._v10_claim_answer_anchors(
                assessment, answer
            )
        except Exception as exc:
            # The Graph must fail CLOSED, but distinguish infrastructure from evidence.
            rate_limited = self._is_rate_limit_error(exc)
            return {
                "semantic_passed": False,
                "semantic_audit": {
                    "verdict": "error",
                    "reason": "judge_error",
                    "error_type": type(exc).__name__,
                    "failure_kind": "rate_limited" if rate_limited else "judge_api_error",
                    "evidence_mode": mode,
                    "judge_calls_completed": retry_stats["judge_calls_completed"],
                    "judge_attempts": retry_stats["judge_attempts"],
                    "structured_output_truncation_retry": retry_stats.get("structured_output_truncation_retry", 0),
                    "rate_limit_retries": retry_stats["rate_limit_retries"],
                    "retry_wait_seconds": round(retry_stats["retry_wait_seconds"], 2),
                    "retry_wait_sources": retry_stats["retry_wait_sources"],
                    "retry_aborted_long_wait": retry_stats["retry_aborted_long_wait"],
                    **self._safe_model_error_info(exc),
                },
            }

        checked_claims = assessment.claims
        consistent_claims, quote_problems, validated_quotes = self._verify_claim_quote_anchors(
            assessment, source_by_ref, cited_refs
        )
        supported = bool(answer_anchors_ok and self._semantic_fully_supported(assessment, source_by_ref, cited_refs))
        # Fail-closed on missing/misquoted evidence. Quote matching does not prove entailment.
        effective_verdict = (assessment.verdict if consistent_claims and answer_anchors_ok else "uncertain")

        return {
            "semantic_passed": supported,
            "semantic_audit": {
                "verdict": "supported" if supported else effective_verdict,
                "judge_verdict": assessment.verdict,
                "verification_method": "llm_as_judge",
                "judge_max_tokens": self.SEMANTIC_JUDGE_MAX_TOKENS,
                "judge_reasoning_effort": self.SEMANTIC_JUDGE_REASONING_EFFORT,
                "validated_claims": len(checked_claims),
                "claims": [claim.model_dump() for claim in checked_claims],
                "reason": ("all_claims_supported" if supported else "claim_level_review_failed"),
                "schema_consistent": bool(consistent_claims and answer_anchors_ok),
                "answer_anchor_consistent": answer_anchors_ok,
                "claim_extraction_problems": claim_extraction_problems,
                "claim_extraction_retry_attempted": claim_extraction_retry_attempted,
                "quote_anchor_consistent": consistent_claims,
                "quote_anchor_problems": quote_problems,
                "validated_quote_anchors": {str(i): items for i, items in validated_quotes.items()},
                "claim_level_warning": "Verbatim quote matching is not semantic proof; check actors/actions manually on critical cases.",
                "evidence_mode": mode,
                "cited_evidence_chars_original": original_chars,
                "cited_evidence_chars_final_review": sent_chars,
                "compacted_any": compacted_any,
                "fallback_to_full": fallback_to_full,
                "judge_calls": retry_stats["judge_calls_completed"],
                "judge_attempts": retry_stats["judge_attempts"],
                    "structured_output_truncation_retry": retry_stats.get("structured_output_truncation_retry", 0),
                "rate_limit_retries": retry_stats["rate_limit_retries"],
                "retry_wait_seconds": round(retry_stats["retry_wait_seconds"], 2),
            },
        }

    def _semantic_validation_evidence_ids(self, state: State):
        """v11: ID-selected grounded claims, with ONE 400-JSON recovery at most."""
        if not state.get("validation_passed") or state.get("status") != "answered":
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "skipped", "reason": "structural_validation_failed"}}

        cited_refs = set(state.get("citations") or [])
        source_by_ref = {
            src["reference"]: src for src in (state.get("sources") or [])
            if isinstance(src, dict) and isinstance(src.get("reference"), str)
        }
        if not cited_refs or not cited_refs.issubset(source_by_ref):
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": "missing_cited_source"}}
        answer = str(state.get("answer") or "")
        if not answer.strip():
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": "empty_answer"}}

        catalogue, evidence_text = self._v11_evidence_catalogue(source_by_ref, cited_refs)
        if not catalogue:
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": "empty_cited_evidence"}}

        question = str(state.get("standalone_question") or state.get("question") or "")
        stats = {"judge_attempts": 0, "judge_calls_completed": 0,
                 "rate_limit_retries": 0, "retry_wait_seconds": 0.,
                 "retry_wait_sources": [], "retry_aborted_long_wait": False,
                 "structured_output_recovery_attempted": False,
                 "claim_extraction_retry_attempted": False}
        recovery_reason = ""
        try:
            try:
                primary = self._v11_call_with_429(
                    self.v11_judge_llm,
                    self._v11_judge_evidence(answer, question, evidence_text), stats
                )
                raw = self._v11_normalize_primary(primary)
            except Exception as exc:
                if not (self.V11_JSON_RECOVERY_ENABLED and self._v11_is_json_schema_400(exc)):
                    raise
                stats["structured_output_recovery_attempted"] = True
                recovery_reason = "json_validate_failed"
                fallback = self._v11_call_with_429(
                    self.v11_recovery_llm,
                    [SystemMessage(content=self.V11_RECOVERY_PROMPT),
                     HumanMessage(content=(f"LATEST QUESTION:\n{question}\n\n"
                                           f"CANDIDATE ANSWER:\n{answer}\n\n"
                                           f"EVIDENCE SPAN IDS AND TEXT:\n{evidence_text}"))], stats
                )
                raw = self._v11_normalize_recovery(fallback)

            assessment, id_problems = self._v11_reconstruct_legacy(raw, catalogue)
            anchored, answer_problems = self._v10_claim_answer_anchors(assessment, answer)
            if (not anchored and self.SEMANTIC_CLAIM_EXTRACTION_RETRIES
                    and not stats["structured_output_recovery_attempted"]):
                # One additional constrained call ONLY for invented answer claims.
                stats["claim_extraction_retry_attempted"] = True
                second = self._v11_call_with_429(
                    self.v11_judge_llm,
                    self._v11_judge_evidence(answer, question, evidence_text,
                                       correction=", ".join(answer_problems[:5])), stats
                )
                raw = self._v11_normalize_primary(second)
                assessment, id_problems = self._v11_reconstruct_legacy(raw, catalogue)
                anchored, answer_problems = self._v10_claim_answer_anchors(assessment, answer)
        except Exception as exc:
            return {"semantic_passed": False, "semantic_audit": {
                "verdict": "error", "reason": "judge_error", "error_type": type(exc).__name__,
                "verification_method": "llm_as_judge",
                "failure_kind": "rate_limited" if self._is_rate_limit_error(exc) else "judge_api_error",
                "evidence_mode": "full_span_ids",
                "judge_attempts": stats["judge_attempts"],
                "judge_calls_completed": stats["judge_calls_completed"],
                "rate_limit_retries": stats["rate_limit_retries"],
                "retry_wait_seconds": round(stats["retry_wait_seconds"], 2),
                "structured_output_recovery_attempted": stats["structured_output_recovery_attempted"],
                "recovery_reason": recovery_reason,
                **self._safe_model_error_info(exc),
            }}

        quote_consistent, quote_problems, verified_quotes = self._verify_claim_quote_anchors(
            assessment, source_by_ref, cited_refs
        )
        all_problems = list(dict.fromkeys(id_problems + answer_problems + quote_problems))
        supported = bool(not all_problems and anchored and quote_consistent
                         and assessment.verdict == "supported"
                         and bool(assessment.claims)
                         and all(c.verdict == "supported" for c in assessment.claims))
        verdict = ("supported" if supported else
                   assessment.verdict if not all_problems else "uncertain")

        return {"semantic_passed": supported, "semantic_audit": {
            "verdict": verdict,
            "judge_verdict": assessment.verdict,
            "verification_method": "llm_as_judge",
            "judge_schema": "evidence_id_selection_v11",
            "judge_max_tokens": self.SEMANTIC_JUDGE_MAX_TOKENS,
            "judge_reasoning_effort": self.SEMANTIC_JUDGE_REASONING_EFFORT,
            "validated_claims": len(assessment.claims),
            "claims": [claim.model_dump() for claim in assessment.claims],
            "reason": "all_claims_supported" if supported else "claim_level_review_failed",
            "schema_consistent": bool(not all_problems),
            "answer_anchor_consistent": anchored,
            "claim_extraction_problems": answer_problems,
            "claim_extraction_retry_attempted": stats["claim_extraction_retry_attempted"],
            "quote_anchor_consistent": quote_consistent,
            "quote_anchor_problems": quote_problems,
            "evidence_id_problems": id_problems,
            "evidence_ids_selected": [id_ for claim in raw["claims"]
                                      for id_ in claim.get("evidence_ids", [])],
            "validated_quote_anchors": {str(i): items for i, items in verified_quotes.items()},
            "claim_level_warning": ("Evidence ID/quote authenticity is checked; semantic "
                                    "entailment is a model judgment, not formal proof."),
            "evidence_mode": "full_span_ids",
            "cited_evidence_chars_original": sum(
                len(str(source_by_ref[r].get("content") or "")) for r in cited_refs),
            "cited_evidence_chars_final_review": len(evidence_text),
            "evidence_span_count": len(catalogue),
            "compacted_any": False,
            "fallback_to_full": False,
            "judge_calls": stats["judge_calls_completed"],
            "judge_attempts": stats["judge_attempts"],
            "structured_output_recovery_attempted": stats["structured_output_recovery_attempted"],
            "recovery_reason": recovery_reason,
            "rate_limit_retries": stats["rate_limit_retries"],
            "retry_wait_seconds": round(stats["retry_wait_seconds"], 2),
        }}

    def _semantic_validation_answer_spans(self, state: State):
        """v12: source-ID + answer-ID coverage, no judge-generated claim strings."""
        if not state.get("validation_passed") or state.get("status") != "answered":
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "skipped", "reason": "structural_validation_failed"}}

        cited = set(state.get("citations") or [])
        sources = {s["reference"]: s for s in (state.get("sources") or [])
                   if isinstance(s, dict) and isinstance(s.get("reference"), str)}
        if not cited or not cited.issubset(sources):
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": "missing_cited_source"}}
        answer = str(state.get("answer") or "")
        a_cat, a_prompt = self._v15_answer_catalogue(answer)
        if not a_cat:
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": "no_answer_spans"}}
        e_cat, e_prompt = self._v11_evidence_catalogue(sources, cited)
        if not e_cat:
            return {"semantic_passed": False,
                    "semantic_audit": {"verdict": "uncertain", "reason": "no_evidence_spans"}}
        question = str(state.get("standalone_question") or state.get("question") or "")
        stats = {"judge_attempts": 0, "judge_calls_completed": 0,
                 "rate_limit_retries": 0, "retry_wait_seconds": 0.,
                 "retry_wait_sources": [], "retry_aborted_long_wait": False,
                 "structured_output_recovery_attempted": False,
                 "mapping_recheck_attempted": False}
        recovery_reason = ""
        try:
            try:
                primary = self._v11_call_with_429(
                    self.v12_judge_llm, self._v12_messages(question, a_prompt, e_prompt), stats)
                raw = self._v12_normalize_assessment(primary)
            except Exception as exc:
                if not (self.V12_JSON_RECOVERY_ENABLED and self._v11_is_json_schema_400(exc)):
                    raise
                stats["structured_output_recovery_attempted"] = True
                recovery_reason = "json_validate_failed"
                alternate = self._v11_call_with_429(
                    self.v12_recovery_llm,
                    [SystemMessage(content=self.V12_RECOVERY_PROMPT),
                     HumanMessage(content=f"QUESTION:\n{question}\nANSWER SPANS:\n{a_prompt}"
                                          f"\nEVIDENCE SPANS:\n{e_prompt}")], stats)
                raw = self._v12_normalize_recovery(alternate)
            assessment, mapping_problems, missing = self._v12_validate_selections(raw, a_cat, e_cat)
            if (mapping_problems and self.V12_MAPPING_RECHECK_ENABLED
                    and not stats["structured_output_recovery_attempted"]):
                stats["mapping_recheck_attempted"] = True
                second = self._v11_call_with_429(
                    self.v12_judge_llm, self._v12_messages(
                        question, a_prompt, e_prompt,
                        correction=", ".join(mapping_problems[:4])), stats)
                raw = self._v12_normalize_assessment(second)
                assessment, mapping_problems, missing = self._v12_validate_selections(
                    raw, a_cat, e_cat)
        except Exception as exc:
            return {"semantic_passed": False, "semantic_audit": {
                "verdict": "error", "reason": "judge_error",
                "error_type": type(exc).__name__,
                "failure_kind": "rate_limited" if self._is_rate_limit_error(exc) else "judge_api_error",
                "judge_schema": "dual_answer_evidence_span_ids_v12",
                "judge_attempts": stats["judge_attempts"],
                "rate_limit_retries": stats["rate_limit_retries"],
                "retry_wait_seconds": round(stats["retry_wait_seconds"], 2),
                "structured_output_recovery_attempted": stats["structured_output_recovery_attempted"],
                "mapping_recheck_attempted": stats["mapping_recheck_attempted"],
                **self._safe_model_error_info(exc),
            }}

        quote_ok, quote_problems, verified = self._verify_claim_quote_anchors(
            assessment, sources, cited)
        role_problems = self._v13_actor_guard(
            answer, {r: sources[r] for r in cited}, question)
        # Book-neutral rejection guards: numbers and named people must match evidence.
        generic_problems = (
            numeric_consistency_problems(
                answer, [str(sources[r].get("content") or "") for r in cited])
            + named_person_anchor_problems(
                question, assessment.claims, {r: sources[r] for r in cited})
            + group_membership_problems(question, answer, assessment.claims)
            + purpose_problems(assessment.claims)
            + speaker_attribution_problems(question, assessment.claims)
        )
        problems = list(dict.fromkeys(
            mapping_problems + quote_problems + role_problems + generic_problems))
        good = bool(not problems and quote_ok and assessment.verdict == "supported"
                    and len(assessment.claims) == len(a_cat)
                    and all(c.verdict == "supported" for c in assessment.claims))
        verdict = ("supported" if good else
                   assessment.verdict if not problems else "uncertain")

        return {"semantic_passed": good, "semantic_audit": {
            "verdict": verdict,
            "judge_verdict": assessment.verdict,
            "verification_method": "llm_as_judge_with_deterministic_guards",
            "judge_schema": "dual_answer_evidence_span_ids_v12",
            "claims": [c.model_dump() for c in assessment.claims],
            "validated_claims": len(assessment.claims),
            "reason": "all_spans_supported" if good else "span_level_review_failed",
            "schema_consistent": not mapping_problems,
            "answer_anchor_consistent": not mapping_problems,
            "claim_extraction_problems": mapping_problems,
            "answer_span_count": len(a_cat),
            "answer_span_ids_expected": sorted(a_cat),
            "answer_span_ids_selected": [c.get("answer_span_id") for c in raw],
            "answer_span_missing": missing,
            "answer_span_coverage_complete": not mapping_problems,
            "claim_extraction_retry_attempted": stats["mapping_recheck_attempted"],
            "quote_anchor_consistent": quote_ok,
            "quote_anchor_problems": quote_problems,
            "evidence_id_problems": mapping_problems,
            "evidence_ids_selected": [eid for c in raw for eid in c.get("evidence_ids", [])],
            "actor_recipient_consistent": not role_problems,
            "actor_recipient_problems": role_problems,
            "generic_claim_problems": generic_problems,
            "validated_quote_anchors": {str(i): entry for i, entry in verified.items()},
            "claim_level_warning": "All answer spans were checked, but LLM entailment can still be wrong.",
            "evidence_mode": "full_span_ids",
            "cited_evidence_chars_original": sum(
                len(str(sources[r].get("content") or "")) for r in cited),
            "cited_evidence_chars_final_review": len(e_prompt),
            "evidence_span_count": len(e_cat),
            "compacted_any": False,
            "fallback_to_full": False,
            "judge_calls": stats["judge_calls_completed"],
            "judge_attempts": stats["judge_attempts"],
            "judge_max_tokens": self.SEMANTIC_JUDGE_MAX_TOKENS,
            "structured_output_recovery_attempted": stats["structured_output_recovery_attempted"],
            "recovery_reason": recovery_reason,
            "rate_limit_retries": stats["rate_limit_retries"],
            "retry_wait_seconds": round(stats["retry_wait_seconds"], 2),
        }}

    def _semantic_validation_atomic_claims(self, state: State):
        """Reuse the v12 judge, with v13 splitting and historical guards."""
        if state.get("status") == "answered" and state.get("validation_passed"):
            cat, _ = self._v13_atomic_answer_catalogue(state.get("answer") or "")
            if len(cat) > self.V13_MAX_ATOMIC_SPANS or any(
                    item["chars"] > self.V13_MAX_ATOMIC_CHARS for item in cat.values()):
                return {"semantic_passed": False, "semantic_audit": {
                    "verdict": "uncertain", "judge_verdict": "not_called",
                    "verification_method": "llm_as_judge_with_deterministic_guards",
                    "judge_schema": "atomic_answer_span_ids_v13",
                    "reason": "atomic_span_limit_exceeded",
                    "answer_span_count": len(cat),
                    "max_atomic_spans": self.V13_MAX_ATOMIC_SPANS,
                    "max_atomic_span_chars": self.V13_MAX_ATOMIC_CHARS,
                    "judge_calls": 0,
                }}
        result = self._semantic_validation_answer_spans(state)
        if isinstance(result, dict) and isinstance(result.get("semantic_audit"), dict):
            audit = dict(result["semantic_audit"])
            if audit.get("judge_schema") == "dual_answer_evidence_span_ids_v12":
                audit["judge_schema"] = "atomic_answer_span_ids_v13"
                audit["atomic_claims_verified"] = audit.get("answer_span_count", 0)
                audit["atomic_method"] = "verbatim_clauses_with_bounded_source_evidence_ids"
            result = {**result, "semantic_audit": audit}
        return result

    def _semantic_validation_duration(self, state: State):
        """Pre-judge L11 temporal guard; then unchanged v13 claim-level judge."""
        if state.get('status') == 'answered' and state.get('validation_passed'):
            sources = self._v14_source_map(state)
            cited = set(state.get('citations') or [])
            if cited and cited.issubset(sources):
                q = str(state.get('standalone_question') or state.get('question') or '')
                problem = self._v14_duration_problem(
                    str(state.get('answer') or ''), q,
                    {ref:sources[ref] for ref in cited})
                if problem:
                    return {'semantic_passed':False, 'semantic_audit':{
                        'verdict':'unsupported', 'judge_verdict':'not_called',
                        'verification_method':'llm_as_judge_with_deterministic_guards',
                        'judge_schema':'atomic_answer_span_ids_v13_with_duration_v14',
                        'reason':'unsupported_temporal_detail',
                        'duration_detail_problem':problem,
                        'actor_recipient_consistent':False,
                        'actor_recipient_problems':[problem],
                        'answer_span_count':len(self._v13_atomic_answer_catalogue(state.get('answer') or '')[0]),
                        'judge_calls':0,
                    }}
        return self._semantic_validation_atomic_claims(state)

    def _semantic_validation_claim_repair(self, state: State):
        """Catch one known L11 actor ambiguity before spending judge tokens."""
        if state.get('status') == 'answered' and state.get('validation_passed'):
            question = str(state.get('standalone_question') or state.get('question') or '')
            sources = self._v14_source_map(state)
            cited = set(state.get('citations') or [])
            if cited and cited.issubset(sources):
                issue = self._v15_grant_ambiguity(
                    str(state.get('answer') or ''), question,
                    {ref:sources[ref] for ref in cited})
                if issue:
                    return {'semantic_passed':False, 'semantic_audit':{
                        'verdict':'uncertain', 'judge_verdict':'not_called',
                        'verification_method':'llm_as_judge_with_deterministic_guards',
                        'judge_schema':'atomic_answer_span_ids_v15',
                        'reason':'ambiguous_father_son_grant',
                        'actor_recipient_consistent':False,
                        'actor_recipient_problems':[issue],
                        'judge_calls':0,
                    }}
        return self._semantic_validation_duration(state)

    def semantic_validation_node(self, state: State):
        """Run every semantic gate, then log which gate rejected (category codes only)."""
        result = self._semantic_validation_gates(state)
        if not result.get("semantic_passed"):
            # Never the question, answer or evidence text.
            logging.getLogger(__name__).warning(
                "agent_semantic_rejected rejected_by=%s repair_attempts=%d",
                ",".join(rejection_categories(result.get("semantic_audit") or {})),
                int(state.get("repair_attempts") or 0),
            )
        return result

    def _semantic_validation_gates(self, state: State):
        """Reject added calendars and bounded source-role or temporal scope gaps.

    Only current cited evidence is checked. Every other case retains the
    existing semantic, actor-role, repair and quality validation paths.
    """
        if state.get("status") == "answered" and state.get("validation_passed"):
            sources = self._v14_source_map(state)
            cited = set(state.get("citations") or [])
            if cited and cited.issubset(sources):
                question = str(state.get("standalone_question") or state.get("question") or "")
                from agentic_eval.source_scope_guards import detect_source_scope_problem
                scope_problem = detect_source_scope_problem(
                    str(state.get("answer") or ""), question,
                    {reference: sources[reference] for reference in cited},
                )
                if scope_problem is not None:
                    return {"semantic_passed": False, "semantic_audit": {
                        "verdict": "uncertain", "reason": "source_scope_problem",
                        "verification_method": "deterministic_source_scope_guard",
                        "source_scope_problem": scope_problem, "judge_calls": 0,
                    }}
                problems = unsupported_calendar_labels(
                    str(state.get("answer") or ""), question,
                    {ref: sources[ref] for ref in cited},
                )
                if problems:
                    return {"semantic_passed": False, "semantic_audit": {
                        "verdict": "unsupported",
                        "verification_method": "llm_as_judge_with_deterministic_guards",
                        "reason": "unsupported_calendar_label",
                        "calendar_label_problems": problems,
                        "judge_calls": 0,
                    }}
                if self.IDENTITY_QUOTE_CONFINEMENT:
                    from agentic_eval.identity_quote_policy import named_identity_quote_problem
                    identity_problem = named_identity_quote_problem(
                        question, str(state.get("answer") or ""),
                        {reference: sources[reference] for reference in cited},
                    ) or named_identity_quote_problem(
                        str(state.get("question") or ""), str(state.get("answer") or ""),
                        {reference: sources[reference] for reference in cited},
                    )
                    if identity_problem is not None:
                        return {"semantic_passed": False, "semantic_audit": {
                            "verdict": "uncertain", "reason": "named_identity_quote_required",
                            "verification_method": "llm_as_judge_with_deterministic_guards",
                            "identity_quote_problem": identity_problem, "judge_calls": 0,
                        }}
                location_problem = self._v15_upbringing_location_problem(
                    str(state.get("answer") or ""), question,
                    {ref: sources[ref] for ref in cited},
                )
                if location_problem:
                    return {"semantic_passed": False, "semantic_audit": {
                        "verdict": "uncertain",
                        "verification_method": "llm_as_judge_with_deterministic_guards",
                        "reason": "unsupported_upbringing_location_scope",
                        "location_scope_problem": location_problem,
                        "judge_calls": 0,
                    }}
        result = self._semantic_validation_claim_repair(state)
        if result.get("semantic_passed"):
            audit = dict(result.get("semantic_audit") or {})
            audit["reviewed_answer_sha256"] = hashlib.sha256(str(state.get("answer") or "").encode("utf-8")).hexdigest()
            result["semantic_audit"] = audit
        return result
