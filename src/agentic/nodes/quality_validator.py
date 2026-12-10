"""Extracted v15 behavior; no notebook execution or client initialization."""

from langchain_core.messages import SystemMessage, HumanMessage
import re, time
from agentic_eval.quality_scope_guards import verified_child_exclusions, quality_exclusion_context, quality_feedback_conflicts
from src.agentic.state import State
from src.agentic.schemas.outputs import AnswerQualityAssessment


class QualityValidatorNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _quality_title_echo_only(self, question: str, answer: str) -> bool:
        """Narrow, fail-closed title-only identity check retained from v6."""
        if self._repair_question_kind(question) != "identity":
            return False
        subject = self._normalize_fast_text(self._identity_subject(question))
        text = self._normalize_fast_text(answer)
        if not subject or subject not in text:
            return False
        text = text.replace(subject, " ")
        text = re.sub(r"\be\d+\b", " ", text)
        text = re.sub(r"\b(?:ورد|المصادر|في|حسب|المصدر|الكتاب|هو|كان|الملك|العادل|السلطان|الامير|القائد|المعروف|باسم)\b", " ", text)
        return not " ".join(text.split())

    def _quality_needs_llm(self, state: State) -> bool:
        """Use the configured policy; all grounded answers are checked by default."""
        if self.QUALITY_CHECK_SCOPE == "all":
            return True
        if self.QUALITY_CHECK_SCOPE != "repair_or_open":
            raise ValueError("QUALITY_CHECK_SCOPE must be 'all' or 'repair_or_open'")
        question = self._normalize_fast_text(state.get("standalone_question") or state.get("question") or "")
        open_question = (
            self._repair_question_kind(question) != "general"
            or question.startswith(("لماذا ", "كيف ", "علل ", "فسر ", "اشرح ",
                                    "اذكر ", "عدد ", "ما هي ", "ما اهم ", "ما اسباب ",
                                    "قارن ", "وضح ", "حدثني عن ", "من هو ", "من هي ", "ما سبب "))
        )
        return bool(int(state.get("repair_attempts") or 0) > 0 or open_question)

    def _quality_evidence(self, state: State) -> str:
        """Exactly the FULL content of final cited refs, as seen by the semantic judge.

    Never silently truncate, because truncation caused false 'partial' ratings
    in L08. This costs more tokens than v6; measure before production usage.
    """
        cited = set(state.get("citations") or [])
        excerpts = []
        for source in state.get("sources") or []:
            if not isinstance(source, dict) or source.get("reference") not in cited:
                continue
            content = str(source.get("content") or "")
            if not content.strip():
                continue
            excerpts.append(
                f"<cited_evidence>\nreference: {source['reference']}\n"
                f"page: {source.get('page_number', 'unknown')}\n"
                f"content:\n{content}\n</cited_evidence>"
            )
        return "\n\n".join(excerpts)

    def _quality_verdict(self, assessment: AnswerQualityAssessment) -> str:
        """Map relevance and completeness to a verdict without changing feedback."""
        if assessment.relevance == "irrelevant":
            return "irrelevant"
        if assessment.relevance == "relevant" and assessment.completeness == "complete":
            return "adequate"
        if assessment.relevance == "relevant" and assessment.completeness == "partial":
            return "partial"
        return "uncertain"

    def answer_quality_node(self, state: State):
        """Check quality after grounding and retain witnessed source-role exclusions.

    Contradictory missing requirements yield uncertainty, never approval or a
    retry. Preserve the original judge verdict and feedback for auditing.
    """
        if not (state.get("validation_passed") and state.get("semantic_passed")
                and state.get("status") == "answered"):
            return {"quality_passed": False, "quality_verdict": "skipped",
                    "quality_audit": {"verdict": "skipped", "reason": "grounding_not_approved"}}

        question = str(state.get("standalone_question") or state.get("question") or "")
        answer = str(state.get("answer") or "")
        if self._quality_title_echo_only(question, answer):
            return {"quality_passed": False, "quality_verdict": "partial",
                    "quality_audit": {"verdict": "partial", "relevance": "relevant",
                                      "completeness": "partial",
                                      "missing_aspects": ["توضيح دور الشخصية أو سياقها في الدرس"],
                                      "method": "deterministic_title_echo_check"}}

        if not self.IDENTITY_QUOTE_CONFINEMENT:
            from agentic_eval.identity_quality import grounded_identity_minimum
            minimum = grounded_identity_minimum(question, answer, state.get("semantic_audit") or {})
            if minimum is not None:
                return {"quality_passed": True, "quality_verdict": "adequate", "quality_audit": minimum}

        if not self._quality_needs_llm(state):
            return {"quality_passed": False, "quality_verdict": "not_checked",
                    "quality_audit": {"verdict": "not_checked", "reason": "quality_scope_fast_path"}}

        full_evidence = self._quality_evidence(state)
        if not full_evidence:
            return {"quality_passed": False, "quality_verdict": "uncertain",
                    "quality_audit": {"verdict": "uncertain", "reason": "missing_full_cited_evidence"}}

        role_exclusions = verified_child_exclusions(state)
        role_context = quality_exclusion_context(role_exclusions)
        messages = [
            SystemMessage(content=self.QUALITY_JUDGE_PROMPT),
            HumanMessage(content=f"LATEST USER QUESTION:\n{question}\n\n"
                                 f"CANDIDATE ANSWER:\n{answer}\n\n"
                                 f"FULL CITED EVIDENCE (context, not grading targets):\n{full_evidence}{role_context}"),
        ]
        retries, retry_wait = 0, 0.0
        try:
            while True:
                try:
                    assessment = self.quality_llm.invoke(messages)
                    break
                except Exception as exc:
                    if not (self._is_rate_limit_error(exc) and retries < self.QUALITY_429_MAX_RETRIES):
                        raise
                    wait, _source = self._retry_wait_seconds(exc, retries + 1)
                    if wait > self.QUALITY_MAX_RETRY_WAIT_SECONDS:
                        raise
                    retries += 1
                    retry_wait += wait
                    time.sleep(wait)
        except Exception as exc:
            return {"quality_passed": False, "quality_verdict": "error",
                    "quality_audit": {"verdict": "error", "reason": "quality_judge_api_error",
                                      **self._safe_model_error_info(exc),
                                      "error_type": type(exc).__name__,
                                      "rate_limit_retries": retries,
                                      "retry_wait_seconds": round(retry_wait, 2)}}

        verdict = self._quality_verdict(assessment)
        raw_missing = [str(x) for x in (assessment.missing_aspects or [])]
        missing = [aspect[:160] for aspect in raw_missing[:2]]
        conflicts = quality_feedback_conflicts(raw_missing, role_exclusions)
        audit = {"verdict": verdict, "relevance": assessment.relevance,
                 "completeness": assessment.completeness, "missing_aspects": missing,
                 "method": "evidence_aware_minimum_completeness_v7",
                 "evidence_mode": "full_cited_sources", "evidence_chars": len(full_evidence),
                 "rate_limit_retries": retries, "retry_wait_seconds": round(retry_wait, 2)}
        if role_exclusions:
            audit["source_role_constraints"] = role_exclusions
        if conflicts:
            audit.update(verdict="uncertain", reason="source_role_feedback_conflict",
                         judge_verdict=verdict, judge_missing_aspects=raw_missing,
                         feedback_conflicts=conflicts)
            return {"quality_passed": False, "quality_verdict": "uncertain", "quality_audit": audit}
        if verdict == "adequate":
            audit["missing_aspects"] = []
        return {"quality_passed": verdict == "adequate", "quality_verdict": verdict,
                "quality_audit": audit}
