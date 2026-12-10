"""Extracted v15 behavior; no notebook execution or client initialization."""

from src.agentic.state import State


class RoutingNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _route_after_legacy_semantic(self, state: State) -> str:
        'Preserve the existing v15 route after semantic validation behavior.'
        if state.get("semantic_passed"):
            return "answer_quality"
        audit = state.get("semantic_audit") or {}
        repairable = (self.GROUNDING_REPAIR_ENABLED
                      and state.get("validation_passed")
                      and state.get("status") == "answered"
                      and audit.get("verification_method") == "llm_as_judge"
                      and audit.get("verdict") in {"unsupported", "uncertain"}
                      and int(state.get("repair_attempts") or 0) < self.MAX_GROUNDING_REPAIR_ATTEMPTS)
        return "repair_answer" if repairable else "final_response"

    def route_after_repair(self, state: State) -> str:
        'Preserve the existing v15 route after repair behavior.'
        return ("citation_validation"
                if (state.get("repair_audit") or {}).get("result") == "candidate_generated"
                and (state.get("repair_audit") or {}).get("question_relevance_passed")
                else "final_response")

    def route_after_semantic_validation(self, state: State) -> str:
        """Route bounded witnessed failures to repair; never repair API/JSON errors.

    Preserve the structural gate and single-repair limit. Deterministic source
    scope audits are eligible only for the two explicitly witnessed patterns.
    """
        if state.get("semantic_passed"):
            return "answer_quality"
        audit = state.get("semantic_audit") or {}
        supported_methods = {
            "llm_as_judge", "llm_as_judge_with_deterministic_guards",
        }
        witnessed_scope_guard = (
            audit.get("verification_method") == "deterministic_source_scope_guard"
            and audit.get("reason") == "source_scope_problem"
            and (audit.get("source_scope_problem") or {}).get("kind")
            in {"child_list_parent_role", "burial_transfer_omitted"}
        )
        if witnessed_scope_guard:
            supported_methods.add("deterministic_source_scope_guard")
        repairable = (
            bool(self.GROUNDING_REPAIR_ENABLED)
            and state.get("validation_passed") is True
            and state.get("status") == "answered"
            and audit.get("verification_method") in supported_methods
            and audit.get("verdict") in {"unsupported", "uncertain"}
            and audit.get("reason") != "atomic_span_limit_exceeded"
            and int(state.get("repair_attempts") or 0) < self.MAX_GROUNDING_REPAIR_ATTEMPTS
        )
        return "repair_answer" if repairable else "final_response"

    def route_after_structural_validation(self, state: State):
        'Preserve the existing v15 route after structural validation behavior.'
        return "semantic_validation" if state.get("validation_passed") else "final_response"
