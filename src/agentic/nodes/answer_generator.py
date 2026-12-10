"""Extracted v15 behavior; no notebook execution or client initialization."""

import json
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from agentic_eval.attributed_kinship import attributed_uncle_quote_candidate
from agentic_eval.response_boundaries import canonical_inline_references, citation_references_from_answer
from agentic_eval.identity_quote_policy import (
    named_identity_subject, descriptive_identity_question, has_additional_identity_request,
)
from src.agentic.state import State


class AnswerGeneratorNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def structured_answer_node(self, state: State):
        """Generate a candidate from the latest real retrieval tool payload.

    A narrow attributed kinship quote may become an unverified candidate after
    a model refusal. Its validation flags are reset and its repair allowance is
    consumed; it must pass the same downstream gates as any generated answer.
    Named identity questions can use direct prose confined to explicit source
    predicates, within the existing one-candidate repair allowance. Supporting
    passages stay in the evidence metadata, not a quotation-only answer body.
    This node does not approve grounding. Structural, semantic and quality
    checks remain separate graph nodes, including after a repair. Duplicate
    citation metadata is normalized once; every inline ID also reaches the
    unchanged structural validator, including unknown references.
    """
        latest_tool = next(
            (
                msg for msg in reversed(state["messages"])
                if isinstance(msg, ToolMessage)
                and msg.name == "search_lesson_material"
            ),
            None,
        )

        if latest_tool is None:
            return {
                "answer": "لا توجد نتائج بحث جديدة لهذا السؤال.",
                "status": "insufficient_evidence",
                "citations": [],
                "sources": [],
            }

        try:
            tool_result = json.loads(latest_tool.content)
        except (json.JSONDecodeError, TypeError):
            tool_result = {}

        sources = tool_result.get("sources") or []
        context = tool_result.get("context") or ""
        if tool_result.get("status") != "retrieved" or not sources or not context:
            return {
                "answer": "لا تتوفر معلومات كافية في المصادر المعتمدة.",
                "status": "insufficient_evidence",
                "citations": [],
                "sources": sources,
            }

        question = state.get("standalone_question") or state["question"]
        original = str(state.get("question") or "")
        identity_question = original if named_identity_subject(original) else question
        if (self.IDENTITY_QUOTE_CONFINEMENT and named_identity_subject(identity_question) and self.GROUNDING_REPAIR_ENABLED
                and int(state.get("repair_attempts") or 0) < self.MAX_GROUNDING_REPAIR_ATTEMPTS):
            proposal = self._identity_prose_candidate(
                identity_question, self._v14_source_map({"sources": sources}))
            if proposal is not None:
                # Direct prose is a candidate only. The graph still runs
                # structural, semantic and quality checks, with one bounded
                # candidate allowance and no duplicate generation/judge retry.
                return {**self._v14_repair_payload(
                    state, proposal["answer"], proposal["citations"],
                    "source_bound_identity_prose_no_llm",
                    {"source_witnesses": proposal["witnesses"]},
                ), "sources": sources}
        generation_prompt = self.GENERATION_PROMPT
        if self.IDENTITY_QUOTE_CONFINEMENT and named_identity_subject(identity_question):
            from src.agentic.prompts.templates import NAMED_IDENTITY_GENERATION_CONTRACT
            generation_prompt += "\n" + NAMED_IDENTITY_GENERATION_CONTRACT
        elif (self.IDENTITY_QUOTE_CONFINEMENT and descriptive_identity_question(identity_question)
              and not has_additional_identity_request(identity_question)):
            from src.agentic.prompts.templates import DESCRIPTIVE_IDENTITY_GENERATION_CONTRACT
            generation_prompt += "\n" + DESCRIPTIVE_IDENTITY_GENERATION_CONTRACT
        if self.IDENTITY_QUOTE_CONFINEMENT:
            generation_messages = [
                SystemMessage(content=generation_prompt),
                HumanMessage(content=f"Question:\n{question}\n\nEvidence:\n{context}"),
            ]
        else:
            from src.generation.prompt import get_rag_prompt
            generation_messages = get_rag_prompt().format_messages(context=context, question=question)
        response = self.structured_llm.invoke(generation_messages)

        if response.status == "insufficient_evidence":
            candidate = attributed_uncle_quote_candidate(question, sources, context)
            if candidate is not None:
                return {
                    "answer": candidate["answer"], "status": "answered",
                    "citations": candidate["citations"], "sources": sources,
                    "validation_passed": False, "semantic_passed": False,
                    "quality_passed": False, "semantic_audit": {}, "quality_audit": {},
                    "repair_attempts": 1,
                    "repair_audit": {
                        "attempted": True, "attempts": 1,
                        "mode": "attributed_kinship_quote_candidate_no_llm",
                        "question_relevance_passed": True,
                        "initial_status": response.status, "initial_answer": response.answer,
                        "result": "candidate_generated",
                        "revalidation_required": "structural_then_semantic_then_quality",
                        "witnesses": {key: value for key, value in candidate.items()
                                      if key not in {"answer", "citations"}},
                    },
                }

        answer = canonical_inline_references(response.answer)
        return {
            "answer": answer,
            "status": response.status,
            "citations": citation_references_from_answer(response.citations, answer),
            "sources": sources,
        }
