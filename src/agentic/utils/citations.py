"""Extracted v15 behavior; no notebook execution or client initialization."""

import hashlib
from src.application.citation_validation import validate_structural_citations
from src.agentic.state import State


class CitationsNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def citation_validation_node(self, state: State):

        # Insufficient evidence requires no citation validation
        'Preserve the existing v15 citation validation node behavior.'
        if state["status"] != "answered":
            return {
                "validation_passed": False,
                "citation_audit": {
                    "valid": False,
                    "reason": "insufficient_evidence"
                }
            }

        sources = state["sources"]

        # Match the existing RAGService validation contract
        source_metadata = (
            sources[0].get("metadata", {})
            if sources else {}
        )

        validation_input = {
            "id": hashlib.sha256(
                state["question"].encode("utf-8")
            ).hexdigest()[:12],
            "question": state["question"],
            "answer": state["answer"],
            "status": state["status"],
            "citations": state["citations"],
            "sources": sources,
            "book_id": source_metadata.get("document_id"),
            "book_title": source_metadata.get("document_title")
        }

        audit = validate_structural_citations(
            validation_input
        )

        valid = (
            audit.get("valid", False)
            and bool(state["citations"])
        )

        return {
            "validation_passed": valid,
            "citation_audit": audit
        }
