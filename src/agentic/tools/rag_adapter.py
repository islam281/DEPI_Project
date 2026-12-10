"""Extracted v15 behavior; no notebook execution or client initialization."""

import json
import logging
from agentic_eval.relocation_retrieval import retrieve_with_relocation_fallback
from agentic_eval.children_retrieval import recover_children_summary
from agentic_eval.identity_retrieval import recover_identity_context
from langchain_core.messages import AIMessage
from uuid import uuid4
from src.agentic.state import State


class PageScopedRag:
    """The book's RAG restricted to a page range (one chapter) for one question.

    Every retrieval helper goes through this view, so fallbacks and literal
    lookups cannot bring in passages from outside the chapter.
    """

    def __init__(self, rag, pages):
        self._rag, self.pages = rag, pages

    def retrieve_context(self, question):
        return self._rag.retrieve_context(question, pages=self.pages)

    def retrieve_literal_context(self, phrase):
        return self._rag.retrieve_literal_context(phrase, pages=self.pages)

    def __getattr__(self, name):
        return getattr(self._rag, name)


class RagAdapterNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    # (first_page, last_page) while one chapter-scoped question runs; None otherwise.
    PAGE_SCOPE = None

    def _active_rag(self):
        scope = getattr(self, "PAGE_SCOPE", None)
        return PageScopedRag(self.rag, scope) if scope else self.rag

    def _identity_query_hint(self, question: str):
        from agentic_eval.identity_roles import attested_office_query
        return attested_office_query(question, getattr(self.manager, "registry", None), self.SELECTED_BOOK_ID)

    def _retrieve_identity_context(self, query: str):
        rag = self._active_rag()
        literal = getattr(rag, "retrieve_literal_context", None)
        if callable(literal):
            result = literal(query)
            if result.get("status") == "retrieved":
                return result
        return rag.retrieve_context(query)

    def _has_identity_context(self, question: str, sources: list) -> bool:
        """Detect an existing source candidate; this is no validation verdict."""
        source_map = {source["reference"]: source for source in sources}
        return bool(self._identity_prose_candidate(question, source_map))

    def _entity_payload(self, query: str):
        """Entity-focused sources for a named "who is X" question, else None.

        Any other question, a retrieval object without the local index parts,
        a subject named in too few children, or a local failure keeps the
        unchanged retrieval path. Validators run on these sources as usual.
        """
        if not getattr(self, "ENTITY_RETRIEVAL", False) or getattr(self, "PAGE_SCOPE", None):
            # The name search scans the whole book; a chapter question uses the scoped path.
            return None
        if not all(hasattr(self.rag, name) for name in ("children", "parents", "retrieval", "rerank")):
            return None
        from agentic_eval.entity_retrieval import entity_focused_retrieval
        try:
            payload = entity_focused_retrieval(
                self.rag, query, book_topic=getattr(self, "ENTITY_BOOK_TOPIC", True))
        except Exception as error:
            # Category only; never the question or source text.
            logging.getLogger(__name__).warning(
                "agent_entity_retrieval_failed error=%s", type(error).__name__)
            return None
        return payload if payload and payload.get("status") == "retrieved" else None

    def search_lesson_material(self, query: str) -> str:
        """
    Search approved NATEQ lesson sources.
    Return focused context with complete source metadata. One equivalent
    relocation query may be tried if the first sources miss its explicit
    anchor. A direct children-list query may try one equivalent search when
    a mixed roster lacks the named family summary, preserving existing source
    witnesses. A named identity can try one equivalent local query when the
    first focused windows lack complementary definition context. Each helper
    selects one native RAG payload and leaves all validators required.
    """

        focused = self._entity_payload(query)
        if focused is not None:
            return json.dumps({"status": focused["status"], "context": focused["context"],
                               "sources": focused["sources"],
                               "diagnostics": focused.get("diagnostics", {})},
                              ensure_ascii=False, default=str)
        retrieve = self._active_rag().retrieve_context
        result = retrieve_with_relocation_fallback(query, retrieve)
        result = recover_children_summary(query, result, retrieve)
        if self.IDENTITY_QUOTE_CONFINEMENT:
            result = recover_identity_context(
                query, result, self._retrieve_identity_context, self._has_identity_context,
                query_hint=self._identity_query_hint,
            )

        return json.dumps(
            {
                "status": result["status"],
                "context": result["context"],
                "sources": result["sources"],
                "diagnostics": result.get("diagnostics", {})
            },
            ensure_ascii=False,
            default=str
        )

    def rag_tool_call_node(self, state: State):
        """Create an explicit tool call; the ToolNode executes it next.

    No LLM is allowed to skip retrieval on a lesson question.
    """
        query = (state.get("standalone_question") or state["question"]).strip()
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "search_lesson_material",
                        "args": {"query": query},
                        "id": f"rag_{uuid4().hex[:16]}",
                        "type": "tool_call",
                    }],
                )
            ]
        }
