"""Extracted v15 behavior; no notebook execution or client initialization."""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from agentic_eval.initial_context import needs_initial_clarification
import re, unicodedata
from src.agentic.state import State


class IntentRouterNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _normalize_fast_text(self, text: str) -> str:
        """Normalize only for exact conversational lookup; do NOT rewrite RAG queries."""
        value = unicodedata.normalize("NFKC", text).casefold()
        value = "".join(c for c in value if unicodedata.category(c) != "Mn" and c != "ـ")
        value = value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"}))
        value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
        return " ".join(value.split())

    def _fast_conversational_reply(self, text: str) -> str | None:
        """Match the entire normalized message, never a fragment of a lesson question."""
        if not self.FAST_PATH_ENABLED:
            return None
        return self._NORMALIZED_FAST_REPLIES.get(self._normalize_fast_text(text))

    def _latest_question(self, state: State) -> str:
        'Preserve the existing v15 latest question behavior.'
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                return str(msg.content)
        raise ValueError("No HumanMessage found for the current turn")

    def _recent_dialogue(self, state: State, limit: int = 6) -> str:
        """Only recent user and final assistant text; never include tool dumps."""
        turns = []
        for msg in state["messages"]:
            if isinstance(msg, HumanMessage):
                turns.append(("Student", str(msg.content)[:500]))
            elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                turns.append(("NATEQ", str(msg.content)[:350]))
        # Latest user message is supplied separately.
        if turns and turns[-1][0] == "Student":
            turns.pop()
        return "\n".join(f"{role}: {value}" for role, value in turns[-limit:])

    def intent_router_node(self, state: State):
        """Route each turn, preserving clear conversation and source-attested scope.

    A positive identity-phrase match in existing selected-book pages can correct
    a non-lesson model route. It supplies no answer or RAG evidence and never
    replaces the required lesson retrieval and validation workflow.
    """
        question = self._latest_question(state).strip()
        # A normalized FULL-MESSAGE match is safe for short conversational phrases.
        fast_reply = self._fast_conversational_reply(question)
        has_prior_assistant = any(
            getattr(message, "type", None) == "ai"
            for message in (state.get("messages") or [])[:-1]
        )
        if needs_initial_clarification(question, has_prior_assistant):
            intent, reason = "conversational", "clarification_required_unresolved_initial_reference"
        elif fast_reply is not None:
            intent, reason = "conversational", "fast_path_exact_conversation"
        else:
            history = self._recent_dialogue(state)
            registry = getattr(self.manager, "registry", None)
            book_title = self.SELECTED_BOOK_ID
            if registry is not None:
                try:
                    book_title = registry.get_book(self.SELECTED_BOOK_ID).get("title") or book_title
                except (OSError, ValueError, KeyError):
                    pass
            try:
                decision = self.router_llm.invoke([
                    SystemMessage(content=self.ROUTER_PROMPT.format(
                        book_id=self.SELECTED_BOOK_ID, book_title=book_title)),
                    HumanMessage(content=f"Recent dialogue:\n{history or '(none)'}\n\nLATEST USER MESSAGE:\n{question}"),
                ])
                intent, reason = decision.intent, decision.reason
            except Exception as exc:
                # Fail closed: uncertain classification goes to source retrieval.
                intent, reason = "lesson", f"router_error_{type(exc).__name__}"

        if intent != "lesson" and fast_reply is None:
            from agentic_eval.attested_identity_scope import attested_identity_scope
            registry = getattr(self.manager, "registry", None)
            try:
                attestation = attested_identity_scope(question, registry, self.SELECTED_BOOK_ID)
            except (OSError, ValueError, KeyError):
                attestation = None
            if attestation is not None:
                intent = "lesson"
                reason = ("attested_identity_in_selected_source:"
                          + str(attestation["page_number"]))

        # Reset stale fields from the previous checkpointer turn.
        return {
            "question": question,
            "intent": intent,
            "router_reason": reason,
            "standalone_question": "",
            "answer": "",
            "status": "pending",
            "citations": [],
            "sources": [],
            "citation_audit": {},
            "validation_passed": False,
            "semantic_passed": False,
            "semantic_audit": {},
            "quality_passed": False,
            "quality_audit": {},
            "quality_verdict": "not_run",
            "final_answer": "",
            "cited_sources": [],
            "repair_attempts": 0,
            "repair_audit": {"attempted": False},
            "rejected_citations": [],
        }

    def route_by_intent(self, state: State):
        'Preserve the existing v15 route by intent behavior.'
        return state.get("intent", "lesson")
