"""Extracted v15 behavior; no notebook execution or client initialization."""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.agentic.state import State


class QueryRewriterNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def question_rewriter_node(self, state: State):
        """Rewrite the current question while preserving an unanswered relative target.

    The normal LLM path remains. A narrow postcondition reuses the preceding
    user question's relation after refusal, without adding historical knowledge.
    """
        current_question = state["question"]
        history = self._recent_dialogue(state)

        if not history:
            rewritten = current_question
        else:
            try:
                reply = self.llm.invoke([
                    SystemMessage(content=self.REWRITER_PROMPT),
                    HumanMessage(content=(
                        f"Recent dialogue:\n{history}\n\n"
                        f"LATEST QUESTION:\n{current_question}"
                    )),
                ])
                rewritten = str(reply.content).strip() or current_question
            except Exception:
                # Safer than inventing a guessed entity; retrieval may say no evidence.
                rewritten = current_question

        if history:
            from agentic_eval.relative_followups import relative_followup_after_refusal
            messages = list(state.get("messages") or [])
            current_index = next(
                (index for index in range(len(messages)-1, -1, -1)
                 if isinstance(messages[index], HumanMessage)), -1,
            )
            prior_messages = messages[:current_index]
            previous_question = next(
                (str(message.content) for message in reversed(prior_messages)
                 if isinstance(message, HumanMessage)), "",
            )
            previous_answer = next(
                (str(message.content) for message in reversed(prior_messages)
                 if isinstance(message, AIMessage) and message.content and not message.tool_calls), "",
            )
            guarded = relative_followup_after_refusal(previous_question, previous_answer, current_question)
            if guarded is not None:
                rewritten = guarded

        return {"standalone_question": rewritten}
