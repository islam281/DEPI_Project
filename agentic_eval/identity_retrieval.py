"""One bounded local identity search when focused evidence lacks useful context."""

from collections.abc import Callable

from agentic_eval.identity_quote_policy import named_identity_subject


def recover_identity_context(question: str, primary: dict, retrieve_context: Callable,
                             has_context: Callable[[str, list], bool], *, query_hint: Callable | None = None) -> dict:
    """Select a complete native payload; never merge/relabel sources or approve it.

    The supplied retriever performs local retrieval only. Model generation still
    receives the student's original question, and every validator must run.
    """
    subject = named_identity_subject(question)
    if (subject is None or primary.get("status") != "retrieved"
            or not primary.get("sources") or has_context(question, primary["sources"])):
        return primary
    variant = f"{subject} اسمه ولقبه ومنصبه ودوره"
    if query_hint is not None:
        try:
            variant = query_hint(question) or variant
        except (OSError, KeyError, ValueError):
            pass
    try:
        alternative = retrieve_context(variant)
    except Exception:
        # Keep already available evidence if this optional local lookup fails.
        return primary
    if (alternative.get("status") != "retrieved"
            or not has_context(question, alternative.get("sources", []))):
        return primary
    return {**alternative, "diagnostics": {
        **alternative.get("diagnostics", {}),
        "agentic_identity_context": {
            "used": True, "effective_query": variant,
            "primary_pages": [source.get("page_number") for source in primary["sources"]],
        },
    }}
