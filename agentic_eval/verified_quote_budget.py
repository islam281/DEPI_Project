"""Pack complete, previously witnessed quotations into an unverified repair."""

import unicodedata
from collections.abc import Callable
from agentic_eval.generic_claim_guards import strip_layout_artifacts


def _word_character(character: str) -> bool:
    """Recognize letters, digits and combining marks at literal quote edges."""
    return unicodedata.category(character)[0] in {"L", "M", "N"}


def _whole_word_excerpt(text: str, excerpt: str) -> dict | None:
    """Expand a unique exact match to word edges, preserving the full excerpt.

    This only repairs mechanical word clipping in an earlier source anchor.
    It does not resolve pronouns, infer claims or shorten source statements.
    """
    start = text.find(excerpt)
    if start < 0 or text.find(excerpt, start + 1) >= 0:
        return None
    end = start + len(excerpt)
    left, right = start, end
    while left > 0 and _word_character(text[left]) and _word_character(text[left - 1]):
        left -= 1
    while right < len(text) and _word_character(text[right - 1]) and _word_character(text[right]):
        right += 1
    if start - left > 24 or right - end > 24:
        return None
    return {
        "quote": text[left:right],
        "source_start": left,
        "source_end": right,
        "original_verified_quote": excerpt,
        "expanded_to_word_boundaries": (left, right) != (start, end),
    }


def pack_verified_quote_candidate(
    state: dict,
    rejected_repair: dict,
    source_map: dict,
    is_bounded: Callable[[str], bool],
) -> dict | None:
    """Pack whole general-question excerpts after the existing size rejection.

    Only exact current-source anchors of previously supported claims qualify.
    Keep the existing ranking and omit whole excerpts that do not fit, never
    cut an excerpt to meet the limit. Word-edge expansion can add source text
    but cannot remove any original quote characters. This proposes a candidate
    only: callers must reset citation, semantic and quality validation. Missing
    context or answer coverage can still cause those validators to reject it.
    """
    audit = state.get("semantic_audit") or {}
    consistent = (
        "schema_consistent", "answer_span_coverage_complete",
        "quote_anchor_consistent", "actor_recipient_consistent",
    )
    if (
        state.get("status") != "answered"
        or state.get("validation_passed") is not True
        or state.get("semantic_passed") is True
        or int(state.get("repair_attempts") or 0) != 0
        or audit.get("verdict") not in {"unsupported", "uncertain"}
        or audit.get("verification_method") not in {
            "llm_as_judge", "llm_as_judge_with_deterministic_guards",
        }
        or not all(audit.get(key) is True for key in consistent)
        or rejected_repair.get("result") != "bounded_repair_rejected"
        or rejected_repair.get("mode") != "question_aware_extractive_no_llm_v8"
        or rejected_repair.get("question_kind") != "general"
        or rejected_repair.get("initial_answer") != state.get("answer")
    ):
        return None
    references = set(state.get("citations") or [])
    if (
        not references or not references.issubset(source_map)
        or set(rejected_repair.get("initial_citations") or []) != references
    ):
        return None
    verified = {
        (entry.get("reference"), quote)
        for index, claim in enumerate(audit.get("claims") or [])
        if claim.get("verdict") == "supported"
        for entry in (audit.get("validated_quote_anchors") or {}).get(str(index), [])
        # Repair may cut footer/watermark lines from a verified quote.
        for quote in {entry.get("quote"), strip_layout_artifacts(str(entry.get("quote") or "")).strip()}
    }
    excerpts = rejected_repair.get("selected_quotes") or []
    if not 1 < len(excerpts) <= 3:
        return None
    witnessed = []
    for entry in excerpts:
        reference, quote = entry.get("reference"), entry.get("quote")
        if reference not in references or not quote or (reference, quote) not in verified:
            return None
        whole = _whole_word_excerpt(str(source_map[reference].get("content") or ""), quote)
        if whole is None:
            return None
        witnessed.append({**entry, **whole})

    selected, answer = [], ""
    for entry in witnessed:
        trial = selected + [entry]
        candidate = "ورد في المصادر:\n" + "\n".join(
            f'«{item["quote"]}» [{item["reference"]}]' for item in trial
        )
        if is_bounded(candidate):
            selected, answer = trial, candidate
    if not selected or len(selected) == len(witnessed):
        return None
    return {
        "answer": answer,
        "citations": list(dict.fromkeys(entry["reference"] for entry in selected)),
        "selected_quotes": selected,
        "omitted_whole_quotes": len(witnessed) - len(selected),
        "revalidation_required": "structural_then_semantic_then_quality",
    }
