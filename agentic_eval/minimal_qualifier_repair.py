"""Propose one local qualifier omission; never approve the repaired answer."""

import re


def omit_single_rejected_qualifier(answer: str, catalogue: dict, claims: list[dict]) -> dict | None:
    """Remove one rejected modifier when every other exact answer span passed.

    The caller must verify the audit and source mappings first. Quoted source
    text, main predicates, missing coverage and multiple rejected spans are
    left untouched. The returned candidate still needs structural, semantic
    and quality revalidation; omission is not proof of completeness.
    """
    if not catalogue or len(claims) != len(catalogue):
        return None
    rejected = [claim for claim in claims if claim.get("verdict") != "supported"]
    if len(rejected) != 1 or rejected[0].get("verdict") not in {"unsupported", "uncertain"}:
        return None
    quote = rejected[0].get("answer_quote") or rejected[0].get("claim") or ""
    parts = [part for part in catalogue.values() if part["quote"] == quote]
    if len(parts) != 1:
        return None
    part = parts[0]
    if answer[part["start"]:part["end"]] != quote:
        return None
    if not re.match(r"^(?:حتى|حيث|بسبب|نتيجة|(?:في|ضمن)\s+(?:بيئة|ظروف|حالة))\b", quote):
        return None
    prefix, suffix = answer[:part["start"]], answer[part["end"]:]
    # Never cut a clause out of an open literal source quotation.
    quote_pairs = [("«", "»"), ("“", "”"), ("‘", "’")]
    if any(prefix.count(left) != prefix.count(right) for left, right in quote_pairs):
        return None
    if prefix.count('"') % 2 or prefix.count("'") % 2:
        return None
    candidate = " ".join(piece.strip() for piece in [prefix, suffix] if piece.strip())
    if not candidate or candidate == answer:
        return None
    return {
        "answer": candidate, "removed_quote": quote,
        "removed_start": part["start"], "removed_end": part["end"],
    }
