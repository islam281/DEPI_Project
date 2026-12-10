"""Extract an already-reviewed identity core without inventing new predicates."""
import re

from agentic_eval.identity_quote_policy import named_identity_subject, _plain


def accepted_identity_core(question: str, answer: str, catalogue: dict, claims: list[dict]) -> str | None:
    """Keep supported spans in original order and preserve their named topic.

    The topic is a label, not a new historical assertion. Removing rejected
    spans can change context, so the caller MUST revalidate references, meaning
    and quality. This function does not approve or silently truncate anything.
    """
    subject = named_identity_subject(question)
    if subject is None or not catalogue or len(claims) != len(catalogue):
        return None
    by_quote = {}
    for claim in claims:
        quote = claim.get("answer_quote")
        if quote in by_quote:
            return None
        by_quote[quote] = claim.get("verdict")
    if set(by_quote) != {part["quote"] for part in catalogue.values()}:
        return None
    selected = [part["quote"] for part in catalogue.values() if by_quote[part["quote"]] == "supported"]
    if not selected or len(selected) == len(catalogue):
        return None
    if any(answer[part["start"]:part["end"]] != part["quote"] for part in catalogue.values()):
        return None
    if _removes_inside_a_sentence(answer, list(catalogue.values()), by_quote):
        return None
    # Never remove a part of an open literal quotation and reinterpret its words.
    if any(mark in answer for mark in ("«", "»", "“", "”", '"')):
        return None
    name_pattern = re.escape(subject).replace(r"\ ", r"\s+")
    if subject.split()[0] in {"ابو", "ابي", "ابا"}:
        name_pattern = r"اب[ويا]" + name_pattern[3:]
    if re.search(r"(?<!\w)" + name_pattern + r"(?!\w)", _plain(answer)) is None:
        return None
    topic = re.sub(r"^\s*من\s+(?:هو|هي)\s+", "", question).strip(" ؟?!. ")
    body = " ".join(_close_cut_sentences(answer, list(catalogue.values()), by_quote)).rstrip(" ،؛;,. ") + "."
    # The topic is only a label; do not repeat it when the kept text already opens with it.
    if _plain(body).startswith(_plain(topic)):
        return body
    return f"{topic}: {body}"


# A sentence ends at terminal punctuation, a line break or an inline [E<n>] marker.
_SENTENCE_END = re.compile(r"[.!؟?\n]|\[E\d+\]")


def _close_cut_sentences(answer: str, parts: list[dict], verdicts: dict) -> list[str]:
    """Kept spans in order; a kept span whose sentence lost its tail ends with "."

    Only punctuation changes: a trailing comma or semicolon left by a removed
    tail would otherwise run into the next sentence.
    """
    parts = sorted(parts, key=lambda part: part["start"])
    kept = []
    for index, part in enumerate(parts):
        if verdicts[part["quote"]] != "supported":
            continue
        text = part["quote"].strip()
        following = parts[index + 1] if index + 1 < len(parts) else None
        cut_here = (following is not None and verdicts[following["quote"]] != "supported"
                    and not _SENTENCE_END.search(answer[part["start"]:following["start"]]))
        if cut_here:
            text = text.rstrip(" ،؛;,") + "."
        kept.append(text)
    return kept


def _removes_inside_a_sentence(answer: str, parts: list[dict], verdicts: dict) -> bool:
    """True when a rejected span is followed by a kept span in the same sentence.

    Dropping a sentence's trailing spans keeps a readable prefix. Dropping an
    earlier or middle span can leave a dangling reference or connective (for
    example a clause that opens with "ف" or "حتى" whose antecedent was removed),
    so such a core is not built and the other fallbacks decide instead.
    """
    parts = sorted(parts, key=lambda part: part["start"])
    removed_in_sentence = False
    for index, part in enumerate(parts):
        if index and _SENTENCE_END.search(answer[parts[index - 1]["start"]:part["start"]]):
            removed_in_sentence = False
        kept = verdicts[part["quote"]] == "supported"
        if kept and removed_in_sentence:
            return True
        if not kept:
            removed_in_sentence = True
    return False
