"""Normalize Agentic citation metadata without approving or dropping references."""

import re


def unique_citation_references(references: list[str]) -> list[str]:
    """Keep each supplied reference once, preserving its original order.

    Unknown and malformed references remain present for the unchanged source
    validator to reject. No reference is invented or replaced with another.
    """
    return list(dict.fromkeys(references))


def citation_references_from_answer(references: list[str], answer: str) -> list[str]:
    """Validate every emitted ID by carrying inline references into metadata.

    This does not approve an inline reference. Unknown IDs are retained so the
    existing structural validator can reject them, including when the model
    omitted an inline ID from its structured citation list.
    """
    inline = re.findall(r"(?<!\w)E\d+(?!\w)", answer or "")
    return unique_citation_references([*references, *inline])


# A group made only of reference IDs, in parentheses or brackets, e.g. "(E2)",
# "(E1، E2)" or "[E4, E5]". Any other parenthetical text is never touched.
_REFERENCE_GROUP = re.compile(
    r"[\(\[]\s*(E\d+(?:\s*(?:[\u060c,\u061b;]|\u0648)\s*E\d+)*)\s*[\)\]]")


def canonical_inline_references(answer: str) -> str:
    """Rewrite inline reference groups to the pipeline's "[E1] [E2]" form.

    The validators split claim spans at "[E<n>]" markers and the display keeps
    them. Some models write "(E2)" or "(E1، E2)" instead; those would otherwise
    stay inside claim text. Only the ID markers change: no words, no IDs added
    or removed, and the order of IDs is preserved.
    """
    def bracketed(match):
        return " ".join(f"[{ref}]" for ref in re.findall(r"E\d+", match.group(1)))
    return _REFERENCE_GROUP.sub(bracketed, answer or "")
