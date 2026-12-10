"""Recover an explicit family-summary passage through the unchanged RAG service.

This is a bounded query-selection adapter, not a genealogy parser or a proof of
answer completeness. No documents, source IDs or retrieval settings are changed.
"""

from collections.abc import Callable
import re
import unicodedata


def _plain(text: str) -> str:
    """Normalize lexical comparisons only; never rewrite retrieved source text."""
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = "".join(char for char in value if unicodedata.category(char) != "Mn" and char != "ـ")
    return " ".join(value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"})).split())


def children_query_variant(question: str) -> tuple[str, str] | None:
    """Rephrase a direct list-of-children question while preserving its subject.

    Only an explicit multiword subject and an optional book-scope suffix are
    supported. Generation still receives the untouched original question,
    including its scope. No child names, counts, dates or answers are inserted.
    """
    word = r"[\u0621-\u064A][\u0621-\u064A\u064B-\u065Fـ]*"
    match = re.fullmatch(
        r"(?:من\s+هم|ما\s+(?:أسماء|اسماء)|اذكر\s+(?:أسماء|اسماء))\s+"
        r"(?:أولاد|اولاد|أبناء|ابناء)\s+(?P<subject>" + word
        + r"(?:\s+" + word + r"){1,7}?)"
        r"(?:\s+المذكور(?:ون|ين)\s+في\s+الكتاب)?\s*[؟?.!]?",
        str(question or "").strip(),
    )
    if match is None:
        return None
    subject = " ".join(match["subject"].split())
    if set(_plain(subject).split()) & {
        "هذا", "هذه", "ذلك", "تلك", "في", "عن", "بعد", "قبل",
        "الكتاب", "المذكورون", "المذكورين", "الذين", "التي",
    }:
        return None
    alternative = f"ما أسماء أبناء {subject}؟"
    if _plain(alternative).strip(" ؟?.!") == _plain(question).strip(" ؟?.!"):
        return None
    return alternative, subject


def _child_title_clauses(payload: dict) -> set[str]:
    """Return literal possessive child clauses without deleting their initial waw."""
    pattern = re.compile(r"(?<!\w)و?(?P<clause>(?:ولده|ابنه)\s+الملك[^،.!؟؛]{0,100})")
    return {
        match["clause"]
        for source in payload.get("sources", [])
        for match in pattern.finditer(_plain(source.get("content", "")))
    }


def _has_mixed_child_roster(payload: dict) -> bool:
    """Detect a bounded lexical mix of possessive and named-parent child clauses.

    This only triggers another search. It does not decide whose child any
    person is; the existing source-role and model validators remain required.
    """
    for source in payload.get("sources", []):
        text = _plain(source.get("content", ""))
        for parent in re.finditer(r"(?<!\w)و?ولد\s+[\u0621-\u064A]+", text):
            preceding = text[max(0, parent.start() - 500):parent.start()]
            if len(re.findall(r"(?<!\w)و?(?:ولده|ابنه)\s+", preceding)) >= 2:
                return True
    return False


def _family_summary_reference(payload: dict, subject: str) -> str | None:
    """Find a named-subject family summary in one contiguous source excerpt.

    Require the requested subject near 'left ... children' followed by an
    explicit 'eldest of his children' phrase. This is a coverage indicator,
    not a child-identity or exhaustive-list verdict. Never join source text
    across references to manufacture a witness.
    """
    subject_pattern = re.compile(r"(?<!\w)" + re.escape(_plain(subject)) + r"(?!\w)")
    count_pattern = re.compile(r"(?<!\w)و?خلف\s+[^.!؟]{0,180}?\b(?:ولدا|اولادا|ابناء)\b")
    oldest_pattern = re.compile(r"(?<!\w)اكبر\s+اولاده(?!\w)")
    for source in payload.get("sources", []):
        text = _plain(source.get("content", ""))
        for count in count_pattern.finditer(text):
            named_subject = subject_pattern.search(text, max(0, count.start() - 400), count.start())
            oldest = oldest_pattern.search(text, count.end(), min(len(text), count.end() + 200))
            if named_subject and oldest:
                return source.get("reference")
    return None


def recover_children_summary(
    question: str, primary: dict, retrieve_context: Callable[[str], dict],
) -> dict:
    """Try one equivalent query when a mixed roster lacks the family summary.

    Select the alternative's complete native payload only if it adds that
    summary and preserves every primary child-title clause in a single real
    source each. Never merge, fabricate or relabel sources. The original
    standalone question and all generation/validation gates are unchanged.
    """
    variant = children_query_variant(question)
    if variant is None or primary.get("status") != "retrieved":
        return primary
    alternative_query, subject = variant
    clauses = _child_title_clauses(primary)
    if len(clauses) < 2 or not _has_mixed_child_roster(primary):
        return primary
    if _family_summary_reference(primary, subject):
        return primary
    try:
        alternative = retrieve_context(alternative_query)
    except Exception as exc:
        return {
            **primary,
            "diagnostics": {
                **primary.get("diagnostics", {}),
                "agentic_children_summary_fallback": {
                    "used": False,
                    "attempted": True,
                    "effective_query": alternative_query,
                    "failure_type": type(exc).__name__,
                },
            },
        }
    if alternative.get("status") != "retrieved" or not str(alternative.get("context") or "").strip():
        return primary
    reference = _family_summary_reference(alternative, subject)
    texts = [_plain(source.get("content", "")) for source in alternative.get("sources", [])]
    if not reference or not all(any(clause in text for text in texts) for clause in clauses):
        return primary
    return {
        **alternative,
        "diagnostics": {
            **alternative.get("diagnostics", {}),
            "agentic_children_summary_fallback": {
                "used": True,
                "original_query": question,
                "effective_query": alternative_query,
                "primary_pages": [source.get("page_number") for source in primary.get("sources", [])],
                "family_summary_reference": reference,
                "preserved_child_title_clauses": len(clauses),
                "completeness_verified": False,
            },
        },
    }
