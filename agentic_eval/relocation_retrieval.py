"""A bounded Agentic query fallback; the existing RAG implementation is unchanged."""

from collections.abc import Callable
import re
import unicodedata


def _anchor_text(text: str) -> str:
    """Normalize source-anchor matching only, not the RAG preprocessing pipeline."""
    value = unicodedata.normalize("NFKC", text or "")
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    return value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))


def relocation_query_variant(question: str) -> tuple[str, str] | None:
    """Rephrase a narrow relocation question without adding an answer or relation.

    The subject, the original 'after/from' relation and a single explicit anchor
    are retained. Unresolved deictic anchors and other question forms use the
    existing path. This is a lexical fallback, not general Arabic parsing.
    """
    match = re.fullmatch(
        r"(?:إلى|الى|الي)\s+(?:أي|اي)\s+(?:مدينة|مكان|بلد)\s+انتقل\s+"
        r"(?P<subject>[^؟?!.]+?)\s+(?P<link>بعد|من)\s+"
        r"(?P<anchor>[\u0621-\u064A\u064B-\u065F]+)\s*[؟?!.]?",
        str(question or "").strip(),
    )
    if not match:
        return None
    anchor = match["anchor"]
    if _anchor_text(anchor) in {"ذلك", "هذا", "هذه", "هناك", "حينها", "بعدها"}:
        return None
    return f"انتقال {match['subject']} {match['link']} {anchor}", anchor


def _sources_contain_anchor(payload: dict, anchor: str) -> bool:
    """Check the explicit user anchor in real source text, not page titles or hints."""
    pattern = re.compile(r"(?<!\w)" + re.escape(_anchor_text(anchor)) + r"(?!\w)")
    return any(pattern.search(_anchor_text(source.get("content", "")))
               for source in payload.get("sources", []))


def retrieve_with_relocation_fallback(question: str, retrieve_context: Callable[[str], dict]) -> dict:
    """Try one equivalent query only when primary sources miss the explicit anchor.

    Both calls use the supplied real RAG service. The alternative's complete
    native payload is selected only if it recovers the anchor; sources are never
    merged, fabricated, relabeled or approved here. Generation still receives
    the original standalone question and every existing validation gate.
    """
    primary = retrieve_context(question)
    variant = relocation_query_variant(question)
    if variant is None:
        return primary
    alternative_query, anchor = variant
    if _sources_contain_anchor(primary, anchor):
        return primary
    alternative = retrieve_context(alternative_query)
    if alternative.get("status") != "retrieved" or not _sources_contain_anchor(alternative, anchor):
        return primary
    return {
        **alternative,
        "diagnostics": {
            **alternative.get("diagnostics", {}),
            "agentic_relocation_fallback": {
                "used": True, "original_query": question,
                "effective_query": alternative_query, "anchor": anchor,
                "primary_pages": [source.get("page_number") for source in primary.get("sources", [])],
            },
        },
    }
