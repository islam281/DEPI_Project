"""Build an unverified kinship quote candidate from current retrieved evidence."""

import re
import unicodedata

_QUESTION = re.compile(r"^(?:من|مين)\s+(?:هو\s+)?عم\s+(?P<subject>[^؟?.!]+)[؟?.!]?$")
_NAME_WORD = r"[\u0621-\u064A][\u0621-\u064A\u064B-\u065Fـ]*"
_SPEECH = re.compile(
    r"قال\s+(?P<speaker>[^:،.!؟\n]{2,65}):"
    r"(?P<statement>[^:.;!?؟؛]{1,180}?مع\s+عمي\s+"
    + _NAME_WORD + r"(?:\s+" + _NAME_WORD + r"){0,4})"
    r"(?=[،.;!?؟؛]|\s*$)"
)


def _plain(text: str) -> str:
    """Normalize lexical matching only while retaining original quote offsets."""
    text = unicodedata.normalize("NFKC", text or "")
    text = "".join(char for char in text if unicodedata.category(char) != "Mn" and char != "ـ")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
    return " ".join(text.split())


def attributed_uncle_quote_candidate(question: str, sources: list[dict], context: str) -> dict | None:
    """Extract a narrow literal candidate; never approve a kinship interpretation.

    Require an explicit speaker of at least two words matching the start of the
    requested person's name, literal 'with my uncle', and the entire quote in
    the current generation context. Prefix matching may include a longer name
    in the question; identity and kinship still need all downstream validators.
    Refuse nested speakers and multiple distinct witnesses. This is not a
    general Arabic coreference resolver, person lookup or retrieval fallback.
    """
    question_match = _QUESTION.fullmatch(question.strip())
    if question_match is None:
        return None
    subject = _plain(question_match["subject"])
    candidates = {}
    for source in sources:
        reference = source.get("reference")
        if not reference:
            continue
        for match in _SPEECH.finditer(source.get("content", "")):
            speaker = _plain(match["speaker"])
            if len(speaker.split()) < 2 or not (subject == speaker or subject.startswith(speaker + " ")):
                continue
            if re.search(r"\b(?:قال|فقال|وقال)\b", _plain(match["statement"])):
                continue
            quote = match.group(0)
            if quote not in context or len(quote) > 300:
                continue
            candidates.setdefault(_plain(quote), {
                "answer": f"«{quote}»", "citations": [reference],
                "source_quote": quote, "speaker": match["speaker"],
                "source_reference": reference,
            })
    return next(iter(candidates.values())) if len(candidates) == 1 else None

