"""Prevent unresolved alternative dates from being exposed as a partial factual answer."""

import re
import unicodedata

from agentic_eval.source_claim_guards import literal_year_phrases


def unresolved_single_event_dates(question: str, answer: str) -> bool:
    """Flag affirmative alternative dates for a single birth/death question.

    This is a narrow display-safety guard, not an event/actor/date parser.
    It covers numeric alternatives and repeated event claims with different
    literal year phrases, including per-source attributions. It does not select the
    correct date or resolve source disagreement. Comparative questions,
    combined birth/death requests and explicit negated corrections are excluded.
    """
    def plain(text: str) -> str:
        """Normalize Arabic marks and alif variants for form checks only."""
        text=unicodedata.normalize("NFKC",text or "")
        text="".join(c for c in text if unicodedata.category(c)!="Mn" and c!="ـ")
        return " ".join(text.translate(str.maketrans({"أ":"ا","إ":"ا","آ":"ا"})).split())

    q=plain(question)
    if not re.match(r"^متى\s+(?:ولد|توفي)\b",q):
        return False
    if len(re.findall(r"\b(?:ولد|توفي)\b",q))!=1:
        return False
    text=plain(answer)
    if re.search(r"\b(?:لم|ليس)\b",text):
        return False
    hijri = re.search(r"\bهجري(?:ة|ا)?\b|(?<!\w)\d{1,4}\s*ه(?!\w)",text)
    gregorian = re.search(r"\bميلادي(?:ة|ا)?\b|(?<!\w)\d{1,4}\s*م(?!\w)",text)
    if hijri and gregorian:
        # Explicit calendar formats still require the separate source/calendar guard.
        return False
    event_pattern = (r"\b(?:توفي|وفاته|وفاة)\b" if "توفي" in q
                     else r"\b(?:ولد|مولده|مولد|ولادته)\b")
    if len(re.findall(event_pattern,text)) > 1 and len(set(literal_year_phrases(text))) > 1:
        return True
    alternatives=re.split(r"\bاو\b",text)
    date_fragment=re.compile(r"(?<!\w)\d{1,4}(?!\w)|\b(?:سنة|عام)\b")
    return len(alternatives)>1 and sum(bool(date_fragment.search(part)) for part in alternatives)>=2

