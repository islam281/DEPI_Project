"""Retain the user's relative as a follow-up target after an assistant refusal."""

import re
import unicodedata


def _plain(text: str) -> str:
    """Normalize question matching without adding names, dates or factual answers."""
    value = unicodedata.normalize("NFKC", text or "")
    value = "".join(char for char in value if unicodedata.category(char) != "Mn" and char != "ـ")
    value = value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
    return " ".join(value.strip(" ؟?.!").split())


def relative_followup_after_refusal(previous_question: str, previous_answer: str, followup: str) -> str | None:
    """Preserve an explicit requested relative for two narrow follow-up forms.

    An unanswered 'who is X's father/uncle/...?' still establishes the intended
    target. Reuse that noun phrase for a governor-location or name follow-up;
    never guess the relative's actual name from model knowledge. Other follow-up
    forms and successful prior answers keep the existing rewriting path.
    """
    refusal = _plain(previous_answer).startswith((
        "تعذر", "المصادر المسترجعة لا تحتوي", "لا توجد",
        "المعلومات المتاحة لا تكفي", "لا يمكنني",
    ))
    if not refusal:
        return None
    match = re.fullmatch(
        r"(?:من|مين)\s+(?:(?:هو|هي)\s+)?"
        r"(?P<target>(?:والد|والدة|عم|عمة|اخ|اخت|ابن|ابنة)\s+.+)",
        _plain(previous_question),
    )
    if match is None:
        return None
    target = match["target"]
    current = _plain(followup)
    if re.fullmatch(r"و?(?:اين|فين)\s+كان\s+واليا?", current):
        return f"أين كان {target} واليًا؟"
    if re.fullmatch(r"و?ما\s+اسمه", current):
        return f"ما اسم {target}؟"
    return None

