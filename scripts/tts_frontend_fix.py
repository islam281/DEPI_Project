"""Runtime fixes for two pronunciation bugs in tiny-voca's Arabic front end (model files untouched).

1. A word starting with و/ف/ب/ك + ا + ل is always read as conjunction + article:
   "وَالِدُهُ" -> "wadduhu" (heard as «وَدُّه»), "بَالِغٌ" -> "balɣun".
   When the lam carries a short vowel (and no shadda) it is not an article, so the word
   is passed on as prefix + long a: "وٰلِدُهُ" -> "waːliduhu".
2. In "الَّذِي / الَّتِي / الَّذِينَ" the lam that carries the shadda is dropped:
   "الَّذِي" -> "aððiː". It is passed on as "اللَّذِي" -> "allaðiː".

Only the copy of the word given to the phoneme rules changes; the text, the diacritization
and the model files do not. Words the rules don't match are passed through unchanged.
"""
from __future__ import annotations

SHADDA = "ّ"
DAGGER = "ٰ"
VOWEL_MARKS = set("َُِ") | set("ًٌٍ")


def _letters(word: str, marks: set) -> list[list[str]]:
    out: list[list[str]] = []
    for ch in word:
        if ch in marks and out:
            out[-1][1] += ch
        elif ch not in marks:
            out.append([ch, ""])
    return out


def fix_word(word: str, marks: set) -> str:
    letters = _letters(word, marks)
    p = 1 if letters and letters[0][0] in "وفبك" else 0
    if len(letters) > p + 2 and letters[p][0] == "ا" and letters[p + 1][0] == "ل" and letters[p + 2][0] != "ا":
        lam = letters[p + 1][1]
        if SHADDA in lam and letters[p + 2][0] != "ل":
            fixed = letters[:p + 1] + [["ل", ""], ["ل", lam]] + letters[p + 2:]
            return "".join(c + m for c, m in fixed)
        if p and set(lam) & VOWEL_MARKS and SHADDA not in lam and not set(letters[p][1]) & VOWEL_MARKS:
            fixed = [[letters[0][0], DAGGER]] + letters[p + 1:]
            return "".join(c + m for c, m in fixed)
    return word


def patch(arabic_frontend) -> None:
    """Wrap arabic_frontend.word_phones once."""
    if getattr(arabic_frontend.word_phones, "_nateq_fixed", False):
        return
    original = arabic_frontend.word_phones
    marks = set(arabic_frontend.MARKS)

    def word_phones(word, first_in_phrase, last_in_phrase):
        return original(fix_word(word, marks), first_in_phrase, last_in_phrase)

    word_phones._nateq_fixed = True
    arabic_frontend.word_phones = word_phones
