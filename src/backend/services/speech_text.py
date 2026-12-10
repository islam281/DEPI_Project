"""Text side of «اسمع الإجابة»: prepare an answer for speech and combine diacritics.

Nothing here edits book text or model files. The functions only build the copy
of the answer that the voice reads:

* prepare_for_speech: drops the sources section, citation marks and Markdown,
  replaces Quran verses with «آية كريمة» (a generated voice may mispronounce them),
  reads «ﷺ» in full and «هـ» as «هجرية».
* Merger: combines an LLM's diacritics with CATT's, word by word. The LLM's form
  is used only when its bare letters equal CATT's word and every letter that
  needs a mark has one; otherwise CATT's form stays.
* fix_word: works around two pronunciation bugs in tiny-voca's Arabic front end
  (checked on its rules: «وَالِدُهُ» was read «وَدُّه», «الَّذِي» lost its lam).
* Lexicon: optional pronunciations for names, applied last.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from pathlib import Path

MARKS = set("ًٌٍَُِّْٰ")
SHADDA = "ّ"
DAGGER = "ٰ"
VOWEL_MARKS = set("َُِ") | set("ًٌٍ")
_NO_MARK_NEEDED = set("اويىآ")
_PUNCT = re.compile(r"[،,.:;؛؟?!()\[\]«»\"'…\-]")
# Quran-font glyphs some PDFs extract instead of verse text.
_QURAN_FONT = "ڀ-ڇڊ-ڏڠ-ڨڰ-ڿ"
SOURCES_SEPARATOR = "\n\nالمصادر:\n"
VERSE = "(آية كريمة)"


def strip_marks(text: str) -> str:
    return "".join(c for c in text if c not in MARKS)


def has_letters(text: str) -> bool:
    return bool(re.search(r"[ء-يA-Za-z]", text))


def prepare_for_speech(text: str) -> str:
    """The copy of an answer that is read aloud."""
    text = unicodedata.normalize("NFC", text)
    if SOURCES_SEPARATOR in text:
        text = text.split(SOURCES_SEPARATOR, 1)[0]
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\[\s*E\d+\s*\]", "", text)                                    # citation marks
    text = re.sub(r"﴿[^﴾]*﴾|\{[^{}]*\}", f" {VERSE} ", text)                       # verses
    text = re.sub(rf"[()]\s*[{_QURAN_FONT}\s]+[()]", f" {VERSE} ", text)           # verses in a Quran font
    text = re.sub(r"[\[\]]\s*[ء-يً-ْ\s]+:\s*[\d\-–\s]*[\[\]]", "", text)  # [السورة: 3-5]
    text = re.sub(r"[()]\s*\d+\s*[()]", "", text)                                 # footnote marks (1)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[-*•]|\d+[.)])\s+", "", text)                # Markdown headings and list marks
    text = re.sub(r"[*_`#>|]", " ", text)
    text = text.replace("ﷺ", "صلى الله عليه وسلم").replace("االله", "الله")
    text = text.replace("—", "،").replace("–", "،")
    text = re.sub(r"(?<![ء-ي])هـ(?![ء-ي])", "هجرية", text)
    text = re.sub(r"\s*\n+\s*", ". ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([،.:؛؟!])", r"\1", text)
    text = re.sub(r"([.؟!])(?:\s*[.،])+", r"\1", text)
    return text.strip(" .،")


def words_of(text: str) -> list[str]:
    """Diacritized words of an LLM reply; tokens without letters (stray marks) are dropped."""
    return [token for token in _PUNCT.sub(" ", text).split() if strip_marks(token)]


def _letters(word: str) -> list[list]:
    out: list[list] = []
    for ch in word:
        if ch in MARKS and out:
            out[-1][1] += ch
        elif ch not in MARKS:
            out.append([ch, ""])
    return out


def fully_marked(word: str) -> bool:
    """Every letter that needs a mark has one (the last letter, long-vowel letters
    and the article's alif and lam are exempt)."""
    letters = _letters(word)
    bare = "".join(c for c, _ in letters)
    article = re.match(r"^(?:[وف]?[بك]?)ال", bare)
    article_letters = {article.end() - 2, article.end() - 1} if article else set()
    for i, (ch, marks) in enumerate(letters[:-1]):
        if marks or i in article_letters or (ch in _NO_MARK_NEEDED and not (i == 0 and ch in "وي")):
            continue
        return False
    return True


def usable(word: str) -> bool:
    """An LLM form is used only if fully marked and no vowel sits on a plain alif
    (e.g. «الْاِهْتِمَامِ», which the front end would read as a long a)."""
    return fully_marked(word) and not re.search("ا[ًٌٍَُِ]", word)


class Merger:
    """Walks through the LLM's words while the voice asks for one phrase at a time."""

    def __init__(self, words: list[str]):
        self.words = words
        self.bare = [strip_marks(w) for w in words]
        self.cursor = 0
        self.stats = {"llm": 0, "catt_rejected": 0, "catt_unmatched": 0}

    def merge(self, catt_phrase: str) -> str:
        catt = catt_phrase.split(" ")
        catt_bare = [strip_marks(w) for w in catt]
        window = self.bare[self.cursor:self.cursor + 2 * len(catt) + 10]
        matcher = difflib.SequenceMatcher(None, catt_bare, window, autojunk=False)
        chosen, last = {}, -1
        for a, b, size in matcher.get_matching_blocks():
            for k in range(size):
                chosen[a + k] = self.cursor + b + k
                last = max(last, self.cursor + b + k)
        out = []
        for i, word in enumerate(catt):
            j = chosen.get(i)
            if j is None:
                self.stats["catt_unmatched"] += 1
                out.append(word)
            elif usable(self.words[j]):
                self.stats["llm"] += 1
                out.append(self.words[j])
            else:
                self.stats["catt_rejected"] += 1
                out.append(word)
        if last >= 0:
            self.cursor = last + 1
        return " ".join(out)


# --- tiny-voca front-end fixes -------------------------------------------------

def fix_word(word: str, marks: set | None = None) -> str:
    """Rewrite one diacritized word for tiny-voca's phoneme rules (see module doc)."""
    marks = marks if marks is not None else MARKS
    letters = []
    for ch in word:
        if ch in marks and letters:
            letters[-1][1] += ch
        elif ch not in marks:
            letters.append([ch, ""])
    p = 1 if letters and letters[0][0] in "وفبك" else 0
    if len(letters) > p + 2 and letters[p][0] == "ا" and letters[p + 1][0] == "ل" and letters[p + 2][0] != "ا":
        lam = letters[p + 1][1]
        if SHADDA in lam and letters[p + 2][0] != "ل":
            # «الَّذِي»: the article's lam is fused with the word's lam; spell both.
            fixed = letters[:p + 1] + [["ل", ""], ["ل", lam]] + letters[p + 2:]
            return "".join(c + m for c, m in fixed)
        if p and set(lam) & VOWEL_MARKS and SHADDA not in lam and not set(letters[p][1]) & VOWEL_MARKS:
            # «وَالِدُهُ»: a vowelled lam is not an article; read the alif as a long a.
            fixed = [[letters[0][0], DAGGER]] + letters[p + 1:]
            return "".join(c + m for c, m in fixed)
    return word


def patch_frontend(arabic_frontend) -> None:
    """Wrap tiny-voca's arabic_frontend.word_phones once."""
    if getattr(arabic_frontend.word_phones, "_nateq_fixed", False):
        return
    original = arabic_frontend.word_phones
    marks = set(arabic_frontend.MARKS)

    def word_phones(word, first_in_phrase, last_in_phrase):
        return original(fix_word(word, marks), first_in_phrase, last_in_phrase)

    word_phones._nateq_fixed = True
    arabic_frontend.word_phones = word_phones


# --- optional name lexicon ------------------------------------------------------

_PREFIXES = ("وب", "فب", "و", "ف", "ب", "ل", "ك")


class Lexicon:
    """Diacritized name forms, applied after diacritization. Optional file:
    data/tts/lexicon.json = {"words": ["حِطِّين", "شِيرْكُوه", ...]}"""

    def __init__(self, forms=()):
        self.forms = {strip_marks(f): f for f in forms if isinstance(f, str) and f.strip() and has_letters(f)}

    @classmethod
    def load(cls, path: Path) -> "Lexicon":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        words = data.get("words") if isinstance(data, dict) else None
        return cls(words[:5000] if isinstance(words, list) else ())

    def __bool__(self):
        return bool(self.forms)

    def apply(self, phrase: str) -> str:
        out = []
        for word in phrase.split(" "):
            bare = strip_marks(word)
            new = self.forms.get(bare)
            if new is None:
                for pre in _PREFIXES:
                    if bare.startswith(pre) and bare[len(pre):] in self.forms:
                        letters = _letters(word)
                        head = "".join(c + m for c, m in letters[:len(pre)])
                        new = head + self.forms[bare[len(pre):]]
                        break
            # The bare letters must stay identical, as for the LLM's diacritics.
            out.append(new if new is not None and strip_marks(new) == bare else word)
        return " ".join(out)


# --- spoken words with their times (captions in «محادثة صوتية») -----------------

def word_spans(symbols, durations, is_phone) -> list[tuple[float, float]]:
    """Start and end (in frames) of each spoken word in one utterance: a word is a run of
    phone tokens; the model's word separator, punctuation and the start/end tokens split them."""
    spans: list[tuple[float, float]] = []
    at, start = 0.0, None
    for symbol, frames in zip(symbols, durations):
        if is_phone(symbol):
            if start is None:
                start = at
            at += frames
            continue
        if start is not None:
            spans.append((start, at))
            start = None
        at += frames
    if start is not None:
        spans.append((start, at))
    return spans


def timed_words(shown: list[str], spans: list[tuple[float, float]], begin: float, end: float) -> list[dict]:
    """Pair the words as read (diacritics removed) with their times in seconds. If the counts
    differ (a word the front end merged or skipped), the words share the utterance's time
    by length instead, so captions keep going in step."""
    words = [strip_marks(word) for word in shown if has_letters(word)]
    if not words:
        return []
    if len(words) == len(spans):
        return [{"text": w, "start": round(s, 3), "end": round(e, 3)} for w, (s, e) in zip(words, spans)]
    total = sum(len(word) + 1 for word in words)
    out, at = [], begin
    for word in words:
        step = (end - begin) * (len(word) + 1) / total
        out.append({"text": word, "start": round(at, 3), "end": round(at + step, 3)})
        at += step
    return out
