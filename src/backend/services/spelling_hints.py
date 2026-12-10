"""Suggest corrections for transcribed words that sound alike but are spelled differently.

Speech-to-text often swaps emphatic and plain letters (حطين -> حتين, سافر -> صافر).
A word is only flagged when it appears in none of the library's books. Then:
1. a single swap between sound-alike letters that gives a word the books use
   repeatedly is the one suggestion; otherwise
2. a word ending with a missing or swapped "ه"/"ة" ("شيركو" -> "شيركوه"); otherwise
3. words that sound the same once all those letters are treated as one sound
   (so "حدثين" sounds like "حطين") are offered, at most two, most frequent first.
The result is a suggestion shown to the user; the transcript itself is never changed.
No model is used: the vocabulary is the books' own extracted text.
"""
from __future__ import annotations

import json
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable

# Letters speech recognition confuses in Egyptian and Levantine pronunciation.
SOUND_ALIKE = (("ت", "ط"), ("س", "ص"), ("د", "ض"), ("ز", "ظ"), ("ذ", "ز"), ("ث", "س"))
PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال", "و", "ف", "ب", "ل")
MIN_WORD_LETTERS = 3
MIN_CANDIDATE_COUNT = 3       # The suggested spelling must recur in the books.
MAX_SUGGESTIONS = 3           # Words with suggestions per transcript.
MAX_SOUND_OPTIONS = 2         # Options per word from the broader sound match.
# Letters merged into one sound for the broader match; a run of them counts once.
_ONE_SOUND = frozenset("تطدضثذظزسص")

_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟـ]")
_WORD = re.compile(r"[ء-يً-ٰٟـ]+")
_SWAPS: dict[str, tuple[str, ...]] = {}
for _a, _b in SOUND_ALIKE:
    _SWAPS[_a] = _SWAPS.get(_a, ()) + (_b,)
    _SWAPS[_b] = _SWAPS.get(_b, ()) + (_a,)


def plain(word: str) -> str:
    """Letters as written, without diacritics or tatweel (hamza forms are kept)."""
    return _MARKS.sub("", unicodedata.normalize("NFKC", word))


def _stems(word: str):
    """The word itself, then the word without one common clitic prefix."""
    yield "", word
    for prefix in PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= MIN_WORD_LETTERS:
            yield prefix, word[len(prefix):]


def sound_key(word: str) -> str:
    """The word with sound-alike letters merged: "حدثين" and "حطين" share a key."""
    key = []
    for letter in word:
        mark = "*" if letter in _ONE_SOUND else letter
        if not (mark == "*" and key and key[-1] == "*"):
            key.append(mark)
    return "".join(key)


class Vocabulary:
    def __init__(self, counts: Counter):
        self.counts = counts
        self._by_sound: dict[str, list[tuple[int, str]]] | None = None

    def _sound_index(self) -> dict[str, list[tuple[int, str]]]:
        if self._by_sound is None:
            index: dict[str, list[tuple[int, str]]] = {}
            for word, count in self.counts.items():
                if count >= MIN_CANDIDATE_COUNT and len(word) >= MIN_WORD_LETTERS:
                    index.setdefault(sound_key(word), []).append((count, word))
            for options in index.values():
                options.sort(key=lambda item: (-item[0], item[1]))
            self._by_sound = index
        return self._by_sound

    @classmethod
    def from_texts(cls, texts) -> "Vocabulary":
        counts: Counter = Counter()
        for text in texts:
            for word in _WORD.findall(text):
                word = plain(word)
                # Count the word and its bare form ("وسافر" also counts for "سافر").
                counts.update({stem for _, stem in _stems(word)})
        return cls(counts)

    def known(self, word: str) -> bool:
        return any(self.counts.get(stem, 0) for _, stem in _stems(word))

    def suggestions(self, word: str, prefer: Counter | None = None) -> list[str]:
        """One single-swap correction, else up to two words that sound the same.

        ``prefer`` (the selected book's word counts) ranks its words first.
        """
        if len(word) < MIN_WORD_LETTERS or self.known(word):
            return []
        single = self.suggestion(word) or self.ending(word)
        if single:
            return [single]
        options: list[str] = []
        for prefix, stem in _stems(word):
            key = sound_key(stem)
            # Only where a run of sound-alike letters was merged ("دث" in "حدثين"); a single
            # differing letter is the first rule's job ("بتحبه" is not "بصحبه").
            matches = [candidate for _, candidate in self._sound_index().get(key, [])
                       if candidate != stem and (len(key) < len(stem) or len(key) < len(candidate))]
            if prefer is not None:
                # Stable sort: the selected book's words first, library frequency after.
                matches.sort(key=lambda candidate: -prefer.get(candidate, 0))
            options.extend(prefix + candidate for candidate in matches if prefix + candidate not in options)
            if options:
                break  # The whole word's matches before a prefix-stripped guess.
        return options[:MAX_SOUND_OPTIONS]

    def ending(self, word: str) -> str | None:
        """A final "ه"/"ة" that was dropped or swapped: "شيركو" -> "شيركوه"."""
        if len(word) < MIN_WORD_LETTERS or self.known(word):
            return None
        best, best_count = None, 0
        for prefix, stem in _stems(word):
            # Not after "ي": "العباسي"/"العباسية" are two words (masculine/feminine), not a typo.
            candidates = [] if stem.endswith("ي") else [stem + "ه", stem + "ة"]
            if stem[-1] in "هة":
                candidates.append(stem[:-1] + ("ة" if stem[-1] == "ه" else "ه"))
            for candidate in candidates:
                count = self.counts.get(candidate, 0)
                if count >= MIN_CANDIDATE_COUNT and count > best_count:
                    best, best_count = prefix + candidate, count
        return best

    def suggestion(self, word: str) -> str | None:
        if len(word) < MIN_WORD_LETTERS or self.known(word):
            return None
        best, best_count = None, 0
        for prefix, stem in _stems(word):
            for index, letter in enumerate(stem):
                for other in _SWAPS.get(letter, ()):
                    candidate = stem[:index] + other + stem[index + 1:]
                    count = self.counts.get(candidate, 0)
                    if count >= MIN_CANDIDATE_COUNT and count > best_count:
                        best, best_count = prefix + candidate, count
        return best

    def suggest(self, text: str, prefer: Counter | None = None) -> list[dict]:
        found, seen, flagged = [], set(), 0
        for raw in _WORD.findall(text):
            word = plain(raw)
            if word in seen:
                continue
            seen.add(word)
            options = self.suggestions(word, prefer)
            if options:
                found.extend({"word": raw, "suggestion": option} for option in options)
                flagged += 1
                if flagged >= MAX_SUGGESTIONS:
                    break
        return found


def _pages_text(path: Path):
    payload = json.loads(path.read_bytes().decode("utf-8-sig"))
    rows = payload.get("pages") if isinstance(payload, dict) else payload
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("page_content"), str):
            yield row["page_content"]


class LibraryVocabulary:
    """Vocabulary of every ready book, rebuilt only when a book's text file changes.

    Each book's own counts are kept too, to rank options from the selected book first.
    """

    def __init__(self, registry_source: Callable[[], object] | None) -> None:
        self._registry_source = registry_source
        self._lock = threading.Lock()
        self._key = None
        self._vocabulary: Vocabulary | None = None
        self._books: dict[str, Counter] = {}

    def _sources(self) -> list[tuple[str, Path]]:
        registry = self._registry_source()
        sources = []
        for book in registry.list_books():  # Ready books only.
            entry = registry.get_book(book["book_id"])
            path = (Path(registry.data_dir) / entry["json"]).resolve()
            if path.is_file():
                sources.append((book["book_id"], path))
        return sorted(sources)

    def _load(self) -> tuple[Vocabulary | None, dict[str, Counter]]:
        if self._registry_source is None:
            return None, {}
        sources = self._sources()
        key = tuple((book, str(path), path.stat().st_mtime_ns, path.stat().st_size) for book, path in sources)
        with self._lock:
            if key != self._key:
                books = {book: Vocabulary.from_texts(_pages_text(path)).counts for book, path in sources}
                total: Counter = Counter()
                for counts in books.values():
                    total.update(counts)
                self._vocabulary, self._books, self._key = Vocabulary(total), books, key
            return self._vocabulary, self._books

    def vocabulary(self) -> Vocabulary | None:
        return self._load()[0]

    def suggest(self, text: str, book_id: str | None = None) -> list[dict]:
        vocabulary, books = self._load()
        return vocabulary.suggest(text, books.get(book_id)) if vocabulary else []
