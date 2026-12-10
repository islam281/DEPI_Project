"""Entity-focused retrieval for "who is X" questions (experimental, local only).

The normal pipeline keeps the 5 best children for the whole question, so a
person named on dozens of pages gets a few windows, some of them about other
people who share part of the name. This path:

1. collects children that name the subject (the hybrid candidates plus every
   child of the book that contains a subject pattern),
2. reranks that pool with the existing Cross-Encoder fusion,
3. optionally prefers children whose parent names the subject more than once
   (the subject is the topic, not a passing mention),
4. builds focused parents with the existing helpers.

No index is built or changed, no source text is edited, and no fact is added.
It returns None (caller keeps the normal payload) when the book names the
subject in too few children to be useful.

Book-subject handling (book_topic=True):

* Running headers (a short line repeated on many pages, such as the book title)
  are ignored when counting mentions, so a header that contains the subject's
  name does not make every page look like it is about the subject.
* When such a header names the subject, the subject is the book's own topic.
  Pages that introduce a book's subject often call it "he" rather than by name,
  so one extra search with generic biography words (birth, upbringing, lineage,
  titles) adds a few introduction passages ahead of the named passages. The
  words are the same for every person and book; no fact or name is added.
"""
from __future__ import annotations

import re
import unicodedata

from agentic_eval.identity_quote_policy import named_identity_subject

_KUNYA = {"ابو": "اب[وايي]", "ام": "ام"}
# Generic biography words for a book's own subject; identical for every person.
_INTRODUCTION_WORDS = "مولده ونشأته ونسبه وألقابه"
# An introduction passage must itself contain one of these generic stems.
_INTRODUCTION_STEMS = ("مولد", "ولد", "نشا", "نسب", "لقب")
HEADER_MIN_SHARE = 0.3      # a line on at least 30% of parents is a running header
HEADER_MAX_WORDS = 8
INTRODUCTION_SLOTS = 2      # introduction passages placed ahead of named passages


def _plain(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "")
    value = "".join(c for c in value if unicodedata.category(c) != "Mn" and c != "ـ")
    return " ".join(value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"})).split())


def subject_patterns(subject: str) -> list[re.Pattern]:
    """Name patterns for one subject, without adding any name the user did not type.

    * the full subject as typed («عمرو بن العاص» never matches «عمرو» alone);
    * a kunya in any case ending («ابو بكر» / «ابي بكر» / «ابا بكر»);
    * for a name followed by a trailing epithet (no «بن»), its first two words
      («ابو بكر الصديق» → «ابو بكر», «نور الدين محمود» → «نور الدين»).
    """
    words = _plain(subject).split()
    if not words:
        return []
    variants = [words]
    if len(words) >= 3 and "بن" not in words and "بنت" not in words:
        variants.append(words[:2])
    patterns = []
    for variant in variants:
        parts = [_KUNYA.get(word, re.escape(word)) if index == 0 else re.escape(word)
                 for index, word in enumerate(variant)]
        patterns.append(re.compile(r"(?<![ء-ي])(?:[وفبل]|ال)?"
                                   + r"\s+".join(parts) + r"(?![ء-ي])"))
    return patterns


def _line_key(line: str) -> str:
    return " ".join(re.sub(r"[0-9\u0660-\u0669]", " ", _plain(line)).split())


def running_headers(texts, *, min_share: float = HEADER_MIN_SHARE,
                    max_words: int = HEADER_MAX_WORDS) -> set[str]:
    """Short lines (page numbers ignored) that repeat across many parents."""
    texts = list(texts)
    if not texts:
        return set()
    counts: dict[str, int] = {}
    for text in texts:
        for key in {_line_key(line) for line in str(text or "").splitlines()}:
            if key and len(key.split()) <= max_words:
                counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count >= min_share * len(texts)}


def without_headers(text: str, headers: set[str]) -> str:
    """The text with running-header lines removed (for counting only)."""
    if not headers:
        return text or ""
    return "\n".join(line for line in str(text or "").splitlines() if _line_key(line) not in headers)


def mentions(patterns: list[re.Pattern], text: str, headers: set[str] | None = None) -> int:
    plain = _plain(without_headers(text, headers or set()))
    return max((len(pattern.findall(plain)) for pattern in patterns), default=0)


def _book_headers(rag) -> set[str]:
    """Running headers of the book behind ``rag``, computed once per object.

    Parents carry the printed page header; children may also carry a contextual
    source line added at indexing time (for example the book title). Both are
    detected the same way, separately, because their counts differ.
    """
    cached = getattr(rag, "_nateq_running_headers", None)
    if cached is None:
        cached = set()
        for name in ("parents", "children"):
            items = getattr(rag, name, None) or {}
            docs = items.values() if isinstance(items, dict) else items
            cached |= running_headers(doc.page_content for doc in docs)
        try:
            rag._nateq_running_headers = cached
        except AttributeError:
            pass
    return cached


def entity_focused_retrieval(rag, question: str, *, final_k: int | None = None,
                             focus_budget: int | None = None, topic_first: bool = True,
                             min_children: int = 3, book_topic: bool = True) -> dict | None:
    """Return a normal-shaped payload for a named identity question, or None."""
    from src.retrival.focused_parent import _to_parents, select_focused_parents

    subject = named_identity_subject(question)
    if subject is None:
        return None
    patterns = subject_patterns(subject)
    headers = _book_headers(rag) if book_topic else set()
    children = list(rag.children.values()) if isinstance(rag.children, dict) else list(rag.children)
    named = [child for child in children if mentions(patterns, child.page_content, headers)]
    titles = {str(child.metadata.get("document_title") or "") for child in children[:50]}
    book_subject = book_topic and (any(mentions(patterns, header) for header in headers)
                                   or any(mentions(patterns, title) for title in titles if title))
    if len(named) < min_children and not book_subject:
        return None
    seen, pool = set(), []
    for child in list(rag.retrieval(question)) + named:
        key = child.metadata.get("child_id") or id(child)
        if key in seen or not mentions(patterns, child.page_content, headers):
            continue
        seen.add(key)
        pool.append(child)
    ranked = rag.rerank(question, pool) if pool else []
    if topic_first:
        topic = {pid for pid, parent in rag.parents.items()
                 if mentions(patterns, parent.page_content, headers) >= 2}
        ranked = ([c for c in ranked if c.metadata.get("parent_id") in topic]
                  + [c for c in ranked if c.metadata.get("parent_id") not in topic])
    introduction = []
    if book_subject:
        query = f"{subject} {_INTRODUCTION_WORDS}"
        found = [child for child in rag.retrieval(query)
                 if (child.metadata.get("child_id") or id(child)) not in seen
                 and any(stem in _plain(without_headers(child.page_content, headers))
                         for stem in _INTRODUCTION_STEMS)]
        introduction = rag.rerank(query, found)[:INTRODUCTION_SLOTS] if found else []
        ranked = introduction + ranked
    if not ranked:
        return None
    settings = rag.settings
    final_k = final_k or settings.final_k
    focus_budget = focus_budget or settings.focus_budget_chars
    parents = _to_parents(ranked, rag.parents, max_parents=final_k,
                          max_context_chars=max(settings.max_parent_context_chars,
                                                focus_budget * settings.max_parent_context_chars
                                                // settings.focus_budget_chars))
    focused, windows = select_focused_parents(ranked, parents, focus_budget_chars=focus_budget,
                                              min_chars=settings.focus_min_per_parent,
                                              before_ratio=settings.before_ratio)
    return rag._context_payload(question, focused, {
        "mode": "entity_focused", "subject": subject, "named_children": len(named),
        "pool": len(pool), "topic_first": topic_first, "focused_windows": windows,
        "running_headers": len(headers), "book_subject": book_subject,
        "introduction_passages": len(introduction),
    })
