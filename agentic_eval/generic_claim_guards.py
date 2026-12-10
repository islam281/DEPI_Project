"""Book-neutral deterministic guards run after the semantic judge.

They contain no person, place or book-specific vocabulary. Each guard can only
REJECT a candidate answer; none writes or edits answer text. Passing them is
not proof of correctness.

1. Number consistency: a number written in words followed by a different
   number in digits, e.g. «سنة تسع وستين (66)», is self-contradictory; a
   number in digits must occur in the cited evidence as digits or as words.
2. Named-person anchoring: when the judge supports a claim with specific
   evidence spans, every named person in that claim (other than the person the
   question asks about) must appear in those spans. This catches a name that
   was moved into a sentence whose evidence does not mention it.
3. Group membership: «..., من بينهم/منهم/مثل [اسم]» places a person in the
   group described just before the marker. One evidence span must mention the
   person together with a word of that group description.
"""

from __future__ import annotations

import re
import unicodedata

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_UNITS = {
    "واحد": 1, "واحدة": 1, "احدي": 1, "احد": 1,
    "اثنين": 2, "اثنان": 2, "اثنتين": 2, "اثنتان": 2,
    "ثلاث": 3, "ثلاثة": 3, "اربع": 4, "اربعة": 4, "خمس": 5, "خمسة": 5,
    "ست": 6, "ستة": 6, "سبع": 7, "سبعة": 7, "ثمان": 8, "ثماني": 8, "ثمانية": 8,
    "تسع": 9, "تسعة": 9, "عشر": 10, "عشرة": 10,
}
_TENS = {
    "عشرين": 20, "عشرون": 20, "ثلاثين": 30, "ثلاثون": 30, "اربعين": 40, "اربعون": 40,
    "خمسين": 50, "خمسون": 50, "ستين": 60, "ستون": 60, "سبعين": 70, "سبعون": 70,
    "ثمانين": 80, "ثمانون": 80, "تسعين": 90, "تسعون": 90,
}
_HUNDREDS = {
    "مائة": 100, "مئة": 100, "مائتين": 200, "مائتان": 200, "مئتين": 200, "مئتان": 200,
    "ثلاثمائة": 300, "ثلاثمئة": 300, "اربعمائة": 400, "اربعمئة": 400,
    "خمسمائة": 500, "خمسمئة": 500, "ستمائة": 600, "ستمئة": 600,
    "سبعمائة": 700, "سبعمئة": 700, "ثمانمائة": 800, "ثمانمئة": 800,
    "تسعمائة": 900, "تسعمئة": 900,
}
_THOUSANDS = {"الف": 1000, "الفا": 1000, "الفين": 2000, "الفان": 2000, "آلاف": 1000, "الاف": 1000}


def _plain(text: str) -> str:
    """Normalize Arabic letters and digits for matching; drop diacritics and tatweel."""
    out = []
    for char in unicodedata.normalize("NFKC", str(text or "")):
        if char == "ـ" or unicodedata.category(char) == "Mn":
            continue
        out.append(char)
    text = "".join(out).translate(_DIGITS)
    text = re.sub("[أإآ]", "ا", text).replace("ى", "ي")
    return re.sub(r"\s+", " ", text)


def _word_value(token: str) -> int | None:
    token = token[1:] if token.startswith("و") and token[1:] in {
        **_UNITS, **_TENS, **_HUNDREDS, **_THOUSANDS} else token
    for table in (_UNITS, _TENS, _HUNDREDS, _THOUSANDS):
        if token in table:
            return table[token]
    return None


def word_numbers(text: str) -> list[tuple[int, int, int]]:
    """Return (value, start, end) for runs of Arabic number words in plain text."""
    plain = _plain(text)
    found = []
    tokens = list(re.finditer(r"[ء-ي]+", plain))
    index = 0
    while index < len(tokens):
        value = _word_value(tokens[index].group())
        if value is None:
            index += 1
            continue
        total, start, end = 0, tokens[index].start(), tokens[index].end()
        current = value
        index += 1
        while index < len(tokens):
            gap = plain[end:tokens[index].start()]
            if gap.strip():
                break
            nxt = _word_value(tokens[index].group())
            if nxt is None:
                break
            if nxt in (1000, 2000) and current < 1000:
                current = max(current, 1) * 1000 if nxt == 1000 else nxt
            else:
                current += nxt
            end = tokens[index].end()
            index += 1
        total += current
        found.append((total, start, end))
    return found


def _values_in(text: str) -> set[int]:
    plain = _plain(text)
    values = {int(m.group()) for m in re.finditer(r"(?<![\dA-Za-z])\d+(?!\d)", plain)}
    values |= {value for value, _, _ in word_numbers(plain)}
    return values


def _compatible(written: int, digits: int) -> bool:
    """Words may omit the century (e.g. «تسع وستين» for 569); otherwise equal."""
    return digits == written or (written < 100 and digits % 100 == written)


def numeric_consistency_problems(answer: str, cited_texts: list[str]) -> list[str]:
    """Reject a self-contradictory or unsupported number; ignore citation markers."""
    plain = _plain(answer)
    problems = []
    for value, _, end in word_numbers(plain):
        following = re.match(r"\s*\(\s*(\d+)\s*\)", plain[end:])
        if following and not _compatible(value, int(following.group(1))):
            problems.append(f"number_words_digits_mismatch:{value}!={following.group(1)}")
    evidence = set()
    for text in cited_texts:
        evidence |= _values_in(text)
    for match in re.finditer(r"(?<![\dA-Za-z])\d+(?!\d)", plain):
        if match.start() and plain[match.start() - 1] in "Ee":
            continue
        number = int(match.group())
        if number < 10:
            continue  # Small counts are often restated in words; leave them to the judge.
        if not any(_compatible(value, number) for value in evidence):
            problems.append(f"number_not_in_cited_evidence:{number}")
    return list(dict.fromkeys(problems))


_NAME = re.compile(
    r"(?:(?<=\s)|^)((?:ابو|ابي|ابا|ام)\s+[ء-ي]{2,}"
    r"|[ء-ي]{2,}\s+(?:بن|ابن|بنت)\s+(?:عبد\s+)?[ء-ي]{2,})"
)


def _head(name: str) -> str:
    parts = name.split()
    if parts[0] in {"ابو", "ابي", "ابا", "ام"}:
        return parts[1]
    return parts[0][1:] if parts[0].startswith("و") and len(parts[0]) > 3 else parts[0]


_KINSHIP = re.compile(r"^(?:اخي|اخت|عم|عمت|خال|خالت|اب|ام|ابن|بنت|زوج|جد)[\u0621-\u064A]{0,3}$")


def _is_relation(name: str) -> bool:
    """«ابن أخيه» and similar kinship phrases are relations, not names."""
    parts = name.split()
    return len(parts) >= 3 and bool(_KINSHIP.match(parts[-1])) and parts[-1].endswith(("ه", "ها", "هم"))


def _support_with_neighbours(evidence: list, sources: dict | None, window: int) -> str:
    """Evidence quotes plus up to ``window`` characters around each one in its source.

    Evidence spans have fixed widths, so a span can end inside a name
    («... نور الدين» | «محمود بن زنكي ...»). The neighbourhood repairs that cut
    without admitting text far from the cited evidence.
    """
    parts = []
    for item in evidence:
        quote = item.get("quote") if isinstance(item, dict) else getattr(item, "quote", "")
        reference = item.get("reference") if isinstance(item, dict) else getattr(item, "reference", None)
        quote = _plain(str(quote or ""))
        parts.append(quote)
        source = (sources or {}).get(reference) if reference else None
        content = source.get("content") if isinstance(source, dict) else source
        if not content or not quote.strip():
            continue
        text = _plain(str(content))
        start = text.find(quote.strip())
        if start >= 0:
            end = start + len(quote.strip())
            parts.append(text[max(0, start - window):min(len(text), end + window)])
    return " ".join(parts)


_KINSHIP_BEFORE_NAME = re.compile(
    r"(?:^|\s)و?(?:مع\s+|لـ?|ب)?(?:والد|اب|ابو|ابي|ابن|ابنه|ابنت|اخ|اخو|اخي|اخت|عم|عمت|خال|خالت|"
    r"زوج|زوجت|جد|جدت|ام|بنت)[\u0621-\u064A]{0,3}\s+$")


def _cited_pages(evidence: list, sources: dict | None) -> str:
    """Full text of the pages that a claim's evidence comes from."""
    texts = []
    for item in evidence:
        reference = item.get("reference") if isinstance(item, dict) else getattr(item, "reference", None)
        source = (sources or {}).get(reference) if reference else None
        content = source.get("content") if isinstance(source, dict) else source
        if content:
            texts.append(_plain(str(content)))
    return " ".join(texts)


def named_person_anchor_problems(question: str, claims: list, sources: dict | None = None,
                                 window: int = 80) -> list[str]:
    """Each named person in a supported claim must occur in or right beside its evidence."""
    asked = _plain(question)
    problems = []
    for index, claim in enumerate(claims):
        verdict = getattr(claim, "verdict", None) if not isinstance(claim, dict) else claim.get("verdict")
        if verdict != "supported":
            continue
        quote = (claim.get("answer_quote") if isinstance(claim, dict)
                 else getattr(claim, "answer_quote", "")) or ""
        evidence = (claim.get("evidence_quotes") if isinstance(claim, dict)
                    else getattr(claim, "evidence_quotes", [])) or []
        support = _support_with_neighbours(evidence, sources, window)
        if not support.strip():
            continue
        plain_quote = _plain(quote)
        for match in _NAME.finditer(plain_quote):
            if _is_relation(match.group(1)):
                continue
            head = _head(match.group(1))
            if len(head) < 3 or re.search(rf"(?<![\u0621-\u064A]){re.escape(head)}", asked):
                continue  # The asked-about person may be referred to by pronoun in evidence.
            pattern = rf"(?<![\u0621-\u064A])و?{re.escape(head)}(?![\u0621-\u064A])"
            if re.search(pattern, support):
                continue
            # «والده أيوب بن شاذي»: a name in apposition to a kinship word only
            # identifies that relative; the same cited page may name him elsewhere.
            preceding = plain_quote[max(0, match.start() - 20):match.start()]
            if _KINSHIP_BEFORE_NAME.search(preceding) and re.search(pattern, _cited_pages(evidence, sources)):
                continue
            problems.append(f"claim_{index}_named_person_not_in_evidence:{head}")
    return list(dict.fromkeys(problems))


_LINE_END = re.compile(r"[.!؟?؛:،]\s*$")


def looks_like_heading_list(text: str, *, threshold: float = 0.7) -> bool:
    """True for a block that is mostly short unpunctuated lines (contents, chapter headings).

    Calibrated on every 310-character evidence span of both registered books:
    about 1% of spans match, all of them chapter-heading lists. Such a block can
    still support a claim, but quoting it as the answer is not an explanation.
    """
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if len(lines) < 5:
        return False
    short = [line for line in lines
             if len(line.split()) <= 8 and len(line) <= 55 and not _LINE_END.search(line)]
    return len(short) / len(lines) >= threshold


_QUOTE_HEADER = "ورد في المصادر:"
_QUOTE_LINE = re.compile(r"«[^«»]+»\s*(?:\[[^\[\]\s]+\]\s*)+")
# One or more cited «quote» blocks; a quote may span several lines (headings,
# page breaks), so the default check runs on the whole body, not line by line.
_QUOTE_BODY = re.compile(r"\s*(?:«[^«»]+»\s*(?:\[[^\[\]\s]+\]\s*)+)+")


def is_quote_only_answer(answer: str, *, multiline: bool = True) -> bool:
    """True for the repair fallback: the fixed header followed only by cited «quote» blocks.

    multiline=False keeps the original line-by-line check (one quote per line),
    used only by the legacy identity quote confinement mode.
    """
    text = str(answer or "").strip()
    if not text.startswith(_QUOTE_HEADER):
        return False
    if not multiline:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return (len(lines) >= 2 and lines[0] == _QUOTE_HEADER
                and all(_QUOTE_LINE.fullmatch(line) for line in lines[1:]))
    body = text[len(_QUOTE_HEADER):]
    return bool(body.strip()) and _QUOTE_BODY.fullmatch(body) is not None


_DETERMINISTIC_REASONS = {
    "structural_validation_failed", "missing_cited_source", "no_answer_spans",
    "no_evidence_spans", "unsupported_temporal_detail", "ambiguous_father_son_grant",
    "source_scope_problem", "unsupported_calendar_label", "named_identity_quote_required",
    "unsupported_upbringing_location_scope", "atomic_span_limit_exceeded",
}


def rejection_categories(audit: dict) -> list[str]:
    """Map a semantic audit to fixed category codes for logs; never returns text."""
    if not isinstance(audit, dict) or not audit:
        return ["none"]
    found = []
    generic = audit.get("generic_claim_problems") or []
    if any(str(item).startswith("number_") for item in generic):
        found.append("number_guard")
    if any("named_person_not_in_evidence" in str(item) for item in generic):
        found.append("person_guard")
    if any(str(item).startswith("group_membership_") for item in generic):
        found.append("membership_guard")
    if any("_purpose_not_in_evidence:" in str(item) for item in generic):
        found.append("purpose_guard")
    if any("_speaker_as_subject:" in str(item) for item in generic):
        found.append("speaker_guard")
    if audit.get("actor_recipient_problems"):
        found.append("actor_guard")
    if audit.get("quote_anchor_problems"):
        found.append("quote_anchor")
    if audit.get("claim_extraction_problems") or audit.get("evidence_id_problems"):
        found.append("span_mapping")
    reason = audit.get("reason")
    if reason in _DETERMINISTIC_REASONS:
        found.append(reason)
    if audit.get("verdict") == "error" or reason == "judge_error":
        found.append("judge_error")
    elif audit.get("judge_verdict") in {"unsupported", "uncertain"}:
        found.append("judge")
    if not found and audit.get("verdict") == "supported" and audit.get("judge_verdict") in {None, "supported"}:
        return ["accepted"]  # a clean audit is not an unexplained rejection
    return found or ["other"]


_MEMBERSHIP = re.compile(
    r"(?:^|[\s،,])(?:و?من\s+بينهم|و?من\s+بينهن|و?منهم|و?منهن|مثل|امثال)\s+")
_GROUP_STOPWORDS = {
    "من", "في", "عن", "علي", "الي", "مع", "بين", "بينهم", "هو", "هي", "كان", "كانت",
    "التي", "الذي", "الذين", "قد", "ثم",
}


def _stems(word: str) -> set[str]:
    """Candidate stems: the word, without one clitic, without the article, without a suffix."""
    bases = {word}
    if len(word) > 3 and word[0] in "وفبلك":
        bases.add(word[1:])
    for base in list(bases):
        for article in ("ال", "لل"):
            if base.startswith(article) and len(base) - 2 >= 3:
                bases.add(base[2:])
    out = set()
    for base in bases:
        out.add(base)
        for suffix in ("ين", "ون", "ات", "هم", "هن", "ها", "ه", "ة"):
            if base.endswith(suffix) and len(base) - len(suffix) >= 3:
                out.add(base[: -len(suffix)])
    return {item for item in out if len(item) >= 3}


def _group_description(phrase: str) -> list[set[str]]:
    """Up to three content words of the group named right before the marker."""
    phrase = re.split(r"[.؛!؟]", phrase)[-1]
    parts = re.split(r"(?<![\u0621-\u064A])من(?![\u0621-\u064A])", phrase)
    tail = parts[-1] if len(parts) > 1 and parts[-1].strip() else phrase
    words = re.findall(r"[\u0621-\u064A]+", tail)[-3:]
    return [_stems(word) for word in words
            if word not in _GROUP_STOPWORDS and _word_value(word) is None and _stems(word)]


def _claim_field(claim, name, default):
    return (claim.get(name, default) if isinstance(claim, dict)
            else getattr(claim, name, default)) or default


def group_membership_problems(question: str, answer: str, claims: list) -> list[str]:
    """A person listed as a member of a group must co-occur with that group in evidence."""
    plain, asked = _plain(answer), _plain(question)
    problems = []
    for marker in _MEMBERSHIP.finditer(plain):
        name = _NAME.match(plain, marker.end())
        if not name or _is_relation(name.group(1)):
            continue
        head = _head(name.group(1))
        if len(head) < 3 or re.search(rf"(?<![\u0621-\u064A]){re.escape(head)}", asked):
            continue
        group = _group_description(plain[max(0, marker.start() - 80):marker.start()])
        if not group:
            continue
        pattern = rf"(?<![\u0621-\u064A])و?{re.escape(head)}(?![\u0621-\u064A])"
        spans = []
        for claim in claims:
            if _claim_field(claim, "verdict", None) != "supported":
                continue
            if not re.search(pattern, _plain(_claim_field(claim, "answer_quote", ""))):
                continue
            for item in _claim_field(claim, "evidence_quotes", []):
                quote = item.get("quote") if isinstance(item, dict) else getattr(item, "quote", "")
                spans.append(_plain(str(quote or "")))
        if not spans:
            continue  # The judge did not support a claim naming this person.
        anchored = False
        for span in spans:
            if not re.search(pattern, span):
                continue
            words = re.findall(r"[\u0621-\u064A]+", span)
            stems = set().union(*(_stems(word) for word in words)) if words else set()
            if any(candidates & stems for candidates in group):
                anchored = True
                break
        if not anchored:
            problems.append(f"group_membership_not_in_evidence:{head}")
    return list(dict.fromkeys(problems))


_URL_TOKEN = re.compile(r"(?i)(?:www|https?:|\.(?:com|org|net)\b|\b(?:moc|gro|ten)\.)")


def _is_layout_artifact(line: str) -> bool:
    """A page footer, page number or website watermark line (normal or reversed URL)."""
    text = line.strip()
    return bool(text) and (bool(_URL_TOKEN.search(text))
                           or re.fullmatch(r"[\d٠-٩\s\-–—().]+", text) is not None)


def strip_layout_artifacts(quote: str) -> str:
    """Return the longest run of content lines, still a contiguous substring of ``quote``.

    Footer, page-number and watermark lines are layout, not book text. Cutting at
    them (instead of deleting from the middle) keeps the quote verbatim, so every
    existing source-substring check still applies.
    """
    text = str(quote or "")
    pieces = list(re.finditer(r"[^\n]*(?:\n|$)", text))
    if not any(_is_layout_artifact(piece.group()) for piece in pieces if piece.group()):
        return text
    best, run_start, run_end = (0, 0), None, None
    for piece in pieces:
        if not piece.group():
            continue
        if _is_layout_artifact(piece.group()):
            run_start = None
            continue
        if run_start is None:
            run_start = piece.start()
        run_end = piece.end()
        if len(text[run_start:run_end].strip()) > len(text[best[0]:best[1]].strip()):
            best = (run_start, run_end)
    return text[best[0]:best[1]].strip()


_MOTION = r"(?:سار|سير|خرج|توجه|اتجه|تجه|ذهب|جاء|تحرك|نهض|زحف|قصد|خروج|مسير)"
_PURPOSE = re.compile(
    r"(?:(?:^|\s)[وف]?[يتان]?" + _MOTION + r"[ء-ي]{0,3}\s+(?:[ء-ي]+\s+)?"
    r"(?:ل|لل)(?P<motion>[ء-ي]{4,}))"
    r"|(?:(?:^|\s)و?(?:بهدف|بقصد|لكي|كي|سعيا\s+(?:الي|ل)|من\s+اجل)\s+(?:ال)?(?P<marker>[ء-ي]{4,}))"
)


def _shares_stem(word: str, text_words: list[str]) -> bool:
    """Same stem, or the same first four letters of a stem (اعتقال / اعتقلوا)."""
    candidates = _stems(word)
    for other in text_words:
        stems = _stems(other)
        if candidates & stems:
            return True
        if any(a[:4] == b[:4] for a in candidates if len(a) >= 4 for b in stems if len(b) >= 4):
            return True
    return False


def purpose_problems(claims: list) -> list[str]:
    """A stated purpose (يتجه لاعتقال، بهدف، من أجل) must appear in that claim's evidence.

    Calibrated on recorded answers: catches the reversed «يتجه لاعتقال القافلة»
    (the source says the army set out to protect it). A purpose the source
    states with a different word is rejected too; that answer is then withheld
    or repaired, never accepted wrongly.
    """
    problems = []
    for index, claim in enumerate(claims):
        if _claim_field(claim, "verdict", None) != "supported":
            continue
        quote = _plain(_claim_field(claim, "answer_quote", ""))
        evidence = " ".join(
            _plain(str((item.get("quote") if isinstance(item, dict) else getattr(item, "quote", "")) or ""))
            for item in _claim_field(claim, "evidence_quotes", []))
        if not evidence.strip():
            continue
        words = re.findall(r"[ء-ي]+", evidence)
        for match in _PURPOSE.finditer(quote):
            purpose = match.group("motion") or match.group("marker")
            if purpose and not _shares_stem(purpose, words):
                problems.append(f"claim_{index}_purpose_not_in_evidence:{purpose}")
    return list(dict.fromkeys(problems))


_SPEECH = r"(?:قال|قالت|يقول|تقول)"
_ASKED_PERSON = re.compile(r"(?:من\s+(?:هو|هي|كان|كانت)|عرفني\s+ب|تحدث\s+عن)\s+([ء-ي]{2,})")
# Not «روي»: «رُوي عنه أنه من أحسن الناس» is the error this guard exists for.
_SPEECH_FRAME = re.compile(r"(?:^|\s)[وف]?(?:قال|قالت|يقول|تقول|ذكر|وصف|اخبر|حدث|انشد|ينشد)(?![ء-ي])")
_OTHER_PERSON = re.compile(r"(?:^|\s)(?:ال)?(?:نبي|رسول|نبيه|رسوله)(?:\s|$)|صلي\s+الله\s+عليه")


def _speaker_only(head: str, evidence_text: str) -> bool:
    """True when ``head`` occurs in the evidence only as the speaker in «قال head …:»."""
    word = rf"(?<![ء-ي])[وفب]?{re.escape(head)}(?![ء-ي])"
    total = len(re.findall(word, evidence_text))
    speaker = len(re.findall(
        rf"(?:^|\s)[وف]?{_SPEECH}\s+{re.escape(head)}(?:\s+(?:بن|ابن|بنت)\s+[ء-ي]+){{0,3}}\s*:",
        evidence_text))
    return total > 0 and speaker == total


def speaker_attribution_problems(question: str, claims: list) -> list[str]:
    """Reject a claim whose person appears in its evidence only as the speaker.

    «وقال عمر بن الخطاب: وكان من أحسن الناس ثغرًا» describes someone else, so
    it cannot support «عمر كان من أحسن الناس». A claim that names another
    person (the Prophet, or another full name) is left to the judge, because
    «قال عمر إن النبي ﷺ كان…» reports the speech correctly. Rejection only.
    """
    asked = _plain(question)
    people = {_head(match.group(1)) for match in _NAME.finditer(asked)}
    people |= {match.group(1) for match in _ASKED_PERSON.finditer(asked)}
    problems = []
    for index, claim in enumerate(claims):
        if _claim_field(claim, "verdict", None) != "supported":
            continue
        quote = _plain(_claim_field(claim, "answer_quote", ""))
        evidence = [_plain(item.get("quote") if isinstance(item, dict) else getattr(item, "quote", ""))
                    for item in _claim_field(claim, "evidence_quotes", [])]
        evidence = [text for text in evidence if text.strip()]
        if not evidence:
            continue
        named = {_head(match.group(1)) for match in _NAME.finditer(quote)}
        for head in sorted((people | named) - {""}):
            if not all(_speaker_only(head, text) for text in evidence):
                continue
            if re.search(_SPEECH_FRAME, quote):
                continue  # «قال عمر …» / «رُوي عنه أنه قال …» report speech; the judge decides.
            others = {name for name in named if name != head}
            if others or _OTHER_PERSON.search(quote):
                continue  # The claim says whom the speech is about; the judge decides.
            problems.append(f"claim_{index}_speaker_as_subject:{head}")
    return problems
