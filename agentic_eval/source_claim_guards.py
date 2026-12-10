"""Conservative source checks for explicit calendar labels in Agentic answers."""
import re
import unicodedata


# A bounded vocabulary of common written year components, not a number parser.
_YEAR_WORDS = (
    "واحد واحدة أحد احد إحدى احدى اثنان اثنين اثنتان اثنتين اثنا اثني اثنتا اثنتي "
    "ثلاث ثلاثة أربع اربع أربعة اربعة خمس خمسة ست ستة سبع سبعة ثمان ثماني ثمانية "
    "تسع تسعة عشر عشرة عشرين عشرون ثلاثين ثلاثون أربعين اربعين أربعون اربعون "
    "خمسين خمسون ستين ستون سبعين سبعون ثمانين ثمانون تسعين تسعون "
    "مائة مئة مائتين مئتين مائتان مئتان ثلاثمائة ثلاثمئة أربعمائة اربعمائة "
    "أربعمئة اربعمئة خمسمائة خمسمئة ستمائة ستمئة سبعمائة سبعمئة ثمانمائة "
    "ثمانمئة تسعمائة تسعمئة ألف الف ألفين الفين ألفان الفان"
).split()
_YEAR_ATOM = r"و?(?:" + "|".join(sorted(_YEAR_WORDS, key=len, reverse=True)) + r")"
_WRITTEN_DATE = re.compile(
    r"(?:سنة|عام)\s+(?P<year>" + _YEAR_ATOM
    + r"(?:\s+" + _YEAR_ATOM + r"){0,9})\s+"
    r"(?P<unit>ميلادية|ميلادي|هجرية|هجري|م|ه)(?!\w)"
)
_YEAR_PHRASE = re.compile(
    r"(?:سنة|عام)\s+(?P<year>\d{3,4}|" + _YEAR_ATOM
    + r"(?:\s+" + _YEAR_ATOM + r"){0,9})(?!\w)"
)


_DATE = re.compile(
    r"(?<!\w)(?P<year>\d{1,4})\s*"
    r"(?P<unit>ميلادية|ميلادي|هجرية|هجري|م|ه)(?!\w)"
)
_DATE_CONTEXT = re.compile(r"(?:سنة|عام|تاريخ|ولد|توفي|وفاة|مولد|متى)")


def _normalize_date_text(text: str) -> str:
    """Normalize digit forms and marks without inferring calendar conversions."""
    result = []
    for char in unicodedata.normalize("NFKC", str(text or "")):
        if char == "ـ" or unicodedata.category(char) == "Mn":
            continue
        result.append(str(unicodedata.digit(char)) if char.isdecimal() else char)
    return "".join(result)


def _calendar_key(unit: str) -> str:
    """Group explicit abbreviations with their spelled-out calendar names."""
    return "gregorian" if unit.startswith("ميلاد") or unit == "م" else "hijri"


def literal_year_phrases(text: str) -> list[str]:
    """Return recognized literal year phrases without numeric/calendar conversion."""
    normalized = _normalize_date_text(text)
    return [" ".join(match["year"].split()) for match in _YEAR_PHRASE.finditer(normalized)]


def _labeled_dates(text: str):
    """Yield numeric and recognized written dates without converting their values."""
    yield from _DATE.finditer(text)
    yield from _WRITTEN_DATE.finditer(text)


def _date_key(match) -> tuple[str, str]:
    """Compare literal year wording and calendar, allowing whitespace variation."""
    year = " ".join(_normalize_date_text(match["year"]).split())
    return year, _calendar_key(match["unit"])


def unsupported_calendar_labels(answer: str, question: str, cited_sources: dict) -> list[str]:
    """Flag labeled years lacking the same literal year/calendar in sources.

    This checks added calendar labels, not complete historical chronology or
    event attribution. Common written year forms are recognized, not converted
    to numeric years. Unlabeled years are left to the semantic judge. Date
    context prevents ordinary measurements such as five meters being flagged.
    """
    source_dates = set()
    for source in cited_sources.values():
        for match in _labeled_dates(_normalize_date_text(source.get("content", ""))):
            source_dates.add(_date_key(match))
    text = _normalize_date_text(answer)
    temporal_question = bool(_DATE_CONTEXT.search(_normalize_date_text(question)))
    problems = []
    for match in _labeled_dates(text):
        context = text[max(0, match.start("year") - 45):match.start("year")]
        if not temporal_question and not _DATE_CONTEXT.search(context):
            continue
        pair = _date_key(match)
        if pair not in source_dates:
            problems.append(f"unsupported_calendar_label:{pair[0]}:{pair[1]}")
    return problems


def witnessed_calendar_label_omission(answer: str, question: str, cited_sources: dict) -> dict | None:
    """Propose removing one unattested label only when its year is in a source.

    Preserve all other original characters. Refuse quoted text, ambiguous edits
    and year conversions. A candidate is not an accepted answer: callers must
    reset and rerun structural, semantic and quality validation.
    """
    problems = unsupported_calendar_labels(answer, question, cited_sources)
    if len(problems) != 1 or any(mark in answer for mark in ('«', '»', '"', "'", '“', '”', '‘', '’')):
        return None
    matches = [match for match in _labeled_dates(answer)
               if f"unsupported_calendar_label:{_date_key(match)[0]}:{_date_key(match)[1]}" == problems[0]]
    if len(matches) != 1:
        return None
    match = matches[0]
    year, _ = _date_key(match)
    pattern = re.compile(r"(?:سنة|عام)\s+" + re.escape(year) + r"(?!\w)")
    witnesses = {}
    for reference, source in cited_sources.items():
        text = " ".join(_normalize_date_text(source.get("content", "")).split())
        witness = pattern.search(text)
        if witness:
            witnesses[reference] = witness.group(0)
    if not witnesses:
        return None
    start, end = match.span("unit")
    while start > match.end("year") and answer[start - 1].isspace():
        start -= 1
    candidate = answer[:start] + answer[end:]
    if unsupported_calendar_labels(candidate, question, cited_sources):
        return None
    return {"answer": candidate, "year_text": match["year"],
            "removed_label": match["unit"], "source_witnesses": witnesses}


_DIGIT_GLOSS = re.compile(
    r"\s*[(（]\s*(?P<year>\d{3,4})\s*(?P<unit>ميلادية|ميلادي|هجرية|هجري|هـ|ه|م)?\s*[)）]"
)
_WRITTEN_YEAR_AT_END = re.compile(
    r"(?:سنة|عام)\s+(?P<year>" + _YEAR_ATOM + r"(?:\s+" + _YEAR_ATOM + r"){0,9})\s*$"
)


def witnessed_parenthetical_year_omission(answer: str, question: str,
                                          cited_sources: dict) -> dict | None:
    """Propose deleting one bracketed digit year added after a source-worded year.

    Example: «سنة سبعٍ وستين (567 هـ)» -> «سنة سبعٍ وستين» when a cited source
    itself says «سنة سبع وستين». Only deletes; never writes or converts a year.
    Refuses quoted text, more than one problem, or any problem left afterwards.
    A candidate is not an accepted answer: callers rerun every validation gate.
    """
    problems = unsupported_calendar_labels(answer, question, cited_sources)
    if len(problems) != 1 or any(mark in answer for mark in ('«', '»', '"', "'", '“', '”', '‘', '’')):
        return None
    glosses = list(_DIGIT_GLOSS.finditer(answer))
    if len(glosses) != 1:
        return None
    gloss = glosses[0]
    if not problems[0].startswith(f"unsupported_calendar_label:{gloss['year']}:"):
        return None
    before = _normalize_date_text(answer[:gloss.start()])
    written = _WRITTEN_YEAR_AT_END.search(" ".join(before.split()))
    if written is None:
        return None
    year = " ".join(written["year"].split())
    pattern = re.compile(r"(?:سنة|عام)\s+" + re.escape(year) + r"(?!\w)")
    witnesses = {}
    for reference, source in cited_sources.items():
        text = " ".join(_normalize_date_text(source.get("content", "")).split())
        witness = pattern.search(text)
        if witness:
            witnesses[reference] = witness.group(0)
    if not witnesses:
        return None
    candidate = answer[:gloss.start()] + answer[gloss.end():]
    if unsupported_calendar_labels(candidate, question, cited_sources):
        return None
    return {"answer": candidate, "year_text": year,
            "removed_gloss": gloss.group(0).strip(), "source_witnesses": witnesses}
