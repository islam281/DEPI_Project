"""Narrow source-scope regressions; not a general genealogy or chronology parser."""

import re
import unicodedata


_CHILD_LIST_SEPARATORS = "،,؛;"
_CHILD_LIST_ITEM_PATTERN = re.compile(f"[^{re.escape(_CHILD_LIST_SEPARATORS)}]+")


def _plain(text: str) -> str:
    """Normalize lexical checks without changing source or answer text."""
    value = unicodedata.normalize("NFKC", text or "")
    value = "".join(char for char in value if unicodedata.category(char) != "Mn" and char != "ـ")
    value = value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
    return " ".join(value.split())


def _child_list_problem(answer: str, question: str, cited_sources: dict) -> dict | None:
    """Flag a listed possessor in a mixed 'his son ... and X's son ...' roster.

    This covers explicit child-list answers separated by Arabic or ASCII
    commas or semicolons, including an optional heading. The question's
    relation governs bare items.
    A leading 'ولد' is a relation marker when looking for a named-parent clause,
    not part of that parent's name. Check literal labels too, so an explicit
    child witness for a name beginning with the same letters still wins.
    Require repeated possessive child clauses and the named-parent clause in
    the same excerpt. This flags missing support, not an impossible genealogy.
    Keep original item offsets so a proposed edit cannot cut neighboring text.
    """
    question_text = _plain(question)
    if not re.match(r"^(?:من هم|ما اسماء|اذكر اسماء).*(?:اولاد|ابناء)", question_text):
        return None
    if ":" in answer:
        heading, body = answer.split(":", 1)
        body_offset = len(heading) + 1
    else:
        body, body_offset = answer, 0
    texts = {ref: _plain(source.get("content", "")) for ref, source in cited_sources.items()}
    items = []
    for index, match in enumerate(_CHILD_LIST_ITEM_PATTERN.finditer(body)):
        label = match.group(0).strip().rstrip(".")
        listed_name = _plain(label.split("(", 1)[0])
        name = listed_name
        if name.startswith("وولد ") or (
            index and name.startswith("و") and not name.startswith("ولد ")
        ):
            name = name[1:].lstrip()
        literal_name = name
        name = name.removeprefix("ولد ").lstrip()
        if not re.fullmatch(r"[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+){1,4}", name):
            continue
        escaped = re.escape(name)
        child_labels = "|".join(
            re.escape(value) for value in dict.fromkeys((listed_name, literal_name, name))
        )
        explicit_child = re.compile(r"(?:ولده|ابنه)\s+(?:" + child_labels + r")(?!\w)")
        if any(explicit_child.search(text) for text in texts.values()):
            continue
        parent_clause = re.compile(r"(?<!\w)و?ولد\s+" + escaped + r"(?!\w)")
        for ref, text in texts.items():
            parent = parent_clause.search(text)
            if parent is None:
                continue
            preceding = text[max(0, parent.start()-500):parent.start()]
            if len(re.findall(r"(?<!\w)و?ولده\s+", preceding)) < 2:
                continue
            items.append({
                "name": name, "item_text": match.group(0),
                "start": body_offset+match.start(),
                "end": body_offset+match.end(),
                "reference": ref,
                "normalized_source_witness": text[max(0,parent.start()-120):parent.end()+100],
            })
            break
    return {"kind":"child_list_parent_role","items":items} if items else None


def _burial_transfer_problem(answer: str, question: str, cited_sources: dict) -> dict | None:
    """Catch the attested dwelling-burial then tomb-transfer narrative only.

    This regression is limited to 'where was ... buried?' and an explicit tomb
    near the mosque followed by 'the sultan was transferred there' in one source.
    It neither resolves arbitrary event sequences nor proves a modern location.
    """
    question_text = _plain(question)
    if not re.match(r"^(?:اين|فين)\s+دفن\b", question_text) or "اول" in question_text:
        return None
    answer_text = _plain(answer)
    first_pattern = re.compile(r"و?د[\u064B-\u065F]*ف[\u064B-\u065F]*ن\s+في\s+(?P<place_clause>[^،.؛!?؟]{3,160})")
    later_pattern = re.compile(
        r"(?<!\w)ثم\s+(?:إن|ان)\s+[^.!؟؛]{1,160}?تربة\s+قرب\s+الجامع"
        r"[^.!؟؛]{0,100}?ونقل\s+(?:إليها|اليها)\s+السلطان"
    )
    for ref, source in cited_sources.items():
        text = source.get("content", "")
        first = first_pattern.search(text)
        if first is None:
            continue
        place = _plain(first["place_clause"]).split(" في ", 1)[0]
        if place not in answer_text:
            continue
        later = later_pattern.search(text, first.end())
        if later is None:
            continue
        if "قرب الجامع" in answer_text and re.search(r"نقل|نقلت|نقله", answer_text):
            continue
        return {
            "kind":"burial_transfer_omitted","reference":ref,
            "initial_place":place,"initial_quote":first.group(0),
            "later_quote":later.group(0),
        }
    return None


def detect_source_scope_problem(answer: str, question: str, cited_sources: dict) -> dict | None:
    """Return a bounded source witness requiring uncertainty, never approval."""
    return (_child_list_problem(answer, question, cited_sources)
            or _burial_transfer_problem(answer, question, cited_sources))


def propose_source_scope_repair(answer: str, question: str, cited_sources: dict) -> dict | None:
    """Recompute the witness and propose a candidate needing all gates again.

    Omit at most one unquoted list member or quote both burial phases verbatim.
    Remove that member's following separator, or the preceding separator for
    a final member, using the same delimiters as detection to preserve neighbors.
    Refuse broader list edits. No year, person, city or relationship is inserted
    from a lookup table; the source text and current answer determine the edit.
    """
    problem = detect_source_scope_problem(answer, question, cited_sources)
    if problem is None:
        return None
    if problem["kind"] == "child_list_parent_role":
        if len(problem["items"]) != 1 or any(mark in answer for mark in ('«','»','"',"'",'“','”','‘','’')):
            return None
        item = problem["items"][0]
        start, end = item["start"], item["end"]
        if end >= len(answer.rstrip()):
            candidate = answer[:start].rstrip().rstrip(_CHILD_LIST_SEPARATORS + " ").rstrip(".") + "."
        else:
            cut_end = end+1 if answer[end] in _CHILD_LIST_SEPARATORS else end
            candidate = answer[:start]+answer[cut_end:]
        refs = sorted(cited_sources)
    else:
        candidate = f"«{problem['initial_quote']}».\n«{problem['later_quote']}»."
        refs = [problem["reference"]]
    if detect_source_scope_problem(candidate, question, {ref:cited_sources[ref] for ref in refs}):
        return None
    return {"answer":candidate,"citations":refs,"source_scope_witness":problem}

