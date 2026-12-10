"""Readable identity prose from explicit source predicates, never world knowledge."""

import re

from agentic_eval.role_witness_repair import _normalized_offsets


def _unsafe_context(text: str, start: int, end: int) -> bool:
    """Do not turn conditional, denied or uncertain assertions into facts."""
    before = re.split(r"[.!؟؛\n]", text[max(0, start - 90):start])[-1]
    if re.search(r"(?<!\w)(?:ليس|ليست|لم|لن|لا|لو|لولا|اذا|ان|زعم|قيل|يقال)(?!\w)", before):
        return True
    return bool(re.match(r"\s*[،,]?\s*(?:اذا|ان|لو|الا|علي\s+ان)(?!\w)", text[end:]))


def source_bound_postposed_identity(subject: str, sources: dict) -> dict | None:
    """Copy an explicitly named prophetic identity from current retrieved text.

    A query may prefix the name with النبي/الرسول; the source must itself
    identify that same name as خاتم الأنبياء/النبيين. The predicate must end
    at a clause boundary. This yields one candidate, never a judge verdict.
    """
    name, _ = _normalized_offsets(subject)
    name = re.sub(r"^(?:النبي|الرسول)\s+", "", name)
    if not re.fullmatch(r"[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+){0,7}", name):
        return None
    pattern = re.compile(
        r"(?<!\w)" + re.escape(name).replace(r"\ ", r"\s+")
        + r"\s+(?P<predicate>خاتم\s+(?:الانبياء(?:\s+والرسل)?|النبيين)"
        r"(?:\s+اجمعين)?)(?=\s*(?:[،,.!؟؛:]|$))"
    )
    for reference, source in sorted(sources.items()):
        if re.fullmatch(r"E\d+", reference) is None:
            continue
        raw = str(source.get("content") or "")
        plain, offsets = _normalized_offsets(raw)
        for match in pattern.finditer(plain):
            if _unsafe_context(plain, match.start(), match.end()):
                continue
            start, end = match.span("predicate")
            predicate = raw[offsets[start]:offsets[end - 1] + 1]
            quote = raw[offsets[match.start()]:offsets[match.end() - 1] + 1]
            return {
                "answer": f'{subject} هو {" ".join(predicate.split())}. [{reference}]',
                "citations": [reference],
                "witnesses": [{"reference": reference, "quote": quote}],
            }
    return None


def source_bound_identity_prose(subject: str, sources: dict) -> dict | None:
    """Propose prose for a named prophetic predicate or a title and appointment.

    All names and predicates come from the supplied current sources. The
    connective/copy changes are fixed; no dates, dynasty or causal claims are
    added. Structural, semantic and quality validation remain mandatory.
    """
    postposed = source_bound_postposed_identity(subject, sources)
    if postposed is not None:
        return postposed
    name, _ = _normalized_offsets(subject)
    if not name:
        return None
    name = re.escape(name).replace(r"\ ", r"\s+")
    title_pattern = re.compile(
        r"(?<!\w)(?:الامام|الخليفة)(?:\s+(?:الفاطمي|العباسي))?\s+"
        + name + r"(?!\w)(?:\s+لدين\s+الله)?(?:\s+امير\s+المؤمنين)?"
    )
    role_pattern = re.compile(
        r"(?<!\w)(?:ف|و)?ارسل\s+" + name + r"\s+احضر\s+"
        r"(?P<recipient>[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+){0,7}?)"
        r"\s+وولاه\s+الوزارة\s*،\s*ولقبه\s+"
        r"(?P<epithet>بالملك\s+[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+){0,2}?)"
        r"(?=\s*[،.!؟؛]|$)"
    )
    title, role = None, None
    for reference, source in sorted(sources.items()):
        if re.fullmatch(r"E\d+", reference) is None:
            continue
        raw = str(source.get("content") or "")
        plain, offsets = _normalized_offsets(raw)

        def original(match, group=0):
            start, end = match.span(group)
            return raw[offsets[start]:offsets[end - 1] + 1]

        if title is None:
            for match in title_pattern.finditer(plain):
                if not _unsafe_context(plain, match.start(), match.end()):
                    title = {"reference": reference, "quote": original(match)}
                    break
        if role is None:
            for match in role_pattern.finditer(plain):
                if not _unsafe_context(plain, match.start(), match.end()):
                    role = {"reference": reference, "quote": original(match),
                            "recipient": original(match, "recipient"),
                            "epithet": original(match, "epithet")}
                    break
    if title is None or role is None:
        from agentic_eval.identity_roles import source_bound_office_identity
        return source_bound_office_identity(subject, sources)
    answer = (f'{subject} هو {title["quote"]}. [{title["reference"]}]\n'
              f'وقد ولّى {subject} {role["recipient"]} الوزارة، ولقّبه {role["epithet"]}. [{role["reference"]}]')
    return {"answer": answer,
            "citations": list(dict.fromkeys([title["reference"], role["reference"]])),
            "witnesses": [title, role]}
