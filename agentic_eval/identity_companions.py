"""Source-bound companion definitions with an explicit antecedent in one clause."""
import re

from agentic_eval.identity_prose import _unsafe_context
from agentic_eval.role_witness_repair import _normalized_offsets


def companion_witness(subject: str, raw: str) -> dict | None:
    """Recognize a narrow, explicit owner/action/companion construction.

    A detached roster's possessive pronouns are not resolved here. The owner
    must be named in the same construction, with no intervening named actor.
    Abu/Abi/Aba at the start of a name are grammatical case forms only; the
    remainder of the name must match exactly. No arbitrary spelling correction.
    """
    name, _ = _normalized_offsets(subject)
    parts = name.split()
    if not parts:
        return None
    escaped = [re.escape(part) for part in parts]
    if len(parts) > 1 and parts[0] in {"ابو", "ابي", "ابا"}:
        escaped[0] = r"اب[ويا]"
    pattern = re.compile(
        r"(?<!\w)(?P<owner>النبي|الرسول|رسول\s+ا?الله)\s+"
        r"(?:صلي\s+ا?الله\s+عليه\s+وسلم\s+)?"
        r"(?:اشتدت\s+علي\s+اصحابه\s+)?حتي\s+"
        r"(?:التجا|خرج|ذهب|عاد|هاجر)\s+"
        r"(?P<relation>رفيق|صديق|صاحب)ه(?:\s+الحميم)?\s+"
        r"(?P<name>" + r"\s+".join(escaped) + r")(?!\w)"
    )
    plain, offsets = _normalized_offsets(raw)
    for match in pattern.finditer(plain):
        if _unsafe_context(plain, match.start(), match.end()):
            continue

        def original(group):
            start, end = match.span(group)
            return " ".join(raw[offsets[start]:offsets[end - 1] + 1].split())

        return {"name": original("name"), "owner": original("owner"),
                "relation": original("relation"),
                "quote": raw[offsets[match.start()]:offsets[match.end() - 1] + 1]}
    return None


def source_bound_companion_identity(subject: str, sources: dict) -> dict | None:
    for reference, source in sorted(sources.items()):
        if re.fullmatch(r"E\d+", reference) is None:
            continue
        witness = companion_witness(subject, str(source.get("content") or ""))
        if witness is not None:
            answer = f'{witness["name"]} هو {witness["relation"]} {witness["owner"]}. [{reference}]'
            return {"answer": answer, "citations": [reference],
                    "witnesses": [{"reference": reference, "quote": witness["quote"]}]}
    return None
