"""Literal role/name witnesses: retrieval hints and source-confined definitions."""
import re

from agentic_eval.identity_prose import _unsafe_context
from agentic_eval.identity_quote_policy import named_identity_subject
from agentic_eval.role_witness_repair import _normalized_offsets


def office_witness(subject: str, raw: str) -> dict | None:
    name, _ = _normalized_offsets(subject)
    if not name:
        return None
    pattern = re.compile(
        r"(?<!\w)(?P<role>امير\s+المؤمنين|الخليفة(?:\s+الراشد)?|الصحابي(?:\s+الجليل)?)\s+"
        + re.escape(name).replace(r"\ ", r"\s+") + r"(?!\w)"
    )
    plain, offsets = _normalized_offsets(raw)
    for match in pattern.finditer(plain):
        if _unsafe_context(plain, match.start(), match.end()):
            continue
        start, end = match.span("role")
        return {"role": raw[offsets[start]:offsets[end - 1] + 1],
                "quote": raw[offsets[match.start()]:offsets[match.end() - 1] + 1]}
    return None


def source_bound_office_identity(subject: str, sources: dict) -> dict | None:
    """Copy an explicit office or companion relation, without adding a biography."""
    for reference, source in sorted(sources.items()):
        if re.fullmatch(r"E\d+", reference) is None:
            continue
        witness = office_witness(subject, str(source.get("content") or ""))
        if witness is not None:
            role = " ".join(witness["role"].split())
            return {"answer": f"{subject} هو {role}. [{reference}]", "citations": [reference],
                    "witnesses": [{"reference": reference, "quote": witness["quote"]}]}
    from agentic_eval.identity_companions import source_bound_companion_identity
    return source_bound_companion_identity(subject, sources)


def attested_office_query(question: str, registry, book_id: str) -> str | None:
    """Find an existing book phrase for one local search, never answer from this cache."""
    subject = named_identity_subject(question)
    if subject is None or registry is None:
        return None
    from agentic_eval.attested_identity_scope import _prepared_page_texts
    book = registry.get_book(book_id)
    prepared = (registry.data_dir / book["json"]).resolve()
    if not prepared.is_file():
        return None
    stat = prepared.stat()
    pages = _prepared_page_texts(str(prepared), stat.st_mtime_ns, stat.st_size,
                                 book_id, book["title"], book["pdf"])
    for _, text in pages:
        witness = office_witness(subject, text)
        if witness is None:
            from agentic_eval.identity_companions import companion_witness
            witness = companion_witness(subject, text)
        if witness is not None:
            return witness["quote"]
    return None
