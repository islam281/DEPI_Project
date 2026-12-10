"""Conservative Agentic routing attestation against existing prepared book pages."""

from functools import lru_cache
from pathlib import Path
import re
import unicodedata

from src.ingestion.pdf_loader import load_source_docs_from_json


def _plain(text: str) -> str:
    """Normalize literal scope matching only, not the RAG preprocessing pipeline."""
    value=unicodedata.normalize("NFKC",text or "")
    value="".join(char for char in value if unicodedata.category(char)!="Mn" and char!="ـ")
    value=value.translate(str.maketrans({"أ":"ا","إ":"ا","آ":"ا","ى":"ي"}))
    return " ".join(value.strip(" ؟?.!").split())


def _identity_phrase(question: str) -> str | None:
    """Recognize a short Arabic identity query without claiming general entity recognition."""
    match=re.fullmatch(r"(?:من|مين)\s+(?:(?:هو|هي)\s+)?(?P<name>[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+){0,6})",_plain(question))
    if match is None:
        return None
    name=match["name"]
    if name.split()[0] in {"هذا","هذه","ذلك","تلك","ذاك"}:
        return None
    return name


@lru_cache(maxsize=4)
def _prepared_page_texts(path: str, modified_ns: int, size: int, book_id: str, title: str, source: str) -> tuple:
    """Read approved existing pages into a memory-only scope cache; never build an index."""
    docs=load_source_docs_from_json(path,book_id=book_id,title=title,source_label=source)
    return tuple((doc.metadata["page_number"],_plain(doc.page_content)) for doc in docs)


def attested_identity_scope(question: str, registry, book_id: str) -> dict | None:
    """Allow lookup for a literal identity or an explicitly attested title/name.

    Only existing prepared JSON is read. No registration, extraction, retrieval
    result, citation or answer is produced here. Attestation establishes scope,
    not historical truth; normal RAG and every answer validator remain required.
    A prophetic query title can match only the named prophetic predicate already
    recognized by the source-confined candidate builder, never a world-knowledge alias.
    """
    name=_identity_phrase(question)
    if name is None or registry is None:
        return None
    book=registry.get_book(book_id)
    prepared=(registry.data_dir/book["json"]).resolve()
    if not prepared.is_file():
        return None
    stat=prepared.stat()
    pattern=re.compile(r"(?<!\w)"+re.escape(name)+r"(?!\w)")
    from agentic_eval.identity_prose import source_bound_postposed_identity
    for page,text in _prepared_page_texts(str(prepared),stat.st_mtime_ns,stat.st_size,
                                        book_id,book["title"],book["pdf"]):
        if (pattern.search(text)
                or source_bound_postposed_identity(name, {"E1": {"content": text}}) is not None):
            return {"identity_phrase":name,"page_number":page,"book_id":book_id}
    return None

