"""Conservative quote confinement for named identity answers in the closed-book agent."""

import re
import unicodedata


def _plain(text: str) -> str:
    """Normalize lexical anchors without inventing identities or rewriting evidence."""
    value=unicodedata.normalize("NFKC",text or "")
    value="".join(c for c in value if unicodedata.category(c)!="Mn" and c!="ـ")
    return " ".join(value.translate(str.maketrans({"أ":"ا","إ":"ا","آ":"ا","ى":"ي"})).split())


def has_additional_identity_request(question: str) -> bool:
    """Keep a second request/relative clause out of a simple person's name.

    This recognizes question syntax only. It neither drops a requested fact nor
    approves its answer; compound questions retain ordinary semantic/quality gates.
    """
    q = _plain(question)
    prefix = re.match(r"^من\s+(?:هو|هي|كان|تكون)\s+(.+)$", q)
    if prefix is None:
        return False
    boundary = r"(?:\s+|[،,؛؟?]\s*)"
    return bool(re.search(
        boundary + r"(?:و\s*)?(?:اين|متي|كيف|لماذا|ماذا|هل|كم|"
        r"اذكر|وضح|اشرح|حدد|صف|بين|اعرض|الذي|التي)(?=\s|[؟?،,؛.!]|$)"
        + r"|" + boundary + r"و\s*(?:من|ما|اي|مكان|تاريخ|دور)(?=\s|[؟?،,؛.!]|$)",
        prefix.group(1),
    ))


def descriptive_identity_question(question: str) -> bool:
    """Recognize a requested role/description, rather than an explicitly named person.

    These noun constructions ask the agent to find a name from evidence. Requiring
    the question's whole description inside each quote would prevent that lookup.
    This is syntax classification only; it supplies no identity or answer.
    """
    q = _plain(question).strip(" ؟?.!")
    return bool(re.match(
        r"^من\s+(?:هو|هي|كان|تكون)\s+(?:"
        r"خاتم|خاتمة|مؤسس|مؤسسة|مؤلف|مؤلفة|كاتب|كاتبة|مكتشف|مكتشفة|"
        r"صاحب|صاحبة|فاتح|فاتحة|قائد|قائدة|اول|اولي|ثاني|ثانية|ثالث|ثالثة|رابع|رابعة|اخر|اخيرة"
        r")\s+", q,
    ))


def named_identity_subject(question: str) -> str | None:
    """Recognize the existing named identity form without approving any fact."""
    q=_plain(question).strip(" ؟?.!")
    if has_additional_identity_request(q) or descriptive_identity_question(q):
        return None
    match=re.fullmatch(r"من\s+(?:هو|هي)\s+(?P<subject>[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+){0,7})",q)
    if match is None:
        return None
    subject=match["subject"]
    if subject.split()[0] in {"والد","والدة","عم","عمة","اب","اخ","اخت","ابن","ابنة",
                              "هذا","هذه","ذلك","تلك","ذاك"}:
        return None
    return subject


def named_identity_quote_problem(question: str,answer: str,cited_sources: dict) -> dict | None:
    """Require source-confined prose or anchored quotations for named identities.

    Free biographies were observed transferring another actor's actions despite
    model approval. This conservative policy proposes no facts and approves no
    answer. A fixed readable construction can be checked against its actual
    source predicates; other prose retains the existing confinement policy.
    Single-token names require the same source checks as full names.
    Kinship and unresolved demonstrative questions keep their separate paths. The existing bounded
    repair and all structural, semantic and quality gates remain necessary.
    """
    subject=named_identity_subject(question)
    if subject is None:
        return None
    from agentic_eval.identity_prose import source_bound_identity_prose
    prose = source_bound_identity_prose(subject, cited_sources)
    if prose is not None and _plain(answer) == _plain(prose["answer"]):
        # This is a source-confinement check, never a semantic/quality verdict.
        return None
    quote_pattern=re.compile(r"«([^»]+)»|\"([^\"]+)\"|“([^”]+)”")
    matches=list(quote_pattern.finditer(answer))
    quotes=[next(value for value in item.groups() if value is not None) for item in matches]
    outside=_plain(quote_pattern.sub(" ",answer))
    outside=re.sub(r"\bE\d+\b"," ",outside)
    outside=re.sub(r"(?:ورد في المصادر|ورد في المصدر|بحسب الكتاب|يذكر المصدر|يقول الكتاب)"," ",outside)
    outside=re.sub(r"[^\w]","",outside)
    texts=[_plain(source.get("content","")) for source in cited_sources.values()]
    subject_pattern=re.compile(r"(?<!\w)"+re.escape(subject)+r"(?!\w)")
    anchored=bool(quotes) and not outside and all(
        subject_pattern.search(_plain(quote))
        and any(_plain(quote) in text for text in texts) for quote in quotes
    )
    if anchored:
        return None
    return {"subject":subject,"reason":"named_identity_needs_explicit_source_quotes",
            "quote_count":len(quotes),"unquoted_words_present":bool(outside)}

