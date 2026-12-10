"""Minimum completeness for a simple named identity, using fully verified claims."""
import re
import hashlib

from agentic_eval.identity_quote_policy import _plain, named_identity_subject


def grounded_identity_minimum(question: str, answer: str, audit: dict) -> dict | None:
    """A documented role and context answer a simple 'Who is NAME?' question.

    This does not establish truth: every answer span must already have passed
    the semantic judge and its source/role/coverage guards. Compound requests,
    title-only echoes, negation and incomplete audits defer to ordinary review.
    It never requires a biography absent from the cited book evidence.
    """
    subject = named_identity_subject(question)
    if subject is None or audit.get("verdict") != "supported" or audit.get("reason") != "all_spans_supported":
        return None
    if audit.get("reviewed_answer_sha256") != hashlib.sha256(answer.encode("utf-8")).hexdigest():
        return None
    if not all(audit.get(key) is True for key in (
        "schema_consistent", "answer_anchor_consistent", "quote_anchor_consistent",
        "actor_recipient_consistent", "answer_span_coverage_complete")):
        return None
    claims = audit.get("claims") or []
    if not claims or any(c.get("verdict") != "supported" or not c.get("answer_quote")
                         or c["answer_quote"] not in answer for c in claims):
        return None
    name = re.escape(subject).replace(r"\ ", r"\s+")
    if subject.split()[0] in {"ابو", "ابي", "ابا"}:
        name = r"اب[ويا]" + name[3:]
    name_pattern = re.compile(r"(?<!\w)" + name + r"(?!\w)")
    plain_answer = _plain(answer)
    if name_pattern.search(plain_answer) is None:
        return None
    named_topic = re.match(r"^" + name + r"\s*(?::|،|\s+(?:هو|هي|كان)\b)", plain_answer) is not None
    roles = re.compile(r"(?<!\w)(?:ال)?(?:قائد|قائدا|صحابي|خليفة|وزير|حاكم|كاتب|شاعر|عالم|معلم|داعية|رفيق|امير)(?!\w)")
    actions = re.compile(r"(?<!\w)(?:و|ف)?(?:ارسل(?:ه)?|بعث(?:ه)?|اختار(?:ه)?|يختار(?:ه)?|كلف(?:ه)?|قاد|تولي|حكم|اسس|الف|كتب|درس|علم|دعا|نشر|شارك|عمل)(?!\w)")
    polarity = re.compile(r"(?<!\w)(?:ليس|ليست|لم|لن|لا|لو|لولا|اذا|ان|غير|قيل|يقال)(?!\w)")
    role_spans, context_spans = [], []
    for index, claim in enumerate(claims):
        for clause in re.split(r"[،؛.!؟]+", claim["answer_quote"]):
            plain = _plain(clause).strip()
            if polarity.search(plain):
                continue
            explicit_name = name_pattern.search(plain) is not None
            if roles.search(plain) and (explicit_name or (named_topic and re.match(r"^(?:و|ف)?(?:كان|هو|هي)\b", plain))):
                if index not in role_spans:
                    role_spans.append(index)
            action = actions.search(plain)
            if action and (explicit_name or (named_topic and action.group().endswith("ه"))):
                if index not in context_spans:
                    context_spans.append(index)
    if not role_spans or not context_spans:
        return None
    return {"verdict": "adequate", "relevance": "relevant", "completeness": "complete",
            "missing_aspects": [], "method": "grounded_named_identity_minimum",
            "role_claim_indices": role_spans, "context_claim_indices": context_spans,
            "quality_judge_called": False}
