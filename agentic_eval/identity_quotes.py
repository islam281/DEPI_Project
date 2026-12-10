"""Name-independent, whole-sentence identity quotation candidates from retrieval."""
import re

from agentic_eval.identity_quote_policy import _plain, named_identity_subject


def identity_quote_candidates(question: str, sources: dict) -> list[dict]:
    """Rank explicit roles or named actions; never paraphrase or approve a quote.

    Keep entire source sentences, including all actors and qualifiers. Partial
    focused-window sentences without a terminal boundary are not candidates.
    Scoring estimates relevance only; every candidate must still pass all gates.
    """
    subject = named_identity_subject(question)
    if subject is None:
        return []
    name = re.compile(r"(?<!\w)" + re.escape(subject).replace(r"\ ", r"\s+") + r"(?!\w)")
    roles = re.compile(
        r"(?<!\w)(?:و|ف)?(?:الصحابي|الخليفة|الامام|الملك|السلطان|القائد|الامير|امير المؤمنين|"
        r"صديقه|صديقها|ابن عمه|ابن عمها|قيادة|القيادة|الفرسان)(?!\w)"
    )
    assertions = re.compile(r"\s*[،,:]?\s*(?:هو|هي|كان|اسلم|تولي|ولي|نشا)\b")
    result, seen = [], set()
    for reference, source in sorted(sources.items()):
        if re.fullmatch(r"E\d+", reference) is None:
            continue
        raw = str(source.get("content") or "")
        for sentence in re.finditer(r"[^.!؟؛]+[.!؟؛]", raw):
            quote = sentence.group().strip()
            if not 20 <= len(quote) <= 420 or "«" in quote or "»" in quote:
                continue
            plain = _plain(quote)
            score = 0
            for match in name.finditer(plain):
                # A name such as "أبو بكر الصديق" is not itself a role witness.
                nearby = plain[max(0, match.start() - 70):match.start()] + " " + plain[match.end():match.end() + 50]
                if roles.search(nearby):
                    score = max(score, 100)
                if assertions.match(plain[match.end():]):
                    score = max(score, 80)
            if not score or plain in seen:
                continue
            seen.add(plain)
            result.append({"reference": reference, "quote": quote,
                           "relevance_score": score, "selection": "complete_named_source_sentence"})
    return sorted(result, key=lambda item: (-item["relevance_score"], len(item["quote"]), item["reference"]))
