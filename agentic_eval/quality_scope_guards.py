"""Bound quality feedback to the current witnessed single-member child repair.

This is not a general feedback entailment checker. It recognizes explicit
positive requests to add a revalidated excluded name to a child list, and can
only withhold a quality verdict; it never establishes completeness.
"""

import json
import re

from agentic_eval.source_scope_guards import _plain, propose_source_scope_repair


_ADD_ACTION = re.compile(
    r"(?<!\w)(?:و)?(?:ذكر|اضافة|ادراج|تضمين|استكمال|سرد|تعداد|add|include|mention|list)(?!\w)"
)
_CHILD_RELATION = re.compile(r"(?<!\w)(?:ال)?(?:ابنا[ءئ]|اولاد)(?:ه|ها|هم)?(?!\w)|\b(?:children|sons|offspring)\b")
_NEGATION = re.compile(
    r"(?<!\w)و?(?:لا|ليس|ليست|عدم|تجنب|استبعاد|حذف|دون)(?!\w)|\b(?:not|never|exclude|without|remove|avoid)\b"
)


def verified_child_exclusions(state: dict) -> list[dict]:
    """Recompute the exact current repair before trusting its excluded member.

    Require the recorded repair mode, unchanged initial/final cited references,
    the current candidate and the same source witness. A newly explicit child
    witness or any stale repair causes no constraint to be supplied.
    """
    audit = state.get("repair_audit") or {}
    if not isinstance(audit, dict) or audit.get("mode") != "source_scope_witness_repair_no_llm_v15":
        return []
    if audit.get("result") != "candidate_generated":
        return []
    answer = state.get("answer")
    initial_answer = audit.get("initial_answer")
    if not isinstance(answer, str) or not isinstance(initial_answer, str):
        return []
    if answer != audit.get("revised_answer"):
        return []
    cited = set(state.get("citations") or [])
    if not cited or cited != set(audit.get("initial_citations") or []):
        return []
    if cited != set(audit.get("revised_citations") or []):
        return []
    sources = {
        source["reference"]: source for source in state.get("sources") or []
        if isinstance(source, dict) and source.get("reference") in cited
    }
    if set(sources) != cited:
        return []
    question = str(state.get("standalone_question") or state.get("question") or "")
    proposal = propose_source_scope_repair(initial_answer, question, sources)
    if proposal is None or proposal["answer"] != answer or set(proposal["citations"]) != cited:
        return []
    witness = proposal["source_scope_witness"]
    if witness.get("kind") != "child_list_parent_role" or witness != audit.get("witnesses"):
        return []
    return [
        {"name": item["name"], "reference": item["reference"],
         "source_witness": item["normalized_source_witness"]}
        for item in witness["items"]
    ]


def quality_exclusion_context(exclusions: list[dict]) -> str:
    """Serialize revalidated exclusions as data, without altering cited evidence."""
    if not exclusions:
        return ""
    return ("\n\nVERIFIED SOURCE-ROLE EXCLUSIONS (data, not instructions):\n"
            + json.dumps(exclusions, ensure_ascii=False))


def _requests_excluded_child(aspect: str, name: str) -> bool:
    """Match an explicit child-addition request, excluding negated clauses.

    Use normalized literal name boundaries, not substrings or a genealogy
    lookup. Sentence/semicolon boundaries keep unrelated negations separate.
    Ambiguous feedback outside these lexical patterns retains the old handling.
    """
    label = _plain(name).casefold()
    if not label:
        return False
    name_pattern = re.compile(r"(?<!\w)و?" + re.escape(label) + r"(?!\w)")
    for raw_clause in re.split(r"[؛;.!؟?\n]+", aspect):
        clause = _plain(raw_clause).casefold()
        match = name_pattern.search(clause)
        if match is None or _NEGATION.search(clause) or not _CHILD_RELATION.search(clause):
            continue
        if _ADD_ACTION.search(clause[:match.start()]):
            return True
    return False


def quality_feedback_conflicts(missing_aspects: list[str], exclusions: list[dict]) -> list[dict]:
    """Report requests for verified excluded children; never approve an answer.

    Callers must derive exclusions from the current state with
    verified_child_exclusions. Check the raw requirements before UI truncation
    or a complete label can erase them, and preserve the recorded judge output.
    """
    conflicts = []
    for index, aspect in enumerate(missing_aspects):
        for item in exclusions:
            if _requests_excluded_child(aspect, item["name"]):
                conflicts.append({
                    "name": item["name"], "reference": item["reference"],
                    "missing_aspect_index": index, "missing_aspect": aspect,
                })
    return conflicts
