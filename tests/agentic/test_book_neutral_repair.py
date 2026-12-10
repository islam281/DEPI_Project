"""Repairs and judge prompts must not carry fixed answers or book-specific facts.

These offline regressions use real book pages but no model or network call.
They check only that no fixed prose is emitted; any candidate still has to pass
every validator, which these tests do not claim.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agentic.config import AgenticConfig
from src.agentic.context import AgentContext
from src.agentic.prompts import templates
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]

# Former fixed answers; none may be produced by repair any more.
FIXED_TEXTS = (
    "يذكر الكتاب أن والد صلاح الدين أُعطي بعلبك",
    "بحسب الكتاب، كانت بين نور الدين محمود وصلاح الدين",
    "كونه «مصابر مرابط»",
)
PERSON_SPECIFIC_TERMS = ("صلاح الدين", "نور الدين", "زنكي", "بعلبك", "شيركوه", "532")


@pytest.fixture
def context():
    return AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(),
                        llm=OfflineModel(), book_id="salah_al_din", config=AgenticConfig())


def page(number, reference="E1"):
    path = ROOT / "data/books/salah_al_din/extracted.json"
    pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
    row = next(item for item in pages if item["metadata"]["page_number"] == number)
    return {"reference": reference, "page_number": number, "content": row["page_content"],
            "metadata": row["metadata"], "title": "سيرة صلاح الدين الأيوبي"}


def rejected(question, answer, sources, reason="span_level_review_failed"):
    return {"question": question, "standalone_question": question, "answer": answer,
            "status": "answered", "citations": [sources[0]["reference"]], "sources": sources,
            "validation_passed": True, "semantic_passed": False, "quality_passed": False,
            "repair_attempts": 0,
            "semantic_audit": {"verdict": "unsupported", "reason": reason,
                               "verification_method": "llm_as_judge_with_deterministic_guards"}}


@pytest.mark.parametrize("question,answer,pages", [
    ("كيف نشأ صلاح الدين في بعلبك؟", "نشأ صلاح الدين في بعلبك فترة طويلة. [E1]", [9]),
    ("كيف كانت علاقة نور الدين بصلاح الدين؟", "كانت العلاقة ودية دائمًا. [E1]", [198, 199]),
    ("ما دور أسد الدين شيركوه في حياة صلاح الدين؟", "علّمه الفروسية. [E1]", [191]),
    ("من هو نور الدين محمود بن زنكي؟", "قائد في الدولة الأيوبية. [E1]", [9, 190]),
])
def test_repair_never_emits_fixed_person_specific_prose(context, question, answer, pages):
    sources = [page(number, f"E{index}") for index, number in enumerate(pages, start=1)]
    proposal = context.repair_answer_node(rejected(question, answer, sources))
    text = str(proposal.get("answer") or "")
    assert not any(fixed in text for fixed in FIXED_TEXTS)
    mode = str((proposal.get("repair_audit") or {}).get("mode") or "")
    for removed in ("baalbek", "witnessed_relationship", "literal_role_placement",
                    "minimal_single_unsupported_trait", "explicit_title_and_dispatch"):
        assert removed not in mode
    # A repair never approves itself.
    assert proposal.get("semantic_passed") in (None, False)


def test_ambiguous_grant_is_not_rewritten_from_a_template(context):
    state = rejected("كيف نشأ صلاح الدين في بعلبك؟", "أعطي بعلبك وأقام بها. [E1]",
                     [page(9)], reason="ambiguous_father_son_grant")
    state["semantic_audit"]["verdict"] = "uncertain"
    proposal = context.repair_answer_node(state)
    assert "answer" not in proposal
    assert proposal["repair_audit"]["result"] == "no_verified_father_son_witness"


def test_removed_generators_and_flags_are_gone(context):
    for name in ("_v9_identity_witness_answer", "_v14_witnessed_relationship_candidate",
                 "_v15_minimal_trait_candidate"):
        assert not hasattr(context, name)
    assert not hasattr(AgenticConfig(), "v14_enable_witnessed_relationship_repair")
    assert not hasattr(AgenticConfig(), "v15_enable_minimal_trait_repair")
    # The rejection-only detector stays available to validation.
    assert hasattr(context, "_v15_baalbek_witness")


ENGLISH_TERMS = ("baalbek", "shawar", "nur al-din", "salah al-din", "shirkuh",
                 "zengi", "ayyubid", "amir al-juyush")


def all_prompts():
    prompts = {key: value for key, value in vars(templates).items()
               if key.isupper() and isinstance(value, str)}
    prompts["source_faithfulness_contract"] = templates.source_faithfulness_contract()
    return prompts


def test_every_prompt_carries_no_book_specific_names():
    prompts = all_prompts()
    assert {"V12_JUDGE_PROMPT", "SEMANTIC_VALIDATION_PROMPT", "QUALITY_JUDGE_PROMPT"} <= set(prompts)
    for name, prompt in prompts.items():
        assert not any(term in prompt for term in PERSON_SPECIFIC_TERMS), name
        assert not any(term in prompt.lower() for term in ENGLISH_TERMS), name


def test_quality_prompt_examples_are_placeholders():
    assert "Examples (placeholders; not facts from any book)" in templates.QUALITY_JUDGE_PROMPT


def raheeq_page(number, reference="E1"):
    path = ROOT / "data/books/al_raheeq/extracted.json"
    pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
    row = next(item for item in pages if item["metadata"]["page_number"] == number)
    return {"reference": reference, "page_number": number, "content": row["page_content"],
            "metadata": row["metadata"], "title": "الرحيق المختوم"}


def test_repair_never_quotes_a_table_of_contents_block():
    """Recorded live case: repair quoted chapter headings for a Badr question."""
    raheeq = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(),
                          llm=OfflineModel(), book_id="al_raheeq", config=AgenticConfig())
    source = raheeq_page(196)
    start = source["content"].index("غزوة بدر الكبرى أول معركة")
    headings = source["content"][start:start + 300].rsplit("\n", 1)[0]
    state = rejected("ماذا حدث في غزوة بدر؟",
                     "غزوة بدر أول معركة فاصلة، وقُتل فيها قادة المسلمين. [E1]", [source])
    state["semantic_audit"].update({
        "claims": [{"verdict": "supported", "claim": "غزوة بدر أول معركة فاصلة"},
                   {"verdict": "unsupported", "claim": "وقُتل فيها قادة المسلمين"}],
        "validated_quote_anchors": {"0": [{"reference": "E1", "quote": headings}]},
    })
    proposal = raheeq.repair_answer_node(state)
    assert "سبب الغزوة" not in str(proposal.get("answer") or "")
    assert proposal.get("semantic_passed") in (None, False)


def test_generation_prompt_has_general_rules_and_no_book_names():
    """The default agent and normal RAG generate from this shared prompt."""
    from src.generation.prompt import get_rag_system_instructions

    prompt = get_rag_system_instructions()
    assert not any(term in prompt for term in PERSON_SPECIFIC_TERMS)
    assert not any(term in prompt.lower() for term in ENGLISH_TERMS)
    assert "passive verb" in prompt and "never leave such a verb without" in prompt
    assert "Acting against a group is not membership" in prompt
    assert "Never pair a" in prompt and "number written in words" in prompt


def test_prompts_require_evidence_for_purposes():
    from src.generation.prompt import get_rag_system_instructions

    assert "Never invent or reverse why someone acted" in get_rag_system_instructions()
    assert "invented or reversed purpose is unsupported" in templates.source_faithfulness_contract()


def test_judge_contract_applies_plural_reference_to_listed_people():
    contract = templates.source_faithfulness_contract()
    assert "A plural reference right after a list of people" in contract
    assert "singular attached pronoun" in contract
    assert contract in templates.V12_JUDGE_PROMPT


def test_identity_answers_combine_roles_and_events_from_all_passages():
    from src.generation.prompt import get_rag_system_instructions

    prompt = get_rag_system_instructions()
    assert "built from ALL supplied passages" in prompt
    assert "prefer one or two short sentences" not in prompt  # The old rule made answers thin.
    assert "only mention the person in passing" in prompt


def test_quality_judge_marks_a_single_isolated_event_as_partial():
    assert "A single isolated event" in templates.QUALITY_JUDGE_PROMPT
    assert "one isolated event; it does not say who the person is" in templates.QUALITY_JUDGE_PROMPT
