"""Inline reference groups are normalized to "[E<n>]" markers; no words change."""
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from agentic_eval.response_boundaries import canonical_inline_references
from src.agentic.schemas.outputs import RAGAnswer
from src.generation.prompt import get_rag_system_instructions
from test_identity_context import QUESTION, native  # noqa: F401
from test_identity_grounding import context, forbid_provider_requests  # noqa: F401


@pytest.mark.parametrize("raw, expected", [
    ("وزير. (E2) تولى", "وزير. [E2] تولى"),
    ("توفي (E3، E5).", "توفي [E3] [E5]."),
    ("عُمان. [E4، E5] واختاره", "عُمان. [E4] [E5] واختاره"),
    ("(E1 و E2)", "[E1] [E2]"),
    ("نص [E1]", "نص [E1]"),
])
def test_reference_groups_become_bracket_markers(raw, expected):
    assert canonical_inline_references(raw) == expected


@pytest.mark.parametrize("text", [
    "قال (رحمه الله) كذا [E1]",   # ordinary parentheses stay
    "(انظر E2)",                 # a group with words is not a pure ID group
    "سنة (564) هـ",
    "",
])
def test_other_text_is_never_changed(text):
    assert canonical_inline_references(text) == text


def test_generation_node_normalizes_and_keeps_every_cited_id(context, native):
    context.GROUNDING_REPAIR_ENABLED = False
    context.structured_llm = SimpleNamespace(invoke=lambda messages: RAGAnswer(
        answer="مرشح (E1، E2) النموذج", status="answered", citations=["E1"]))
    result = context.structured_answer_node({
        "question": QUESTION, "repair_attempts": 0,
        "messages": [ToolMessage(content=json.dumps(native[1]), name="search_lesson_material",
                                 tool_call_id="offline")],
    })
    assert result["answer"] == "مرشح [E1] [E2] النموذج"
    assert result["citations"] == ["E1", "E2"]  # An inline-only ID is still validated.


def test_prompt_has_single_passage_event_and_no_empty_text_reference_rules():
    prompt = get_rag_system_instructions()
    assert "must rest on one passage" in prompt
    assert "empty references to the text" in prompt
