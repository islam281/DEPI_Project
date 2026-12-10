"""Direct answer regression: prove every rendered predicate has source witnesses."""

from copy import deepcopy

import pytest

from agentic_eval.identity_prose import source_bound_identity_prose
from agentic_eval.identity_quote_policy import named_identity_quote_problem
from test_identity_context import native, mapped, context  # noqa: F401
from pathlib import Path
import json


def test_real_evidence_produces_a_direct_answer_not_a_quote_list(native):
    sources = mapped(native[1])
    result = source_bound_identity_prose("العاضد", sources)
    assert result["answer"] == (
        "العاضد هو الإمام العاضد لدين الله أمير المؤمنين. [E1]\n"
        "وقد ولّى العاضد صلاح الدين الوزارة، ولقّبه بالملك الناصر. [E2]"
    )
    assert "ورد في المصادر" not in result["answer"]
    assert "«" not in result["answer"]
    assert result["citations"] == ["E1", "E2"]
    for witness in result["witnesses"]:
        assert witness["quote"] in sources[witness["reference"]]["content"]
    assert named_identity_quote_problem("من هو العاضد؟", result["answer"], sources) is None


@pytest.mark.parametrize("change", [
    lambda answer: answer + " وقد تولى الخلافة بعد صلاح الدين.",
    lambda answer: answer + " وتوفي سنة خمسمائة وستة وستين.",
    lambda answer: answer.replace("صلاح الدين", "نور الدين"),
    lambda answer: answer.replace("الوزارة", "الخلافة"),
    lambda answer: answer.replace("الملك الناصر", "الملك المنصور"),
    lambda answer: answer.replace("[E2]", "[E99]"),
])
def test_readable_prose_does_not_permit_added_or_reversed_facts(native, change):
    sources = mapped(native[1])
    result = source_bound_identity_prose("العاضد", sources)
    assert named_identity_quote_problem("من هو العاضد؟", change(result["answer"]), sources) is not None


@pytest.mark.parametrize("prefix", ["لو أرسل", "لم يرسل", "لم يثبت أن أرسل", "قيل أرسل"])
def test_uncertain_or_negated_appointment_is_not_rewritten_as_fact(native, prefix):
    sources = deepcopy(mapped(native[1]))
    sources["E2"]["content"] = sources["E2"]["content"].replace("فأرسل العاضد", prefix + " العاضد")
    assert source_bound_identity_prose("العاضد", sources) is None


def test_missing_either_witness_cannot_supply_the_answer(native):
    sources = mapped(native[1])
    for only in ["E1", "E2"]:
        assert source_bound_identity_prose("العاضد", {only: sources[only]}) is None


def test_names_titles_and_references_come_from_supplied_data():
    # Constructed grammar fixture, not an assertion about a historical person.
    sources = {
        "E7": {"content": "الإمام زيد أمير المؤمنين."},
        "E8": {"content": "فأرسل زيد أحضر عمر بن سالم وولاه الوزارة، ولقبه بالملك العادل."},
    }
    result = source_bound_identity_prose("زيد", sources)
    assert result["answer"] == (
        "زيد هو الإمام زيد أمير المؤمنين. [E7]\n"
        "وقد ولّى زيد عمر بن سالم الوزارة، ولقّبه بالملك العادل. [E8]"
    )
    assert "العاضد" not in result["answer"]
    assert named_identity_quote_problem("من هو زيد؟", result["answer"], sources) is None


def test_quote_only_context_does_not_skip_search_for_a_readable_answer(context, native):
    primary = deepcopy(native[0])
    path = Path(__file__).resolve().parents[2] / "data/books/salah_al_din/extracted.json"
    page = next(row for row in json.loads(path.read_text(encoding="utf-8"))["pages"]
                if row["metadata"]["page_number"] == 32)
    primary["sources"][2]["content"] = page["page_content"]
    assert context._complementary_identity_candidate("من هو العاضد؟", mapped(primary)) is not None
    assert context._identity_prose_candidate("من هو العاضد؟", mapped(primary)) is None
    assert context._has_identity_context("من هو العاضد؟", primary["sources"]) is False
