"""Deleting a bracketed digit year added after a year the source writes in words.

The rejected answer below is the real one saved by scripts/debug_rejected_answer.py.
The repair only deletes; every validation gate still runs on the result.
"""

import json
from pathlib import Path

import pytest

from agentic_eval.source_claim_guards import (
    unsupported_calendar_labels, witnessed_parenthetical_year_omission,
)

ROOT = Path(__file__).resolve().parents[2]
REJECTED = ("العاضد هو الإمام العاضد، أحد الخلفاء الأربعة عشر الذين تولوا الخلافة، "
            "وقد توفي في يوم الاثنين العاشر من المحرم سنة سبعٍ وستين (567 هـ).")


@pytest.fixture(scope="module")
def pages():
    doc = json.loads((ROOT / "data/books/salah_al_din/extracted.json").read_text(encoding="utf-8"))
    return {row["metadata"]["page_number"]: {"content": row["page_content"]} for row in doc["pages"]}


def test_real_rejected_answer_loses_only_the_invented_gloss(pages):
    sources = {"E1": pages[193], "E2": pages[197], "E3": pages[32]}
    assert unsupported_calendar_labels(REJECTED, "من هو العاضد؟", sources)
    proposal = witnessed_parenthetical_year_omission(REJECTED, "من هو العاضد؟", sources)
    assert proposal["answer"] == REJECTED.replace(" (567 هـ)", "")
    assert proposal["year_text"] == "سبع وستين"
    assert set(proposal["source_witnesses"]) == {"E2", "E3"}
    assert unsupported_calendar_labels(proposal["answer"], "من هو العاضد؟", sources) == []


@pytest.mark.parametrize("answer", [
    "توفي سنة 567 هـ",                              # no source-worded year to keep
    "توفي سنة خمس وستين (567 هـ)",                   # written year not in the sources
    "توفي سنة سبع وستين (567 هـ) وولد سنة 532 هـ",   # more than one problem
    "قال: «توفي سنة سبع وستين (567 هـ)»",            # quoted text is never edited
])
def test_refuses_anything_but_one_witnessed_gloss(pages, answer):
    sources = {"E2": pages[197], "E3": pages[32]}
    assert witnessed_parenthetical_year_omission(answer, "متى توفي العاضد؟", sources) is None


def test_refuses_when_no_cited_source_has_the_written_year(pages):
    assert witnessed_parenthetical_year_omission(
        REJECTED, "من هو العاضد؟", {"E1": pages[193]}) is None
