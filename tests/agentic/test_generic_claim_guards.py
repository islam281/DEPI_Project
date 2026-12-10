"""Book-neutral rejection guards: numbers and named people must match evidence.

Cases come from real recorded answers (docs/genericity-baseline). These guards
only reject; passing them is not proof that an answer is correct.
"""

import pytest

from agentic_eval.generic_claim_guards import (
    named_person_anchor_problems, numeric_consistency_problems, purpose_problems,
    rejection_categories, word_numbers,
)


@pytest.mark.parametrize("text,value", [
    ("سنة تسع وستين", 69),
    ("اثنين وثلاثين وخمسمائة", 532),
    ("سنة أربع وستين وخمسمائة", 564),
    ("ثلاثمائة من المهاجرين", 300),
])
def test_word_numbers_are_parsed(text, value):
    assert value in [found for found, _, _ in word_numbers(text)]


def test_number_in_words_contradicted_by_digits_is_rejected():
    # Recorded live answer: the source says «سنة تسعٍ وستين».
    answer = "توفي في سنة تسع وستين (66) مما يذكره النص."
    evidence = ["وتوفي يوم الأربعاء في الحادي والعشرين من شوال سنة تسعٍ وستين",
                "وفي سنة ست وستين سار إلى الموصل"]
    assert "number_words_digits_mismatch:69!=66" in numeric_consistency_problems(answer, evidence)


@pytest.mark.parametrize("answer", [
    "ولد سنة 532 هـ.",
    "توفي سنة تسع وستين (569).",
    "توفي سنة تسع وستين (69).",
    "أرسل ثلاثمائة رجل. [E1]",
])
def test_numbers_matching_evidence_pass(answer):
    evidence = ["في شهور سنة اثنين وثلاثين وخمسمائة", "سنة تسع وستين",
                "فأرسل ثلاثمائة من سراة المهاجرين"]
    assert numeric_consistency_problems(answer, evidence) == []


def test_digits_absent_from_evidence_are_rejected_but_citation_markers_ignored():
    problems = numeric_consistency_problems("حدث ذلك سنة 571. [E12]", ["لا تاريخ هنا"])
    assert problems == ["number_not_in_cited_evidence:571"]


def claim(quote, *evidence, verdict="supported"):
    return {"verdict": verdict, "answer_quote": quote,
            "evidence_quotes": [{"reference": "E1", "quote": text} for text in evidence]}


def test_person_moved_into_a_group_without_evidence_is_rejected():
    # Recorded live answer placed Hamza among the polytheists' losses.
    span = ("وكانت نهاية هذه المبارزة بداية سيئة بالنسبة للمشركين؛ إذ فقدوا ثلاثة "
            "من خيرة فرسانهم وقادتهم دفعة واحدة")
    problems = named_person_anchor_problems(
        "ماذا حدث في غزوة بدر؟",
        [claim("من بينهم ثلاثة من خيرة فرسانهم مثل حمزة بن عبد المطلب", span)])
    assert problems == ["claim_0_named_person_not_in_evidence:حمزة"]


@pytest.mark.parametrize("question,quote,evidence", [
    # The person asked about may be referred to by a pronoun in the evidence.
    ("من هو عمرو بن العاص؟", "عمرو بن العاص قاد حملة", "فأرسله في ثلاثمائة"),
    ("من هو أبو بكر الصديق؟", "أبو بكر من أوائل المسلمين", "وكان أول من أسلم"),
    # Short name in evidence anchors a full name in the answer.
    ("ماذا حدث؟", "قتل النضر بن الحارث", "وأمر بقتل النضر"),
    # A conjunction prefix in the evidence still anchors the name.
    ("ماذا حدث؟", "بارز حمزة بن عبد المطلب شيبة", "وبارز عبيدة، وحمزة شيبة"),
    # Kinship phrases are relations, not names.
    ("ما دوره؟", "وجعل فيها ابن أخيه", "وجعل فيها والياً"),
])
def test_anchored_or_asked_about_people_pass(question, quote, evidence):
    assert named_person_anchor_problems(question, [claim(quote, evidence)]) == []


def test_unsupported_claims_and_missing_evidence_are_left_to_the_judge():
    assert named_person_anchor_problems(
        "ماذا حدث؟", [claim("قتل حمزة بن عبد المطلب", "نص", verdict="unsupported"),
                      claim("قتل حمزة بن عبد المطلب")]) == []


from agentic_eval.generic_claim_guards import looks_like_heading_list, rejection_categories  # noqa: E402

RECORDED_TOC_QUOTE = """غزوة بدر الكبرى أول معركة من معارك الإسلام الفاصلة
سبب الغزوة
مبلغ قوة الجيش الإسلامي وتوزيع القيادات
النذير في مكة
أهل مكة يتجهزون للغزو
قوام الجيش المكي
مشكلة قبائل بني بكر
جيش مكة يتحرك"""

NARRATIVE = """وكانت نهاية هذه المبارزة بداية سيئة بالنسبة للمشركين؛ إذ فقدوا ثلاثة من خيرة
فرسانهم وقادتهم دفعة واحدة،فاستشاطوا غضباً،وكروا على المسلمين كرة رجل واحد .
وأما المسلمون فبعد أن استنصروا ربهم واستغاثوه وأخلصوا له وتضرعوا إليه تلقوا
هجمات المشركين وهم مرابطون في مواقعهم، واقفون موقف الدفاع، وقد ألحقوا بالمشركين
خسائر فادحة، وهم يقولون: أحد أحد."""


def test_recorded_table_of_contents_quote_is_a_heading_list():
    assert looks_like_heading_list(RECORDED_TOC_QUOTE)


@pytest.mark.parametrize("text", [NARRATIVE, "سطر\nسطر\nسطر\nسطر", ""])
def test_narrative_and_short_blocks_are_not_heading_lists(text):
    assert not looks_like_heading_list(text)


@pytest.mark.parametrize("audit,expected", [
    ({"generic_claim_problems": ["number_words_digits_mismatch:69!=66"],
      "judge_verdict": "supported"}, ["number_guard"]),
    ({"generic_claim_problems": ["claim_0_named_person_not_in_evidence:حمزة"],
      "judge_verdict": "supported"}, ["person_guard"]),
    ({"judge_verdict": "unsupported", "actor_recipient_problems": []}, ["judge"]),
    ({"verdict": "uncertain", "reason": "source_scope_problem"}, ["source_scope_problem"]),
    ({"verdict": "error", "reason": "judge_error"}, ["judge_error"]),
    ({}, ["none"]),
    ({"reason": "PRIVATE_SENTINEL free text"}, ["other"]),
    ({"verdict": "supported", "judge_verdict": "supported", "reason": "all_spans_supported"}, ["accepted"]),
    ({"verdict": "supported", "generic_claim_problems": ["number_x"]}, ["number_guard"]),
])
def test_rejection_categories_are_fixed_codes(audit, expected):
    assert rejection_categories(audit) == expected


from agentic_eval.generic_claim_guards import group_membership_problems  # noqa: E402

DUEL_SPAN = ("فبارز عبيدة ـ وكان أسن القوم ـ عتبة بن ربيعة، وبارز حمزة شيبة، وبارز على الوليد . "
             "فأما حمزة وعلى فلم يمهلا قرنيهما أن قتلاهما")
LOSSES_SPAN = ("وكانت نهاية هذه المبارزة بداية سيئة بالنسبة للمشركين؛ إذ فقدوا ثلاثة من خيرة "
               "فرسانهم وقادتهم دفعة واحدة")


@pytest.mark.parametrize("answer", [
    # Two recorded live answers that passed every earlier check.
    "انتهت المعركة بنصرة حاسمة للمسلمين، فقتلوا ثلاثة من أبرز فرسان المشركين، من بينهم حمزة بن عبد المطلب.",
    "أسفر عن خسائر فادحة للمشركين، من بينهم ثلاثة من خيرة فرسانهم مثل حمزة بن عبد المطلب.",
])
def test_person_placed_in_the_wrong_group_is_rejected(answer):
    claims = [claim("من بينهم حمزة بن عبد المطلب", DUEL_SPAN, LOSSES_SPAN),
              claim("مثل حمزة بن عبد المطلب", DUEL_SPAN, LOSSES_SPAN)]
    assert group_membership_problems("ماذا حدث في غزوة بدر؟", answer, claims) == [
        "group_membership_not_in_evidence:حمزة"]


@pytest.mark.parametrize("answer,evidence", [
    ("قاتل المسلمون فرسان المشركين، ومنهم عتبة بن ربيعة.", "وكان عتبة بن ربيعة من فرسان المشركين"),
    ("بارز ثلاثة من الفرسان، منهم حمزة بن عبد المطلب.", "وبارز حمزة شيبة، وكانوا من الفرسان"),
    ("خرج كبار الصحابة، ومنهم أبو بكر.", "وخرج أبو بكر مع كبار الصحابة"),
])
def test_membership_supported_in_one_span_passes(answer, evidence):
    names = [part for part in ("عتبة بن ربيعة", "حمزة بن عبد المطلب", "أبو بكر") if part in answer]
    claims = [claim(answer, evidence)] + [claim(name, evidence) for name in names]
    assert group_membership_problems("ماذا حدث؟", answer, claims) == []


def test_membership_left_to_judge_when_no_supported_claim_names_the_person():
    answer = "قتلوا فرسان المشركين، من بينهم حمزة بن عبد المطلب."
    claims = [claim(answer, DUEL_SPAN, verdict="unsupported")]
    assert group_membership_problems("ماذا حدث؟", answer, claims) == []


def test_membership_category_is_logged_as_a_fixed_code():
    audit = {"generic_claim_problems": ["group_membership_not_in_evidence:حمزة"],
             "judge_verdict": "supported"}
    assert rejection_categories(audit) == ["membership_guard"]


from agentic_eval.generic_claim_guards import strip_layout_artifacts  # noqa: E402

RECORDED_FOOTER_QUOTE = (
    "قد منعوا البكاء على\nقتلاهم في بدر، ومنعوا من الاستعجال في فداء الأساري\nوحزنهم .\n"
    "وعلى أثر غزوة بدر اتفقت قريش على أن تقوم بحرب شاملة ضد المسلمين تشفي غيظها وتروي غلة\n"
    "240 gro.nitellubcimalsi.www"
)


@pytest.mark.parametrize("quote", [
    RECORDED_FOOTER_QUOTE,
    "www.islamicbulletin.org 4\n" + RECORDED_FOOTER_QUOTE.rsplit("\n", 1)[0],
    "سطر\n12\n" + RECORDED_FOOTER_QUOTE.rsplit("\n", 1)[0],
])
def test_footer_and_page_number_lines_are_cut_and_quote_stays_verbatim(quote):
    cleaned = strip_layout_artifacts(quote)
    assert "gro." not in cleaned and "www" not in cleaned and "\n12\n" not in cleaned
    assert cleaned in quote
    assert cleaned.endswith("وتروي غلة")


@pytest.mark.parametrize("quote", [
    "نص عادي بلا ذيل",
    "وفي سنة 564 سار الجيش إلى مصر",  # A year inside a sentence is content, not layout.
    "",
])
def test_quotes_without_layout_lines_are_unchanged(quote):
    assert strip_layout_artifacts(quote) == quote


SOURCE_WITH_CUT_NAME = ("ولاحت عليه لوائح التقدم والسيادة، فقدمه الملك العادل نور الدين "
                        "محمود بن زنكي ـ رحمه الله ـ وعول عليه")


def test_name_cut_at_an_evidence_span_edge_passes_with_its_source():
    """Recorded live false rejection: the span ended at «نور الدين», the name continued."""
    span = "ولاحت عليه لوائح التقدم والسيادة، فقدمه الملك العادل نور الدين"
    claims = [{"verdict": "supported", "answer_quote": "فقدمه الملك العادل نور الدين محمود بن زنكي",
               "evidence_quotes": [{"reference": "E1", "quote": span}]}]
    question = "كيف نشأ صلاح الدين في بعلبك؟"
    assert named_person_anchor_problems(question, claims) == [
        "claim_0_named_person_not_in_evidence:محمود"]
    assert named_person_anchor_problems(
        question, claims, {"E1": {"content": SOURCE_WITH_CUT_NAME}}) == []


def test_source_neighbourhood_does_not_admit_a_distant_name():
    distant = "حمزة قتل قرنه. " + ("نص بلا أسماء " * 40) + LOSSES_SPAN
    claims = [{"verdict": "supported", "answer_quote": "مثل حمزة بن عبد المطلب",
               "evidence_quotes": [{"reference": "E1", "quote": LOSSES_SPAN}]}]
    assert named_person_anchor_problems(
        "ماذا حدث في غزوة بدر؟", claims, {"E1": {"content": distant}}) == [
        "claim_0_named_person_not_in_evidence:حمزة"]


FATHER_PAGE = ("وكان والده أيوب بن شاذي واليًا بها، ثم انتقل إلى الموصل. " + ("نص " * 60)
               + "واتفق لوالده الانتقال إلى الشام، وأعطي بعلبك، فنقل ولده إلى بعلبك وأقام بها في خدمة والده")


@pytest.mark.parametrize("quote,expected", [
    # Recorded false rejection: the father's name is on the same page, far from the span.
    ("نُقل إلى بعلبك مع والده أيوب بن شاذي", []),
    # Without a kinship word the name must still sit next to the evidence.
    ("نُقل إلى بعلبك مع أيوب بن شاذي", ["claim_0_named_person_not_in_evidence:ايوب"]),
])
def test_kinship_apposition_may_use_the_same_cited_page(quote, expected):
    span = "واتفق لوالده الانتقال إلى الشام، وأعطي بعلبك، فنقل ولده إلى بعلبك"
    claims = [{"verdict": "supported", "answer_quote": quote,
               "evidence_quotes": [{"reference": "E1", "quote": span}]}]
    assert named_person_anchor_problems(
        "كيف نشأ صلاح الدين في بعلبك؟", claims, {"E1": {"content": FATHER_PAGE}}) == expected


def _purpose_claim(quote, evidence):
    return [{"verdict": "supported", "answer_quote": quote,
             "evidence_quotes": [{"reference": "E1", "quote": evidence}]}]


def test_reversed_purpose_is_rejected():
    # Recorded answer said the army set out "to seize" the caravan; the book says to protect it.
    quote = "بينما كان الجيش المكي يتجه لاعتقال القافلة التي فلت منه (العير)"
    evidence = "وكانوا قد خرجوا لحماية العير"
    assert purpose_problems(_purpose_claim(quote, evidence)) == [
        "claim_0_purpose_not_in_evidence:اعتقال"]


@pytest.mark.parametrize("quote", [
    "خرج المسلمون لاعتراض العير",
    "سار الجيش لقتال المسلمين",
    "وخرج بهدف حماية القافلة",
    "هاجر النبي إلى المدينة",
    "ذهب المكي إلى السوق",
])
def test_purpose_stated_in_evidence_passes(quote):
    evidence = "فخرج المسلمون لاعتراض العير، وسار الجيش المكي لقتال المسلمين وحماية القافلة"
    assert purpose_problems(_purpose_claim(quote, evidence)) == []


def test_kay_inside_a_word_is_not_a_purpose_marker():
    # «المكي» ends with «كي»; it must not be read as the purpose marker «كي».
    quote = "كان الجيش المكي يتجه إلى بدر"
    assert purpose_problems(_purpose_claim(quote, "سار الجيش إلى بدر")) == []


def test_purpose_guard_skips_unsupported_claims_and_empty_evidence():
    claims = [{"verdict": "unsupported", "answer_quote": "خرج لاعتقال القافلة",
               "evidence_quotes": [{"quote": "خرج لحماية العير"}]},
              {"verdict": "supported", "answer_quote": "خرج لاعتقال القافلة",
               "evidence_quotes": []}]
    assert purpose_problems(claims) == []


def test_purpose_guard_has_its_own_log_code():
    audit = {"generic_claim_problems": ["claim_0_purpose_not_in_evidence:اعتقال"]}
    assert "purpose_guard" in rejection_categories(audit)


def test_quote_only_fallback_is_detected():
    from agentic_eval.generic_claim_guards import is_quote_only_answer
    assert is_quote_only_answer("ورد في المصادر:\n«الإمام العاضد لدين الله أمير المؤمنين» [E1]")
    assert is_quote_only_answer("ورد في المصادر:\n«نص أول» [E1]\n«نص ثان» [E2][E3]")
    # Model prose, prose after the quotes, or a header alone is not a quote-only fallback.
    assert not is_quote_only_answer("العاضد هو الإمام العاضد. [E1]")
    assert not is_quote_only_answer("ورد في المصادر:\n«نص» [E1]\nوهذا يعني أنه خليفة.")
    assert not is_quote_only_answer("ورد في المصادر:")


# Recorded live evidence (al_raheeq p456): Omar is the speaker describing the Prophet.
_OMAR_SPEAKS = ("وقال جابر بن سَمُرةَ : كان في ساقيه حُمُوشة . "
                "وقال عمر بن الخطاب : وكان من أحسن الناس ثـغَرْ ا.ً قال ابن عباس")


def _speaker_claim(quote, evidence=_OMAR_SPEAKS):
    return [{"verdict": "supported", "answer_quote": quote,
             "evidence_quotes": [{"reference": "E2", "quote": evidence}]}]


@pytest.mark.parametrize("quote", [
    "وقد رُوي عنه أنه من أحسن الناس",   # The judge accepted this in 3/3 live runs.
    "كان من أحسن الناس ثغرا",
])
def test_speaker_described_as_subject_is_rejected(quote):
    from agentic_eval.generic_claim_guards import speaker_attribution_problems
    assert speaker_attribution_problems("من هو عمر بن الخطاب", _speaker_claim(quote)) == [
        "claim_0_speaker_as_subject:عمر"]


@pytest.mark.parametrize("quote", [
    "قال عمر بن الخطاب: كان من أحسن الناس ثغرا",          # reports the speech
    "رُوي عنه أنه قال: كان من أحسن الناس",                 # reports the speech
    "وصف عمر رسول الله بأنه من أحسن الناس ثغرا",           # names who is described
    "كان رسول الله ﷺ من أحسن الناس ثغرا",                 # about the Prophet
])
def test_reported_speech_or_another_subject_is_left_to_the_judge(quote):
    from agentic_eval.generic_claim_guards import speaker_attribution_problems
    assert speaker_attribution_problems("من هو عمر بن الخطاب", _speaker_claim(quote)) == []


def test_person_named_outside_the_speaker_slot_is_not_flagged():
    from agentic_eval.generic_claim_guards import speaker_attribution_problems
    evidence = "ألا وهو إسلام عمر بن الخطاب، أسلم في ذى الحجة سنة ست. وقال عمر : كنت أشد الناس"
    assert speaker_attribution_problems(
        "من هو عمر بن الخطاب", _speaker_claim("أسلم في ذي الحجة سنة ست", evidence)) == []
    # «ابن عمر» is another person; «عمر» there is not a speaker slot of Omar.
    assert speaker_attribution_problems(
        "من هو عمر بن الخطاب", _speaker_claim("كان من أحسن الناس", "قال ابن عمر : كان من أحسن الناس")) == []


def test_speaker_guard_has_its_own_log_code():
    audit = {"generic_claim_problems": ["claim_1_speaker_as_subject:عمر"]}
    assert "speaker_guard" in rejection_categories(audit)
