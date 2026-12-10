"""Quote-only fallbacks are never complete; span removal never leaves broken sentences."""
from agentic_eval.accepted_identity_core import accepted_identity_core
from agentic_eval.generic_claim_guards import is_quote_only_answer


def test_a_multiline_quote_with_a_heading_is_still_quote_only():
    # Recorded live shape: a quote that starts with a heading and spans lines.
    answer = "ورد في المصادر:\n«منتخبات\nذكر الخطبة\nثم دخلت سنة» [E1]"
    assert is_quote_only_answer(answer)
    assert is_quote_only_answer(answer + "\n«نص آخر\nعلى سطرين» [E2] [E3]")
    assert not is_quote_only_answer(answer + "\nوهذا يعني شيئًا آخر.")


# Placeholder text (not a fact from any book): the structure is what is tested.
QUESTION = "من هو فلان بن فلان"
ANSWER = ("فلان بن فلان قائد معروف. أسلم في سنة معلومة، بعد أن آذاه رجل، "
          "فواجهه فلان دفاعًا عن قريبه. شارك في معركة أولى، وخرج إلى معركة ثانية. "
          "وفي المعركة الثانية قاتل في المقدمة حتى صُرع.")
SPANS = ["فلان بن فلان قائد معروف.", "أسلم في سنة معلومة،", "بعد أن آذاه رجل،",
         "فواجهه فلان دفاعًا عن قريبه.", "شارك في معركة أولى،", "وخرج إلى معركة ثانية.",
         "وفي المعركة الثانية قاتل في المقدمة", "حتى صُرع."]


def catalogue():
    parts, position = {}, 0
    for index, quote in enumerate(SPANS, 1):
        start = ANSWER.index(quote, position)
        parts[f"A{index}"] = {"quote": quote, "start": start, "end": start + len(quote)}
        position = start + len(quote)
    return parts


def core(verdicts):
    claims = [{"answer_quote": quote, "verdict": verdict} for quote, verdict in zip(SPANS, verdicts)]
    return accepted_identity_core(QUESTION, ANSWER, catalogue(), claims)


S, U = "supported", "unsupported"


def test_removing_a_middle_span_is_refused():
    # Recorded live failure: "فواجهه ..." lost its antecedent, "حتى صُرع" lost its clause.
    assert core([S, S, U, S, S, S, U, S]) is None
    assert core([S, S, S, S, S, S, U, S]) is None


def test_removing_a_sentence_tail_keeps_a_closed_sentence():
    result = core([S, S, U, U, S, S, S, S])
    assert "أسلم في سنة معلومة." in result  # The comma left by the cut becomes a full stop.
    assert "آذاه" not in result and "فواجهه" not in result


def test_whole_sentences_can_still_be_removed():
    result = core([S, S, S, S, S, S, U, U])
    assert result.endswith("وخرج إلى معركة ثانية.") and "صُرع" not in result


def test_the_topic_label_is_not_repeated():
    result = core([S, S, U, U, S, S, S, S])
    assert result.startswith("فلان بن فلان قائد معروف.")
    assert not result.startswith("فلان بن فلان: فلان بن فلان")
