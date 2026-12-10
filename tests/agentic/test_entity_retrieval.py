"""Name patterns for entity-focused retrieval (offline, no models)."""
import pytest

from agentic_eval.entity_retrieval import mentions, subject_patterns


@pytest.mark.parametrize("subject, text, expected", [
    ("عمرو بن العاص", "واختار لحمل هذا الكتاب عمرو بن العاص رضي الله عنه", 1),
    ("عمرو بن العاص", "وكان اسمه عمرو فما سمى هاشمًا", 0),               # another person named عمرو
    ("عمرو بن العاص", "جاءه العاص بن وائل السهمى أبو عمرو", 0),           # his father
    ("ابو بكر الصديق", "مدح فيه أبا بكر، وذم أعداءه", 1),                 # kunya, accusative
    ("ابو بكر الصديق", "روى البخاري عن أبي بكر الصديق", 1),               # kunya, genitive
    ("العاضد", "فخلع عليه العاضد خلعة الوزارة", 1),
    ("العاضد", "وأرسل يعتب على العاضدي", 0),                             # a longer word
    ("نور الدين محمود", "فأرسل نور الدين شيركوه إلى مصر", 1),            # name without epithet
])
def test_subject_patterns(subject, text, expected):
    assert mentions(subject_patterns(subject), text) == expected


def test_patronymic_names_never_shrink_to_the_first_name():
    patterns = subject_patterns("عمر بن الخطاب")
    assert len(patterns) == 1
    assert mentions(patterns, "قال عمر : والله") == 0
