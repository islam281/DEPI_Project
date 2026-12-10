"""A bounded first-turn clarification policy for unresolved deictic questions."""

import re
import unicodedata


def needs_initial_clarification(question: str, has_prior_assistant: bool) -> bool:
    """Recognize a pronoun-only movement question with no earlier answer.

    This intentionally covers a small lexical class, not general Arabic
    coreference. Named people/places or any other content words disable the
    shortcut. Follow-up turns retain the existing contextual router.
    """
    if has_prior_assistant:
        return False
    text = unicodedata.normalize("NFKC", question or "")
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"}))
    tokens = re.findall(r"\w+", text)
    allowed = {
        "هو", "هي", "هم", "هوه", "رجع", "رجعت", "عاد", "عادت", "راح", "راحت",
        "له", "لها", "لهم", "هناك", "هنالك", "ليه", "لماذا", "كيف", "ازاي",
        "متي", "امتي", "فين", "هل",
    }
    return bool(
        tokens
        and tokens[0] in {"هو", "هي", "هم", "هوه"}
        and set(tokens) <= allowed
        and set(tokens) & {"رجع", "رجعت", "عاد", "عادت", "راح", "راحت"}
        and set(tokens) & {"له", "لها", "لهم", "هناك", "هنالك"}
        and set(tokens) & {"ليه", "لماذا", "كيف", "ازاي", "متي", "امتي", "فين"}
    )
