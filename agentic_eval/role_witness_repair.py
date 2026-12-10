"""Shared Arabic normalization helper that keeps offsets into the raw source.

A former person-specific quotation template was removed from this module;
other modules import ``_normalized_offsets`` from here.
"""

import unicodedata


def _normalized_offsets(text: str) -> tuple[str, list[int]]:
    """Normalize lexical matching while retaining offsets into the raw source."""
    characters, offsets = [], []
    mapping = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"})
    for position, character in enumerate(text):
        for value in unicodedata.normalize("NFKC", character):
            if value == "ـ" or unicodedata.category(value) == "Mn":
                continue
            if value.isspace():
                if characters and characters[-1] != " ":
                    characters.append(" ")
                    offsets.append(position)
            else:
                characters.append(value.translate(mapping))
                offsets.append(position)
    while characters and characters[-1] == " ":
        characters.pop()
        offsets.pop()
    return "".join(characters), offsets
