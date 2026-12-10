"""Request bodies for long-term memory; unknown fields are rejected."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]*$"
BOOK_PATTERN = r"^[a-z][a-z0-9_-]{1,63}$"


class ReadingProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chapter: int = Field(ge=0, le=100000)
    # Position inside the chapter as a fraction of its height, so it fits any screen.
    scroll: float = Field(ge=0, le=1)


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    voice: Literal["female", "male"] | None = None
    theme: Literal["dark", "light"] | None = None
    # Things the person asks NATEQ to keep in mind. Stored only in phase 1.
    notes: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("notes")
    @classmethod
    def clean_notes(cls, values):
        cleaned = []
        for value in values:
            text = " ".join(value.split())
            if not text:
                continue
            if len(text) > 200 or any(ord(char) < 32 for char in text):
                raise ValueError("Each note is one line of at most 200 characters")
            cleaned.append(text)
        return cleaned
