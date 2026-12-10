"""Canonical HTTP fields plus a compatible, additive frontend message envelope."""
from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=2000)
    book_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_-]{1,63}$",
                                validation_alias=AliasChoices("book_id", "bookId"))
    session_id: str | None = Field(default=None, min_length=1, max_length=128,
                                   pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
                                   validation_alias=AliasChoices("session_id", "sessionId"))
    # Reading mode: restrict retrieval to one chapter of the selected book.
    chapter: int | None = Field(default=None, ge=0, le=100000)
    # Long-term memory: how the question was asked, and the saved conversation it belongs
    # to (it outlives agent sessions, so continuing an old conversation keeps one record).
    via: Literal["text", "voice"] | None = None
    conversation_id: str | None = Field(default=None, min_length=1, max_length=128,
                                        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
                                        validation_alias=AliasChoices("conversation_id", "conversationId"))

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value):
        if not value.strip():
            raise ValueError("Question must not be blank")
        if any(ord(char) < 32 and char not in "\t\n\r" for char in value):
            raise ValueError("Question contains control characters")
        return value.strip()


class Book(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    book_id: str
    title: str
    is_default: bool = False


class Source(BaseModel):
    """Actual public metadata only; arbitrary internal state is never serialized."""
    model_config = ConfigDict(extra="ignore", strict=True)
    reference: str
    title: str
    page_number: int | str | None = None
    file_name: str = ""
    document_id: str | None = None
    book_id: str | None = None
    author: str | None = None
    excerpt: str = ""
    content: str = ""


class AgentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    book_id: str
    book_title: str
    question: str
    session_id: str
    answer: str = Field(min_length=1)
    answer_with_sources: str
    status: str = Field(min_length=1)
    citations: list[str]
    sources: list[Source]
    checks: dict[str, bool]
    next_request_after: int = Field(default=0, ge=0, le=86400)


class FrontendSource(BaseModel):
    id: str
    title: str
    author: str | None = None
    page: int | str | None
    isDemo: bool = False
    book_id: str
    reference_id: str
    file_name: str
    excerpt: str
    content: str


class Citation(BaseModel):
    id: str
    source: FrontendSource


class Message(BaseModel):
    id: str
    role: str = "assistant"
    content: str
    createdAt: datetime
    citations: list[Citation]
    isDemo: bool = False


class ChapterScope(BaseModel):
    """The chapter a question was restricted to, as the server resolved it."""
    index: int
    title: str
    start_page: int
    end_page: int


class ChatResponse(BaseModel):
    book_id: str
    book_title: str
    question: str
    session_id: str
    sessionId: str
    answer: str
    answer_with_sources: str
    status: str
    citations: list[str]
    sources: list[Source]
    cited_sources: list[Source]
    checks: dict[str, bool]
    message: Message
    next_request_after: int = Field(default=0, ge=0, le=86400)
    scope: ChapterScope | None = None
    # Set only when the request carried a personal key: the saved conversation and whether
    # this turn was written to it (an answer is never withheld because saving failed).
    conversation_id: str | None = None
    memory_saved: bool | None = None
