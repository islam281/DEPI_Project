"""Application-facing request and response contracts, separate from judge schemas."""

from pydantic import BaseModel, ConfigDict, Field


class AgentRequest(BaseModel):
    """Select an existing book and optional in-process conversation."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1)
    book_id: str | None = None
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class AgentResponse(BaseModel):
    """Preserve the established final answer, citation and check fields."""

    model_config = ConfigDict(extra="forbid")
    book_id: str
    book_title: str
    question: str
    session_id: str
    answer: str
    answer_with_sources: str
    status: str
    citations: list[str]
    sources: list[dict]
    cited_sources: list[dict]
    checks: dict[str, bool]
