"""The sole dependency of application services on an answer provider."""
from typing import Protocol

from src.backend.schemas.chat import AgentAnswer, Book


class AgentPort(Protocol):
    def list_books(self) -> list[Book]: ...

    # pages=(first, last) is passed only for chapter-scoped questions.
    def answer(self, question: str, *, book_id: str, session_id: str, pages=None) -> AgentAnswer: ...

    def close(self) -> None: ...
