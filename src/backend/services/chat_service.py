"""Request orchestration and presentation; depends only on AgentPort."""
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

from src.backend.core.exceptions import (
    BackendError, InvalidAgentResult, ProviderLimited, ReaderUnavailable, UnknownBook,
)
from src.backend.ports.agent_port import AgentPort
from src.backend.schemas.chat import (
    ChapterScope, ChatRequest, ChatResponse, Citation, FrontendSource, Message,
)
from src.backend.services.session_service import SessionService


class ChatService:
    def __init__(self, agent: AgentPort, sessions: SessionService, reader=None):
        self.agent = agent
        self.sessions = sessions
        # Resolves a chapter index to its pages from the server's own chapter list.
        self.reader = reader

    def list_books(self):
        return self.agent.list_books()

    def answer(self, request: ChatRequest) -> ChatResponse:
        books = self.agent.list_books()
        book_id = request.book_id or next((book.book_id for book in books if book.is_default), None)
        if book_id is None or book_id not in {book.book_id for book in books}:
            raise UnknownBook()
        # A known provider block rejects the request before it consumes a turn
        # or creates a session. Ports without this optional check behave as before.
        check_available = getattr(self.agent, "check_available", None)
        if callable(check_available):
            try:
                check_available()
            except BackendError as error:
                error.session_id = request.session_id
                raise
        scope = None
        if request.chapter is not None:
            if self.reader is None or not getattr(self.reader, "available", False):
                raise ReaderUnavailable()
            scope = ChapterScope(**self.reader.chapter_scope(book_id, request.chapter))
        session = self.sessions.start_turn(request.session_id, book_id)
        try:
            if scope is None:
                result = self.agent.answer(request.question, book_id=book_id, session_id=session.agent_id)
            else:
                result = self.agent.answer(request.question, book_id=book_id, session_id=session.agent_id,
                                           pages=(scope.start_page, scope.end_page))
            if result.book_id != book_id or result.session_id != session.agent_id:
                raise InvalidAgentResult()
            citations = []
            for source in result.sources:
                source_key = sha256(f"{book_id}|{source.title}|{source.page_number}|{source.file_name}|{source.content}".encode()).hexdigest()[:24]
                citations.append(Citation(id=source.reference, source=FrontendSource(
                    id=source_key, title=source.title, author=source.author, page=source.page_number,
                    book_id=book_id, reference_id=source.reference, file_name=source.file_name,
                    excerpt=source.excerpt, content=source.content,
                )))
            return ChatResponse(
                book_id=result.book_id, book_title=result.book_title, question=request.question,
                session_id=session.external_id, sessionId=session.external_id,
                answer=result.answer, answer_with_sources=result.answer_with_sources,
                status=result.status, citations=result.citations, sources=result.sources,
                cited_sources=result.sources, checks=result.checks,
                message=Message(id=uuid4().hex, content=result.answer,
                                createdAt=datetime.now(timezone.utc), citations=citations),
                # Compatibility field only: successful replies never impose a pause.
                next_request_after=0,
                scope=scope,
            )
        except BackendError as error:
            if isinstance(error, ProviderLimited) and error.preflight:
                # The agent's own latch rejected the call before any graph node ran.
                self.sessions.cancel_turn(session)
            error.session_id = session.external_id
            raise
