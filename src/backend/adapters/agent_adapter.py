"""Lazy AgentService boundary. No graphs, prompts, or retrieval algorithms here."""
from collections.abc import Callable
import logging
from math import ceil
from pathlib import PurePosixPath, PureWindowsPath
from threading import RLock
from time import monotonic
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from src.backend.core.exceptions import (
    AgentTimedOut, BackendError, InvalidAgentResult, ProviderLimited, UnknownBook,
)
from src.backend.schemas.chat import AgentAnswer, Book, Source


class PublicAgentService(Protocol):
    manager: Any
    def answer(self, question: str, *, book_id: str, session_id: str, pages=None) -> dict: ...
    def close(self) -> None: ...


class AgentAdapter:
    def __init__(self, *, project_root, service_factory: Callable[[], PublicAgentService] | None = None, clock=None,
                 quota_probe_seconds: float | None = None):
        # Importing these public helpers does not initialize models or clients.
        from src.agentic.service import QUOTA_PROBE_INTERVAL_SECONDS, _probe_seconds
        self._root = project_root
        self._factory = service_factory
        self._service: PublicAgentService | None = None
        self._lock = RLock()
        self._provider_blocked = False
        self._provider_scope = "unknown"
        self._provider_resume_at = None
        self._provider_blocked_at = None
        self._probe_seconds = _probe_seconds(
            QUOTA_PROBE_INTERVAL_SECONDS if quota_probe_seconds is None else quota_probe_seconds)
        self._clock = clock or monotonic
        self._closed = False
        self._books = None

    @property
    def initialized(self) -> bool:
        return self._service is not None

    def _get_service(self):
        if self._closed:
            raise BackendError()
        if self._service is None:
            if self._factory is not None:
                self._service = self._factory()
            else:
                from src.agentic.service import AgentService
                self._service = AgentService(project_root=self._root, quota_probe_seconds=self._probe_seconds)
        return self._service

    @staticmethod
    def _translate(error: Exception, *, stage="answer") -> BackendError:
        # Importing this public error class does not initialize models or clients.
        from src.agentic.service import ProviderRateLimitError
        if isinstance(error, ProviderRateLimitError) or getattr(error, "status_code", None) == 429:
            return ProviderLimited(scope=getattr(error, "scope", "unknown"), retry_after=getattr(error, "retry_after", None),
                                   preflight=getattr(error, "preflight", False) is True)
        if (isinstance(error, (TimeoutError, httpx.TimeoutException))
                or (type(error).__module__.startswith("groq") and type(error).__name__ == "APITimeoutError")):
            return AgentTimedOut()
        if isinstance(error, KeyError):
            return UnknownBook()
        # Unknown failures need a diagnostic category without exception text,
        # traceback, credentials, question, or retrieved book content.
        kind = type(error).__name__
        if kind not in {
            "ValueError", "RuntimeError", "TypeError", "AttributeError", "OSError",
            "FileNotFoundError", "ImportError", "ModuleNotFoundError", "ValidationError",
            "APIConnectionError", "AuthenticationError", "BadRequestError",
            "InternalServerError", "PermissionDeniedError", "NotFoundError",
            "GraphRecursionError", "OperationalError",
        }:
            kind = "other"
        status = getattr(error, "status_code", None)
        if type(status) is not int or not 100 <= status <= 599:
            status = None
        logging.getLogger(__name__).warning(
            "agent_backend_failure stage=%s kind=%s status_code=%s",
            "list_books" if stage == "list_books" else "answer", kind, status,
        )
        return BackendError()

    def _check_provider_limit(self):
        """Admit a manual call after a trusted wait, or one probe after the interval."""
        if not self._provider_blocked:
            return
        now = self._clock()
        expired_wait = (self._provider_scope == "minute" and self._provider_resume_at is not None
                        and now >= self._provider_resume_at)
        probe_due = (self._provider_resume_at is None and self._provider_blocked_at is not None
                     and now - self._provider_blocked_at >= self._probe_seconds)
        if expired_wait or probe_due:
            self._provider_blocked = False
            self._provider_resume_at = None
            self._provider_blocked_at = None
            return
        remaining = max(1, ceil(self._provider_resume_at - now)) if self._provider_resume_at is not None else None
        raise ProviderLimited(scope=self._provider_scope, retry_after=remaining, preflight=True)

    def check_available(self) -> None:
        """Reject a new request before any session turn is consumed. No request is sent."""
        with self._lock:
            if self._closed:
                raise BackendError()
            self._check_provider_limit()

    def _record_provider_limit(self, error):
        # A local preflight rejection must not restart an existing probe interval.
        if getattr(error, "preflight", False) and self._provider_blocked:
            return
        now = self._clock()
        self._provider_blocked = True
        self._provider_blocked_at = now
        self._provider_scope = error.rate_limit_scope
        self._provider_resume_at = now + error.retry_after if error.retry_after is not None else None
        # Deliberately log only validated categories and seconds, never SDK messages.
        logging.getLogger(__name__).warning("provider_rate_limited scope=%s retry_after_seconds=%s",
                                            self._provider_scope, error.retry_after)

    def book_manager(self):
        """Return the shared BookManager, creating the (still model-free) service if needed."""
        service = self._service
        if service is None:
            with self._lock:
                service = self._get_service()
        if self._closed:
            raise BackendError()
        return service.manager

    def book_ingestor(self):
        """Uploads share this process's BookManager and loaded embedding model."""
        from src.backend.adapters.book_ingestor import ManagerBookIngestor
        return ManagerBookIngestor(self.book_manager, on_published=self.refresh_books)

    def book_registry(self):
        """The registry of the shared BookManager (no model is loaded)."""
        return self.book_manager().registry

    def refresh_books(self) -> None:
        """Forget the cached catalogue so the next listing includes a new book."""
        self._books = None

    def list_books(self) -> list[Book]:
        # The catalogue is cached and served without the agent lock, so listing
        # books never waits for a running answer. A published upload clears the cache.
        books = self._books
        if books is not None:
            if self._closed:
                raise BackendError()
            return list(books)
        with self._lock:
            if self._books is None:
                try:
                    self._books = [Book.model_validate(item) for item in self._get_service().manager.list_books()]
                except BackendError:
                    raise
                except Exception as error:
                    raise self._translate(error, stage="list_books") from None
            return list(self._books)

    def forget_session(self, book_id: str, session_id: str) -> bool:
        """Drop one expired session's agent memory; True only when nothing is left behind."""
        with self._lock:
            if self._service is None:
                return True  # No agent was created, so no checkpoint exists.
            forget = getattr(self._service, "forget_session", None)
            if not callable(forget):
                return False
            try:
                return bool(forget(book_id, session_id))
            except Exception:
                return False

    def answer(self, question: str, *, book_id: str, session_id: str, pages=None) -> AgentAnswer:
        with self._lock:
            self._check_provider_limit()
            try:
                service = self._get_service()
                if pages is None:
                    raw = service.answer(question, book_id=book_id, session_id=session_id)
                else:
                    raw = service.answer(question, book_id=book_id, session_id=session_id, pages=pages)
                return self._convert(raw, book_id, session_id)
            except BackendError as error:
                if isinstance(error, ProviderLimited):
                    self._record_provider_limit(error)
                raise
            except Exception as error:
                mapped = self._translate(error)
                if isinstance(mapped, ProviderLimited):
                    self._record_provider_limit(mapped)
                raise mapped from None

    @staticmethod
    def _convert(raw: dict, book_id: str, session_id: str) -> AgentAnswer:
        try:
            # Copy only fields explicitly present in the existing public schema.
            ids = raw["citations"]
            if not isinstance(ids, list) or any(not isinstance(ref, str) for ref in ids):
                raise InvalidAgentResult()
            seen = set()
            sources = []
            for item in raw.get("cited_sources", raw.get("sources", [])):
                if item.get("reference") not in ids or item.get("reference") in seen:
                    continue
                source = Source.model_validate(item)
                if any(value is not None and value != book_id for value in (source.book_id, source.document_id)):
                    raise InvalidAgentResult()
                # A filename may arrive with a private path; only its basename is public.
                source.file_name = PurePosixPath(PureWindowsPath(source.file_name).name).name if source.file_name else ""
                sources.append(source)
                seen.add(source.reference)
            if set(ids) != seen or raw["book_id"] != book_id or raw["session_id"] != session_id:
                raise InvalidAgentResult()
            return AgentAnswer(
                book_id=raw["book_id"], book_title=raw["book_title"], question=raw["question"],
                session_id=raw["session_id"], answer=raw["answer"],
                answer_with_sources=raw["answer_with_sources"], status=raw["status"],
                citations=ids, sources=sources,
                checks={key: value for key, value in raw["checks"].items()
                        if key in {"structural", "semantic", "quality"}},
            )
        except (KeyError, TypeError, AttributeError, ValidationError):
            raise InvalidAgentResult() from None

    def close(self):
        with self._lock:
            self._closed = True
            if self._service is not None:
                self._service.close()
