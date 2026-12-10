"""One FastAPI entry point with injectable ownership and lazy AI initialization."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.exceptions import HTTPException

from src.backend.adapters.agent_adapter import AgentAdapter
from src.backend.api.memory_routes import router as memory_router
from src.backend.api.routes import router
from src.backend.config import Settings
from src.backend.core.exceptions import BackendError
from src.backend.core.execution import ExecutionService
from src.backend.core.security import RequestGuard, error_response
from src.backend.ports.agent_port import AgentPort
from src.backend.services.chat_service import ChatService
from src.backend.services.ingestion_service import BookIngestor, IngestionService
from src.backend.services.memory_store import KEY_HEADER, MemoryStore
from src.backend.services.reader_service import ReaderService
from src.backend.services.speech_service import SpeechService
from src.backend.services.spelling_hints import LibraryVocabulary
from src.backend.services.transcription_service import TranscriptionService
from src.backend.services.session_service import SessionService


def _voice_hints(reader: ReaderService):
    def hints(book_id, chapter):
        if not reader.available or not book_id:
            return {}
        result = {"book_title": reader.book_title(book_id)}
        if chapter is not None:
            result["chapter_title"] = reader.chapter_scope(book_id, chapter)["title"]
        return result
    return hints


def _serve_frontend(app: FastAPI, dist: Path) -> None:
    """The built interface on the same origin as the API: files from `dist`, and index.html
    for any other path that is not under /api. Nothing outside `dist` is ever served."""
    root = dist.resolve()
    index = root / "index.html"
    if not index.is_file():
        raise RuntimeError(f"serve_frontend is on but {index} is missing: run `npm run build` in frontend/")

    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404)
        target = (root / path).resolve()
        if path and target.is_file() and root in target.parents:
            # Built assets have hashed names and never change; the page itself is always revalidated.
            cache = "public, max-age=31536000, immutable" if target.parent.name == "assets" else "no-cache"
            return FileResponse(target, headers={"Cache-Control": cache})
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def create_app(*, settings: Settings | None = None, agent: AgentPort | None = None,
               ingestor: BookIngestor | None = None, ingestion_runner=None,
               reader: ReaderService | None = None,
               transcriber: TranscriptionService | None = None,
               speaker: SpeechService | None = None,
               memory: MemoryStore | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        provider = agent if agent is not None else AgentAdapter(
            project_root=settings.project_root, quota_probe_seconds=settings.provider_probe_interval_seconds)
        app.state.chat_service = ChatService(provider, SessionService(
            settings, on_evict=getattr(provider, "forget_session", None)))
        app.state.execution_service = ExecutionService(provider, settings.request_timeout_seconds)
        # A test agent without a catalog gets no uploads unless an ingestor is injected.
        book_ingestor = ingestor
        if book_ingestor is None and callable(getattr(provider, "book_ingestor", None)):
            book_ingestor = provider.book_ingestor()
        extra = {"runner": ingestion_runner} if ingestion_runner is not None else {}
        app.state.ingestion_service = IngestionService(
            book_ingestor, settings, upload_dir=settings.project_root / "data" / "uploads_tmp", **extra)
        # Reading needs only the book registry; a test agent without one gets none.
        if reader is not None:
            app.state.reader_service = reader
        else:
            source = getattr(provider, "book_registry", None)
            app.state.reader_service = ReaderService(source if callable(source) else None)
        # A chapter-scoped question resolves its pages from the same chapter list.
        app.state.chat_service.reader = app.state.reader_service
        # Voice input: the book title and chosen chapter give the transcriber context.
        registry = getattr(provider, "book_registry", None)
        app.state.transcription_service = transcriber if transcriber is not None else TranscriptionService(
            settings, hints=_voice_hints(app.state.reader_service),
            suggest=LibraryVocabulary(registry if callable(registry) else None).suggest)
        # Listening: the real server loads the local voice in the background at start.
        # A test agent gets no voice unless one is injected (no model load in tests).
        if speaker is not None:
            app.state.speech_service = speaker
        else:
            app.state.speech_service = SpeechService(settings, enabled=agent is None)
            app.state.speech_service.preload()
        # Long-term memory: the real server keeps it in data/memory/; a test agent gets it
        # only with an explicit memory_path (or an injected store), never the real file.
        if memory is not None:
            app.state.memory_store = memory
        else:
            path = settings.memory_path
            if path is None and agent is None:
                path = settings.project_root / "data" / "memory" / "memory.sqlite"
            app.state.memory_store = MemoryStore(
                path if settings.memory_enabled else None,
                max_conversations=settings.memory_max_conversations,
                max_messages=settings.memory_max_messages)
        try:
            yield
        finally:
            app.state.memory_store.close()
            app.state.ingestion_service.close()
            await app.state.execution_service.close()

    app = FastAPI(title="NATEQ Backend", version="1.0.20", lifespan=lifespan,
                  description="Independent API boundary. AI is lazy and owned by the existing AgentService.")
    app.state.settings = settings
    app.include_router(router)
    app.include_router(memory_router)
    if settings.serve_frontend:
        _serve_frontend(app, settings.frontend_dist or settings.project_root / "frontend" / "dist")

    @app.exception_handler(BackendError)
    async def application_error(request: Request, error: BackendError):
        headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
        return error_response(error.code, error.message, error.status_code, request.state.request_id,
                              headers=headers, session_id=error.session_id,
                              rate_limit_scope=getattr(error, "rate_limit_scope", None))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        # Never echo rejected input, exception context, credentials, or raw body.
        details = [{"field": ".".join(map(str, item["loc"])), "type": item["type"]} for item in error.errors()]
        return error_response("validation_error", "راجع السؤال ومعرّف الكتاب والجلسة.", 422,
                              request.state.request_id, details=details)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException):
        return error_response("http_error", "المسار أو طريقة الطلب غير متاحة.", error.status_code,
                              request.state.request_id, headers=error.headers)

    app.add_middleware(RequestGuard, settings=settings)
    # Outermost user middleware also applies CORS to sanitized application errors.
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_credentials=False, allow_methods=["GET", "POST", "PUT", "DELETE"],
                       allow_headers=["Content-Type", KEY_HEADER], expose_headers=["X-Request-ID", "Retry-After", "Server-Timing"])
    return app


app = create_app()
