"""Thin routes: validation, dependency resolution, and bounded service dispatch."""
import asyncio
import base64
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from src.backend.api.dependencies import (
    get_chat_service, get_execution_service, get_ingestion_service, get_memory_store, get_reader_service,
    get_speech_service, get_transcription_service,
)
from src.backend.schemas.chat import Book, ChatRequest, ChatResponse
from src.backend.schemas.speech import SpeakRequest
from src.backend.services.chat_service import ChatService
from src.backend.core.execution import ExecutionService
from src.backend.services.ingestion_service import IngestionService
from src.backend.services.reader_service import ReaderService
from src.backend.services.speech_service import SpeechService
from src.backend.services.transcription_service import TranscriptionService
from src.backend.services.memory_store import KEY_HEADER, MemoryStore
from src.backend.core.exceptions import BackendError, NoSpeech

router = APIRouter(prefix="/api")
log = logging.getLogger(__name__)


@router.get("/health", tags=["health"])
async def health(request: Request):
    return {"status": "ok", "service": "NATEQ", "agent_busy": request.app.state.execution_service.busy}


@router.get("/books", response_model=list[Book], tags=["books"])
async def books(service: ChatService = Depends(get_chat_service)):
    # Not routed through the single agent worker: a running answer must not make
    # the book list fail with "busy". The adapter serves a cached catalogue.
    return await asyncio.to_thread(service.list_books)


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(body: ChatRequest, request: Request, service: ChatService = Depends(get_chat_service),
               execution: ExecutionService = Depends(get_execution_service),
               memory: MemoryStore = Depends(get_memory_store)):
    raw_key = request.headers.get(KEY_HEADER)
    if not raw_key:
        return await execution.run(lambda: service.answer(body))
    # With a personal key the turn is also saved. A wrong key or a failed save never
    # withholds the answer: the reply says memory_saved=false and the page explains.
    user_id = None
    try:
        user_id = await asyncio.to_thread(memory.user_for, raw_key)
    except BackendError as error:
        log.info("memory_key_rejected code=%s", error.code)
    asked_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    response = await execution.run(lambda: service.answer(body))
    conversation_id = body.conversation_id or response.session_id
    saved = False
    if user_id is not None:
        try:
            await asyncio.to_thread(
                memory.save_turn, user_id, conversation_id, book_id=response.book_id,
                question=response.question, via=body.via, asked_at=asked_at,
                answer=response.message.content, status=response.status,
                citations=[citation.model_dump(mode="json") for citation in response.message.citations],
                scope=response.scope.model_dump() if response.scope else None,
                answered_at=response.message.createdAt.isoformat(timespec="milliseconds"))
            saved = True
        except BackendError as error:
            log.warning("memory_save_failed code=%s", error.code)
        except Exception as error:  # Never log the text; the category is enough.
            log.warning("memory_save_failed category=%s", type(error).__name__)
    return response.model_copy(update={"conversation_id": conversation_id, "memory_saved": saved})


@router.post("/books/upload", status_code=202, tags=["books"])
async def upload_book(title: str = Form(default=""), file: UploadFile | None = File(default=None),
                      service: IngestionService = Depends(get_ingestion_service)):
    # The guard already checked the declared size and the upload rate limit.
    # Validation and saving run off the event loop; processing runs on one worker.
    try:
        return await asyncio.to_thread(service.submit, title=title, source=file.file if file else None)
    finally:
        if file is not None:
            await file.close()


@router.get("/books/jobs/{job_id}", tags=["books"])
async def upload_status(job_id: str, service: IngestionService = Depends(get_ingestion_service)):
    return service.status(job_id)


@router.get("/books/upload/limits", tags=["books"])
async def upload_limits(request: Request, service: IngestionService = Depends(get_ingestion_service)):
    settings = request.app.state.settings
    return {"enabled": service.available, "max_bytes": settings.max_upload_bytes,
            "max_pages": settings.max_upload_pages, "types": ["pdf", "json"]}


@router.get("/books/{book_id}/chapters", tags=["reading"])
async def book_chapters(book_id: str, service: ReaderService = Depends(get_reader_service)):
    # The first request per book may read the PDF layout (seconds); later ones use the cache.
    return await asyncio.to_thread(service.chapters, book_id)


@router.get("/books/{book_id}/chapters/{index}", tags=["reading"])
async def book_chapter(book_id: str, index: int, service: ReaderService = Depends(get_reader_service)):
    return await asyncio.to_thread(service.chapter, book_id, index)


@router.get("/transcribe/status", tags=["voice"])
async def transcribe_status(request: Request, service: TranscriptionService = Depends(get_transcription_service)):
    settings = request.app.state.settings
    return {"enabled": service.available, "max_bytes": settings.max_audio_bytes}


@router.post("/transcribe", tags=["voice"])
async def transcribe(audio: UploadFile | None = File(default=None), book_id: str | None = Form(default=None),
                     chapter: int | None = Form(default=None, ge=0, le=100000),
                     service: TranscriptionService = Depends(get_transcription_service)):
    # The guard already checked the declared size and the voice rate limit.
    # The transcript goes back to the browser for review; nothing is sent to the agent here.
    if audio is None:
        raise NoSpeech()
    try:
        data = await audio.read(service.max_bytes + 1)  # One byte more detects an oversized file.
    finally:
        await audio.close()
    return await asyncio.to_thread(service.transcribe, data, book_id=book_id, chapter=chapter)


@router.get("/speak/status", tags=["voice"])
async def speak_status(service: SpeechService = Depends(get_speech_service)):
    return {"enabled": service.available, "max_chars": service.max_chars, "default_voice": service.voice}


@router.post("/speak", tags=["voice"])
async def speak(body: SpeakRequest, service: SpeechService = Depends(get_speech_service)):
    # The guard already checked the body size and the listening rate limit.
    # Synthesis runs off the event loop and never on the chat worker.
    if body.timings:
        audio, words = await asyncio.to_thread(service.speak_timed, body.text, body.voice)
        return JSONResponse({"audio": base64.b64encode(audio).decode("ascii"), "media_type": "audio/wav", "words": words},
                            headers={"Cache-Control": "no-store"})
    audio = await asyncio.to_thread(service.speak, body.text, body.voice)
    return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
