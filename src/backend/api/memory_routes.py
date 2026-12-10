"""Long-term memory endpoints. Every route except key creation needs the X-Nateq-Key header."""
import asyncio

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import JSONResponse

from src.backend.api.dependencies import get_memory_store
from src.backend.schemas.memory import BOOK_PATTERN, ID_PATTERN, Preferences, ReadingProgress
from src.backend.services.memory_store import KEY_HEADER, MemoryStore

router = APIRouter(prefix="/api/memory", tags=["memory"])
PRIVATE = {"Cache-Control": "no-store"}


async def _user(request: Request, memory: MemoryStore = Depends(get_memory_store)) -> str:
    return await asyncio.to_thread(memory.user_for, request.headers.get(KEY_HEADER))


def _private(body, status=200):
    return JSONResponse(body, status_code=status, headers=PRIVATE)


@router.get("/status")
async def status(memory: MemoryStore = Depends(get_memory_store)):
    return {"enabled": memory.available}


@router.post("/key")
async def create_key(memory: MemoryStore = Depends(get_memory_store)):
    # The guard already applied the key-creation rate limit. The key is in this reply only.
    return _private({"key": await asyncio.to_thread(memory.create_key)}, 201)


@router.get("/me")
async def me(user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    return _private(await asyncio.to_thread(memory.summary, user))


@router.delete("/me")
async def forget_me(user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    await asyncio.to_thread(memory.forget_user, user)
    return _private({"deleted": True})


@router.get("/export")
async def export(user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    data = await asyncio.to_thread(memory.export, user)
    return JSONResponse(data, headers={**PRIVATE, "Content-Disposition": 'attachment; filename="nateq-memory.json"'})


@router.get("/conversations")
async def conversations(user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store),
                        book_id: str | None = Query(default=None, pattern=BOOK_PATTERN),
                        limit: int = Query(default=50, ge=1, le=200),
                        before: str | None = Query(default=None, max_length=40)):
    items = await asyncio.to_thread(memory.conversations, user, book_id=book_id, limit=limit, before=before)
    return _private({"conversations": items})


@router.get("/conversations/{conversation_id}")
async def conversation(conversation_id: str = Path(max_length=128, pattern=ID_PATTERN),
                       user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    return _private(await asyncio.to_thread(memory.conversation, user, conversation_id))


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str = Path(max_length=128, pattern=ID_PATTERN),
                              user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    await asyncio.to_thread(memory.delete_conversation, user, conversation_id)
    return _private({"deleted": True})


@router.get("/reading")
async def all_reading(user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    return _private({"reading": await asyncio.to_thread(memory.reading, user)})


@router.get("/reading/{book_id}")
async def reading(book_id: str = Path(pattern=BOOK_PATTERN), user: str = Depends(_user),
                  memory: MemoryStore = Depends(get_memory_store)):
    return _private({"reading": await asyncio.to_thread(memory.reading, user, book_id)})


@router.put("/reading/{book_id}")
async def save_reading(body: ReadingProgress, book_id: str = Path(pattern=BOOK_PATTERN),
                       user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    saved = await asyncio.to_thread(memory.save_reading, user, book_id, body.chapter, body.scroll)
    return _private({"reading": saved})


@router.get("/preferences")
async def preferences(user: str = Depends(_user), memory: MemoryStore = Depends(get_memory_store)):
    return _private({"preferences": await asyncio.to_thread(memory.preferences, user)})


@router.put("/preferences")
async def save_preferences(body: Preferences, user: str = Depends(_user),
                           memory: MemoryStore = Depends(get_memory_store)):
    saved = await asyncio.to_thread(memory.save_preferences, user, body.model_dump(exclude_none=True))
    return _private({"preferences": saved})
