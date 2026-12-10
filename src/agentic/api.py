"""Optional FastAPI router factory; no application, server or service at import."""

from src.agentic.schemas.api import AgentRequest, AgentResponse
from src.agentic.service import ProviderRateLimitError


def create_router(service, *, path: str = "/api/agent/answer"):
    """Attach an explicitly owned service without modifying an existing backend.

    The synchronous endpoint runs in FastAPI's thread pool. The caller owns
    service startup/shutdown; no request constructs a separate quota bypass.
    """
    from fastapi import APIRouter, HTTPException

    router = APIRouter()

    @router.post(path, response_model=AgentResponse)
    def answer(request: AgentRequest):
        """Return final public data and sanitized errors, never internal prompts."""
        try:
            return service.answer(request.question, book_id=request.book_id,
                                  session_id=request.session_id)
        except ProviderRateLimitError:
            raise HTTPException(429, "توقف الوكيل عند حد استخدام المزود دون إعادة تلقائية.") from None
        except KeyError:
            raise HTTPException(404, "الكتاب المطلوب غير مسجل.") from None
        except ValueError:
            raise HTTPException(422, "السؤال أو معرّف الجلسة غير صالح.") from None
        except TimeoutError:
            raise HTTPException(504, "انتهت مهلة الطلب.") from None
        except Exception:
            raise HTTPException(503, "تعذر إكمال تشغيل الوكيل حاليًا.") from None

    return router
