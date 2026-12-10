"""Bounded guest throttling, body size checks, safe errors, and request identifiers."""
from collections import deque
from math import ceil
from threading import Lock
from time import monotonic, perf_counter
from uuid import uuid4

from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders

from src.backend.core.exceptions import (
    AudioTooLarge, BackendError, MemoryRateLimited, RateLimited, SpeechRateLimited, SttRateLimited, SttUnavailable, UploadLengthRequired,
    UploadRateLimited, UploadTooLarge, UploadUnavailable,
)

UPLOAD_PATH = "/api/books/upload"
TRANSCRIBE_PATH = "/api/transcribe"
SPEAK_PATH = "/api/speak"
MEMORY_KEY_PATH = "/api/memory/key"
# Multipart framing and the small form fields around the file itself.
UPLOAD_OVERHEAD_BYTES = 64 * 1024
TRANSCRIBE_OVERHEAD_BYTES = 16 * 1024


def error_response(code, message, status, request_id, *, details=None, headers=None, session_id=None, rate_limit_scope=None):
    body = {"error": {"code": code, "message": message}, "request_id": request_id}
    if details is not None:
        body["error"]["details"] = details
    if session_id is not None:
        body["session_id"] = session_id
    if rate_limit_scope in {"minute", "daily", "unknown"}:
        body["error"]["rate_limit"] = {"scope": rate_limit_scope}
    return JSONResponse(body, status_code=status, headers=headers)


class RateLimiter:
    def __init__(self, settings, clock=monotonic, *, requests=None, window_seconds=None, error=RateLimited):
        self._settings, self._clock = settings, clock
        self._requests = requests if requests is not None else settings.rate_limit_requests
        self._window = window_seconds if window_seconds is not None else settings.rate_limit_window_seconds
        self._error = error
        self._clients: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check(self, key: str):
        with self._lock:
            now = self._clock()
            cutoff = now - self._window
            for client in list(self._clients):
                history = self._clients[client]
                while history and history[0] <= cutoff:
                    history.popleft()
                if not history:
                    del self._clients[client]
            if key not in self._clients:
                if len(self._clients) >= self._settings.rate_limit_max_clients:
                    raise self._error(retry_after=ceil(self._window))
                self._clients[key] = deque()
            history = self._clients[key]
            if len(history) >= self._requests:
                raise self._error(retry_after=max(1, ceil(history[0] - cutoff)))
            history.append(now)


class _BodyOverflow(Exception):
    """A client sent more upload bytes than it declared or than is allowed."""


class RequestGuard:
    def __init__(self, app, *, settings):
        self.app, self.settings = app, settings
        self.limiter = RateLimiter(settings)
        self.upload_limiter = RateLimiter(settings, requests=settings.upload_rate_limit_requests,
                                          window_seconds=settings.upload_rate_limit_window_seconds,
                                          error=UploadRateLimited)

        self.stt_limiter = RateLimiter(settings, requests=settings.stt_rate_limit_requests,
                                       window_seconds=settings.stt_rate_limit_window_seconds,
                                       error=SttRateLimited)
        self.tts_limiter = RateLimiter(settings, requests=settings.tts_rate_limit_requests,
                                       window_seconds=settings.tts_rate_limit_window_seconds,
                                       error=SpeechRateLimited)
        self.memory_key_limiter = RateLimiter(settings, requests=settings.memory_key_rate_limit_requests,
                                              window_seconds=settings.memory_key_rate_limit_window_seconds,
                                              error=MemoryRateLimited)

    def _upload_receive(self, scope, receive):
        """Admit one book upload (see _streamed_receive)."""
        return self._streamed_receive(
            scope, receive, enabled=self.settings.uploads_enabled, unavailable=UploadUnavailable,
            limit=self.settings.max_upload_bytes + UPLOAD_OVERHEAD_BYTES, too_large=UploadTooLarge,
            limiter=self.upload_limiter)

    def _transcribe_receive(self, scope, receive):
        """Admit one recorded question (see _streamed_receive)."""
        return self._streamed_receive(
            scope, receive, enabled=self.settings.stt_enabled, unavailable=SttUnavailable,
            limit=self.settings.max_audio_bytes + TRANSCRIBE_OVERHEAD_BYTES, too_large=AudioTooLarge,
            limiter=self.stt_limiter)

    def _streamed_receive(self, scope, receive, *, enabled, unavailable, limit, too_large, limiter):
        """Admit one file body: declared size, rate limit, then a counting receive.

        The body is parsed by the route, never buffered here. The counter is
        defense in depth against a client that sends more than it declared.
        """
        if not enabled:
            raise unavailable()
        content_length = Headers(scope=scope).get("content-length")
        if content_length is None:
            raise UploadLengthRequired()
        if not content_length.isdecimal() or int(content_length) > limit:
            raise too_large()
        limiter.check((scope.get("client") or ("unknown", 0))[0])
        declared, received = int(content_length), 0

        async def counted_receive():
            nonlocal received
            event = await receive()
            if event["type"] == "http.request":
                received += len(event.get("body", b""))
                if received > declared:
                    raise _BodyOverflow()
            return event
        return counted_receive

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = perf_counter()
        response_started = False

        async def send_headers(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["Server-Timing"] = f"app;dur={(perf_counter() - started) * 1000:.3f}"
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        try:
            if scope["path"] == "/api/chat" and scope["method"] == "POST":
                # Use the socket peer, never an untrusted X-Forwarded-For header.
                self.limiter.check((scope.get("client") or ("unknown", 0))[0])
            if scope["path"] == SPEAK_PATH and scope["method"] == "POST":
                self.tts_limiter.check((scope.get("client") or ("unknown", 0))[0])
            if scope["path"] == MEMORY_KEY_PATH and scope["method"] == "POST":
                self.memory_key_limiter.check((scope.get("client") or ("unknown", 0))[0])
            if scope["path"] == UPLOAD_PATH and scope["method"] == "POST":
                receive = self._upload_receive(scope, receive)
            elif scope["path"] == TRANSCRIBE_PATH and scope["method"] == "POST":
                receive = self._transcribe_receive(scope, receive)
            elif scope["method"] in {"POST", "PUT", "PATCH"}:
                content_length = Headers(scope=scope).get("content-length")
                if content_length is not None and (not content_length.isdecimal()):
                    response = error_response("invalid_request", "حجم الطلب غير صالح.", 400, request_id)
                    await response(scope, receive, send_headers)
                    return
                if content_length is not None and int(content_length) > self.settings.max_body_bytes:
                    await error_response("request_too_large", "حجم الطلب أكبر من المسموح.", 413, request_id)(scope, receive, send_headers)
                    return
                chunks, length = [], 0
                while True:
                    event = await receive()
                    if event["type"] == "http.disconnect":
                        return
                    chunk = event.get("body", b"")
                    length += len(chunk)
                    if length > self.settings.max_body_bytes:
                        await error_response("request_too_large", "حجم الطلب أكبر من المسموح.", 413, request_id)(scope, receive, send_headers)
                        return
                    chunks.append(chunk)
                    if not event.get("more_body", False):
                        break
                body = b"".join(chunks)
                delivered = False
                original_receive = receive

                async def buffered_receive():
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": body, "more_body": False}
                    return await original_receive()
                receive = buffered_receive
            await self.app(scope, receive, send_headers)
        except Exception as error:
            if isinstance(error, _BodyOverflow):
                error = AudioTooLarge() if scope["path"] == TRANSCRIBE_PATH else UploadTooLarge()
            if response_started:
                raise
            if isinstance(error, BackendError):
                headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
                response = error_response(error.code, error.message, error.status_code, request_id,
                                          headers=headers, session_id=error.session_id,
                                          rate_limit_scope=getattr(error, "rate_limit_scope", None))
            else:
                response = error_response("internal_error", "حدث خطأ داخلي. حاول لاحقًا.", 500, request_id)
            await response(scope, receive, send_headers)

