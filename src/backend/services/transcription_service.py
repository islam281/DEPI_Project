"""Turn one short recorded question into text with a hosted speech-to-text model.

The transcript is returned to the browser for the user to review; it is never
sent to the agent from here. Audio and transcripts are not stored or logged:
logs carry only the provider, model, byte size and an error category.

Configuration (private .env, read on the server only):
  NATEQ_STT_PROVIDER = openai (default) | groq
  NATEQ_STT_MODEL    = model id (default: gpt-transcribe on OpenAI, whisper-large-v3 on Groq)
OpenAI is the default: in a first live check it heard book names ("حطين",
"سافر") that Whisper on Groq got wrong; Groq stays available as a cheaper option.
  GROQ_API_KEY / OPENAI_API_KEY
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from math import ceil
from typing import Any, Callable

from src.backend.core.exceptions import (
    AudioTooLarge, NoSpeech, SttFailed, SttRateLimited, SttUnavailable, UnsupportedAudio,
)

log = logging.getLogger(__name__)

PROVIDERS = {
    # provider: (OpenAI-compatible base URL, key variable, default model)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "whisper-large-v3"),
    "openai": (None, "OPENAI_API_KEY", "gpt-transcribe"),
}
MIN_AUDIO_BYTES = 1024          # Smaller than this is a click, not a question.
MAX_TRANSCRIPT_CHARS = 2000     # Same limit as a typed question.
TIMEOUT_SECONDS = 30.0

# Phrases Whisper is known to produce for silence or noise in Arabic audio
# (subtitle credits and video outros from its training data). A transcript
# made only of one of these is treated as "no speech", never as a question.
_SILENCE_PHRASES = (
    "ترجمة نانسي قنقر", "اشتركوا في القناة", "اشترك في القناة", "شكرا للمشاهدة",
    "شكرا على المشاهدة", "لا تنسوا الاشتراك في القناة", "موسيقى",
)
_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟـ]")


def _letters(text: str) -> str:
    text = _MARKS.sub("", unicodedata.normalize("NFKC", text))
    text = text.translate(str.maketrans("أإآٱىة", "اااايه"))
    return re.sub(r"[^\w]|[\d_]", "", text)


_SILENCE = {_letters(phrase) for phrase in _SILENCE_PHRASES}


def sniff_audio(data: bytes) -> tuple[str, str]:
    """(file extension, MIME type) from the container's magic bytes."""
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm", "audio/webm"          # Chrome, Edge, Firefox (MediaRecorder)
    if data[:4] == b"OggS":
        return "ogg", "audio/ogg"
    if data[4:8] == b"ftyp":
        return "mp4", "audio/mp4"            # Safari (MediaRecorder)
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav", "audio/wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "mp3", "audio/mpeg"
    raise UnsupportedAudio()


def clean_transcript(text: object) -> str:
    """Collapse whitespace, bound the length, and reject silence artifacts."""
    if not isinstance(text, str):
        raise SttFailed()
    text = " ".join(text.split())[:MAX_TRANSCRIPT_CHARS].strip()
    letters = _letters(text)
    if not letters or letters in _SILENCE:
        raise NoSpeech()
    return text


def _default_client(base_url: str | None, api_key: str):
    from openai import OpenAI
    # No retries: a failure is reported, never silently repeated (project policy).
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=TIMEOUT_SECONDS)


class TranscriptionService:
    """One provider, chosen at startup from the private environment."""

    def __init__(self, settings, *, environ=None, client_factory: Callable[..., Any] | None = None,
                 hints: Callable[[str | None, int | None], dict] | None = None,
                 suggest: Callable[..., list[dict]] | None = None) -> None:
        if environ is None:
            from dotenv import load_dotenv
            load_dotenv()
            environ = os.environ
        self._settings = settings
        self._hints = hints
        self._suggest = suggest
        self.provider = (environ.get("NATEQ_STT_PROVIDER") or "openai").strip().lower()
        if self.provider not in PROVIDERS:
            log.warning("stt_disabled reason=unknown_provider")
            self.provider = ""
        base_url, key_name, default_model = PROVIDERS.get(self.provider, (None, "", ""))
        self.model = (environ.get("NATEQ_STT_MODEL") or "").strip() or default_model
        self._api_key = environ.get(key_name) if key_name else None
        self._base_url = base_url
        self._client_factory = client_factory or _default_client
        self._client = None

    @property
    def max_bytes(self) -> int:
        return self._settings.max_audio_bytes

    @property
    def available(self) -> bool:
        return bool(self._settings.stt_enabled and self.provider and self._api_key)

    def _get_client(self):
        if self._client is None:
            self._client = self._client_factory(self._base_url, self._api_key)
        return self._client

    def _prompt(self, book_id, chapter) -> str | None:
        """Short context in the audio's language: the book and, if any, the chapter title."""
        if self._hints is None or not book_id:
            return None
        try:
            hints = self._hints(book_id, chapter) or {}
        except Exception:  # noqa: BLE001 - hints only help; never fail transcription for them
            return None
        parts = []
        if hints.get("book_title"):
            parts.append(f"سؤال عن كتاب «{hints['book_title']}».")
        if hints.get("chapter_title"):
            parts.append(f"الفصل: {hints['chapter_title']}.")
        return " ".join(parts)[:400] or None

    def transcribe(self, audio: bytes, *, book_id: str | None = None, chapter: int | None = None) -> dict:
        if not self.available:
            raise SttUnavailable()
        if len(audio) > self._settings.max_audio_bytes:
            raise AudioTooLarge()
        if len(audio) < MIN_AUDIO_BYTES:
            raise NoSpeech()
        extension, mime = sniff_audio(audio)
        request = {"model": self.model, "file": (f"question.{extension}", audio, mime),
                   "response_format": "json", "temperature": 0}
        prompt = self._prompt(book_id, chapter)
        if prompt:
            request["prompt"] = prompt
        if self.provider == "openai" and self.model.startswith("gpt-transcribe"):
            request["extra_body"] = {"languages": ["ar"]}  # Replaces "language" on this model.
        else:
            request["language"] = "ar"
        try:
            result = self._get_client().audio.transcriptions.create(**request)
        except Exception as error:  # noqa: BLE001 - mapped to authored errors below
            raise self._mapped(error) from None
        text = clean_transcript(getattr(result, "text", None))
        log.info("stt_ok provider=%s model=%s audio_bytes=%d", self.provider, self.model, len(audio))
        return {"text": text, "suggestions": self._suggestions(text, book_id)}

    def _suggestions(self, text: str, book_id: str | None = None) -> list[dict]:
        """Spelling suggestions for the user to accept or ignore; the text itself is unchanged."""
        if self._suggest is None:
            return []
        try:
            # The selected book's words rank first among equally close options.
            return self._suggest(text, book_id) if book_id else self._suggest(text)
        except Exception as error:  # noqa: BLE001 - suggestions are optional
            log.warning("stt_suggestions_failed error_type=%s", type(error).__name__)
            return []

    def _mapped(self, error: Exception) -> Exception:
        name = type(error).__name__
        status = getattr(error, "status_code", None)
        # Only the category and status are logged: never the provider's message or body.
        log.warning("stt_failed provider=%s model=%s error_type=%s status=%s",
                    self.provider, self.model, name, status)
        if name == "RateLimitError" or status == 429:
            retry = None
            response = getattr(error, "response", None)
            try:
                value = float(response.headers.get("retry-after")) if response is not None else None
                retry = max(1, min(3600, ceil(value))) if value else None
            except (TypeError, ValueError, AttributeError):
                retry = None
            return SttRateLimited(retry_after=retry or 30)
        if status == 400:
            # The provider could not decode the recording (e.g. a truncated file).
            return UnsupportedAudio()
        return SttFailed()
