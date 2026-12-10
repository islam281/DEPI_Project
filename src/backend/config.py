"""Backend settings, independent of model/retrieval configuration and .env."""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    project_root: Path = Path(__file__).resolve().parents[2]
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:5173", "http://localhost:5173",
                                    "http://127.0.0.1:4173", "http://localhost:4173")
    request_timeout_seconds: float = Field(default=180, gt=0, le=900)
    session_ttl_seconds: float = Field(default=3600, gt=0)
    max_sessions: int = Field(default=256, ge=1, le=10000)
    max_turns_per_session: int = Field(default=30, ge=1, le=200)
    rate_limit_requests: int = Field(default=20, ge=1)
    rate_limit_window_seconds: float = Field(default=60, gt=0)
    rate_limit_max_clients: int = Field(default=2048, ge=1)
    max_body_bytes: int = Field(default=16384, ge=4096, le=1048576)
    # After a provider limit without a trusted wait, one manual request may probe the provider.
    provider_probe_interval_seconds: float = Field(default=600, ge=60, le=86400)
    # Book upload is open to every visitor, so every limit below is enforced
    # server-side and only one book is processed at a time.
    uploads_enabled: bool = True
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1024 * 1024, le=500 * 1024 * 1024)
    max_upload_pages: int = Field(default=1000, ge=1, le=10000)
    max_books: int = Field(default=20, ge=1, le=1000)
    upload_rate_limit_requests: int = Field(default=3, ge=1)
    upload_rate_limit_window_seconds: float = Field(default=3600, gt=0)
    # Voice input: one short recorded question per request, sent to the
    # configured speech-to-text provider (NATEQ_STT_PROVIDER / NATEQ_STT_MODEL).
    stt_enabled: bool = True
    max_audio_bytes: int = Field(default=2 * 1024 * 1024, ge=64 * 1024, le=25 * 1024 * 1024)
    stt_rate_limit_requests: int = Field(default=20, ge=1)
    stt_rate_limit_window_seconds: float = Field(default=600, gt=0)
    # Listen to an answer: read aloud by the local voice model, one at a time.
    tts_enabled: bool = True
    max_speech_chars: int = Field(default=3000, ge=200, le=10000)
    tts_rate_limit_requests: int = Field(default=30, ge=1)
    tts_rate_limit_window_seconds: float = Field(default=600, gt=0)
    tts_wait_seconds: float = Field(default=60, gt=0, le=600)
    tts_cache_bytes: int = Field(default=64 * 1024 * 1024, ge=1024 * 1024, le=1024 * 1024 * 1024)
    # One port for phone and tablet use (e.g. behind `tailscale serve`): the backend also serves
    # the built interface (`npm run build` → frontend/dist). Off unless asked for.
    serve_frontend: bool = False
    frontend_dist: Path | None = None
    # Long-term memory (phase 1): conversations, reading progress and preferences kept on
    # the server under a personal key. Read only by the person's own requests, never by the agent.
    memory_enabled: bool = True
    memory_path: Path | None = None  # Default: data/memory/memory.sqlite (real server only).
    memory_key_rate_limit_requests: int = Field(default=5, ge=1)
    memory_key_rate_limit_window_seconds: float = Field(default=3600, gt=0)
    memory_max_conversations: int = Field(default=1000, ge=1, le=100000)
    memory_max_messages: int = Field(default=600, ge=2, le=10000)

    @field_validator("cors_origins")
    @classmethod
    def valid_origins(cls, origins):
        for origin in origins:
            parsed = urlsplit(origin)
            if (parsed.scheme not in {"http", "https"} or not parsed.netloc
                    or parsed.username or parsed.password or parsed.path
                    or parsed.query or parsed.fragment or "*" in origin):
                raise ValueError("CORS origins must be explicit HTTP(S) origins")
        return origins

    @classmethod
    def from_env(cls):
        values = {}
        for name in cls.model_fields:
            key = "NATEQ_BACKEND_" + name.upper()
            if key in os.environ:
                values[name] = json.loads(os.environ[key]) if name == "cors_origins" else os.environ[key]
        return cls(**values)
