"""Listen to an answer: the browser sends the answer text it shows."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SpeakRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The service enforces the configured limit with its own message (tts_too_long).
    text: str = Field(min_length=1, max_length=20000)
    # The listener's choice in the header; unset uses the server default (NATEQ_TTS_VOICE).
    voice: Literal["arcs_female", "arcs_male"] | None = None
    # «محادثة صوتية» captions: JSON with the WAV (base64) and each spoken word's start and end.
    timings: bool = False
