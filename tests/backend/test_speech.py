"""Listen to an answer: fake voice and fake diacritizer only; no model load, no OpenAI call."""
import base64
import logging
import threading
import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

from src.backend.config import Settings
from src.backend.core.exceptions import (
    NothingToSpeak, SpeechBusy, SpeechFailed, SpeechTooLong, SpeechUnavailable,
)
from src.backend.services.speech_service import LlmDiacritizer, SpeechService, to_wav
from src.backend.services.speech_text import (
    Lexicon, Merger, fix_word, fully_marked, prepare_for_speech, strip_marks, timed_words, usable, word_spans, words_of,
)


# --- text ------------------------------------------------------------------------

def test_prepare_for_speech_reads_only_the_answer():
    text = ("وُلد صلاح الدين سنة 532 هـ [E1]، قال ﷺ — كما ورد ﴿وَالَّذِينَ جَاهَدُوا﴾."
            "\n\nالمصادر:\n[E1] نص المصدر")
    spoken = prepare_for_speech(text)
    assert "المصادر" not in spoken and "[E1]" not in spoken and "نص المصدر" not in spoken
    assert "532 هجرية" in spoken and "صلى الله عليه وسلم" in spoken
    assert "(آية كريمة)" in spoken and "جاهدوا" not in spoken


def test_prepare_for_speech_drops_markdown_and_joins_lines():
    spoken = prepare_for_speech("## الخلاصة\n- **أولًا** نقطة\n- ثانيًا نقطة")
    assert "#" not in spoken and "*" not in spoken and "-" not in spoken
    assert spoken == "الخلاصة. أولًا نقطة. ثانيًا نقطة"


def test_llm_words_are_used_only_when_complete_and_identical():
    assert fully_marked("حِطِّين") and fully_marked("الْكَرَكِ") and fully_marked("وَالِيًا")
    assert not fully_marked("وكانَ") and not fully_marked("والِيًا") and not fully_marked("في")
    assert not usable("الْاِهْتِمَامِ") and usable("الِاهْتِمَامِ")
    merger = Merger(words_of("فِي وَاقِعَةِ حِطِّينَ، وكانَ مَلِكِ ٍ"))
    out = merger.merge("فِي وَاقِعَةِ حُطَيْنٍ وَكَانَ مِلْكِ الْإِفْرِنْجِ")
    assert out == "فِي وَاقِعَةِ حِطِّينَ وَكَانَ مَلِكِ الْإِفْرِنْجِ"
    assert merger.stats == {"llm": 4, "catt_rejected": 1, "catt_unmatched": 1}
    assert strip_marks(out) == strip_marks("فِي وَاقِعَةِ حُطَيْنٍ وَكَانَ مِلْكِ الْإِفْرِنْجِ")


def test_a_joined_word_from_the_llm_is_not_used():
    merger = Merger(words_of("عَلَى نَبِيِّنَا"))
    assert merger.merge("عَلَى نَبِيِّ نَا") == "عَلَى نَبِيِّ نَا"


@pytest.mark.parametrize("word, expected", [
    ("وَالِدُهُ", "وٰلِدُهُ"), ("بَالِغٌ", "بٰلِغٌ"), ("الَّذِي", "اللَّذِي"), ("وَالَّذِي", "وَاللَّذِي"),
    ("وَالْكِتَابُ", "وَالْكِتَابُ"), ("وَالدِّينُ", "وَالدِّينُ"), ("اللَّهُ", "اللَّهُ"), ("وَاللَّيْلِ", "وَاللَّيْلِ"),
    ("وَالِاهْتِمَامُ", "وَالِاهْتِمَامُ"), ("لِوَالِدِهِ", "لِوَالِدِهِ"),
])
def test_front_end_fixes_touch_only_the_two_known_cases(word, expected):
    assert fix_word(word) == expected


def test_lexicon_keeps_letters_and_prefix():
    lexicon = Lexicon(["حِطِّين", "", 5])
    assert lexicon.apply("وَحَطِينَ فِي حُطَيْنٍ") == "وَحِطِّين فِي حِطِّين"
    assert not Lexicon() and lexicon


def test_word_spans_follow_the_models_word_separators():
    symbols = ['<bos>', 'k', 'a', '<sp>', 'b', 'a', ',', 'd', '<eos>']
    is_phone = lambda symbol: len(symbol) == 1 and symbol.isalpha()
    assert word_spans(symbols, [1, 2, 2, 1, 1, 1, 1, 3, 1], is_phone) == [(1, 5), (6, 8), (9, 12)]


def test_timed_words_pair_words_with_times_or_share_the_time_by_length():
    words = timed_words(["قَالَ", "يَا", "رَسُولَ"], [(0.1, 0.4), (0.5, 0.6), (0.7, 1.2)], 0, 1.3)
    assert words == [{"text": "قال", "start": 0.1, "end": 0.4}, {"text": "يا", "start": 0.5, "end": 0.6},
                     {"text": "رسول", "start": 0.7, "end": 1.2}]
    shared = timed_words(["قال", "يا"], [(0.1, 0.9)], 2.0, 3.0)  # counts differ
    assert [w["text"] for w in shared] == ["قال", "يا"] and shared[0]["start"] == 2.0 and shared[-1]["end"] == 3.0
    assert timed_words(["،", ""], [], 0, 1) == []


# --- service ---------------------------------------------------------------------

class FakeEngine:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def synthesize(self, text, voice, diacritized):
        self.calls.append((text, voice, diacritized))
        if self.error:
            raise self.error
        return [0.0, 0.5, -0.5, 2.0], {"llm": 1}


class FakeDiacritizer:
    model = "fake-model"

    def __init__(self, result="نَصٌّ"):
        self.calls, self.result = [], result

    def diacritize(self, text):
        self.calls.append(text)
        return self.result


def service(engine=None, diacritizer=None, environ=None, **settings):
    engine = engine or FakeEngine()
    speech = SpeechService(Settings(**settings), environ=environ or {}, engine_factory=lambda: engine,
                           diacritizer=diacritizer)
    return speech, engine


def test_speak_returns_wav_and_caches_it():
    diacritizer = FakeDiacritizer()
    speech, engine = service(diacritizer=diacritizer)
    assert speech.available and speech.voice == "arcs_female"
    audio = speech.speak("إجابة قصيرة [E1].")
    with wave.open(BytesIO(audio)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 24000, 4)
    assert engine.calls == [("إجابة قصيرة", "arcs_female", "نَصٌّ")]
    assert speech.speak("إجابة قصيرة [E1].") == audio
    assert len(engine.calls) == 1 and diacritizer.calls == ["إجابة قصيرة"]


def test_speak_timed_returns_the_spoken_words_and_caches_them():
    class TimedEngine(FakeEngine):
        def synthesize(self, text, voice, diacritized):
            samples, stats = super().synthesize(text, voice, diacritized)
            return samples, stats, [{"text": "نص", "start": 0.0, "end": 0.2}]
    engine = TimedEngine()
    speech = SpeechService(Settings(), environ={}, engine_factory=lambda: engine)
    audio, words = speech.speak_timed("نص")
    assert audio[:4] == b"RIFF" and words == [{"text": "نص", "start": 0.0, "end": 0.2}]
    assert speech.speak_timed("نص") == (audio, words) and speech.speak("نص") == audio and len(engine.calls) == 1


def test_the_listener_chooses_the_voice_and_each_voice_is_cached_apart():
    speech, engine = service()
    female = speech.speak("نص")
    male = speech.speak("نص", "arcs_male")
    assert speech.speak("نص", "arcs_male") == male and speech.speak("نص", "arcs_female") == female
    assert speech.speak("نص", "nobody") == female  # Unknown voice: the server default.
    assert [call[1] for call in engine.calls] == ["arcs_female", "arcs_male"]


def test_without_an_llm_catt_reads_alone():
    speech, engine = service(environ={"NATEQ_TTS_DIACRITIZER": "none", "OPENAI_API_KEY": "k"})
    speech.speak("نص")
    assert engine.calls == [("نص", "arcs_female", None)]
    no_key, _ = service(environ={})
    assert no_key._diacritizer is None


def test_luna_without_reasoning_is_the_default_diacritizer():
    made = []
    speech, _ = service(environ={"OPENAI_API_KEY": "k", "NATEQ_TTS_VOICE": "arcs_male"})
    assert speech._diacritizer.model == "gpt-6-luna" and speech.voice == "arcs_male"
    other = SpeechService(Settings(), environ={"OPENAI_API_KEY": "k", "NATEQ_TTS_DIACRITIZER_MODEL": "m2",
                                               "NATEQ_TTS_VOICE": "nobody"},
                          engine_factory=FakeEngine, chat_factory=lambda model, key: made.append((model, key)))
    assert other._diacritizer.model == "m2" and other.voice == "arcs_female"


def test_limits_and_errors():
    speech, _ = service(max_speech_chars=200)
    with pytest.raises(SpeechTooLong):
        speech.speak("ا" * 201)
    with pytest.raises(NothingToSpeak):
        speech.speak("[E1] ... ،")
    failing, _ = service(engine=FakeEngine(error=RuntimeError("boom")))
    with pytest.raises(SpeechFailed):
        failing.speak("نص")


def test_disabled_or_missing_model_is_unavailable(tmp_path):
    off = SpeechService(Settings(tts_enabled=False), environ={}, engine_factory=FakeEngine)
    assert not off.available
    with pytest.raises(SpeechUnavailable):
        off.speak("نص")
    missing = SpeechService(Settings(), environ={"NATEQ_TTS_MODEL_DIR": str(tmp_path)})
    assert not missing.available


def test_a_voice_that_fails_to_load_stays_unavailable():
    def broken():
        raise ImportError("no torch")
    speech = SpeechService(Settings(), environ={}, engine_factory=broken)
    with pytest.raises(SpeechUnavailable):
        speech.speak("نص")
    assert not speech.available


def test_one_synthesis_at_a_time():
    speech, _ = service(tts_wait_seconds=0.05)
    speech._lock.acquire()
    try:
        with pytest.raises(SpeechBusy):
            speech.speak("نص")
    finally:
        speech._lock.release()


def test_preload_loads_in_the_background():
    loaded = threading.Event()

    def factory():
        loaded.set()
        return FakeEngine()
    SpeechService(Settings(), environ={}, engine_factory=factory).preload()
    assert loaded.wait(2)


def test_wav_clips_out_of_range_samples():
    with wave.open(BytesIO(to_wav([2.0, -2.0]))) as wav:
        assert wav.readframes(2) == b"\xff\x7f\x01\x80"


def test_llm_diacritizer_strips_tags_and_never_raises_or_logs_text(caplog):
    good = LlmDiacritizer("m", "k", lambda model, key: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="<text>نَصٌّ</text>")))
    assert good.diacritize("نص") == "نَصٌّ"

    def fail(messages):
        raise RuntimeError("secret provider body with النص")
    bad = LlmDiacritizer("m", "k", lambda model, key: SimpleNamespace(invoke=fail))
    with caplog.at_level(logging.WARNING):
        assert bad.diacritize("نص سري") is None
    assert "RuntimeError" in caplog.text and "سري" not in caplog.text and "secret" not in caplog.text


# --- API -------------------------------------------------------------------------

def test_speak_api(fake):
    from fastapi.testclient import TestClient
    from src.backend.main import create_app
    speech, engine = service()
    app = create_app(agent=fake, settings=Settings(tts_rate_limit_requests=3), speaker=speech)
    with TestClient(app) as client:
        assert client.get("/api/speak/status").json() == {"enabled": True, "max_chars": 3000,
                                                          "default_voice": "arcs_female"}
        response = client.post("/api/speak", json={"text": "إجابة", "voice": "arcs_male"})
        assert response.status_code == 200 and response.headers["content-type"] == "audio/wav"
        assert response.content[:4] == b"RIFF" and response.headers["cache-control"] == "no-store"
        timed = client.post("/api/speak", json={"text": "إجابة", "voice": "arcs_male", "timings": True})
        assert timed.status_code == 200 and timed.json()["media_type"] == "audio/wav"
        assert base64.b64decode(timed.json()["audio"]) == response.content and timed.json()["words"] == []
        too_long = client.post("/api/speak", json={"text": "ا" * 3001})
        assert too_long.status_code == 413 and too_long.json()["error"]["code"] == "tts_too_long"
        limited = client.post("/api/speak", json={"text": "إجابة"})
        assert limited.status_code == 429 and limited.json()["error"]["code"] == "tts_rate_limited"
    assert engine.calls[0][1] == "arcs_male"


def test_an_unknown_voice_is_rejected(fake):
    from fastapi.testclient import TestClient
    from src.backend.main import create_app
    speech, engine = service()
    with TestClient(create_app(agent=fake, settings=Settings(), speaker=speech)) as client:
        response = client.post("/api/speak", json={"text": "إجابة", "voice": "someone"})
        assert response.status_code == 422 and response.json()["error"]["code"] == "validation_error"
    assert engine.calls == []


def test_a_test_agent_gets_no_voice(client):
    assert client.get("/api/speak/status").json()["enabled"] is False
    response = client.post("/api/speak", json={"text": "إجابة"})
    assert response.status_code == 503 and response.json()["error"]["code"] == "tts_unavailable"
