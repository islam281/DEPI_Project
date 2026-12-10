"""Voice input: a fake provider client only; no audio or text ever reaches Groq or OpenAI."""
from types import SimpleNamespace

import pytest

from src.backend.config import Settings
from src.backend.core.exceptions import (
    AudioTooLarge, NoSpeech, SttFailed, SttRateLimited, SttUnavailable, UnsupportedAudio,
)
from src.backend.services.transcription_service import TranscriptionService, clean_transcript, sniff_audio

WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 4000
MP4 = b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 4000


class FakeClient:
    def __init__(self, text="متى ولد صلاح الدين؟", error=None):
        self.requests, self.text, self.error = [], text, error
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def service(client=None, environ=None, hints=None, suggest=None, **settings):
    client = client or FakeClient()
    made = []

    def factory(base_url, api_key):
        made.append((base_url, api_key))
        return client
    environ = environ or {"NATEQ_STT_PROVIDER": "groq", "GROQ_API_KEY": "test-key"}
    stt = TranscriptionService(Settings(**settings), environ=environ,
                               client_factory=factory, hints=hints, suggest=suggest)
    return stt, client, made


def test_openai_is_the_default_provider():
    stt, _, made = service(environ={"OPENAI_API_KEY": "k"})
    assert stt.provider == "openai" and stt.model == "gpt-transcribe" and stt.available
    stt.transcribe(WEBM)
    assert made == [(None, "k")]


def test_groq_whisper_gets_arabic_and_context():
    hints = lambda book, chapter: {"book_title": "سيرة صلاح الدين", "chapter_title": "ذكر طرف من كرمه"}  # noqa: E731
    stt, client, made = service(hints=hints)
    assert stt.available and stt.provider == "groq" and stt.model == "whisper-large-v3"
    assert stt.transcribe(WEBM, book_id="salah_al_din", chapter=6) == {"text": "متى ولد صلاح الدين؟", "suggestions": []}
    request = client.requests[0]
    assert made == [("https://api.groq.com/openai/v1", "test-key")]
    assert request["model"] == "whisper-large-v3" and request["language"] == "ar"
    assert request["file"] == ("question.webm", WEBM, "audio/webm")
    assert "سيرة صلاح الدين" in request["prompt"] and "ذكر طرف من كرمه" in request["prompt"]


def test_openai_gpt_transcribe_uses_language_hints():
    stt, client, made = service(environ={"NATEQ_STT_PROVIDER": "openai", "OPENAI_API_KEY": "k"})
    stt.transcribe(MP4)
    assert made == [(None, "k")]
    request = client.requests[0]
    assert request["model"] == "gpt-transcribe" and request["extra_body"] == {"languages": ["ar"]}
    assert "language" not in request and request["file"][2] == "audio/mp4"


def test_model_can_be_switched_from_the_environment():
    stt, _, _ = service(environ={"NATEQ_STT_PROVIDER": "groq", "GROQ_API_KEY": "k",
                                 "NATEQ_STT_MODEL": "whisper-large-v3-turbo"})
    assert stt.model == "whisper-large-v3-turbo"


@pytest.mark.parametrize("environ", [{}, {"GROQ_API_KEY": "k"}, {"NATEQ_STT_PROVIDER": "openai", "GROQ_API_KEY": "k"},
                                     {"NATEQ_STT_PROVIDER": "elsewhere", "GROQ_API_KEY": "k"}])
def test_unavailable_without_a_key_or_with_an_unknown_provider(environ):
    stt = TranscriptionService(Settings(), environ=environ, client_factory=lambda *a: pytest.fail("no client"))
    assert not stt.available
    with pytest.raises(SttUnavailable):
        stt.transcribe(WEBM)


def test_disabled_by_setting():
    stt, client, _ = service(stt_enabled=False)
    with pytest.raises(SttUnavailable):
        stt.transcribe(WEBM)
    assert client.requests == []


def test_size_and_format_are_checked_before_any_request():
    stt, client, _ = service(max_audio_bytes=64 * 1024)
    with pytest.raises(AudioTooLarge):
        stt.transcribe(b"\x1a\x45\xdf\xa3" + b"\x00" * (64 * 1024))
    with pytest.raises(NoSpeech):
        stt.transcribe(b"\x1a\x45\xdf\xa3")
    with pytest.raises(UnsupportedAudio):
        stt.transcribe(b"<html>" + b"\x00" * 4000)
    assert client.requests == []


@pytest.mark.parametrize("data,kind", [(WEBM, "webm"), (MP4, "mp4"), (b"OggS" + b"\x00" * 10, "ogg"),
                                       (b"RIFF\x00\x00\x00\x00WAVE", "wav"), (b"ID3\x04", "mp3")])
def test_containers_are_recognized(data, kind):
    assert sniff_audio(data)[0] == kind


@pytest.mark.parametrize("text", ["", "   ", "ترجمة نانسي قنقر", "اشتركوا في القناة.", "...", None])
def test_silence_and_artifacts_are_not_questions(text):
    with pytest.raises((NoSpeech, SttFailed)):
        clean_transcript(text)


def test_transcript_is_tidied_and_bounded():
    assert clean_transcript("  من   هو\nشيركوه؟ ") == "من هو شيركوه؟"
    assert len(clean_transcript("س" * 5000)) == 2000


def test_provider_errors_are_mapped_without_their_text(caplog):
    class RateLimitError(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"retry-after": "12"})

    stt, _, _ = service(client=FakeClient(error=RateLimitError("secret provider body")))
    with pytest.raises(SttRateLimited) as limited:
        stt.transcribe(WEBM)
    assert limited.value.retry_after == 12
    class Boom(Exception):
        status_code = 500
    stt, _, _ = service(client=FakeClient(error=Boom("secret provider body")))
    with pytest.raises(SttFailed):
        stt.transcribe(WEBM)
    assert "secret" not in caplog.text


def test_hint_failures_never_block_transcription():
    def broken(book, chapter):
        raise KeyError("unknown book")
    stt, client, _ = service(hints=broken)
    assert stt.transcribe(WEBM, book_id="missing")["text"]
    assert "prompt" not in client.requests[0]


# ---- HTTP -----------------------------------------------------------------

def client_for(fake, transcriber, **overrides):
    from fastapi.testclient import TestClient
    from src.backend.main import create_app
    settings = Settings(rate_limit_requests=1000, request_timeout_seconds=2, **overrides)
    return TestClient(create_app(agent=fake, settings=settings, transcriber=transcriber),
                      raise_server_exceptions=False)


def post(client, data=WEBM, **form):
    return client.post("/api/transcribe", data=form, files={"audio": ("q.webm", data, "audio/webm")})


def test_transcribe_endpoint(fake):
    stt, fake_client, _ = service()
    with client_for(fake, stt) as client:
        assert client.get("/api/transcribe/status").json()["enabled"] is True
        response = post(client)
        assert response.status_code == 200 and response.json() == {"text": "متى ولد صلاح الدين؟", "suggestions": []}
        assert post(client, data=b"<html>" + b"\x00" * 4000).json()["error"]["code"] == "unsupported_audio"
        assert client.post("/api/transcribe", data={}).json()["error"]["code"] == "no_speech"
        assert post(client, chapter="-1").status_code == 422
    assert len(fake_client.requests) == 1  # Only the valid recording reached the provider.


def test_declared_size_and_voice_rate_limit(fake):
    stt, fake_client, _ = service(max_audio_bytes=64 * 1024)
    with client_for(fake, stt, max_audio_bytes=64 * 1024, stt_rate_limit_requests=2) as client:
        big = post(client, data=b"\x1a\x45\xdf\xa3" + b"\x00" * (90 * 1024))
        assert big.status_code == 413 and big.json()["error"]["code"] == "audio_too_large"
        assert post(client).status_code == 200
        assert post(client).status_code == 200
        limited = post(client)
        assert limited.status_code == 429 and limited.json()["error"]["code"] == "stt_rate_limited"
        # Voice limits do not consume chat limits.
        assert client.post("/api/chat", json={"question": "سؤال"}).status_code == 200
    assert len(fake_client.requests) == 2


def test_unavailable_voice(fake):
    stt = TranscriptionService(Settings(), environ={}, client_factory=lambda *a: pytest.fail("no client"))
    with client_for(fake, stt) as client:
        assert client.get("/api/transcribe/status").json()["enabled"] is False
        assert post(client).json()["error"]["code"] == "stt_unavailable"
    with client_for(fake, stt, stt_enabled=False) as client:
        assert post(client).json()["error"]["code"] == "stt_unavailable"


# ---- Spelling suggestions -------------------------------------------------

from src.backend.services.spelling_hints import LibraryVocabulary, Vocabulary  # noqa: E402

BOOKS = ["ثم كانت وقعة حطين", "وانتصر في حطين", "بعد حطين سار إلى القدس", "ثم سافر إلى دمشق",
         "سافر مع عمه", "وسافر بعد ذلك", "وكان الظاهر ابنه", "الظاهر غازي", "ولاه الظاهر",
         "صلاح الدين يوسف", "حمل السلاح", "السلاح والخيل", "وسلاح كثير"]


def test_sound_alike_letters_are_suggested_only_for_unknown_words():
    vocabulary = Vocabulary.from_texts(BOOKS)
    assert vocabulary.suggest("ماذا حدث في حتين؟") == [{"word": "حتين", "suggestion": "حطين"}]
    assert vocabulary.suggest("أين صافر؟") == [{"word": "صافر", "suggestion": "سافر"}]
    assert vocabulary.suggest("دور الزاهر") == [{"word": "الزاهر", "suggestion": "الظاهر"}]
    assert vocabulary.suggest("وحتين") == [{"word": "وحتين", "suggestion": "وحطين"}]  # With a clitic.
    # A word the books use is never "corrected", even if its sound-alike is more common.
    assert vocabulary.suggest("من هو صلاح الدين") == []
    # Unknown words without a frequent sound-alike in the books are left alone.
    assert vocabulary.suggest("شافت إيه من الخير") == []


def test_words_that_sound_the_same_are_offered_as_choices():
    vocabulary = Vocabulary.from_texts(BOOKS + ["حسين بن علي", "وجاء حسين", "قال حسين", "وقعة حطين الكبرى"])
    # Most frequent first (حطين 4, حسين 3). Two letters differ (ط -> د and an extra ث): no single swap, but the same sound.
    assert vocabulary.suggest("أين حدثت موقعات حدثين؟") == [
        {"word": "حدثين", "suggestion": "حطين"}, {"word": "حدثين", "suggestion": "حسين"}]
    # A single swap still gives exactly one suggestion.
    assert vocabulary.suggest("حتين") == [{"word": "حتين", "suggestion": "حطين"}]
    # Known words are never flagged, however they sound.
    assert vocabulary.suggest("حسين") == []


def test_the_selected_books_words_rank_first(tmp_path):
    import json
    from src.ingestion.book_registry import BookRegistry
    data = tmp_path / "data"
    books = {"saladin": ["وقعة حطين", "بعد حطين", "يوم حطين"],
             "other": ["حسين", "وحسين", "قال حسين", "حسين بن علي", "جاء حسين"]}
    for book, texts in books.items():
        (data / "books" / book).mkdir(parents=True)
        (data / "books" / book / "extracted.json").write_text(json.dumps(
            {"pages": [{"page_content": " ".join(texts), "metadata": {"page_number": 1}}]}, ensure_ascii=False),
            encoding="utf-8")
    (data / "books.json").write_text(json.dumps({"default_book": "saladin", "books": {
        book: {"title": book, "pdf": None, "json": f"books/{book}/extracted.json", "text_mode": "provided_json"}
        for book in books}}), encoding="utf-8")
    registry = BookRegistry(data)
    library = LibraryVocabulary(lambda: registry)
    options = lambda book: [item["suggestion"] for item in library.suggest("حدثين", book)]  # noqa: E731
    assert options(None) == ["حسين", "حطين"]          # Library frequency only.
    assert options("saladin") == ["حطين", "حسين"]     # The book being asked about first.


def test_a_dropped_or_swapped_final_letter_is_suggested():
    vocabulary = Vocabulary.from_texts(["أسد الدين شيركوه", "عمه شيركوه", "وسار شيركوه", "الدولة العباسية",
                                        "العباسية", "بني العباسية", "في الخزانة", "الخزانة", "خزانة"])
    assert vocabulary.suggest("مين هو شيركو؟") == [{"word": "شيركو", "suggestion": "شيركوه"}]
    assert vocabulary.suggest("الخزانه") == [{"word": "الخزانه", "suggestion": "الخزانة"}]
    # Adding "ة" after "ي" makes the feminine adjective, a different word: no suggestion.
    assert vocabulary.suggest("الخليفة العباسي") == []


def test_sound_match_needs_a_merged_run():
    vocabulary = Vocabulary.from_texts(["بصحبه"] * 5 + ["حطين"] * 4)
    assert vocabulary.suggest("ليه الناس كانت بتحبه") == []          # One letter differs: not a sound match.
    assert vocabulary.suggest("حدثين") == [{"word": "حدثين", "suggestion": "حطين"}]  # "دث" merged.


def test_sound_key_merges_sound_alike_runs():
    from src.backend.services.spelling_hints import sound_key
    assert sound_key("حدثين") == sound_key("حطين") == sound_key("حتين")
    assert sound_key("حدثين") != sound_key("حنين")


def test_a_rare_sound_alike_is_not_suggested():
    vocabulary = Vocabulary.from_texts(["حطين مرة واحدة"])
    assert vocabulary.suggest("حتين") == []


def test_library_vocabulary_uses_ready_books_and_rebuilds_on_change(tmp_path):
    import json
    data = tmp_path / "data"
    (data / "books" / "a").mkdir(parents=True)
    text = data / "books" / "a" / "extracted.json"
    text.write_text(json.dumps({"pages": [{"page_content": " ".join(BOOKS), "metadata": {"page_number": 1}}]},
                               ensure_ascii=False), encoding="utf-8")
    (data / "books.json").write_text(json.dumps({"default_book": "a", "books": {
        "a": {"title": "أ", "pdf": None, "json": "books/a/extracted.json", "text_mode": "provided_json"}}}),
        encoding="utf-8")
    from src.ingestion.book_registry import BookRegistry
    registry = BookRegistry(data)
    library = LibraryVocabulary(lambda: registry)
    assert library.suggest("حتين") == [{"word": "حتين", "suggestion": "حطين"}]
    import os
    text.write_text(json.dumps({"pages": [{"page_content": "نص آخر", "metadata": {"page_number": 1}}]},
                               ensure_ascii=False), encoding="utf-8")
    os.utime(text, ns=(1, 1))
    assert library.suggest("حتين") == []
    assert LibraryVocabulary(None).suggest("حتين") == []


def test_transcription_returns_suggestions_without_changing_the_text():
    stt, _, _ = service(client=FakeClient(text="اللي حصل في حتين"), suggest=Vocabulary.from_texts(BOOKS).suggest)
    assert stt.transcribe(WEBM) == {"text": "اللي حصل في حتين",
                                    "suggestions": [{"word": "حتين", "suggestion": "حطين"}]}

    def broken(text):
        raise RuntimeError("index missing")
    stt, _, _ = service(suggest=broken)
    assert stt.transcribe(WEBM)["suggestions"] == []
