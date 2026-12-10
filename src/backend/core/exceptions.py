"""Only these safe, authored messages are returned for application failures."""


class BackendError(Exception):
    status_code = 503
    code = "agent_unavailable"
    message = "خدمة الإجابة غير متاحة حاليًا."

    def __init__(self, *, retry_after: int | None = None):
        super().__init__(self.code)
        self.retry_after = retry_after
        self.session_id: str | None = None


class UnknownBook(BackendError):
    status_code, code, message = 404, "unknown_book", "الكتاب المطلوب غير مسجل."


class ProviderLimited(BackendError):
    status_code, code, message = 429, "provider_rate_limited", "توقفت خدمة الإجابة عند حد استخدام المزود؛ لا توجد إعادة تلقائية."

    def __init__(self, *, scope="unknown", retry_after=None, preflight=False):
        self.rate_limit_scope = scope if isinstance(scope, str) and scope in {"minute", "daily", "unknown"} else "unknown"
        # True only when the local latch rejected a new call before the agent ran.
        self.preflight = preflight is True
        safe_retry = retry_after if (self.rate_limit_scope == "minute" and isinstance(retry_after, int)
                                    and not isinstance(retry_after, bool) and 1 <= retry_after <= 86400) else None
        super().__init__(retry_after=safe_retry)
        if self.rate_limit_scope == "minute" and safe_retry is not None:
            self.message = "وصلت الخدمة لحد استخدام مؤقت. انتظر المدة المحددة ثم أرسل سؤالك يدويًا."
        elif self.rate_limit_scope == "daily":
            self.message = "وصلت الخدمة لحد الاستخدام اليومي. لا توجد إعادة تلقائية قبل تجدد الحصة."


class RateLimited(BackendError):
    status_code, code, message = 429, "rate_limited", "وصلت للحد المؤقت للطلبات. انتظر قليلًا."


class AgentBusy(BackendError):
    status_code, code, message = 503, "agent_busy", "الخدمة تنفّذ طلبًا آخر. انتظر اكتماله."


class AgentTimedOut(BackendError):
    status_code, code, message = 504, "agent_timeout", "انتهت مهلة انتظار الإجابة. قد يظل الطلب قيد التنفيذ؛ لم نرسل طلبًا بديلًا."


class SessionExpired(BackendError):
    status_code, code, message = 410, "session_expired", "انتهت صلاحية الجلسة. ابدأ محادثة بمعرّف جديد."


class SessionCapacity(BackendError):
    status_code, code, message = 503, "session_capacity", "وصلت سعة الجلسات في هذا التشغيل للحد المسموح."


class SessionTurnLimit(BackendError):
    status_code, code, message = 429, "session_turn_limit", "وصلت الجلسة للحد المسموح من الأسئلة. ابدأ محادثة جديدة."


class InvalidAgentResult(BackendError):
    code, message = "invalid_agent_response", "تعذّر عرض استجابة موثوقة من خدمة الإجابة."


# Book upload errors. Messages are authored here; no file content or exception
# text from parsing is ever returned to the client.
class UploadUnavailable(BackendError):
    status_code, code, message = 503, "upload_unavailable", "إضافة الكتب غير متاحة في هذا التشغيل."


class UploadRateLimited(BackendError):
    status_code, code, message = 429, "upload_rate_limited", "وصلت للحد المسموح من رفع الكتب. حاول بعد قليل."


class UploadBusy(BackendError):
    status_code, code, message = 409, "upload_busy", "يتم تجهيز كتاب آخر الآن. انتظر اكتماله ثم حاول."


class BookLimitReached(BackendError):
    status_code, code, message = 409, "book_limit", "وصلت المكتبة للحد الأقصى من الكتب."


class DuplicateTitle(BackendError):
    status_code, code, message = 409, "duplicate_title", "يوجد كتاب بنفس العنوان. اختر عنوانًا آخر."


class InvalidTitle(BackendError):
    status_code, code, message = 422, "invalid_title", "اكتب عنوانًا للكتاب من 2 إلى 120 حرفًا."


class MissingFile(BackendError):
    status_code, code, message = 422, "missing_file", "اختر ملف الكتاب أولًا."


class UnsupportedFile(BackendError):
    status_code, code, message = 415, "unsupported_file", "نوع الملف غير مدعوم. ارفع ملف PDF أو JSON مجهّز."


class UploadTooLarge(BackendError):
    status_code, code, message = 413, "upload_too_large", "حجم الملف أكبر من المسموح."


class UploadLengthRequired(BackendError):
    status_code, code, message = 411, "length_required", "تعذّر تحديد حجم الملف المرفوع."


class InvalidBookJson(BackendError):
    status_code, code, message = 422, "invalid_json", "ملف JSON غير صالح. يجب أن يحتوي قائمة صفحات فيها نص الصفحة ورقمها."


class TooManyPages(BackendError):
    status_code, code, message = 422, "too_many_pages", "عدد صفحات الكتاب أكبر من المسموح."


class UnknownJob(BackendError):
    status_code, code, message = 404, "unknown_job", "عملية الرفع غير موجودة أو انتهت صلاحيتها."


# Reading mode errors.
class ReaderUnavailable(BackendError):
    status_code, code, message = 503, "reader_unavailable", "وضع القراءة غير متاح في هذا التشغيل."


class UnknownChapter(BackendError):
    status_code, code, message = 404, "unknown_chapter", "الفصل المطلوب غير موجود."


class BookTextMissing(BackendError):
    status_code, code, message = 409, "book_text_missing", "نص هذا الكتاب غير متاح للقراءة بعد."


# Voice input (speech to text) errors. Provider error bodies are never returned.
class SttUnavailable(BackendError):
    status_code, code, message = 503, "stt_unavailable", "الإدخال بالصوت غير متاح حاليًا. اكتب سؤالك بدلًا من ذلك."


class SttRateLimited(BackendError):
    status_code, code, message = 429, "stt_rate_limited", "خدمة الصوت مشغولة الآن. اكتب سؤالك أو حاول بعد قليل."


class SttFailed(BackendError):
    status_code, code, message = 502, "stt_failed", "تعذّر تحويل الصوت إلى نص. حاول مرة أخرى أو اكتب سؤالك."


class AudioTooLarge(BackendError):
    status_code, code, message = 413, "audio_too_large", "التسجيل أطول من المسموح. سجّل سؤالًا أقصر."


class UnsupportedAudio(BackendError):
    status_code, code, message = 415, "unsupported_audio", "صيغة التسجيل غير مدعومة في هذا المتصفح."


class NoSpeech(BackendError):
    status_code, code, message = 422, "no_speech", "لم نسمع كلامًا واضحًا. حاول مرة أخرى بصوت أوضح."


# Listen to an answer (text to speech) errors. Provider error bodies are never returned.
class SpeechUnavailable(BackendError):
    status_code, code, message = 503, "tts_unavailable", "الاستماع للإجابة غير متاح حاليًا."


class SpeechRateLimited(BackendError):
    status_code, code, message = 429, "tts_rate_limited", "وصلت للحد المؤقت للاستماع. انتظر قليلًا ثم حاول."


class SpeechBusy(BackendError):
    status_code, code, message = 503, "tts_busy", "يتم تجهيز صوت إجابة أخرى الآن. حاول بعد قليل."


class SpeechFailed(BackendError):
    status_code, code, message = 502, "tts_failed", "تعذّر تجهيز صوت الإجابة. حاول مرة أخرى."


class SpeechTooLong(BackendError):
    status_code, code, message = 413, "tts_too_long", "الإجابة أطول من المسموح للاستماع."


class NothingToSpeak(BackendError):
    status_code, code, message = 422, "tts_empty", "لا يوجد نص يمكن قراءته في هذه الإجابة."


# Long-term memory (personal key).
class MemoryUnavailable(BackendError):
    status_code, code, message = 503, "memory_unavailable", "حفظ المحادثات غير متاح في هذا التشغيل."


class MemoryKeyInvalid(BackendError):
    status_code, code, message = 401, "memory_key_invalid", "المفتاح الشخصي غير صحيح. راجعه وحاول مرة أخرى."


class MemoryRateLimited(BackendError):
    status_code, code, message = 429, "memory_rate_limited", "وصلت للحد المسموح من إنشاء المفاتيح. حاول لاحقًا."


class MemoryLimit(BackendError):
    status_code, code, message = 409, "memory_limit", "وصل الحفظ للحد المسموح. احذف محادثات قديمة أولًا."


class UnknownConversation(BackendError):
    status_code, code, message = 404, "unknown_conversation", "المحادثة غير موجودة أو حُذفت."
