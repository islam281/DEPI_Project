import type { Book, MemoryPreferences, ReadingPosition, SavedConversation, SavedConversationSummary, ReadingVoice, SpokenWord, Transcript, ChapterList, ChapterMethod, ChapterSummary, ChapterText, ChatRequest, ChatResponse, ChatService, Citation, SourceMetadata, UploadJob, UploadLimits, UploadStage } from '../types'

import { memoryHeaders } from '../memory/memoryKey'

const savedIdPattern = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/

const messages: Record<string, string> = {
  network_error: 'مش قادرين نتصل بالخادم. اتأكد إنه شغّال ومن اتصال الشبكة؛ لم نرسل طلبًا بديلًا.',
  request_timeout: 'انتهت مهلة الانتظار. قد يكون السؤال لسه قيد التنفيذ؛ انتظر قبل إرسال سؤال جديد.',
  agent_timeout: 'الخادم أنهى انتظار الإجابة. قد يظل السؤال قيد التنفيذ؛ لا توجد إعادة تلقائية.',
  agent_busy: 'الخدمة مشغولة بسؤال آخر. انتظر اكتماله ثم حاول مجددًا.',
  rate_limited: 'وصلت للحد المؤقت للطلبات. انتظر قليلًا قبل المحاولة.',
  provider_rate_limited: 'توقفت خدمة الإجابة عند حد استخدام المزوّد. لا توجد إعادة تلقائية.',
  provider_retry_exhausted: 'تعذّر إكمال الإجابة بسبب استمرار حد استخدام المزوّد. توقفت المحاولات التلقائية؛ يمكنك المحاولة لاحقًا.',
  validation_error: 'راجع السؤال واختيار الكتاب. الحد الأقصى للسؤال 2000 حرف.',
  unknown_book: 'الكتاب المختار غير متاح. حدّث قائمة الكتب واختر كتابًا مسجّلًا.',
  session_expired: 'انتهت الجلسة. اضغط «محادثة جديدة» للبدء من جديد.',
  session_turn_limit: 'وصلت الجلسة للحد المسموح. اضغط «محادثة جديدة».',
  session_capacity: 'سعة الجلسات ممتلئة حاليًا. حاول لاحقًا.',
  agent_unavailable: 'خدمة الإجابة غير متاحة حاليًا. حاول لاحقًا.',
  invalid_response: 'وصل رد غير مكتمل من الخادم. لم نعرض إجابة أو مراجع بديلة.',
  invalid_agent_response: 'تعذّر عرض استجابة موثوقة من خدمة الإجابة.',
  internal_error: 'تعذّر إكمال الطلب حاليًا. لم نعرض أي تفاصيل داخلية.',
  configuration_error: 'عنوان الخادم غير صالح. راجع إعداد عنوان الواجهة البرمجية.',
  upload_unavailable: 'إضافة الكتب غير متاحة حاليًا.',
  upload_rate_limited: 'وصلت للحد المسموح من رفع الكتب. حاول بعد قليل.',
  upload_busy: 'يتم تجهيز كتاب آخر الآن. انتظر اكتماله ثم حاول.',
  book_limit: 'وصلت المكتبة للحد الأقصى من الكتب.',
  duplicate_title: 'يوجد كتاب بنفس العنوان. اختر عنوانًا آخر.',
  invalid_title: 'اكتب عنوانًا للكتاب من 2 إلى 120 حرفًا.',
  missing_file: 'اختر ملف الكتاب أولًا.',
  unsupported_file: 'نوع الملف غير مدعوم. ارفع ملف PDF أو JSON مجهّز.',
  upload_too_large: 'حجم الملف أكبر من المسموح.',
  length_required: 'تعذّر تحديد حجم الملف المرفوع.',
  invalid_json: 'ملف JSON غير صالح. يجب أن يحتوي قائمة صفحات فيها نص الصفحة ورقمها.',
  too_many_pages: 'عدد صفحات الكتاب أكبر من المسموح.',
  unknown_job: 'لم نعد نجد عملية الرفع على الخادم (ربما أُعيد تشغيله). ارفع الكتاب مرة أخرى.',
  no_text_layer: 'الملف لا يحتوي على نص قابل للقراءة (قد يكون PDF مصوّرًا). ارفع PDF نصيًا أو ملف JSON مجهّزًا.',
  invalid_pdf: 'تعذّر قراءة ملف PDF. قد يكون تالفًا أو محميًا بكلمة مرور.',
  cancelled: 'توقف تجهيز الكتاب لأن الخادم أُغلق. ارفع الكتاب مرة أخرى.',
  processing_failed: 'تعذّر تجهيز الكتاب. حاول مرة أخرى لاحقًا.',
  reader_unavailable: 'وضع القراءة غير متاح حاليًا.',
  unknown_chapter: 'الفصل المطلوب غير موجود.',
  book_text_missing: 'نص هذا الكتاب غير متاح للقراءة بعد.',
  stt_unavailable: 'الإدخال بالصوت غير متاح حاليًا. اكتب سؤالك بدلًا من ذلك.',
  stt_rate_limited: 'خدمة الصوت مشغولة الآن. اكتب سؤالك أو حاول بعد قليل.',
  stt_failed: 'تعذّر تحويل الصوت إلى نص. حاول مرة أخرى أو اكتب سؤالك.',
  audio_too_large: 'التسجيل أطول من المسموح. سجّل سؤالًا أقصر.',
  unsupported_audio: 'صيغة التسجيل غير مدعومة في هذا المتصفح.',
  no_speech: 'لم نسمع كلامًا واضحًا. حاول مرة أخرى بصوت أوضح.',
  tts_unavailable: 'الاستماع للإجابة غير متاح حاليًا.',
  tts_rate_limited: 'وصلت للحد المؤقت للاستماع. انتظر قليلًا ثم حاول.',
  tts_busy: 'يتم تجهيز صوت إجابة أخرى الآن. حاول بعد قليل.',
  tts_failed: 'تعذّر تجهيز صوت الإجابة. حاول مرة أخرى.',
  tts_too_long: 'الإجابة أطول من المسموح للاستماع.',
  tts_empty: 'لا يوجد نص يمكن قراءته في هذه الإجابة.',
  memory_unavailable: 'حفظ المحادثات غير متاح على الخادم ده.',
  memory_key_invalid: 'المفتاح الشخصي مش صحيح. راجعه وجرّب تاني.',
  memory_rate_limited: 'عملت مفاتيح كتير في وقت قصير. جرّب بعد شوية.',
  memory_limit: 'الحفظ وصل للحد المسموح. امسح محادثات قديمة الأول.',
  unknown_conversation: 'المحادثة دي مش موجودة أو اتمسحت.',
}

export class ChatApiError extends Error {
  readonly retryAllowed: boolean
  constructor(readonly code: string, readonly httpStatus?: number, readonly retryAfter?: number,
    readonly rateLimitScope: 'minute' | 'daily' | 'unknown' = 'unknown') {
    super(code === 'provider_rate_limited' && rateLimitScope === 'minute' && retryAfter
      ? 'وصلت الخدمة لحد استخدام مؤقت.'
      : code === 'provider_rate_limited' && rateLimitScope === 'daily'
        ? 'وصلت الخدمة لحد الاستخدام اليومي. الإرسال متوقف لحين تجدد الحصة.'
        : messages[code] ?? messages.internal_error)
    this.name = 'ChatApiError'
    this.retryAllowed = ['agent_busy', 'rate_limited', 'agent_unavailable', 'provider_retry_exhausted'].includes(code)
      || (code === 'provider_rate_limited' && rateLimitScope === 'minute'
        && typeof retryAfter === 'number' && Number.isFinite(retryAfter) && retryAfter > 0)
  }
}

type JsonObject = Record<string, unknown>
function object(value: unknown): JsonObject {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new ChatApiError('invalid_response')
  return value as JsonObject
}
function string(value: unknown): string {
  if (typeof value !== 'string' || !value.trim()) throw new ChatApiError('invalid_response')
  return value
}
function optionalString(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value : undefined
}

export function safeSourceUrl(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  try {
    const url = new URL(value)
    const host = url.hostname.toLowerCase()
    if (url.protocol !== 'https:' || url.username || url.password || !host.includes('.') || host.includes(':')
      || /^(localhost|127\.|0\.|10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host)
      || /\.(local|internal)$/.test(host)) return undefined
    return url.href
  } catch { return undefined }
}

function normalizeResponse(value: unknown, request: ChatRequest): ChatResponse {
  const body = object(value)
  const sessionId = string(body.session_id)
  if (sessionId !== request.sessionId || (body.sessionId !== undefined && body.sessionId !== sessionId)
    || (request.bookId && body.book_id !== request.bookId)) throw new ChatApiError('invalid_response')
  const message = object(body.message)
  const status = string(body.status)
  const answer = string(body.answer)
  if (message.role !== 'assistant' || message.content !== answer || message.isDemo === true
    || !Array.isArray(body.citations) || !body.citations.every((id) => typeof id === 'string')
    || !Array.isArray(message.citations)) throw new ChatApiError('invalid_response')
  const citationIds = new Set(body.citations as string[])
  const canonicalSources = new Map<string, JsonObject>()
  if (Array.isArray(body.cited_sources)) {
    for (const item of body.cited_sources) {
      const source = object(item)
      if (typeof source.reference === 'string') canonicalSources.set(source.reference, source)
    }
  }
  const seen = new Map<string, string>()
  const citations: Citation[] = []
  for (const value of message.citations) {
    const citation = object(value), raw = object(citation.source)
    const id = string(citation.id)
    const canonical = canonicalSources.get(id)
    if (!citationIds.has(id) || raw.isDemo === true || raw.book_id !== body.book_id
      || (canonical?.book_id !== undefined && canonical.book_id !== null && canonical.book_id !== body.book_id)
      || (raw.reference_id !== undefined && raw.reference_id !== id)) throw new ChatApiError('invalid_response')
    const page = raw.page
    if (page !== undefined && page !== null && typeof page !== 'string'
      && !(typeof page === 'number' && Number.isFinite(page))) throw new ChatApiError('invalid_response')
    const source: SourceMetadata = {
      id: string(raw.id), title: optionalString(raw.title) ?? '',
      author: optionalString(raw.author), page: page as SourceMetadata['page'], isDemo: false,
      bookId: string(body.book_id), documentId: optionalString(raw.document_id ?? canonical?.document_id), referenceId: id,
      fileName: optionalString(raw.file_name)?.split(/[\\/]/).pop(),
      excerpt: optionalString(raw.excerpt), content: optionalString(raw.content),
      url: safeSourceUrl(raw.url ?? raw.source_url),
    }
    const key = JSON.stringify(source)
    if (seen.has(id)) {
      if (seen.get(id) !== key) throw new ChatApiError('invalid_response')
      continue
    }
    seen.set(id, key)
    citations.push({ id, source })
  }
  if (citationIds.size !== seen.size) throw new ChatApiError('invalid_response')
  const createdAt = string(message.createdAt)
  if (!Number.isFinite(Date.parse(createdAt))) throw new ChatApiError('invalid_response')
  const conversationId = typeof body.conversation_id === 'string' && savedIdPattern.test(body.conversation_id) ? body.conversation_id : undefined
  return { sessionId, status, message: {
    id: string(message.id), role: 'assistant', content: answer, createdAt, citations, isDemo: false, status,
  }, ...(conversationId ? { conversationId } : {}),
  ...(typeof body.memory_saved === 'boolean' ? { memorySaved: body.memory_saved } : {}) }
}

function configuredBaseUrl(): string {
  const raw = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() || '/api'
  if (raw.startsWith('/') && !raw.startsWith('//') && !/[?#\\]/.test(raw)) return raw.replace(/\/$/, '')
  try {
    const url = new URL(raw)
    if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw 0
    if (location.protocol === 'https:' && url.protocol !== 'https:') throw 0
    return url.href.replace(/\/$/, '')
  } catch { throw new ChatApiError('configuration_error') }
}

/** JSON request; with `binary`, a successful body is returned as a Blob (errors are still JSON). */
async function requestJson(path: string, init: RequestInit = {}, externalSignal?: AbortSignal, timeoutMs = 195000, binary = false) {
  const controller = new AbortController()
  let timedOut = false
  const abort = () => controller.abort()
  if (externalSignal?.aborted) throw new DOMException('Cancelled', 'AbortError')
  externalSignal?.addEventListener('abort', abort, { once: true })
  const timer = setTimeout(() => { timedOut = true; controller.abort() }, timeoutMs)
  const started = performance.now()
  try {
    const response = await fetch(`${configuredBaseUrl()}${path}`, { ...init, signal: controller.signal, credentials: 'omit' })
    if (binary && response.ok) {
      const blob = await response.blob()
      return { data: blob as unknown, durationMs: performance.now() - started, backendMs: undefined }
    }
    let data: unknown
    try { data = await response.json() } catch { throw new ChatApiError('invalid_response', response.status) }
    if (!response.ok) {
      const error = object(object(data).error)
      const code = typeof error.code === 'string' && error.code in messages ? error.code : 'internal_error'
      const retry = Number(response.headers.get('Retry-After'))
      const limit = error.rate_limit && typeof error.rate_limit === 'object' ? error.rate_limit as JsonObject : undefined
      const scope = limit?.scope === 'minute' || limit?.scope === 'daily' ? limit.scope : 'unknown'
      throw new ChatApiError(code, response.status,
        Number.isFinite(retry) && retry > 0 && retry <= 86400 ? Math.ceil(retry) : undefined, scope)
    }
    const backendMatch = /app;dur=([\d.]+)/.exec(response.headers.get('Server-Timing') ?? '')
    return { data, durationMs: performance.now() - started, backendMs: backendMatch ? Number(backendMatch[1]) : undefined }
  } catch (error) {
    if (externalSignal?.aborted) throw new DOMException('Cancelled', 'AbortError')
    if (timedOut) throw new ChatApiError('request_timeout')
    if (error instanceof ChatApiError) throw error
    throw new ChatApiError('network_error')
  } finally {
    clearTimeout(timer)
    externalSignal?.removeEventListener('abort', abort)
  }
}

let booksInFlight: Promise<Book[]> | null = null
export const apiChatService: ChatService = {
  async listBooks() {
    // Share StrictMode's overlapping catalog reads. This never sends a chat request.
    booksInFlight ??= requestJson('/books', {}, undefined, 20000).then(({ data }) => {
      if (!Array.isArray(data) || !data.length) throw new ChatApiError('invalid_response')
      const books = data.map((value) => {
        const book = object(value)
        return { id: string(book.book_id), title: string(book.title), isDefault: book.is_default === true }
      })
      if (new Set(books.map((book) => book.id)).size !== books.length) throw new ChatApiError('invalid_response')
      return books
    }).finally(() => { booksInFlight = null })
    return booksInFlight
  },
  async sendMessage(request, signal) {
    const response = await requestJson('/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json', ...memoryHeaders() },
      body: JSON.stringify({ question: request.question, book_id: request.bookId, session_id: request.sessionId, chapter: request.chapter,
        via: request.via, conversation_id: request.conversationId }),
    }, signal)
    return { ...normalizeResponse(response.data, request), requestDurationMs: response.durationMs, backendDurationMs: response.backendMs }
  },
}

const uploadStages: UploadStage[] = ['saving', 'queued', 'registering', 'extracting', 'preparing', 'indexing', 'finalizing', 'ready', 'failed']
const jobIdPattern = /^[0-9a-f]{32}$/

function normalizeJob(value: unknown): UploadJob {
  const job = object(value)
  const stage = job.stage as UploadStage
  const state = job.state
  const count = (item: unknown) => typeof item === 'number' && Number.isFinite(item) && item >= 0 ? Math.floor(item) : 0
  if (!jobIdPattern.test(string(job.job_id)) || !uploadStages.includes(stage)
    || (state !== 'running' && state !== 'ready' && state !== 'failed')) throw new ChatApiError('invalid_response')
  let error: UploadJob['error']
  if (state === 'failed') {
    const raw = job.error && typeof job.error === 'object' ? job.error as JsonObject : {}
    // Show only messages authored in this client for known codes.
    const code = typeof raw.code === 'string' && raw.code in messages ? raw.code : 'processing_failed'
    error = { code, message: messages[code] }
  }
  return { jobId: job.job_id as string, bookId: string(job.book_id), title: string(job.title), state, stage,
    done: count(job.done), total: count(job.total), percent: Math.min(100, count(job.percent)), error }
}

export const apiBookUploads = {
  async limits(): Promise<UploadLimits> {
    const { data } = await requestJson('/books/upload/limits', {}, undefined, 20000)
    const body = object(data)
    return { enabled: body.enabled === true, maxBytes: Number(body.max_bytes) || 0, maxPages: Number(body.max_pages) || 0 }
  },

  /** Send the file with byte progress (XHR), returning the queued server job. */
  upload(file: File, title: string, onProgress: (fraction: number) => void, signal?: AbortSignal): Promise<UploadJob> {
    return new Promise((resolve, reject) => {
      let url: string
      try { url = `${configuredBaseUrl()}/books/upload` } catch (error) { reject(error); return }
      const form = new FormData()
      form.append('title', title)
      form.append('file', file)
      const xhr = new XMLHttpRequest()
      xhr.open('POST', url)
      xhr.withCredentials = false
      xhr.responseType = 'json'
      xhr.upload.onprogress = (event) => { if (event.lengthComputable && event.total > 0) onProgress(event.loaded / event.total) }
      xhr.onerror = () => reject(new ChatApiError('network_error'))
      xhr.onabort = () => reject(new DOMException('Cancelled', 'AbortError'))
      xhr.onload = () => {
        const body = xhr.response as unknown
        if (xhr.status === 202) {
          try { resolve(normalizeJob(body)) } catch (error) { reject(error) }
          return
        }
        let code = 'internal_error'
        try {
          const raw = object(object(body).error).code
          if (typeof raw === 'string' && raw in messages) code = raw
        } catch { /* Keep the generic message. */ }
        const retry = Number(xhr.getResponseHeader('Retry-After'))
        reject(new ChatApiError(code, xhr.status, Number.isFinite(retry) && retry > 0 ? Math.ceil(retry) : undefined))
      }
      signal?.addEventListener('abort', () => xhr.abort(), { once: true })
      xhr.send(form)
    })
  },

  async job(jobId: string, signal?: AbortSignal): Promise<UploadJob> {
    if (!jobIdPattern.test(jobId)) throw new ChatApiError('unknown_job')
    const { data } = await requestJson(`/books/jobs/${jobId}`, {}, signal, 20000)
    return normalizeJob(data)
  },
}

const bookIdPattern = /^[a-z][a-z0-9_-]{1,63}$/
const chapterMethods: ChapterMethod[] = ['headings', 'provided', 'pages']

function whole(value: unknown): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) throw new ChatApiError('invalid_response')
  return value
}

function chapterSummary(value: unknown): ChapterSummary {
  const item = object(value)
  return { index: whole(item.index), title: string(item.title), part: typeof item.part === 'string' && item.part ? item.part : null,
    startPage: whole(item.start_page), endPage: whole(item.end_page) }
}

export const apiReader = {
  /** The first request for a book may take tens of seconds: its layout is read once on the server. */
  async chapters(bookId: string, signal?: AbortSignal): Promise<ChapterList> {
    if (!bookIdPattern.test(bookId)) throw new ChatApiError('unknown_book')
    const { data } = await requestJson(`/books/${bookId}/chapters`, {}, signal, 150000)
    const body = object(data)
    const method = body.method as ChapterMethod
    if (!chapterMethods.includes(method) || !Array.isArray(body.chapters)) throw new ChatApiError('invalid_response')
    return { bookId, title: string(body.title), method, chapters: body.chapters.map(chapterSummary) }
  },

  async chapter(bookId: string, index: number, signal?: AbortSignal): Promise<ChapterText> {
    if (!bookIdPattern.test(bookId) || !Number.isInteger(index) || index < 0) throw new ChatApiError('unknown_chapter')
    const { data } = await requestJson(`/books/${bookId}/chapters/${index}`, {}, signal, 150000)
    const body = object(data)
    if (!Array.isArray(body.pages)) throw new ChatApiError('invalid_response')
    const optional = (value: unknown) => value === null || value === undefined ? null : whole(value)
    return { ...chapterSummary(body), chapterCount: whole(body.chapter_count), previous: optional(body.previous), next: optional(body.next),
      pages: body.pages.map((page) => { const item = object(page); return { pageNumber: whole(item.page_number), text: string(item.text) } }) }
  },
}

export const apiVoice = {
  async enabled(): Promise<boolean> {
    try {
      const { data } = await requestJson('/transcribe/status', {}, undefined, 15000)
      return object(data).enabled === true
    } catch { return false }
  },

  /** Returns the transcript for the user to review; it is never sent as a question here. */
  async transcribe(audio: Blob, context: { bookId?: string; chapter?: number }, signal?: AbortSignal): Promise<Transcript> {
    const form = new FormData()
    const extension = audio.type.includes('wav') ? 'wav' : audio.type.includes('mp4') ? 'mp4' : audio.type.includes('ogg') ? 'ogg' : 'webm'
    form.append('audio', audio, `question.${extension}`)
    if (context.bookId) form.append('book_id', context.bookId)
    if (context.chapter !== undefined) form.append('chapter', String(context.chapter))
    const { data } = await requestJson('/transcribe', { method: 'POST', body: form }, signal, 45000)
    const body = object(data)
    const suggestions = Array.isArray(body.suggestions) ? body.suggestions.flatMap((item) => {
      const entry = item && typeof item === 'object' ? item as JsonObject : {}
      return typeof entry.word === 'string' && typeof entry.suggestion === 'string' && entry.word && entry.suggestion
        ? [{ word: entry.word, suggestion: entry.suggestion }] : []
    }).slice(0, 3) : []
    return { text: string(body.text), suggestions }
  },
}

export const apiSpeech = {
  /** Whether the server can read aloud, and the longest text one request may carry. */
  async status(): Promise<{ enabled: boolean; maxChars: number }> {
    try {
      const { data } = await requestJson('/speak/status', {}, undefined, 15000)
      const body = object(data)
      const maxChars = typeof body.max_chars === 'number' && Number.isFinite(body.max_chars) ? Math.floor(body.max_chars) : 0
      return { enabled: body.enabled === true && maxChars >= 200, maxChars }
    } catch { return { enabled: false, maxChars: 0 } }
  },

  /** The answer read aloud by the server's local voice, as a WAV file. */
  async speak(text: string, voice: ReadingVoice, signal?: AbortSignal): Promise<Blob> {
    const { data } = await requestJson('/speak', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, voice: voice === 'male' ? 'arcs_male' : 'arcs_female' }),
    }, signal, 120000, true)
    if (!(data instanceof Blob) || !data.size || !data.type.startsWith('audio/')) throw new ChatApiError('tts_failed')
    return data
  },

  /** The same audio with each spoken word's time, for the captions of «محادثة صوتية». */
  async speakTimed(text: string, voice: ReadingVoice, signal?: AbortSignal): Promise<{ audio: Blob; words: SpokenWord[] }> {
    const { data } = await requestJson('/speak', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, voice: voice === 'male' ? 'arcs_male' : 'arcs_female', timings: true }),
    }, signal, 120000)
    const body = object(data)
    if (typeof body.audio !== 'string' || !body.audio) throw new ChatApiError('tts_failed')
    let bytes: Uint8Array<ArrayBuffer>
    try {
      const binary = atob(body.audio)
      bytes = new Uint8Array(binary.length)
      for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i)
    } catch { throw new ChatApiError('tts_failed') }
    const words = (Array.isArray(body.words) ? body.words : []).flatMap((item): SpokenWord[] => {
      const word = object(item)
      return typeof word.text === 'string' && word.text && typeof word.start === 'number' && typeof word.end === 'number'
        && Number.isFinite(word.start) && Number.isFinite(word.end) ? [{ text: word.text.slice(0, 80), start: word.start, end: word.end }] : []
    })
    return { audio: new Blob([bytes], { type: 'audio/wav' }), words }
  },
}

/** A saved source, read leniently: a malformed one is dropped instead of failing the conversation. */
function savedCitation(value: unknown, bookId: string): Citation[] {
  if (!value || typeof value !== 'object') return []
  const item = value as JsonObject
  const raw = item.source && typeof item.source === 'object' ? item.source as JsonObject : null
  if (typeof item.id !== 'string' || !raw || typeof raw.id !== 'string') return []
  const page = typeof raw.page === 'string' || (typeof raw.page === 'number' && Number.isFinite(raw.page)) ? raw.page : null
  return [{ id: item.id, source: {
    id: raw.id, title: optionalString(raw.title) ?? '', author: optionalString(raw.author), page, isDemo: false,
    bookId, referenceId: item.id, fileName: optionalString(raw.file_name)?.split(/[\\/]/).pop(),
    excerpt: optionalString(raw.excerpt), content: optionalString(raw.content), url: safeSourceUrl(raw.url ?? raw.source_url),
  } }]
}

function savedSummary(value: unknown): SavedConversationSummary {
  const item = object(value)
  const id = string(item.id)
  if (!savedIdPattern.test(id)) throw new ChatApiError('invalid_response')
  return { id, bookId: string(item.book_id), title: string(item.title), createdAt: string(item.created_at),
    updatedAt: string(item.updated_at), turns: typeof item.turns === 'number' ? item.turns : 0 }
}

function preferencesOf(value: unknown): MemoryPreferences {
  const body = value && typeof value === 'object' ? value as JsonObject : {}
  return {
    ...(body.voice === 'male' || body.voice === 'female' ? { voice: body.voice } : {}),
    ...(body.theme === 'dark' || body.theme === 'light' ? { theme: body.theme } : {}),
    notes: Array.isArray(body.notes) ? body.notes.filter((note): note is string => typeof note === 'string').slice(0, 20) : [],
  }
}

function positionOf(value: unknown): ReadingPosition | null {
  if (!value || typeof value !== 'object') return null
  const item = value as JsonObject
  const chapter = item.chapter, scroll = item.scroll
  if (typeof item.book_id !== 'string' || typeof item.updated_at !== 'string'
    || typeof chapter !== 'number' || !Number.isInteger(chapter) || chapter < 0
    || typeof scroll !== 'number' || !(scroll >= 0 && scroll <= 1)) return null
  return { bookId: item.book_id, chapter, scroll, updatedAt: item.updated_at }
}

const json = (method: string, body?: unknown): RequestInit => ({
  method, headers: { ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...memoryHeaders() },
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
})

/** Long-term memory (phase 1). Every call except status and createKey sends this device's key. */
export const apiMemory = {
  async enabled(): Promise<boolean> {
    try {
      const { data } = await requestJson('/memory/status', {}, undefined, 15000)
      return object(data).enabled === true
    } catch { return false }
  },

  /** A new key, shown once: the server keeps only its hash. */
  async createKey(): Promise<string> {
    const { data } = await requestJson('/memory/key', json('POST'), undefined, 15000)
    return string(object(data).key)
  },

  /** Checks a key (typed on another device) without storing it first. */
  async check(key: string, signal?: AbortSignal): Promise<{ createdAt: string; conversations: number }> {
    const { data } = await requestJson('/memory/me', { headers: { 'X-Nateq-Key': key } }, signal, 15000)
    const body = object(data)
    return { createdAt: string(body.created_at), conversations: typeof body.conversations === 'number' ? body.conversations : 0 }
  },

  async conversations(bookId?: string, signal?: AbortSignal): Promise<SavedConversationSummary[]> {
    const query = bookId && bookIdPattern.test(bookId) ? `?book_id=${bookId}` : ''
    const { data } = await requestJson(`/memory/conversations${query}`, json('GET'), signal, 20000)
    const list = object(data).conversations
    if (!Array.isArray(list)) throw new ChatApiError('invalid_response')
    return list.map(savedSummary)
  },

  async conversation(id: string, signal?: AbortSignal): Promise<SavedConversation> {
    if (!savedIdPattern.test(id)) throw new ChatApiError('unknown_conversation')
    const { data } = await requestJson(`/memory/conversations/${id}`, json('GET'), signal, 20000)
    const body = object(data)
    const summary = savedSummary(body)
    if (!Array.isArray(body.messages)) throw new ChatApiError('invalid_response')
    const messages = body.messages.map((value, index) => {
      const item = object(value)
      const role = item.role === 'user' ? 'user' as const : 'assistant' as const
      return {
        id: `${summary.id}:${typeof item.seq === 'number' ? item.seq : index}`, role, content: string(item.content),
        createdAt: string(item.createdAt), isDemo: false,
        citations: role === 'assistant' && Array.isArray(item.citations) ? item.citations.flatMap((entry) => savedCitation(entry, summary.bookId)) : [],
        ...(typeof item.status === 'string' ? { status: item.status } : {}),
        ...(item.via === 'voice' ? { via: 'voice' as const } : {}),
      }
    })
    return { ...summary, messages }
  },

  async deleteConversation(id: string): Promise<void> {
    if (!savedIdPattern.test(id)) throw new ChatApiError('unknown_conversation')
    await requestJson(`/memory/conversations/${id}`, json('DELETE'), undefined, 15000)
  },

  async reading(bookId: string, signal?: AbortSignal): Promise<ReadingPosition | null> {
    if (!bookIdPattern.test(bookId)) return null
    const { data } = await requestJson(`/memory/reading/${bookId}`, json('GET'), signal, 8000)
    return positionOf(object(data).reading)
  },

  async saveReading(bookId: string, chapter: number, scroll: number): Promise<void> {
    if (!bookIdPattern.test(bookId)) return
    await requestJson(`/memory/reading/${bookId}`, json('PUT', { chapter, scroll: Math.min(1, Math.max(0, scroll)) }), undefined, 15000)
  },

  async preferences(signal?: AbortSignal): Promise<MemoryPreferences> {
    const { data } = await requestJson('/memory/preferences', json('GET'), signal, 15000)
    return preferencesOf(object(data).preferences)
  },

  async savePreferences(values: MemoryPreferences): Promise<MemoryPreferences> {
    const { data } = await requestJson('/memory/preferences', json('PUT', values), undefined, 15000)
    return preferencesOf(object(data).preferences)
  },

  /** Everything kept for this key, as a JSON file the person downloads. */
  async exportAll(): Promise<Blob> {
    const { data } = await requestJson('/memory/export', json('GET'), undefined, 60000, true)
    if (!(data instanceof Blob)) throw new ChatApiError('invalid_response')
    return data
  },

  /** Deletes the person and everything kept for them on the server; the key stops working. */
  async forgetEverything(): Promise<void> {
    await requestJson('/memory/me', json('DELETE'), undefined, 20000)
  },
}
