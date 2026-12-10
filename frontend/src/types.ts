/** Public presentation contracts normalized from the actual FastAPI API. */
export interface SourceMetadata {
  id: string
  title: string
  author?: string
  page?: number | string | null
  isDemo: boolean
  bookId?: string
  documentId?: string
  referenceId?: string
  fileName?: string
  excerpt?: string
  content?: string
  url?: string
}

export interface Citation {
  id: string
  source: SourceMetadata
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  createdAt: string
  citations: Citation[]
  isDemo?: boolean
  status?: string
  /** Asked or answered in «محادثة صوتية»; kept in the chat as text. */
  via?: 'voice'
}

export interface ChatRequest {
  question: string
  sessionId: string
  bookId?: string
  /** Reading mode: restrict retrieval to this chapter index of the book. */
  chapter?: number
  /** Long-term memory: how it was asked, and the saved conversation it continues. */
  via?: 'voice'
  conversationId?: string
}

export interface ChatResponse {
  sessionId: string
  status: string
  message: Message
  /** Present when this device has a memory key: the saved conversation and whether the turn was kept. */
  conversationId?: string
  memorySaved?: boolean
  requestDurationMs?: number
  backendDurationMs?: number
}

export interface Book { id: string; title: string; isDefault: boolean }

export interface ChatService {
  sendMessage(request: ChatRequest, signal?: AbortSignal): Promise<ChatResponse>
  listBooks(signal?: AbortSignal): Promise<Book[]>
}

export interface ConversationState {
  sessionId: string
  /** The saved conversation (long-term memory); it outlives agent sessions. */
  conversationId?: string
  messages: Message[]
  status: 'idle' | 'loading' | 'error'
  error: string | null
}

/** Book upload: server job state, polled until ready or failed. */
export type UploadStage = 'uploading' | 'saving' | 'queued' | 'registering' | 'extracting'
  | 'preparing' | 'indexing' | 'finalizing' | 'ready' | 'failed'

export interface UploadJob {
  jobId: string
  bookId: string
  title: string
  state: 'running' | 'ready' | 'failed'
  stage: UploadStage
  done: number
  total: number
  percent: number
  error?: { code: string; message: string }
}

export interface UploadLimits { enabled: boolean; maxBytes: number; maxPages: number }

/** Reading mode: the book's original text, chapter by chapter. */
export type ChapterMethod = 'headings' | 'provided' | 'pages'

export interface ChapterSummary { index: number; title: string; part: string | null; startPage: number; endPage: number }

export interface ChapterList { bookId: string; title: string; method: ChapterMethod; chapters: ChapterSummary[] }

export interface ChapterText extends ChapterSummary {
  chapterCount: number
  previous: number | null
  next: number | null
  pages: { pageNumber: number; text: string }[]
}

/** Voice input result: the transcript plus optional spelling suggestions the user may accept. */
export interface SpellingSuggestion { word: string; suggestion: string }
export interface Transcript { text: string; suggestions: SpellingSuggestion[] }

/** A word of a reply as it is spoken, with its time in the audio (seconds). */
export interface SpokenWord { text: string; start: number; end: number }

/** «اسمع الإجابة»: the reading voice chosen in the header. */
export type ReadingVoice = 'female' | 'male'

/** Long-term memory: a conversation kept on the server under the personal key. */
export interface SavedConversationSummary {
  id: string
  bookId: string
  title: string
  createdAt: string
  updatedAt: string
  turns: number
}

export interface SavedConversation extends SavedConversationSummary { messages: Message[] }

export interface MemoryPreferences { voice?: ReadingVoice; theme?: 'dark' | 'light'; notes: string[] }

export interface ReadingPosition { bookId: string; chapter: number; scroll: number; updatedAt: string }
