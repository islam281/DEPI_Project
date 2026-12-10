import { useEffect, useRef, useState } from 'react'
import type { Book, ChapterSummary, ChatResponse, ChatService, ConversationState, Message, SavedConversation } from '../types'
import { ChatApiError } from '../services/apiClient'

const MAX_AUTOMATIC_RETRIES = 3
const AUTOMATIC_RETRY_WINDOW_MS = 120_000

const idPattern = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/

function storedSession(key: string): { sessionId: string; bookId?: string; conversationId?: string } {
  try {
    const value = JSON.parse(sessionStorage.getItem(key) ?? 'null')
    if (value && typeof value.sessionId === 'string' && idPattern.test(value.sessionId)) {
      return { sessionId: value.sessionId, bookId: typeof value.bookId === 'string' ? value.bookId : undefined,
        conversationId: typeof value.conversationId === 'string' && idPattern.test(value.conversationId) ? value.conversationId : undefined }
    }
  } catch { /* Storage is optional; an in-memory guest session still works. */ }
  return { sessionId: crypto.randomUUID() }
}

export function useChat(service: ChatService, initialMessages: Message[], demo: boolean) {
  const storageKey = demo ? 'nateq-demo-session' : 'nateq-guest-session'
  const [initial] = useState(() => storedSession(storageKey))
  const [conversation, setConversation] = useState<ConversationState>(() => ({ sessionId: initial.sessionId, conversationId: initial.conversationId, messages: initialMessages, status: 'idle', error: null }))
  const [books, setBooks] = useState<Book[]>([])
  const [bookId, setBookId] = useState(initial.bookId ?? '')
  const [catalogState, setCatalogState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [catalogError, setCatalogError] = useState('')
  const [catalogRevision, setCatalogRevision] = useState(0)
  const [error, setError] = useState<ChatApiError | null>(null)
  const [quotaBlocked, setQuotaBlocked] = useState(false)
  const [cooldownSeconds, setCooldownSeconds] = useState(0)
  const [retryPending, setRetryPending] = useState(false)
  // With a memory key: the last turn reached its answer but was not saved (wrong key, limit…).
  const [memoryNotSaved, setMemoryNotSaved] = useState(false)
  const pendingRetryRef = useRef<{ bookId: string; run: () => void } | null>(null)
  // A chapter chosen in reading mode: questions search only its pages until cleared.
  const [scope, setScope] = useState<ChapterSummary | null>(null)
  const retryBudgetRef = useRef<{ startedAt: number; attempts: number } | null>(null)
  const cooldownTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(initialMessages.at(-1)?.id ?? null)
  const [activeSourceId, setActiveSourceId] = useState<string | null>(initialMessages.at(-1)?.citations[0]?.source.id ?? null)
  const requestRef = useRef<AbortController | null>(null)
  const bookIdRef = useRef(initial.bookId ?? '')
  const quotaBlockedRef = useRef(false)
  const lastRequestRef = useRef<string | null>(null)
  const catalogGeneration = useRef(0)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      // Only leaving the page cancels an in-flight answer; refreshing the catalogue does not.
      mountedRef.current = false
      if (cooldownTimerRef.current !== null) clearTimeout(cooldownTimerRef.current)
      pendingRetryRef.current = null
      requestRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    const generation = ++catalogGeneration.current
    void service.listBooks().then((result) => {
      if (!mountedRef.current || generation !== catalogGeneration.current) return
      if (!pendingRetryRef.current) setRetryPending(false)
      setBooks(result)
      const nextBook = result.find((book) => book.id === bookIdRef.current) ?? result.find((book) => book.isDefault) ?? result[0]
      if (bookIdRef.current && nextBook.id !== bookIdRef.current) {
        requestRef.current?.abort()
        requestRef.current = null
        lastRequestRef.current = null
        setSelectedMessageId(null)
        setActiveSourceId(null)
        setError((current) => quotaBlockedRef.current ? current : null)
        setConversation((current) => ({ sessionId: crypto.randomUUID(), messages: [], status: 'idle', error: quotaBlockedRef.current ? current.error : null }))
      }
      bookIdRef.current = nextBook.id
      setBookId(nextBook.id)
      setCatalogState('ready')
    }).catch((error: unknown) => {
      if (!mountedRef.current || generation !== catalogGeneration.current) return
      setRetryPending(false)
      setCatalogState('error')
      setCatalogError(error instanceof ChatApiError ? error.message : 'تعذّر تحميل قائمة الكتب. حاول مجددًا.')
    })
    return () => {
      // A newer catalogue load supersedes this one (checked through the generation).
      pendingRetryRef.current = null
    }
  }, [service, catalogRevision])

  useEffect(() => {
    if (!bookId) return
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({ sessionId: conversation.sessionId, bookId, conversationId: conversation.conversationId }))
    } catch { /* Storage may be disabled. */ }
  }, [bookId, conversation.sessionId, conversation.conversationId, storageKey])

  // Only a wait the server asked for (Retry-After) blocks sending; there is no fixed pause.
  function startCooldown(seconds: number, clearErrorOnFinish = true) {
    if (cooldownTimerRef.current !== null) clearTimeout(cooldownTimerRef.current)
    const until = Date.now() + seconds * 1000
    quotaBlockedRef.current = true
    setQuotaBlocked(true)
    setCooldownSeconds(seconds)
    const tick = () => {
      if (!mountedRef.current) return
      const remaining = Math.max(0, Math.ceil((until - Date.now()) / 1000))
      setCooldownSeconds(remaining)
      if (remaining > 0) { cooldownTimerRef.current = setTimeout(tick, 1000); return }
      cooldownTimerRef.current = null
      quotaBlockedRef.current = false
      setQuotaBlocked(false)
      if (clearErrorOnFinish) {
        setError(null)
        setConversation((current) => ({ ...current, status: 'idle', error: null }))
      }
      const pending = pendingRetryRef.current
      pendingRetryRef.current = null
      setRetryPending(false)
      if (pending?.bookId === bookIdRef.current) pending.run()
    }
    cooldownTimerRef.current = setTimeout(tick, 1000)
  }

  function send(question: string, retry = false, automatic = false): boolean {
    if (requestRef.current || !question.trim() || question.length > 2000 || catalogState !== 'ready' || !bookId || quotaBlockedRef.current) return false
    if (!automatic) retryBudgetRef.current = { startedAt: Date.now(), attempts: 0 }
    const controller = new AbortController()
    requestRef.current = controller
    pendingRetryRef.current = null
    setRetryPending(false)
    lastRequestRef.current = question
    setError(null)
    setConversation((current) => ({ ...current, status: 'loading', error: null, messages: retry ? current.messages : [...current.messages, {
      id: crypto.randomUUID(), role: 'user', content: question, createdAt: new Date().toISOString(), citations: [],
    }] }))
    void service.sendMessage({ question, sessionId: conversation.sessionId, bookId, ...(scope ? { chapter: scope.index } : {}),
      ...(conversation.conversationId ? { conversationId: conversation.conversationId } : {}) }, controller.signal).then((response) => {
      if (controller.signal.aborted || !mountedRef.current || requestRef.current !== controller) return
      setConversation((current) => ({ ...current, sessionId: response.sessionId, conversationId: response.conversationId ?? current.conversationId,
        status: 'idle', messages: [...current.messages, response.message] }))
      setMemoryNotSaved(response.memorySaved === false)
      setSelectedMessageId(response.message.id)
      setActiveSourceId(response.message.citations[0]?.source.id ?? null)
    }).catch((failure: unknown) => {
      if (controller.signal.aborted || !mountedRef.current || requestRef.current !== controller) return
      let failureState = failure instanceof ChatApiError ? failure : new ChatApiError(demo ? 'agent_unavailable' : 'network_error')
      if (failureState.code === 'provider_rate_limited') {
        quotaBlockedRef.current = true
        setQuotaBlocked(true)
        if (cooldownTimerRef.current !== null) clearTimeout(cooldownTimerRef.current)
        setCooldownSeconds(0)
        if (failureState.rateLimitScope === 'minute' && failureState.retryAllowed && failureState.retryAfter) {
          const wait = failureState.retryAfter as number  // Guarded above: a positive number.
          const budget = retryBudgetRef.current
          if (!demo && budget && budget.attempts < MAX_AUTOMATIC_RETRIES
            && Date.now() + wait * 1000 - budget.startedAt <= AUTOMATIC_RETRY_WINDOW_MS) {
            budget.attempts++
            pendingRetryRef.current = { bookId, run: () => { send(question, true, true) } }
            setRetryPending(true)
            setConversation((current) => ({ ...current, status: 'loading', error: null }))
            startCooldown(wait, false)
            return
          }
          startCooldown(wait, false)
          if (!demo) failureState = new ChatApiError('provider_retry_exhausted', 429)
        }
      } else if (!demo && (failureState.retryAfter ?? 0) > 0) {
        startCooldown(failureState.retryAfter as number, false)
      }
      setError(failureState)
      setConversation((current) => ({ ...current, status: 'error', error: demo ? 'تعذّر إعداد الإجابة التجريبية. حاول مرة تانية أو اكتب سؤالًا جديدًا.' : failureState.message }))
    }).finally(() => { if (requestRef.current === controller) requestRef.current = null })
    return true
  }

  function reset(nextBookId = bookId) {
    retryBudgetRef.current = null
    pendingRetryRef.current = null
    setRetryPending(false)
    requestRef.current?.abort()
    requestRef.current = null
    lastRequestRef.current = null
    setBookId(nextBookId)
    bookIdRef.current = nextBookId
    setScope(null)
    setSelectedMessageId(null)
    setActiveSourceId(null)
    if (!quotaBlocked) setError(null)
    setMemoryNotSaved(false)
    setConversation({ sessionId: crypto.randomUUID(), messages: [], status: 'idle', error: quotaBlocked ? error?.message ?? null : null })
    document.getElementById('question')?.focus()
  }

  /**
   * Reopen a saved conversation: its whole text is shown, and new questions continue the same
   * saved record. The agent starts a fresh session (earlier turns are not sent to it in phase 1).
   */
  function openSaved(saved: SavedConversation) {
    reset(saved.bookId)
    const last = [...saved.messages].reverse().find((message) => message.role === 'assistant')
    setConversation((current) => ({ ...current, conversationId: saved.id, messages: saved.messages }))
    setSelectedMessageId(last?.id ?? null)
    setActiveSourceId(last?.citations[0]?.source.id ?? null)
  }

  /**
   * A question and answer from «محادثة صوتية», kept in this conversation as text. They share
   * the session, so a typed follow-up continues the same conversation.
   */
  function addTurn(question: string, response: ChatResponse, askedAt: string) {
    if (!mountedRef.current) return
    setMemoryNotSaved(response.memorySaved === false)
    setConversation((current) => ({ ...current, sessionId: response.sessionId, conversationId: response.conversationId ?? current.conversationId, messages: [...current.messages,
      { id: crypto.randomUUID(), role: 'user', content: question, createdAt: askedAt, citations: [], via: 'voice' },
      { ...response.message, via: 'voice' }] }))
    setSelectedMessageId(response.message.id)
    setActiveSourceId(response.message.citations[0]?.source.id ?? null)
  }

  function reloadBooks() {
    retryBudgetRef.current = null
    if (pendingRetryRef.current) {
      setConversation((current) => ({ ...current, status: 'idle', error: null }))
    }
    pendingRetryRef.current = null
    setRetryPending(false)
    setCatalogState('loading'); setCatalogError(''); setCatalogRevision((current) => current + 1)
  }

  return { conversation, books, bookId, catalogState, catalogError, loadBooks: reloadBooks, error, cooldownSeconds, retryPending,
    selectedMessageId, activeSourceId, setSelectedMessageId, setActiveSourceId,
    scope, setScope, send, reset, addTurn, openSaved, memoryNotSaved, retry: () => lastRequestRef.current ? send(lastRequestRef.current, true) : false,
    available: catalogState === 'ready' && !!bookId && !quotaBlocked }
}
