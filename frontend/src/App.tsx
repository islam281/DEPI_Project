import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import type { ChatService, Message, ReadingVoice, SourceMetadata } from './types'
import { apiChatService, apiMemory, apiSpeech, apiVoice } from './services/apiClient'
import { voiceSupported } from './hooks/useVoiceInput'
import { useAnswerAudio } from './hooks/useAnswerAudio'
import { useChat } from './hooks/useChat'
import { suggestedQuestions as liveQuestions } from './content'
import { Header } from './components/Header'
import { SourcesPanel } from './components/SourcesPanel'
import { MessageItem } from './components/MessageItem'
import { Composer } from './components/Composer'
import { AboutDialog } from './components/AboutDialog'
import { AddBookDialog } from './components/AddBookDialog'
import { useBookUpload } from './hooks/useBookUpload'
import { ReaderView } from './components/ReaderView'
import { VoiceMode } from './components/VoiceMode'
import { BookSelector } from './components/BookSelector'
import { Icon } from './components/Icon'
import { Brand } from './components/Brand'
import { MemoryDialog } from './components/MemoryDialog'
import { memoryKeyStore } from './memory/memoryKey'
import { pushPreferences, rememberPreferences } from './memory/sync'

const noMessages: Message[] = []
const VOICE_KEY = 'nateq.readingVoice'
function savedVoice(): ReadingVoice {
  try { return localStorage.getItem(VOICE_KEY) === 'male' ? 'male' : 'female' } catch { return 'female' }
}
export function App({ chatService = apiChatService, initialMessages = noMessages, demo = false }: {
  chatService?: ChatService; initialMessages?: Message[]; demo?: boolean
}) {
  const chat = useChat(chatService, initialMessages, demo)
  const { conversation, bookId, books, selectedMessageId, activeSourceId } = chat
  const [theme, setTheme] = useState<'dark' | 'light'>(() => document.documentElement.dataset.theme === 'light' ? 'light' : 'dark')
  const [aboutOpen, setAboutOpen] = useState(false)
  const [memoryOpen, setMemoryOpen] = useState(false)
  const memoryKey = useSyncExternalStore(memoryKeyStore.subscribe, memoryKeyStore.snapshot)
  const [addBookOpen, setAddBookOpen] = useState(false)
  // Reading shows the selected book's original text by chapter; chat state is kept meanwhile.
  const [mode, setMode] = useState<'chat' | 'read' | 'voice'>('chat')
  // Voice input appears only when the server has a speech-to-text provider and the browser can record.
  const [voiceEnabled, setVoiceEnabled] = useState(false)
  useEffect(() => {
    if (demo || !voiceSupported()) return
    let active = true
    void apiVoice.enabled().then((enabled) => { if (active) setVoiceEnabled(enabled) })
    return () => { active = false }
  }, [demo])
  // «اسمع الإجابة» and «استمع للفصل» appear only when the server can read aloud.
  const [speech, setSpeech] = useState({ enabled: false, maxChars: 0 })
  const speechEnabled = speech.enabled
  useEffect(() => {
    if (demo) return
    let active = true
    void apiSpeech.status().then((status) => { if (active) setSpeech(status) })
    return () => { active = false }
  }, [demo])
  const [voice, setVoice] = useState<ReadingVoice>(savedVoice)
  const listen = useAnswerAudio(apiSpeech.speak, voice)
  const stopListening = listen.stop
  // Choosing another voice stops the answer being read in the old one.
  const applyVoice = (next: ReadingVoice) => {
    stopListening()
    setVoice(next)
    try { localStorage.setItem(VOICE_KEY, next) } catch { /* Storage may be unavailable; the choice lasts this visit. */ }
  }
  const chooseVoice = (next: ReadingVoice) => {
    if (next === voice) return
    applyVoice(next)
    void pushPreferences({ voice: next })
  }
  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    void pushPreferences({ theme: next })
  }
  // With a memory key, the voice and theme chosen on another device apply here too.
  const applyVoiceRef = useRef(applyVoice)
  useEffect(() => { applyVoiceRef.current = applyVoice })
  useEffect(() => {
    rememberPreferences(null)
    if (demo || !memoryKey) return
    const controller = new AbortController()
    void apiMemory.preferences(controller.signal).then((values) => {
      rememberPreferences(values)
      if (values.voice) applyVoiceRef.current(values.voice)
      if (values.theme) setTheme(values.theme)
    }).catch(() => { /* This device's own settings stay in use. */ })
    return () => controller.abort()
  }, [demo, memoryKey])
  // A new conversation or book stops the answer being read.
  useEffect(() => { stopListening() }, [conversation.sessionId, stopListening])
  const reading = mode === 'read' && !demo
  const speaking = mode === 'voice' && !demo
  function switchMode(next: 'chat' | 'read' | 'voice') {
    if (next === 'voice') stopListening()  // An answer being read in the chat stops before the voice session.
    setMode(next)
  }
  const voiceUnavailable = !voiceSupported() ? 'هذا المتصفح لا يدعم تسجيل الصوت.'
    : !voiceEnabled ? 'تحويل الصوت إلى نص غير متاح على الخادم الآن.'
      : !speechEnabled ? 'قراءة الردود بالصوت غير متاحة على الخادم الآن.' : undefined
  // A finished upload refreshes the catalogue so the new book appears in the list.
  const upload = useBookUpload(() => chat.loadBooks())
  const [sourcesExpanded, setSourcesExpanded] = useState(true)
  const scrollRef = useRef<HTMLDivElement>(null)
  const sourcesRef = useRef<HTMLElement>(null)
  const loading = conversation.status === 'loading'
  const selectedMessage = conversation.messages.find((message) => message.id === selectedMessageId)
  const sources: SourceMetadata[] = Array.from(new Map(selectedMessage?.citations.map(({ source }) => [source.id, source]) ?? []).values())
  const questions = demo ? ['أين ولد صلاح الدين الأيوبي؟', 'ماذا تعرف عن الدولة الأيوبية؟', 'كيف أستخدم ناطق؟'] : liveQuestions

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#06111e' : '#f1f7fc')
    try { localStorage.setItem('nateq-theme', theme) } catch { /* Storage is optional. */ }
  }, [theme])

  useEffect(() => {
    const view = scrollRef.current
    view?.scrollTo({ top: view.scrollHeight, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
  }, [conversation.messages, conversation.status])

  function selectMessage(id: string) {
    const firstSource = conversation.messages.find((item) => item.id === id)?.citations[0]?.source.id ?? null
    chat.setSelectedMessageId(id)
    chat.setActiveSourceId(firstSource)
    setSourcesExpanded(true)
    if (firstSource) requestAnimationFrame(() => sourcesRef.current?.querySelector(`[data-source-id="${CSS.escape(firstSource)}"]`)?.scrollIntoView({ block: 'nearest' }))
  }

  function selectCitation(messageId: string, sourceId: string) {
    chat.setSelectedMessageId(messageId)
    chat.setActiveSourceId(sourceId)
    setSourcesExpanded(true)
    requestAnimationFrame(() => {
      const card = sourcesRef.current?.querySelector<HTMLButtonElement>(`[data-source-id="${CSS.escape(sourceId)}"]`)
      card?.focus({ preventScroll: true })
      card?.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
    })
  }

  return (
    <div className="app-shell" data-chat-mode={demo ? 'demo' : 'live'}>
      <a className="skip-link" href="#question">انتقل لكتابة سؤالك</a>
      <Header theme={theme} onToggleTheme={toggleTheme} onAbout={() => setAboutOpen(true)} onMemory={demo ? undefined : () => setMemoryOpen(true)} onNewChat={() => { switchMode('chat'); chat.reset() }}
        voice={speechEnabled && !demo ? voice : undefined} onVoice={chooseVoice}>
        {!demo && <div className="mode-switch" role="group" aria-label="الصفحة">
          <button type="button" aria-pressed={mode === 'chat'} className={mode === 'chat' ? 'active' : ''} onClick={() => switchMode('chat')}><Icon name="chat" /><span>محادثة</span></button>
          <button type="button" aria-pressed={mode === 'voice'} className={mode === 'voice' ? 'active' : ''} onClick={() => switchMode('voice')}><Icon name="mic" /><span>محادثة صوتية</span></button>
          <button type="button" aria-pressed={reading} className={reading ? 'active' : ''} onClick={() => switchMode('read')}><Icon name="book" /><span>قراءة</span></button>
        </div>}
        <BookSelector books={books} value={bookId} loading={chat.catalogState === 'loading'} onChange={chat.reset} />
        <button className="icon-button refresh-books" aria-label="تحديث قائمة الكتب" disabled={chat.catalogState === 'loading'} onClick={() => void chat.loadBooks()}><Icon name="refresh" /></button>
        {!demo && <button className={upload.busy ? 'add-book-button busy' : 'add-book-button'} aria-label={upload.busy ? 'متابعة تجهيز الكتاب' : 'إضافة كتاب'} onClick={() => { setAddBookOpen(true); void upload.loadLimits() }}><Icon name="upload" /><span>{upload.busy ? `جارٍ التجهيز ${upload.phase === 'uploading' ? Math.round(upload.uploadFraction * 100) : upload.job?.percent ?? 0}%` : 'إضافة كتاب'}</span></button>}
      </Header>
      <main id="workspace" className={reading ? 'workspace reading' : speaking ? 'workspace voice' : 'workspace'} aria-label={reading ? 'قراءة الكتاب' : speaking ? 'محادثة صوتية' : 'محادثة ناطق'}>
        {speaking ? <VoiceMode key={bookId} bookId={bookId} chapter={chat.scope?.index} voice={voice} maxChars={speech.maxChars}
          unavailable={voiceUnavailable} chatService={chatService} sessionId={conversation.sessionId} conversationId={conversation.conversationId} onTurn={chat.addTurn} /> : <>
        {!reading && <SourcesPanel ref={sourcesRef} sources={sources} activeId={activeSourceId} expanded={sourcesExpanded} onToggle={() => setSourcesExpanded(!sourcesExpanded)} onSelect={chat.setActiveSourceId} demo={demo} />}
        <section id="conversation" className="chat-panel" aria-label={reading ? 'القراءة' : 'المحادثة'}>
          {!reading && <div className="chat-toolbar"><div className="session-label"><span className="status-dot" /><span>مساحة للسؤال والاكتشاف</span><span className="demo-tag">{demo ? 'نسخة تجريبية' : 'محادثة مع الكتاب'}</span></div><button className="new-chat-button" onClick={() => chat.reset()}><Icon name="plus" /><span>محادثة جديدة</span></button></div>}
          {reading ? <ReaderView key={bookId} bookId={bookId} onAsk={(chapter) => { chat.reset(); chat.setScope(chapter); setMode('chat') }}
            audio={speechEnabled ? { maxChars: speech.maxChars, phaseOf: listen.phaseOf, progressOf: listen.progressOf, errorOf: listen.errorOf, toggle: (id, parts) => void listen.toggle(id, parts) } : undefined} /> : <>
          <div ref={scrollRef} className="chat-history" role="log" aria-label="سجل المحادثة" aria-live="polite" aria-relevant="additions text" tabIndex={0}>
            {chat.catalogError && <div className="error-message" role="alert"><Icon name="alert" /><p>{chat.catalogError}</p><button onClick={() => void chat.loadBooks()}>إعادة تحميل الكتب</button></div>}
            {!conversation.messages.length && <div className="empty-state"><div className="empty-brand"><Brand compact /></div><span className="eyebrow">أهلًا بك في ناطق</span><h1>كل معرفة تبدأ بسؤال.</h1><p>اسأل، اكتشف، وتعرّف على المراجع وراء الإجابة.</p>{!chat.scope && <div className="suggested-questions">{questions.map((question) => <button key={question} disabled={!chat.available || loading} onClick={() => chat.send(question)}>{question}<Icon name="arrow" /></button>)}</div>}<small>{demo ? 'تجربة توضيحية · لا يوجد اتصال بمصادر حقيقية' : 'اسأل عن الكتاب المحدد، وستظهر المراجع عند توفرها.'}</small></div>}
            {conversation.messages.map((message) => <MessageItem key={message.id} message={message} activeSourceId={activeSourceId} selected={message.id === selectedMessageId} onCitation={selectCitation} onSelect={selectMessage}
              listen={speechEnabled && !demo && !message.isDemo ? { phase: listen.phaseOf(message.id), error: listen.errorOf(message.id), onToggle: (text) => void listen.toggle(message.id, text) } : undefined} />)}
            {loading && <div className="typing-row" role="status"><div className="avatar assistant-avatar"><Brand compact /></div><div className="typing-indicator"><span /><span /><span /></div><span className="sr-only">ناطق بيجهّز الإجابة{demo ? ' التجريبية' : ' من الكتاب'}</span></div>}
            {chat.memoryNotSaved && memoryKey && <p className="memory-warning" role="status"><Icon name="alert" />الإجابة دي متحفظتش في ذاكرتك. افتح «ذاكرتي» واتأكد من المفتاح.</p>}
            {conversation.error && <div className="error-message" role="alert" data-error-code={chat.error?.code}><Icon name="alert" /><p>{conversation.error}</p>{(demo || chat.error?.retryAllowed) && <button disabled={!chat.available || loading} onClick={chat.retry}><Icon name="refresh" />إعادة المحاولة</button>}</div>}
          </div>
          {chat.scope && <div className="scope-bar" role="status">
            <Icon name="book" /><span>الأسئلة الآن عن فصل <strong>«{chat.scope.title}»</strong> فقط ({chat.scope.startPage === chat.scope.endPage ? `صفحة ${chat.scope.startPage}` : `الصفحات ${chat.scope.startPage}–${chat.scope.endPage}`})</span>
            <button onClick={() => chat.setScope(null)}>البحث في الكتاب كله</button>
          </div>}
          <Composer loading={loading} disabled={!chat.available} demo={demo} onSend={chat.send}
            transcribe={voiceEnabled ? (audio, signal) => apiVoice.transcribe(audio, { bookId: chat.bookId, chapter: chat.scope?.index }, signal) : undefined} />
          </>}
        </section>
        </>}
      </main>
      <footer className="site-footer"><span dir="ltr">NATEQ <span className="footer-dot">·</span> ناطق</span><span>المعرفة تبدأ بسؤال</span><span className="footer-demo"><span className="status-dot" />{demo ? 'بيئة تجريبية مستقلة' : 'المراجع من الكتاب المحدد'}</span></footer>
      <AboutDialog open={aboutOpen} onClose={() => setAboutOpen(false)} demo={demo} />
      {!demo && <MemoryDialog open={memoryOpen} onClose={() => setMemoryOpen(false)} books={books}
        onOpenConversation={(saved) => { switchMode('chat'); chat.openSaved(saved) }} />}
      {!demo && <AddBookDialog open={addBookOpen} onClose={() => setAddBookOpen(false)} phase={upload.phase} job={upload.job}
        uploadFraction={upload.uploadFraction} error={upload.error} limits={upload.limits} onStart={(file, title) => void upload.start(file, title)}
        onCancelUpload={upload.cancelUpload} onClear={upload.clear} onOpenBook={(bookId) => { switchMode('chat'); chat.reset(bookId); chat.loadBooks() }} />}
    </div>
  )
}
