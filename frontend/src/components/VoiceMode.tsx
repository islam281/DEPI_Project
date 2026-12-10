import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChatResponse, ChatService, ReadingVoice, SourceMetadata } from '../types'
import { apiSpeech, apiVoice, ChatApiError } from '../services/apiClient'
import { VoiceSession, type VoicePhase } from '../voice/VoiceSession'
import { SourcesPanel } from './SourcesPanel'
import { Brand } from './Brand'
import { Icon } from './Icon'

const statusText: Record<VoicePhase, string> = {
  idle: 'اضغط «ابدأ المحادثة» واسأل بصوتك عن الكتاب.',
  starting: 'بنجهّز الميكروفون…',
  listening: 'ناطق بيسمعك',
  transcribing: 'ناطق بيحضّر الرد',
  thinking: 'ناطق بيحضّر الرد',
  speaking: 'ناطق بيتكلم',
  muted: 'الميكروفون مكتوم',
  error: '',
}

/** The animation follows the session's state and loudness; it never drives the session. */
function VoiceOrb({ phase, level, pulse }: { phase: VoicePhase; level: () => number; pulse: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let frame = 0
    const step = () => {
      ref.current?.style.setProperty('--level', level().toFixed(3))
      frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [level])
  const look = phase === 'transcribing' || phase === 'thinking' ? 'thinking' : phase
  return (
    <div ref={ref} className="voice-orb" data-state={look} data-pulse={pulse ? 'true' : undefined} aria-hidden="true">
      <span className="orb-halo" />
      <span className="orb-ring" /><span className="orb-ring" /><span className="orb-ring" />
      <span className="orb-arc" />
      <span className="orb-core"><Brand compact /></span>
    </div>
  )
}

/**
 * The words of the reply as they are spoken, five at most (see VoiceSession.caption).
 * Hidden from screen readers: they hear the reply itself.
 */
function VoiceCaptions({ read }: { read: () => string[] }) {
  const [words, setWords] = useState<string[]>([])
  useEffect(() => {
    let frame = 0
    let shown = ''
    const step = () => {
      const next = read()
      const key = next.join(' ')
      if (key !== shown) { shown = key; setWords(next) }
      frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [read])
  return (
    <p className="voice-captions" dir="rtl" aria-hidden="true">
      {words.map((word, index) => <span key={`${index}-${word}`} className={index === words.length - 1 ? 'is-current' : ''}>{word}</span>)}
    </p>
  )
}

function uniqueSources(sources: SourceMetadata[]) {
  return Array.from(new Map(sources.map((source) => [source.id, source])).values())
}

/**
 * «محادثة صوتية»: ask by voice and hear the answer. Questions go through the same answer
 * path as the text chat (same book, chapter scope and service); the text itself is not shown.
 */
export function VoiceMode({ bookId, chapter, voice, maxChars, unavailable, chatService, sessionId, conversationId, onTurn }: {
  bookId: string; chapter?: number; voice: ReadingVoice; maxChars: number
  /** Why voice mode cannot run here (missing speech services or browser support), if so. */
  unavailable?: string
  chatService: ChatService
  /** The chat's conversation: spoken turns continue it and are kept there as text. */
  sessionId: string
  /** The saved conversation (long-term memory) these turns continue, if any. */
  conversationId?: string
  onTurn: (question: string, response: ChatResponse, askedAt: string) => void
}) {
  const [phase, setPhase] = useState<VoicePhase>('idle')
  const [muted, setMuted] = useState(false)
  const [error, setError] = useState('')
  const [pulse, setPulse] = useState(false)
  const [sources, setSources] = useState<SourceMetadata[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [expanded, setExpanded] = useState(true)
  const sessionRef = useRef<VoiceSession | null>(null)
  const conversationRef = useRef('')
  const savedRef = useRef<string | undefined>(undefined)
  const voiceRef = useRef(voice)
  const maxCharsRef = useRef(maxChars)
  const chatRef = useRef({ sessionId, conversationId, onTurn })
  useEffect(() => { voiceRef.current = voice }, [voice])
  useEffect(() => { maxCharsRef.current = maxChars }, [maxChars])
  useEffect(() => { chatRef.current = { sessionId, conversationId, onTurn } }, [sessionId, conversationId, onTurn])
  // Leaving the mode (or another book) ends the session: microphone, audio and requests stop.
  useEffect(() => () => { sessionRef.current?.end(); sessionRef.current = null }, [])

  const level = useCallback(() => sessionRef.current?.level() ?? 0, [])
  const caption = useCallback(() => sessionRef.current?.caption() ?? [], [])

  function start() {
    sessionRef.current?.end()
    conversationRef.current = chatRef.current.sessionId
    savedRef.current = chatRef.current.conversationId
    setError('')
    setMuted(false)
    setSources([])
    setActiveId(null)
    const session: VoiceSession = new VoiceSession({
      transcribe: async (audio, signal) => (await apiVoice.transcribe(audio, { bookId, chapter }, signal)).text,
      ask: async (question, signal) => {
        const askedAt = new Date().toISOString()
        const send = () => chatService.sendMessage({ question, sessionId: conversationRef.current, bookId, via: 'voice',
          ...(chapter !== undefined ? { chapter } : {}), ...(savedRef.current ? { conversationId: savedRef.current } : {}) }, signal)
        let response: ChatResponse
        try {
          response = await send()
        } catch (error) {
          // The chat's session expired on the server (idle too long): continue in a new one.
          if (!(error instanceof ChatApiError) || error.code !== 'session_expired') throw error
          conversationRef.current = crypto.randomUUID()
          response = await send()
        }
        conversationRef.current = response.sessionId
        savedRef.current = response.conversationId ?? savedRef.current
        // Kept as text in «محادثة» unless the session ended while the answer was on its way.
        if (sessionRef.current === session && !signal.aborted) chatRef.current.onTurn(question, response, askedAt)
        return { answer: response.message.content, sources: uniqueSources(response.message.citations.map(({ source }) => source)) }
      },
      speak: (text, signal) => apiSpeech.speakTimed(text, voiceRef.current, signal),
      maxChars: () => maxCharsRef.current,
    }, {
      phase: (next) => { setPhase(next); setPulse(next === 'speaking' && !session.measuringOutput()) },
      muted: setMuted,
      error: setError,
      // Each reply replaces the panel: a reply without sources clears the previous reply's.
      reply: (next) => { setSources(next); setActiveId(next[0]?.id ?? null) },
    })
    sessionRef.current = session
    void session.start()
  }

  function end() {
    sessionRef.current?.end()
    sessionRef.current = null
  }

  const running = phase !== 'idle'
  const status = phase === 'error' ? error : statusText[phase]

  return (
    <>
      <SourcesPanel sources={sources} activeId={activeId} expanded={expanded} onToggle={() => setExpanded(!expanded)}
        onSelect={setActiveId} context="مراجع آخر رد" />
      <section id="conversation" className="chat-panel voice-panel" aria-label="محادثة صوتية">
        <div className="voice-stage">
          <VoiceOrb phase={phase} level={level} pulse={pulse} />
          {phase === 'speaking' && <VoiceCaptions read={caption} />}
          <p className={phase === 'error' ? 'voice-status is-error' : 'voice-status'} role={phase === 'error' ? 'alert' : 'status'} aria-live="polite">
            {unavailable && !running ? unavailable : status}</p>
          {!running && <button type="button" className="voice-start" disabled={!!unavailable || !bookId} onClick={start}>
            <Icon name="mic" />ابدأ المحادثة</button>}
          {phase === 'error' && <button type="button" className="voice-retry" onClick={() => sessionRef.current?.retry()}>
            <Icon name="refresh" />حاول مرة أخرى</button>}
          <p className="voice-note"><Icon name="chat" />المحادثة بتتحفظ مكتوبة في «محادثة» بأسئلتها وردودها ومراجعها.</p>
        </div>
        {running && <div className="voice-controls">
          <button type="button" className="voice-round voice-mute" aria-pressed={muted}
            aria-label={muted ? 'إلغاء كتم الميكروفون' : 'كتم الميكروفون'} onClick={() => sessionRef.current?.toggleMute()}>
            <Icon name={muted ? 'micOff' : 'mic'} /></button>
          <button type="button" className="voice-round voice-end" aria-label="إنهاء المحادثة الصوتية" onClick={end}>
            <Icon name="hangup" /></button>
        </div>}
      </section>
    </>
  )
}
