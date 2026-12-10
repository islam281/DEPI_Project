import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatApiError } from '../services/apiClient'
import type { Transcript } from '../types'

export type VoiceState = 'idle' | 'recording' | 'transcribing'

const MAX_SECONDS = 60
const MIN_MILLISECONDS = 700
// Preferred containers: Chrome/Edge/Firefox record WebM, Safari records MP4.
const MIME_TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus']

export function voiceSupported(): boolean {
  return typeof window !== 'undefined' && typeof window.MediaRecorder !== 'undefined'
    && typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia
}

function micMessage(error: unknown): string {
  const name = error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'اسمح للموقع باستخدام الميكروفون من إعدادات المتصفح، ثم حاول مرة أخرى.'
  if (name === 'NotFoundError') return 'لا يوجد ميكروفون متصل بهذا الجهاز.'
  return 'تعذّر تشغيل الميكروفون.'
}

/** Record one short question and turn it into text; the caller decides what to do with the text. */
export function useVoiceInput(transcribe: (audio: Blob, signal: AbortSignal) => Promise<Transcript>, onText: (transcript: Transcript) => void) {
  const [state, setState] = useState<VoiceState>('idle')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState('')
  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const startedRef = useRef(0)
  const timerRef = useRef<number | null>(null)
  const discardRef = useRef(false)
  const abortRef = useRef<AbortController | null>(null)

  const release = useCallback(() => {
    if (timerRef.current !== null) clearInterval(timerRef.current)
    timerRef.current = null
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    recorderRef.current = null
  }, [])

  useEffect(() => () => {
    discardRef.current = true
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
    abortRef.current?.abort()
    release()
  }, [release])

  const send = useCallback(async (audio: Blob) => {
    setState('transcribing')
    const controller = new AbortController()
    abortRef.current = controller
    try {
      const transcript = await transcribe(audio, controller.signal)
      onText(transcript)
      setError('')
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') return
      setError(caught instanceof ChatApiError ? caught.message : 'تعذّر تحويل الصوت إلى نص. حاول مرة أخرى أو اكتب سؤالك.')
    } finally {
      if (abortRef.current === controller) abortRef.current = null
      setState('idle')
    }
  }, [onText, transcribe])

  const stop = useCallback((discard = false) => {
    discardRef.current = discard
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
  }, [])

  const start = useCallback(async () => {
    if (state !== 'idle' || !voiceSupported()) return
    setError('')
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
    } catch (caught) {
      setError(micMessage(caught))
      return
    }
    const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type))
    const recorder = new MediaRecorder(stream, { ...(mimeType ? { mimeType } : {}), audioBitsPerSecond: 32000 })
    streamRef.current = stream
    recorderRef.current = recorder
    chunksRef.current = []
    discardRef.current = false
    recorder.ondataavailable = (event) => { if (event.data.size) chunksRef.current.push(event.data) }
    recorder.onstop = () => {
      const duration = Date.now() - startedRef.current
      const audio = new Blob(chunksRef.current, { type: recorder.mimeType || mimeType || 'audio/webm' })
      release()
      if (discardRef.current) { setState('idle'); return }
      if (duration < MIN_MILLISECONDS || !audio.size) {
        setState('idle'); setError('التسجيل قصير جدًا. اضغط على الميكروفون وتكلّم، ثم اضغط مرة أخرى للإيقاف.')
        return
      }
      void send(audio)
    }
    startedRef.current = Date.now()
    setSeconds(0)
    recorder.start()
    setState('recording')
    timerRef.current = window.setInterval(() => {
      const elapsed = Math.floor((Date.now() - startedRef.current) / 1000)
      setSeconds(elapsed)
      if (elapsed >= MAX_SECONDS) stop()  // Auto-stop keeps every question short and cheap.
    }, 250)
  }, [release, send, state, stop])

  return { state, seconds, error, start, stop: () => stop(false), cancel: () => stop(true),
    clearError: () => setError(''), maxSeconds: MAX_SECONDS }
}
