import { ChatApiError } from '../services/apiClient'
import { speechParts } from '../speechParts'
import type { SourceMetadata, SpokenWord } from '../types'

/**
 * One spoken conversation: microphone → speech detection → speech-to-text → the existing
 * answer path → text-to-speech → back to listening. It owns every resource it opens
 * (microphone, audio graph, captured question, requests, playback) and releases them on end().
 * The UI only reads `phase` (through events) and `level()`; nothing here depends on it.
 */
export type VoicePhase = 'idle' | 'starting' | 'listening' | 'transcribing' | 'thinking' | 'speaking' | 'muted' | 'error'

export interface VoiceServices {
  transcribe: (audio: Blob, signal: AbortSignal) => Promise<string>
  ask: (question: string, signal: AbortSignal) => Promise<{ answer: string; sources: SourceMetadata[] }>
  /** Reads with the voice chosen at the moment of the call; words carry their times (may be empty). */
  speak: (text: string, signal: AbortSignal) => Promise<{ audio: Blob; words: SpokenWord[] }>
  maxChars: () => number
}

export interface VoiceEvents {
  phase: (phase: VoicePhase) => void
  muted: (muted: boolean) => void
  error: (message: string) => void
  /** Sources of the latest reply; an empty list clears those of the previous reply. */
  reply: (sources: SourceMetadata[]) => void
}

// Speech detection on the microphone's loudness (RMS), one audio block (~43 ms) at a time.
const TICK_MS = 50                // animation smoothing only
const BLOCK = 2048                // samples per audio block
const START_BLOCKS = 3            // ~130 ms above the start level begins a question
const END_SILENCE_MS = 900        // this much quiet after speech ends it
const MIN_SPEECH_MS = 400         // shorter sounds (a cough, a click) are ignored
const MAX_SPEECH_MS = 30_000      // a question is cut here and sent
const PREROLL_MS = 600            // kept from just before speech was detected, so no word is clipped
const WAV_RATE = 16_000           // what is sent: 16 kHz mono 16-bit (32 KB per second)
const REPEAT_WINDOW_MS = 8_000    // the same question heard again this soon is not resent
const CAPTION_WORDS = 5           // words on screen at most while a reply is spoken
const SOURCES_SEPARATOR = '\n\nالمصادر:\n'

/**
 * Only the question is sent for transcription (billed per audio minute): the audio from
 * PREROLL_MS before speech starts until it ends, not the silence while waiting.
 */
export function encodeWav(blocks: Float32Array[], sampleRate: number, targetRate = WAV_RATE): Blob {
  const total = blocks.reduce((sum, block) => sum + block.length, 0)
  const ratio = sampleRate / targetRate
  const length = Math.max(0, Math.floor(total / ratio))
  const flat = new Float32Array(total)
  let offset = 0
  for (const block of blocks) { flat.set(block, offset); offset += block.length }
  const buffer = new ArrayBuffer(44 + length * 2)
  const view = new DataView(buffer)
  const text = (at: number, value: string) => { for (let i = 0; i < value.length; i += 1) view.setUint8(at + i, value.charCodeAt(i)) }
  text(0, 'RIFF'); view.setUint32(4, 36 + length * 2, true); text(8, 'WAVE')
  text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, targetRate, true); view.setUint32(28, targetRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true)
  text(36, 'data'); view.setUint32(40, length * 2, true)
  for (let i = 0; i < length; i += 1) {
    // Average the samples that fall into each output sample (a simple low-pass before decimation).
    const from = Math.floor(i * ratio), to = Math.max(from + 1, Math.floor((i + 1) * ratio))
    let sum = 0
    for (let j = from; j < to && j < total; j += 1) sum += flat[j]
    const value = Math.max(-1, Math.min(1, sum / (to - from)))
    view.setInt16(44 + i * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true)
  }
  return new Blob([buffer], { type: 'audio/wav' })
}

export function micMessage(error: unknown): string {
  const name = error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'إذن الميكروفون مرفوض. اسمح للموقع باستخدام الميكروفون من إعدادات المتصفح، ثم اضغط «حاول مرة أخرى».'
  if (name === 'NotFoundError') return 'لا يوجد ميكروفون متصل بهذا الجهاز.'
  return 'تعذّر تشغيل الميكروفون.'
}

const squash = (text: string) => text.replace(/[\s.,،؟?!]+/g, ' ').trim()

/**
 * Without word times from the server, the words share the part's length by their size.
 * The audio's duration is not known yet, so a calm speaking rate is assumed (~13 letters a second).
 */
function guessTimes(text: string): SpokenWord[] {
  const words = text.replace(/[ً-ْٰ]/g, '').split(/\s+/).filter((word) => /[ء-يA-Za-z0-9]/.test(word))
  let at = 0
  return words.map((word) => {
    const length = (word.length + 1) / 13
    const item = { text: word.replace(/[.,،؛؟?!:]+$/, ''), start: at, end: at + length }
    at += length
    return item
  })
}

export class VoiceSession {
  private stream: MediaStream | null = null
  private context: AudioContext | null = null
  private processor: ScriptProcessorNode | null = null
  private outAnalyser: AnalyserNode | null = null
  private samples: Float32Array<ArrayBuffer> = new Float32Array(1024)
  private player: HTMLAudioElement | null = null
  private preroll: Float32Array[] = []
  private capture: Float32Array[] | null = null
  private micLevel = 0
  private timer: number | null = null
  private request: AbortController | null = null
  private turn = 0
  private ended = false
  private isMuted = false
  private current: VoicePhase = 'idle'
  private smoothed = 0
  private outputMeasured = false
  private lastQuestion = { text: '', at: 0 }
  private spoken: SpokenWord[] = []
  private vad = { floor: 0.008, voiced: 0, speaking: false, startedAt: 0, quietSince: 0 }
  private services: VoiceServices
  private events: VoiceEvents

  constructor(services: VoiceServices, events: VoiceEvents) {
    this.services = services
    this.events = events
  }

  get phase() { return this.current }
  get muted() { return this.isMuted }
  /** 0..1 loudness for the animation: the microphone while listening, the reply while speaking. */
  level() { return this.smoothed }
  /**
   * The captions while a reply plays: the words said so far, five at most. When five have
   * been said the line starts again. Empty when nothing is being said.
   */
  caption(): string[] {
    if (this.current !== 'speaking' || !this.player || !this.spoken.length) return []
    const time = this.player.currentTime
    let index = -1
    for (let i = 0; i < this.spoken.length && this.spoken[i].start <= time; i += 1) index = i
    if (index < 0) return []
    const first = index - (index % CAPTION_WORDS)
    return this.spoken.slice(first, index + 1).map((word) => word.text)
  }

  /** Whether the reply's loudness can be measured (otherwise the UI uses a calm pulse). */
  measuringOutput() { return this.outputMeasured }

  private setPhase(phase: VoicePhase) {
    if (this.ended && phase !== 'idle') return
    this.current = phase
    this.events.phase(phase)
  }

  private alive(turn: number) { return !this.ended && turn === this.turn }

  /** Must be called from the click that starts the session (audio may only start after a gesture). */
  async start() {
    this.setPhase('starting')
    try {
      this.context ??= new AudioContext()
      void this.context.resume()
    } catch { this.context = null }
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
    } catch (error) {
      if (this.ended) return
      this.fail(micMessage(error))
      return
    }
    if (this.ended) { stream.getTracks().forEach((track) => track.stop()); return }
    this.stream = stream
    try {
      stream.getAudioTracks().forEach((track) => { track.enabled = !this.isMuted })
      if (!this.context) throw new Error('no audio context')
      // The microphone is read block by block: loudness for detection and the animation,
      // and the samples of the question itself. The silent output keeps the node running.
      const source = this.context.createMediaStreamSource(stream)
      const processor = this.context.createScriptProcessor(BLOCK, 1, 1)
      const mute = this.context.createGain()
      mute.gain.value = 0
      processor.onaudioprocess = (event) => this.onBlock(event.inputBuffer.getChannelData(0))
      source.connect(processor)
      processor.connect(mute)
      mute.connect(this.context.destination)
      this.processor = processor
      this.ensurePlayer()
      this.timer ??= window.setInterval(() => this.tick(), TICK_MS)
      this.listen()
    } catch {
      this.fail('تعذّر تشغيل الميكروفون.')
    }
  }

  /** After an error: listen again, or ask for the microphone again if it was never opened. */
  retry() {
    if (this.ended) return
    if (!this.stream) void this.start()
    else this.listen()
  }

  toggleMute() {
    if (this.ended) return
    this.isMuted = !this.isMuted
    this.stream?.getAudioTracks().forEach((track) => { track.enabled = !this.isMuted })
    this.events.muted(this.isMuted)
    if (this.isMuted && this.current === 'listening') {
      this.capture = null
      this.setPhase('muted')
    } else if (!this.isMuted && this.current === 'muted') {
      this.listen()
    }
  }

  /** Stops everything; a reply that arrives later is dropped. */
  end() {
    if (this.ended) return
    this.ended = true
    this.turn += 1
    this.request?.abort()
    this.request = null
    this.capture = null
    if (this.processor) { this.processor.onaudioprocess = null; this.processor.disconnect() }
    this.processor = null
    if (this.timer !== null) clearInterval(this.timer)
    this.timer = null
    if (this.player) { this.player.onended = null; this.player.onerror = null; this.player.pause(); this.player.removeAttribute('src') }
    this.stream?.getTracks().forEach((track) => track.stop())
    this.stream = null
    void this.context?.close().catch(() => undefined)
    this.context = null
    this.smoothed = 0
    this.current = 'idle'
    this.events.phase('idle')
  }

  private fail(message: string) {
    this.capture = null
    this.setPhase('error')
    this.events.error(message)
  }

  private listen() {
    if (this.ended || !this.stream) return
    if (this.isMuted) { this.setPhase('muted'); return }
    this.vad = { ...this.vad, voiced: 0, speaking: false, startedAt: 0, quietSince: 0 }
    this.capture = null
    this.preroll = []
    this.setPhase('listening')
  }

  /** One microphone block: keep a short pre-roll, record the question, detect its end. */
  private onBlock(input: Float32Array) {
    let sum = 0
    for (const value of input) sum += value * value
    const rms = Math.sqrt(sum / input.length)
    this.micLevel = rms
    if (this.ended || this.current !== 'listening' || this.isMuted || !this.context) { this.preroll = []; return }
    const block = new Float32Array(input)  // The browser reuses its buffer.
    if (this.capture) this.capture.push(block)
    else {
      this.preroll.push(block)
      const keep = Math.ceil((PREROLL_MS / 1000) * this.context.sampleRate / BLOCK)
      while (this.preroll.length > keep) this.preroll.shift()
    }
    this.detect(rms)
  }

  private loudness(analyser: AnalyserNode | null) {
    if (!analyser) return 0
    if (this.samples.length !== analyser.fftSize) this.samples = new Float32Array(analyser.fftSize)
    analyser.getFloatTimeDomainData(this.samples)
    let sum = 0
    for (const value of this.samples) sum += value * value
    return Math.sqrt(sum / this.samples.length)
  }

  private tick() {
    if (this.ended) return
    const listening = this.current === 'listening'
    const speaking = this.current === 'speaking'
    const rms = listening ? this.micLevel : speaking ? this.loudness(this.outAnalyser) : 0
    // Map loudness to 0..1 for the animation, relative to the room's quiet level.
    const target = listening ? Math.min(1, Math.max(0, (rms - this.vad.floor) * 14)) : speaking ? Math.min(1, rms * 6) : 0
    this.smoothed += (target - this.smoothed) * (target > this.smoothed ? 0.5 : 0.15)
  }

  /** Energy-based speech detection with an adaptive quiet level. */
  private detect(rms: number) {
    const now = performance.now()
    const vad = this.vad
    if (!vad.speaking) {
      vad.floor = vad.floor * 0.97 + Math.min(rms, 0.05) * 0.03
      vad.voiced = rms > Math.max(0.015, vad.floor * 3) ? vad.voiced + 1 : 0
      if (vad.voiced >= START_BLOCKS) {
        vad.speaking = true
        vad.startedAt = now
        vad.quietSince = 0
        this.capture = this.preroll  // The question starts a little before it was detected.
        this.preroll = []
      }
      return
    }
    if (rms < Math.max(0.01, vad.floor * 2)) vad.quietSince ||= now
    else vad.quietSince = 0
    const quiet = vad.quietSince ? now - vad.quietSince : 0
    if (quiet >= END_SILENCE_MS || now - vad.startedAt >= MAX_SPEECH_MS) {
      const spoken = now - vad.startedAt - quiet
      const blocks = this.capture
      vad.speaking = false
      vad.voiced = 0
      this.capture = null
      if (!blocks || spoken < MIN_SPEECH_MS - START_BLOCKS * 43) { this.preroll = []; return }  // A short noise, not a question.
      void this.finishQuestion(encodeWav(blocks, this.context?.sampleRate ?? 48000))
    }
  }

  private async finishQuestion(audio: Blob) {
    const turn = ++this.turn
    this.setPhase('transcribing')
    const controller = new AbortController()
    this.request = controller
    let question: string
    try {
      question = (await this.services.transcribe(audio, controller.signal)).trim()
    } catch (error) {
      if (!this.alive(turn)) return
      // Silence or noise that the transcriber rejects: keep listening, no error.
      if (error instanceof ChatApiError && error.code === 'no_speech') { this.listen(); return }
      this.fail(error instanceof ChatApiError ? error.message : 'تعذّر تحويل الصوت إلى نص. اضغط «حاول مرة أخرى».')
      return
    }
    if (!this.alive(turn)) return
    const now = Date.now()
    if (!squash(question) || (squash(question) === this.lastQuestion.text && now - this.lastQuestion.at < REPEAT_WINDOW_MS)) {
      this.listen()
      return
    }
    this.lastQuestion = { text: squash(question), at: now }
    this.setPhase('thinking')
    let reply: { answer: string; sources: SourceMetadata[] }
    try {
      reply = await this.services.ask(question, controller.signal)
    } catch (error) {
      if (!this.alive(turn)) return
      this.fail(error instanceof ChatApiError ? error.message : 'تعذّر إعداد الإجابة. اضغط «حاول مرة أخرى».')
      return
    }
    if (!this.alive(turn)) return
    this.events.reply(reply.sources)
    const text = reply.answer.split(SOURCES_SEPARATOR)[0].trim()
    try {
      await this.say(text, turn, controller.signal)
    } catch (error) {
      if (!this.alive(turn)) return
      this.fail(error instanceof ChatApiError ? error.message : 'تعذّر تشغيل الرد. اضغط «حاول مرة أخرى».')
      return
    }
    if (!this.alive(turn)) return
    this.request = null
    this.listen()
  }

  /** Read the reply part by part; the next part is prepared while one plays. */
  private async say(text: string, turn: number, signal: AbortSignal) {
    const parts = speechParts([text], this.services.maxChars(), 500, 1200)
    if (!parts.length) return
    let next: Promise<{ audio: Blob; words: SpokenWord[] }> | null = this.services.speak(parts[0], signal)
    for (let index = 0; index < parts.length && next; index += 1) {
      const { audio, words } = await next
      if (!this.alive(turn)) return
      next = index + 1 < parts.length ? this.services.speak(parts[index + 1], signal) : null
      next?.catch(() => undefined)  // Its error is reported when its turn comes.
      this.spoken = words.length ? words : guessTimes(parts[index])
      this.setPhase('speaking')
      try {
        await this.play(audio, signal)
      } finally {
        this.spoken = []
      }
    }
  }

  private ensurePlayer() {
    if (this.player) return this.player
    this.player = new Audio()
    if (this.context) {
      try {
        // Route the reply through the audio graph to measure its loudness for the animation.
        const source = this.context.createMediaElementSource(this.player)
        this.outAnalyser = this.context.createAnalyser()
        this.outAnalyser.fftSize = 1024
        source.connect(this.outAnalyser)
        this.outAnalyser.connect(this.context.destination)
        this.outputMeasured = true
      } catch { this.outputMeasured = false }
    }
    return this.player
  }

  private play(blob: Blob, signal: AbortSignal) {
    const player = this.ensurePlayer()
    const url = URL.createObjectURL(blob)
    return new Promise<void>((resolve, reject) => {
      const finish = (error?: Error) => {
        signal.removeEventListener('abort', stop)
        player.onended = null
        player.onerror = null
        URL.revokeObjectURL(url)
        if (error) reject(error)
        else resolve()
      }
      const stop = () => { player.pause(); finish() }
      signal.addEventListener('abort', stop, { once: true })
      player.onended = () => finish()
      player.onerror = () => finish(new Error('playback'))
      player.src = url
      player.play().catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'AbortError') finish()
        else finish(new Error('playback'))
      })
    })
  }
}
