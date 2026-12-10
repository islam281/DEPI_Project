import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatApiError } from '../services/apiClient'
import type { ReadingVoice } from '../types'

export type ListenPhase = 'idle' | 'loading' | 'playing'
export interface ListenProgress { part: number; parts: number }

// Recently heard parts stay playable without asking the server again (WAV files are large).
const KEEP_AUDIO = 12
const PLAY_ERROR = 'تعذّر تشغيل الصوت في هذا المتصفح.'

class PlaybackError extends Error {}

/** The one audio element and the recent recordings, kept outside React state. */
class AnswerPlayer {
  private audio: HTMLAudioElement | null = null
  private urls = new Map<string, string>()

  url(key: string) { return this.urls.get(key) }

  remember(key: string, blob: Blob) {
    const url = URL.createObjectURL(blob)
    this.urls.set(key, url)
    while (this.urls.size > KEEP_AUDIO) {
      const [oldest, oldUrl] = this.urls.entries().next().value as [string, string]
      URL.revokeObjectURL(oldUrl)
      this.urls.delete(oldest)
    }
    return url
  }

  /** Resolves when the part ends or playback is stopped; rejects if it cannot play. */
  play(url: string, signal: AbortSignal) {
    this.audio ??= new Audio()
    const audio = this.audio
    return new Promise<void>((resolve, reject) => {
      const done = () => { signal.removeEventListener('abort', done); resolve() }
      const fail = () => { signal.removeEventListener('abort', done); reject(new PlaybackError()) }
      signal.addEventListener('abort', done, { once: true })
      audio.onended = done
      audio.onerror = fail
      audio.src = url
      audio.play().catch((caught: unknown) => {
        if (caught instanceof DOMException && caught.name === 'AbortError') done()  // Stopped meanwhile.
        else fail()
      })
    })
  }

  stop() {
    const audio = this.audio
    if (!audio) return
    audio.onended = null
    audio.onerror = null
    audio.pause()
    audio.removeAttribute('src')
    audio.load()
  }

  dispose() {
    this.stop()
    this.urls.forEach((url) => URL.revokeObjectURL(url))
    this.urls.clear()
  }
}

/**
 * Reads one text aloud at a time; pressing again stops it. A long text (a chapter) is
 * given as parts: each part is requested while the one before it plays.
 * Each voice keeps its own recordings.
 */
export function useAnswerAudio(speak: (text: string, voice: ReadingVoice, signal: AbortSignal) => Promise<Blob>, voice: ReadingVoice) {
  const [current, setCurrent] = useState<{ id: string; phase: Exclude<ListenPhase, 'idle'> } & ListenProgress | null>(null)
  const [error, setError] = useState<{ id: string; text: string } | null>(null)
  const playerRef = useRef<AnswerPlayer | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const player = useCallback(() => {
    playerRef.current ??= new AnswerPlayer()
    return playerRef.current
  }, [])

  const stop = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    playerRef.current?.stop()
    setCurrent(null)
  }, [])

  useEffect(() => () => {
    abortRef.current?.abort()
    playerRef.current?.dispose()
  }, [])

  const toggle = useCallback(async (id: string, input: string | string[]) => {
    const same = current?.id === id
    stop()
    setError(null)
    if (same) return
    const parts = (Array.isArray(input) ? input : [input]).filter((part) => part.trim())
    if (!parts.length) return
    const controller = new AbortController()
    abortRef.current = controller
    const fetchPart = (index: number): Promise<string> => {
      const key = `${id}:${voice}:${index}`
      const known = player().url(key)
      return known ? Promise.resolve(known) : speak(parts[index], voice, controller.signal).then((blob) => player().remember(key, blob))
    }
    setCurrent({ id, phase: 'loading', part: 1, parts: parts.length })
    try {
      let next: Promise<string> | null = fetchPart(0)
      for (let index = 0; index < parts.length && next; index += 1) {
        const url: string = await next
        if (controller.signal.aborted) return
        next = index + 1 < parts.length ? fetchPart(index + 1) : null
        next?.catch(() => undefined)  // Its error is reported when its turn comes.
        setCurrent({ id, phase: 'playing', part: index + 1, parts: parts.length })
        await player().play(url, controller.signal)
        if (controller.signal.aborted) return
      }
      setCurrent((value) => value?.id === id ? null : value)
    } catch (caught) {
      if (controller.signal.aborted || (caught instanceof DOMException && caught.name === 'AbortError')) return
      setCurrent((value) => value?.id === id ? null : value)
      setError({ id, text: caught instanceof PlaybackError ? PLAY_ERROR
        : caught instanceof ChatApiError ? caught.message : 'تعذّر تجهيز الصوت. حاول مرة أخرى.' })
    } finally {
      if (abortRef.current === controller) abortRef.current = null
    }
  }, [current, player, speak, stop, voice])

  const phaseOf = useCallback((id: string): ListenPhase => current?.id === id ? current.phase : 'idle', [current])
  const progressOf = useCallback((id: string): ListenProgress | null => current?.id === id ? { part: current.part, parts: current.parts } : null, [current])
  const errorOf = useCallback((id: string) => error?.id === id ? error.text : '', [error])
  return { toggle, stop, phaseOf, progressOf, errorOf }
}
