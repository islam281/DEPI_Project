import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChapterList, ChapterText } from '../types'
import { apiReader, ChatApiError } from '../services/apiClient'
import { adoptServerReading, chapterKey as storageKey, pushReading } from '../memory/sync'

type Load = 'idle' | 'loading' | 'ready' | 'error'

function savedIndex(bookId: string): number {
  try {
    const value = Number(localStorage.getItem(storageKey(bookId)))
    return Number.isInteger(value) && value >= 0 ? value : 0
  } catch { return 0 }
}

function message(error: unknown): string {
  return error instanceof ChatApiError ? error.message : 'تعذّر تحميل الكتاب للقراءة. حاول مرة أخرى.'
}

/** Chapter list and the open chapter of one book; remembers the last chapter read per book (and, with a memory key, across devices). */
export function useReader(bookId: string) {
  const [list, setList] = useState<ChapterList | null>(null)
  const [listState, setListState] = useState<Load>('idle')
  const [chapter, setChapter] = useState<ChapterText | null>(null)
  const [chapterState, setChapterState] = useState<Load>('idle')
  const [error, setError] = useState('')
  const [reloadKey, setReloadKey] = useState(0)
  const chapterAbort = useRef<AbortController | null>(null)

  const open = useCallback(async (index: number) => {
    if (!bookId) return
    chapterAbort.current?.abort()
    const controller = new AbortController()
    chapterAbort.current = controller
    setChapterState('loading'); setError('')
    try {
      const next = await apiReader.chapter(bookId, index, controller.signal)
      setChapter(next); setChapterState('ready')
      // Another chapter is a new reading position (the same one reopened keeps its place).
      if (next.index !== savedIndex(bookId)) pushReading(bookId, next.index, 0)
      try { localStorage.setItem(storageKey(bookId), String(next.index)) } catch { /* Storage is optional. */ }
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') return
      setChapterState('error'); setError(message(caught))
    }
  }, [bookId])

  useEffect(() => {
    if (!bookId) return
    const controller = new AbortController()
    let active = true
    const load = async () => {
      setList(null); setChapter(null); setListState('loading'); setError('')
      try {
        const next = await apiReader.chapters(bookId, controller.signal)
        if (!active) return
        // With a memory key, a newer position from another device becomes this one's.
        await adoptServerReading(bookId, controller.signal)
        if (!active) return
        setList(next); setListState('ready')
        const index = Math.min(savedIndex(bookId), Math.max(next.chapters.length - 1, 0))
        if (next.chapters.length) void open(index)
      } catch (caught) {
        if (!active || (caught instanceof DOMException && caught.name === 'AbortError')) return
        setListState('error'); setError(message(caught))
      }
    }
    void load()
    return () => { active = false; controller.abort(); chapterAbort.current?.abort() }
  }, [bookId, open, reloadKey])

  const retry = useCallback(() => {
    if (listState === 'error' || !list) setReloadKey((key) => key + 1)
    else void open(chapter?.index ?? 0)
  }, [chapter, list, listState, open])

  return { list, listState, chapter, chapterState, error, open, retry }
}
