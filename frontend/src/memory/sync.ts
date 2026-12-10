/**
 * Long-term memory on this device: reading position and preferences follow the personal key
 * across devices. Every call is best effort: without a key, or when the server cannot be
 * reached, reading and settings keep working from this browser's own storage.
 */
import type { MemoryPreferences } from '../types'
import { apiMemory } from '../services/apiClient'
import { getMemoryKey } from './memoryKey'

export const chapterKey = (bookId: string) => `nateq-reading:${bookId}`
export const scrollKey = (bookId: string) => `nateq-reading-scroll:${bookId}`
const stampKey = (bookId: string) => `nateq-reading-at:${bookId}`

function stamp(bookId: string, time: number) {
  try { localStorage.setItem(stampKey(bookId), String(time)) } catch { /* Storage is optional. */ }
}

const timers = new Map<string, ReturnType<typeof setTimeout>>()

/** Save the reading position on the server a moment after the reader stops moving. */
export function pushReading(bookId: string, chapter: number, scroll: number) {
  stamp(bookId, Date.now())
  if (!getMemoryKey()) return
  const pending = timers.get(bookId)
  if (pending !== undefined) clearTimeout(pending)
  timers.set(bookId, setTimeout(() => {
    timers.delete(bookId)
    void apiMemory.saveReading(bookId, chapter, scroll).catch(() => { /* The next move tries again. */ })
  }, 2000))
}

/**
 * Before a book opens: if the server has a newer position (read on another device), make it
 * this device's saved position, so the usual restore opens that chapter at that place.
 */
export async function adoptServerReading(bookId: string, signal?: AbortSignal) {
  if (!getMemoryKey()) return
  let position
  try { position = await apiMemory.reading(bookId, signal) } catch { return }
  if (!position) return
  const serverTime = Date.parse(position.updatedAt)
  let localTime = 0
  try { localTime = Number(localStorage.getItem(stampKey(bookId))) || 0 } catch { /* Storage is optional. */ }
  if (!Number.isFinite(serverTime) || serverTime <= localTime) return
  try {
    localStorage.setItem(chapterKey(bookId), String(position.chapter))
    localStorage.setItem(scrollKey(bookId), JSON.stringify({ index: position.chapter, fraction: position.scroll }))
  } catch { return }
  stamp(bookId, serverTime)
}

let preferences: MemoryPreferences | null = null

/** The preferences last read from or written to the server (null before the first read). */
export function knownPreferences() { return preferences }
export function rememberPreferences(values: MemoryPreferences | null) { preferences = values }

/** Change one setting on the server, keeping everything else (notes included) as it is. */
export async function pushPreferences(change: Partial<MemoryPreferences>) {
  if (!getMemoryKey()) return
  try {
    const base = preferences ?? await apiMemory.preferences()
    preferences = await apiMemory.savePreferences({ ...base, ...change })
  } catch { /* Kept on this device; the server copy updates with the next change. */ }
}
