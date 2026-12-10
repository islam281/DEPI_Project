/**
 * The personal memory key on this device. The server keeps only its hash, so this browser
 * (and the person's own copy) are the only places the key itself lives.
 */
const STORAGE_KEY = 'nateq.memoryKey'
const ALPHABET = /^[A-Z2-7]+$/
const listeners = new Set<() => void>()

/** Accept the key as typed (spaces, dashes, lower case); return the canonical form or null. */
export function normalizeMemoryKey(raw: string): string | null {
  const letters = raw.toUpperCase().replace(/[\s-]/g, '')
  if (!letters.startsWith('NATEQ')) return null
  const body = letters.slice(5)
  if (body.length !== 20 || !ALPHABET.test(body)) return null
  return ['NATEQ', ...(body.match(/.{4}/g) ?? [])].join('-')
}

export function getMemoryKey(): string | null {
  try {
    const value = localStorage.getItem(STORAGE_KEY)
    return value ? normalizeMemoryKey(value) : null
  } catch { return null }
}

let current: string | null = getMemoryKey()

export function setMemoryKey(key: string | null) {
  try {
    if (key) localStorage.setItem(STORAGE_KEY, key)
    else localStorage.removeItem(STORAGE_KEY)
  } catch { /* Without storage the key lasts until the page closes. */ }
  current = key
  for (const listener of listeners) listener()
}

/** For useSyncExternalStore: the key in use and a way to hear when it changes. */
export const memoryKeyStore = {
  subscribe(listener: () => void) {
    listeners.add(listener)
    const storage = (event: StorageEvent) => {
      if (event.key !== STORAGE_KEY) return
      current = getMemoryKey()
      listener()
    }
    window.addEventListener('storage', storage)
    return () => { listeners.delete(listener); window.removeEventListener('storage', storage) }
  },
  snapshot: () => current,
}

/** The header a request carries when this device has a key; empty otherwise. */
export function memoryHeaders(): Record<string, string> {
  return current ? { 'X-Nateq-Key': current } : {}
}
