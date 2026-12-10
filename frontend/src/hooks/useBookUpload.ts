import { useCallback, useEffect, useRef, useState } from 'react'
import type { UploadJob, UploadLimits } from '../types'
import { apiBookUploads, ChatApiError } from '../services/apiClient'

const POLL_MS = 1500
const storageKey = 'nateq-upload-job'

function savedJobId(): string | null {
  try {
    const saved = sessionStorage.getItem(storageKey)
    return saved && /^[0-9a-f]{32}$/.test(saved) ? saved : null
  } catch { return null }
}

export type UploadPhase = 'idle' | 'uploading' | 'processing' | 'ready' | 'failed'

/** Upload one book, then poll its server job until it is ready or failed.
 *  The job id survives a page reload, so progress resumes after refreshing. */
export function useBookUpload(onReady: (job: UploadJob) => void) {
  const [phase, setPhase] = useState<UploadPhase>(() => savedJobId() ? 'processing' : 'idle')
  const [job, setJob] = useState<UploadJob | null>(null)
  const [uploadFraction, setUploadFraction] = useState(0)
  const [error, setError] = useState('')
  const [limits, setLimits] = useState<UploadLimits | null>(null)
  const pollRef = useRef<number | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const onReadyRef = useRef(onReady)
  useEffect(() => { onReadyRef.current = onReady }, [onReady])

  const stopPolling = useCallback(() => {
    if (pollRef.current !== null) clearTimeout(pollRef.current)
    pollRef.current = null
  }, [])

  const poll = useCallback((jobId: string) => {
    stopPolling()
    const tick = async () => {
      try {
        const next = await apiBookUploads.job(jobId)
        setJob(next)
        if (next.state === 'running') { pollRef.current = window.setTimeout(tick, POLL_MS); return }
        try { sessionStorage.removeItem(storageKey) } catch { /* Storage is optional. */ }
        if (next.state === 'ready') { setPhase('ready'); onReadyRef.current(next) }
        else { setPhase('failed'); setError(next.error?.message ?? 'تعذّر تجهيز الكتاب.') }
      } catch (caught) {
        if (caught instanceof ChatApiError && caught.code === 'unknown_job') {
          try { sessionStorage.removeItem(storageKey) } catch { /* Storage is optional. */ }
          setPhase('failed'); setError(caught.message); return
        }
        // A transient network error: keep tracking, a little slower.
        pollRef.current = window.setTimeout(tick, POLL_MS * 2)
      }
    }
    void tick()
  }, [stopPolling])

  useEffect(() => {
    const saved = savedJobId()
    if (saved) poll(saved)
    return () => { stopPolling(); abortRef.current?.abort() }
  }, [poll, stopPolling])

  const loadLimits = useCallback(async () => {
    try { setLimits(await apiBookUploads.limits()) } catch { setLimits(null) }
  }, [])

  const start = useCallback(async (file: File, title: string) => {
    if (phase === 'uploading' || phase === 'processing') return
    setError(''); setJob(null); setUploadFraction(0); setPhase('uploading')
    const controller = new AbortController()
    abortRef.current = controller
    try {
      const queued = await apiBookUploads.upload(file, title, setUploadFraction, controller.signal)
      try { sessionStorage.setItem(storageKey, queued.jobId) } catch { /* Storage is optional. */ }
      setJob(queued); setPhase('processing'); poll(queued.jobId)
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') { setPhase('idle'); return }
      setPhase('failed')
      setError(caught instanceof ChatApiError ? caught.message : 'تعذّر رفع الملف. حاول مرة أخرى.')
    } finally {
      abortRef.current = null
    }
  }, [phase, poll])

  /** Cancel only the file transfer; a book already processing on the server continues. */
  const cancelUpload = useCallback(() => abortRef.current?.abort(), [])

  const clear = useCallback(() => {
    if (phase === 'uploading' || phase === 'processing') return
    setPhase('idle'); setJob(null); setError(''); setUploadFraction(0)
  }, [phase])

  return { phase, job, uploadFraction, error, limits, loadLimits, start, cancelUpload, clear,
    busy: phase === 'uploading' || phase === 'processing' }
}
