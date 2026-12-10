import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import type { Book, SavedConversation, SavedConversationSummary } from '../types'
import { apiMemory, ChatApiError } from '../services/apiClient'
import { memoryKeyStore, normalizeMemoryKey, setMemoryKey } from '../memory/memoryKey'
import { knownPreferences, rememberPreferences } from '../memory/sync'
import { Icon } from './Icon'

const failure = (error: unknown) => error instanceof ChatApiError ? error.message : 'حصلت مشكلة. جرّب تاني.'
const masked = (key: string) => `${key.slice(0, 6)}••••-••••-••••-••••-${key.slice(-4)}`
const dateOf = (value: string) => {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString('ar-EG', { day: 'numeric', month: 'long', year: 'numeric' })
}

/**
 * «ذاكرتي»: the personal key, saved conversations, notes to remember, export and deletion.
 * Phase 1 only keeps things; nothing here changes how answers are made.
 */
export function MemoryDialog({ open, onClose, books, onOpenConversation }: {
  open: boolean; onClose: () => void; books: Book[]; onOpenConversation: (conversation: SavedConversation) => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const key = useSyncExternalStore(memoryKeyStore.subscribe, memoryKeyStore.snapshot)
  const [enabled, setEnabled] = useState<boolean | null>(null)
  const [freshKey, setFreshKey] = useState('')
  const [typed, setTyped] = useState('')
  const [shown, setShown] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [list, setList] = useState<SavedConversationSummary[] | null>(null)
  const [notes, setNotes] = useState('')
  const [confirm, setConfirm] = useState<string | null>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (open && !dialog?.open) dialog?.showModal()
    else if (!open && dialog?.open) dialog.close()
  }, [open])

  useEffect(() => {
    if (!open) return
    let active = true
    void apiMemory.enabled().then((value) => { if (active) setEnabled(value) })
    return () => { active = false }
  }, [open])

  // With a key: the saved conversations and the notes, read fresh each time the dialog opens.
  useEffect(() => {
    if (!open || !key) return
    const controller = new AbortController()
    void apiMemory.conversations(undefined, controller.signal).then(setList).catch((caught: unknown) => {
      if (!controller.signal.aborted) setError(failure(caught))
    })
    void apiMemory.preferences(controller.signal).then((values) => {
      rememberPreferences(values)
      setNotes(values.notes.join('\n'))
    }).catch(() => { /* The list above reports a wrong key or an unreachable server. */ })
    return () => controller.abort()
  }, [open, key])

  function close() {
    setFreshKey(''); setTyped(''); setShown(false); setError(''); setNotice(''); setConfirm(null); setList(null)
    onClose()
  }

  async function run(name: string, task: () => Promise<void>) {
    setBusy(name); setError(''); setNotice('')
    try { await task() } catch (caught) { setError(failure(caught)) } finally { setBusy('') }
  }

  const createKey = () => run('create', async () => {
    const created = await apiMemory.createKey()
    setMemoryKey(created)
    setFreshKey(created)
  })

  const applyTyped = () => run('use', async () => {
    const normalized = normalizeMemoryKey(typed)
    if (!normalized) throw new ChatApiError('memory_key_invalid')
    await apiMemory.check(normalized)
    setMemoryKey(normalized)
    setTyped('')
    setNotice('تمام، الجهاز ده بقى مربوط بذاكرتك.')
  })

  const copyKey = (value: string) => run('copy', async () => {
    try { await navigator.clipboard.writeText(value); setNotice('اتنسخ المفتاح.') } catch { setShown(true); setNotice('مقدرناش ننسخ تلقائيًا؛ انسخه بإيدك من فوق.') }
  })

  const openConversation = (id: string) => run(`open:${id}`, async () => {
    onOpenConversation(await apiMemory.conversation(id))
    close()
  })

  const deleteConversation = (id: string) => run(`delete:${id}`, async () => {
    await apiMemory.deleteConversation(id)
    setList((current) => current?.filter((item) => item.id !== id) ?? null)
    setConfirm(null)
  })

  function saveNotes() {
    const lines = notes.split('\n').map((line) => line.trim().replace(/\s+/g, ' ')).filter(Boolean)
    if (lines.length > 20 || lines.some((line) => line.length > 200)) {
      setNotice(''); setError('الحد 20 سطر، وكل سطر لحد 200 حرف.')
      return
    }
    void run('notes', async () => {
      const base = knownPreferences() ?? await apiMemory.preferences()
      rememberPreferences(await apiMemory.savePreferences({ ...base, notes: lines }))
      setNotes(lines.join('\n'))
      setNotice('اتحفظ.')
    })
  }

  const exportAll = () => run('export', async () => {
    const blob = await apiMemory.exportAll()
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'nateq-memory.json'
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  })

  const forgetEverything = () => run('forget', async () => {
    await apiMemory.forgetEverything()
    rememberPreferences(null)
    setMemoryKey(null)
    setList(null); setConfirm(null)
    setNotice('اتمسح كل حاجة على الخادم، والمفتاح ده مبقاش شغال.')
  })

  function leaveDevice() {
    rememberPreferences(null)
    setMemoryKey(null)
    setList(null); setConfirm(null)
    setNotice('الجهاز ده اتفصل عن ذاكرتك. بياناتك لسه محفوظة، وترجعلها بنفس المفتاح.')
  }

  const titleOf = (bookId: string) => books.find((book) => book.id === bookId)?.title

  return (
    <dialog ref={dialogRef} className="about-dialog memory-dialog" aria-labelledby="memory-title" onCancel={close} onClose={close}
      onClick={(event) => { if (event.target === event.currentTarget) close() }}>
      <div className="about-content memory-content">
        <button className="icon-button dialog-close" aria-label="إغلاق ذاكرتي" onClick={close}><Icon name="close" /></button>
        <h2 id="memory-title"><Icon name="key" />ذاكرتي</h2>
        <p className="memory-lead">ناطق يحفظ محادثاتك (المكتوبة والصوتية) ومكانك في القراءة على الخادم، تحت مفتاح شخصي ليك. اكتب نفس المفتاح على الموبايل أو التابلت وهتلاقي كل حاجة.</p>

        {enabled === false && <p className="upload-error" role="alert"><Icon name="alert" />حفظ المحادثات مش متاح على الخادم ده.</p>}

        {enabled && !key && <div className="memory-section">
          <button className="primary-button" disabled={!!busy} onClick={() => void createKey()}><Icon name="key" />{busy === 'create' ? 'بنجهّز المفتاح…' : 'اعمل مفتاح جديد'}</button>
          <label htmlFor="memory-key-input">عندك مفتاح من جهاز تاني؟</label>
          <div className="memory-row">
            <input id="memory-key-input" dir="ltr" autoComplete="off" autoCapitalize="characters" spellCheck={false}
              placeholder="NATEQ-XXXX-XXXX-XXXX-XXXX-XXXX" value={typed} onChange={(event) => setTyped(event.target.value)}
              onKeyDown={(event) => { if (event.key === 'Enter' && typed.trim()) void applyTyped() }} />
            <button className="secondary-button" disabled={!!busy || !typed.trim()} onClick={() => void applyTyped()}>{busy === 'use' ? 'بنتأكد…' : 'استخدمه'}</button>
          </div>
        </div>}

        {freshKey && <div className="memory-fresh" role="status">
          <strong>ده مفتاحك. احفظه في مكان آمن دلوقتي:</strong>
          <code dir="ltr">{freshKey}</code>
          <p>مش هنقدر نعرضه لك تاني من الخادم (بنحفظ بصمته بس). أي حد معاه المفتاح يقدر يشوف محادثاتك.</p>
          <button className="secondary-button" onClick={() => void copyKey(freshKey)}><Icon name="copy" />انسخ المفتاح</button>
        </div>}

        {key && <>
          {!freshKey && <div className="memory-section">
            <span className="memory-label">مفتاح الجهاز ده</span>
            <div className="memory-row">
              <code dir="ltr">{shown ? key : masked(key)}</code>
              <button className="secondary-button" onClick={() => setShown(!shown)}>{shown ? 'اخفيه' : 'اعرضه'}</button>
              <button className="secondary-button" aria-label="انسخ المفتاح" onClick={() => void copyKey(key)}><Icon name="copy" /></button>
            </div>
          </div>}

          <section className="memory-section" aria-labelledby="memory-saved-title">
            <h3 id="memory-saved-title">المحادثات المحفوظة</h3>
            {list === null && !error && <p className="upload-hint">بنحمّل…</p>}
            {list?.length === 0 && <p className="upload-hint">لسه مفيش. أي سؤال من دلوقتي (مكتوب أو صوتي) هيتحفظ هنا.</p>}
            {!!list?.length && <ul className="memory-list">
              {list.map((item) => {
                const bookTitle = titleOf(item.bookId)
                return <li key={item.id}>
                  <div className="memory-item-text">
                    <strong>{item.title}</strong>
                    <small>{bookTitle ?? 'كتاب مش موجود دلوقتي'} · {dateOf(item.updatedAt)} · {item.turns} {item.turns === 1 ? 'سؤال' : 'أسئلة'}</small>
                  </div>
                  {confirm === item.id
                    ? <div className="memory-actions"><button className="danger-button" disabled={!!busy} onClick={() => void deleteConversation(item.id)}>امسح</button><button className="secondary-button" onClick={() => setConfirm(null)}>لأ</button></div>
                    : <div className="memory-actions">
                      <button className="secondary-button" disabled={!!busy || !bookTitle} onClick={() => void openConversation(item.id)}>{busy === `open:${item.id}` ? 'بنفتح…' : 'كمّل'}</button>
                      <button className="icon-button" aria-label={`امسح «${item.title}»`} disabled={!!busy} onClick={() => setConfirm(item.id)}><Icon name="trash" /></button>
                    </div>}
                </li>
              })}
            </ul>}
          </section>

          <section className="memory-section" aria-labelledby="memory-notes-title">
            <h3 id="memory-notes-title">حاجات عايز ناطق يفتكرها</h3>
            <p className="upload-hint">سطر لكل حاجة (مثلًا: «بحب الإجابات المختصرة»). محفوظة بس دلوقتي، ولسه مش بتأثر على الإجابات.</p>
            <textarea className="memory-notes" rows={4} value={notes} maxLength={4200} onChange={(event) => setNotes(event.target.value)} />
            <button className="secondary-button" disabled={!!busy} onClick={saveNotes}>{busy === 'notes' ? 'بنحفظ…' : 'احفظ'}</button>
          </section>

          <section className="memory-section memory-danger" aria-label="بياناتك">
            <div className="memory-row">
              <button className="secondary-button" disabled={!!busy} onClick={() => void exportAll()}><Icon name="download" />{busy === 'export' ? 'بنجهّز…' : 'نزّل كل بياناتي (JSON)'}</button>
              <button className="secondary-button" disabled={!!busy} onClick={leaveDevice}>افصل الجهاز ده</button>
            </div>
            {confirm === 'forget'
              ? <div className="memory-row" role="alert"><span>هيتمسح كل حاجة محفوظة والمفتاح هيبطل. متأكد؟</span>
                <button className="danger-button" disabled={!!busy} onClick={() => void forgetEverything()}>{busy === 'forget' ? 'بنمسح…' : 'أيوه، امسح'}</button>
                <button className="secondary-button" onClick={() => setConfirm(null)}>لأ</button></div>
              : <button className="danger-link" disabled={!!busy} onClick={() => setConfirm('forget')}><Icon name="trash" />امسح كل بياناتي من الخادم</button>}
          </section>
        </>}

        {error && <p className="upload-error" role="alert"><Icon name="alert" />{error}</p>}
        {notice && <p className="upload-success" role="status"><Icon name="info" />{notice}</p>}
      </div>
    </dialog>
  )
}
