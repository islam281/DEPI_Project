import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChapterSummary, ChapterText } from '../types'
import type { ListenPhase, ListenProgress } from '../hooks/useAnswerAudio'
import { useReader } from '../hooks/useReader'
import { Icon } from './Icon'
import { speechParts } from '../speechParts'
import { pushReading, scrollKey } from '../memory/sync'

/** Reading a chapter aloud: the same voice service and voice choice as the answers. */
export interface ChapterAudio {
  maxChars: number
  phaseOf: (id: string) => ListenPhase
  progressOf: (id: string) => ListenProgress | null
  errorOf: (id: string) => string
  toggle: (id: string, parts: string[]) => void
}

const squash = (text: string) => text.replace(/\s+/g, ' ').trim()
const toArabicDigits = (value: number) => value.toLocaleString('ar-EG', { useGrouping: false })

/** The heading (and its part label) is shown once as a title, so drop it from the top of the text. */
function bodyOf(chapter: ChapterText) {
  return chapter.pages.map((page, number) => {
    if (number > 0) return page
    const lines = page.text.split('\n')
    let skip = 0
    if (chapter.part && squash(lines[0] ?? '') === squash(chapter.part)) skip = 1
    for (let span = 1; span <= 3 && skip + span <= lines.length; span += 1) {
      if (squash(lines.slice(skip, skip + span).join(' ')) === squash(chapter.title)) { skip += span; break }
    }
    return { ...page, text: lines.slice(skip).join('\n') }
  }).filter((page) => page.text.trim())
}

/**
 * The extracted text keeps the printed line breaks. Lines are joined into paragraphs:
 * a paragraph ends on a short line that closes a sentence; a short line without closing
 * punctuation (a running header or a section heading) stays on its own. The words are unchanged.
 */
function paragraphs(text: string): string[] {
  const lines = text.split('\n').map((line) => line.trim()).filter(Boolean)
  if (lines.length <= 3) return lines.length ? [lines.join(' ')] : []
  const lengths = lines.map((line) => line.length).sort((a, b) => a - b)
  const median = lengths[Math.floor(lengths.length / 2)]
  const out: string[] = []
  let current: string[] = []
  const flush = () => { if (current.length) out.push(current.join(' ')); current = [] }
  for (const line of lines) {
    const closes = /[.!؟?:»)"']$/.test(line)
    if (!closes && line.length < median * 0.6) { flush(); out.push(line); continue }
    current.push(line)
    if (closes && line.length < median * 0.8) flush()
  }
  flush()
  return out
}

function normalize(text: string) {
  return text.replace(/[ً-ْٰـ]/g, '').replace(/[أإآ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه').toLowerCase()
}

function groups(chapters: ChapterSummary[]) {
  const result: { part: string | null; items: ChapterSummary[] }[] = []
  for (const chapter of chapters) {
    const last = result[result.length - 1]
    if (last && last.part === chapter.part) last.items.push(chapter)
    else result.push({ part: chapter.part, items: [chapter] })
  }
  return result
}

/** Where to scroll a reopened chapter: this device's own pixels, or a fraction from another device. */
function savedScroll(bookId: string, index: number, element: HTMLElement | null): number {
  try {
    const saved = JSON.parse(localStorage.getItem(scrollKey(bookId)) ?? 'null') as { index?: unknown; top?: unknown; fraction?: unknown } | null
    if (!saved || saved.index !== index) return 0
    if (typeof saved.top === 'number' && saved.top > 0) return saved.top
    if (typeof saved.fraction === 'number' && saved.fraction > 0 && element) {
      return Math.round(Math.min(saved.fraction, 1) * Math.max(0, element.scrollHeight - element.clientHeight))
    }
    return 0
  } catch { return 0 }
}

const listenLabels: Record<ListenPhase, string> = { idle: 'استمع للفصل', loading: 'جارٍ تجهيز الصوت…', playing: 'إيقاف' }

export function ReaderView({ bookId, onAsk, audio }: {
  bookId: string; onAsk?: (chapter: ChapterSummary) => void; audio?: ChapterAudio
}) {
  const reader = useReader(bookId)
  const { list, chapter } = reader
  const textRef = useRef<HTMLElement>(null)
  const tocRef = useRef<HTMLElement>(null)
  const saveTimer = useRef<number | null>(null)
  const [query, setQuery] = useState('')
  const [tocOpen, setTocOpen] = useState(false)

  useEffect(() => {
    if (!chapter) return
    // Back from the chat (or a reload): the same chapter opens where the reader stopped.
    textRef.current?.scrollTo({ top: savedScroll(bookId, chapter.index, textRef.current) })
    textRef.current?.focus({ preventScroll: true })
    // Keep the open chapter visible in the side list without scrolling the page.
    const toc = tocRef.current
    const active = toc?.querySelector<HTMLElement>('[aria-current="true"]')
    if (toc && active) {
      const above = active.offsetTop < toc.scrollTop
      const below = active.offsetTop + active.offsetHeight > toc.scrollTop + toc.clientHeight
      if (above || below) toc.scrollTop = active.offsetTop - toc.clientHeight / 2 + active.offsetHeight / 2
    }
  }, [bookId, chapter])

  useEffect(() => () => { if (saveTimer.current !== null) clearTimeout(saveTimer.current) }, [])

  useEffect(() => {
    if (!tocOpen) return
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setTocOpen(false) }
    document.addEventListener('keydown', escape)
    return () => document.removeEventListener('keydown', escape)
  }, [tocOpen])

  const body = useMemo(() => chapter ? bodyOf(chapter).map((page) => ({ ...page, paragraphs: paragraphs(page.text) })) : [], [chapter])
  const filtered = useMemo(() => {
    const needle = normalize(query.trim())
    return list ? list.chapters.filter((item) => !needle || normalize(item.title).includes(needle) || normalize(item.part ?? '').includes(needle)) : []
  }, [list, query])

  if (!bookId) return <div className="reader-state"><p>اختر كتابًا لبدء القراءة.</p></div>
  if (reader.listState === 'loading' || (reader.listState === 'idle' && !list)) {
    return <div className="reader-state" role="status"><div className="typing-indicator"><span /><span /><span /></div>
      <p>جارٍ تجهيز فصول الكتاب…</p><small>في أول مرة لكل كتاب قد يستغرق ذلك حتى نصف دقيقة.</small></div>
  }
  if (reader.listState === 'error' || !list) {
    return <div className="error-message" role="alert"><Icon name="alert" /><p>{reader.error}</p><button onClick={reader.retry}><Icon name="refresh" />إعادة المحاولة</button></div>
  }
  if (!list.chapters.length) return <div className="reader-state"><p>لا يوجد نص مقروء في هذا الكتاب.</p></div>

  const current = chapter?.index ?? 0
  const count = list.chapters.length
  const percent = Math.round(((current + 1) / count) * 100)
  const busy = reader.chapterState === 'loading'
  const pages = chapter ? (chapter.startPage === chapter.endPage ? `صفحة ${chapter.startPage}` : `الصفحات ${chapter.startPage}–${chapter.endPage}`) : ''
  const listenId = chapter ? `chapter:${bookId}:${chapter.index}` : ''
  const phase = audio && chapter ? audio.phaseOf(listenId) : 'idle'
  const progress = audio && chapter ? audio.progressOf(listenId) : null
  const listenError = audio && chapter ? audio.errorOf(listenId) : ''

  function remember() {
    if (saveTimer.current !== null) clearTimeout(saveTimer.current)
    saveTimer.current = window.setTimeout(() => {
      saveTimer.current = null
      const element = textRef.current
      const top = Math.round(element?.scrollTop ?? 0)
      const fraction = element ? Math.min(1, top / Math.max(1, element.scrollHeight - element.clientHeight)) : 0
      try { localStorage.setItem(scrollKey(bookId), JSON.stringify({ index: chapter?.index, top, fraction })) } catch { /* Storage is optional. */ }
      if (chapter) pushReading(bookId, chapter.index, fraction)
    }, 250)
  }

  function choose(index: number) {
    setTocOpen(false)
    if (index !== current) void reader.open(index)
  }

  function listen() {
    if (!audio || !chapter) return
    const blocks = [[chapter.part, chapter.title].filter(Boolean).join('، ') + '.', ...body.flatMap((page) => page.paragraphs)]
    audio.toggle(listenId, speechParts(blocks, audio.maxChars))
  }

  return (
    <div className="reader">
      {list.method === 'pages' && <p className="reader-note"><Icon name="info" />لم نجد عناوين واضحة في هذا الكتاب، فقسّمناه كل 10 صفحات.</p>}

      <div className="reader-body">
        <aside id="reader-toc" className={tocOpen ? 'reader-toc is-open' : 'reader-toc'} aria-label="فهرس الفصول">
          <div className="reader-toc-head">
            <div className="reader-progress">
              <span>الفصل {toArabicDigits(current + 1)} من {toArabicDigits(count)}</span>
              <div className="progress-track" aria-hidden="true"><div className="progress-fill" style={{ width: `${percent}%` }} /></div>
            </div>
            <button type="button" className="icon-button toc-close" aria-label="إغلاق الفهرس" onClick={() => setTocOpen(false)}><Icon name="close" /></button>
          </div>
          <label className="toc-search">
            <span className="sr-only">ابحث في عناوين الفصول</span>
            <input type="search" value={query} placeholder="ابحث في الفهرس" onChange={(event) => setQuery(event.target.value)} />
          </label>
          <nav ref={tocRef} className="toc-list" aria-label="فصول الكتاب">
            {!filtered.length && <p className="toc-empty">لا توجد فصول بهذا الاسم.</p>}
            {groups(filtered).map((group, number) => <div key={`${group.part ?? ''}-${number}`} className="toc-group">
              {group.part && <span className="toc-part">{group.part}</span>}
              <ul>{group.items.map((item) => <li key={item.index}>
                <button type="button" className="toc-item" aria-current={item.index === current ? 'true' : undefined}
                  aria-label={`الفصل ${item.index + 1} من ${count}: ${item.title}`} disabled={busy} onClick={() => choose(item.index)}>
                  <span className="toc-number" aria-hidden="true">{toArabicDigits(item.index + 1)}</span><span>{item.title}</span>
                </button>
              </li>)}</ul>
            </div>)}
          </nav>
        </aside>
        {tocOpen && <button type="button" className="toc-backdrop" aria-label="إغلاق الفهرس" tabIndex={-1} onClick={() => setTocOpen(false)} />}

        <article ref={textRef} className="reader-text" tabIndex={0} aria-busy={busy} aria-label="نص الفصل" onScroll={remember}>
          <div className="reader-column">
            {reader.chapterState === 'error' && <div className="error-message" role="alert"><Icon name="alert" /><p>{reader.error}</p><button onClick={reader.retry}><Icon name="refresh" />إعادة المحاولة</button></div>}
            {chapter && <>
              <header className="reader-heading">
                {chapter.part && <span className="eyebrow">{chapter.part}</span>}
                <h2>{chapter.title}</h2>
                <div className="reader-meta">
                  <span className="reader-pages"><Icon name="file" />{pages} من الكتاب</span>
                  <button type="button" className="toc-open" aria-expanded={tocOpen} aria-controls="reader-toc" onClick={() => setTocOpen(true)}>
                    <Icon name="menu" />الفهرس · {toArabicDigits(current + 1)}/{toArabicDigits(count)}</button>
                  {audio && <button type="button" className={`listen-button ${phase}`} aria-pressed={phase === 'playing'}
                    aria-label={phase === 'loading' ? 'إلغاء تجهيز صوت الفصل' : phase === 'playing' ? 'إيقاف قراءة الفصل' : 'استمع للفصل'} onClick={listen}>
                    <Icon name={phase === 'playing' ? 'stop' : 'speaker'} />
                    <span>{listenLabels[phase]}{progress && progress.parts > 1 && phase !== 'idle' ? ` · الجزء ${toArabicDigits(progress.part)} من ${toArabicDigits(progress.parts)}` : ''}</span>
                  </button>}
                  {listenError && <span className="listen-error" role="alert">{listenError}</span>}
                </div>
              </header>
              {body.map((page) => <section key={page.pageNumber} className="reader-page" aria-label={`صفحة ${page.pageNumber}`}>
                {page.paragraphs.map((text, index) => <p key={index} dir="auto">{text}</p>)}
                <span className="page-marker">— صفحة {page.pageNumber} —</span>
              </section>)}
            </>}
          </div>
        </article>
      </div>

      <div className="reader-footer">
        <button className="secondary-button nav-previous" disabled={busy || chapter?.previous == null} onClick={() => chapter?.previous != null && choose(chapter.previous)}>
          <Icon name="arrow" />الفصل السابق</button>
        {onAsk && chapter && <button className="ask-chapter-button" disabled={busy}
          onClick={() => onAsk({ index: chapter.index, title: chapter.title, part: chapter.part, startPage: chapter.startPage, endPage: chapter.endPage })}>
          <Icon name="chat" />اسأل عن هذا الفصل</button>}
        <button className="primary-button nav-next" disabled={busy || chapter?.next == null} onClick={() => chapter?.next != null && choose(chapter.next)}>
          الفصل التالي<Icon name="arrow" /></button>
      </div>
    </div>
  )
}
