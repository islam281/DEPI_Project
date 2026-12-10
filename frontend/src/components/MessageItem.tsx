import { useId, useState, type ReactNode } from 'react'
import type { Citation, Message } from '../types'
import { Brand } from './Brand'
import { Icon } from './Icon'
import { statusLabels } from '../content'
import type { ListenPhase } from '../hooks/useAnswerAudio'

/** «اسمع الإجابة»: given only for answers the server can read aloud. */
export interface ListenControl { phase: ListenPhase; error: string; onToggle: (text: string) => void }

const listenLabels: Record<ListenPhase, string> = { idle: 'اسمع الإجابة', loading: 'جارٍ تجهيز الصوت…', playing: 'إيقاف' }

const timeFormat = new Intl.DateTimeFormat('ar-EG', { hour: 'numeric', minute: '2-digit' })
// The agent marks each supported statement with its reference, e.g. «... [E2]» or «[E1, E3]».
const MARKER = /\[\s*(E\d+(?:\s*[,،]\s*E\d+)*)\s*\]/g

function pageLabel(page: Citation['source']['page']) {
  if (typeof page === 'number') return page.toLocaleString('ar-EG', { useGrouping: false })
  return typeof page === 'string' && page.trim() ? page.trim() : ''
}

/**
 * The answer with each reference marker shown as the cited page number, raised beside the
 * statement it supports. Only markers that match a citation of this answer become links;
 * an unknown marker is dropped. Without markers the text is shown as is.
 */
function withPageMarks(text: string, citations: Citation[], active: string | null, onCite: (sourceId: string) => void): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  for (const match of text.matchAll(MARKER)) {
    const start = match.index ?? 0
    out.push(text.slice(last, start).replace(/\s+$/, ''))
    last = start + match[0].length
    for (const id of match[1].split(/[,،]/).map((item) => item.trim())) {
      const citation = citations.find((item) => item.id === id)
      if (!citation) continue
      const page = pageLabel(citation.source.page)
      const title = citation.source.title || id
      out.push(<sup key={`${start}-${id}`} className="page-mark">
        <button type="button" className={active === citation.source.id ? 'is-active' : ''} aria-pressed={active === citation.source.id}
          aria-label={page ? `صفحة ${page} من ${title}` : `مرجع ${id} من ${title}`} onClick={() => onCite(citation.source.id)}>
          {page || id}</button></sup>)
    }
  }
  out.push(text.slice(last))
  return out
}

export function MessageItem({ message, activeSourceId, selected, onCitation, onSelect, listen }: {
  message: Message; activeSourceId: string | null; selected: boolean
  onCitation: (messageId: string, sourceId: string) => void; onSelect: (messageId: string) => void
  listen?: ListenControl
}) {
  const assistant = message.role === 'assistant'
  const [showAll, setShowAll] = useState(false)
  const citationListId = useId()
  const expanded = showAll || (selected && activeSourceId !== null && activeSourceId !== message.citations[0]?.source.id)
  // The public agent formatter appends cited passages to its final answer.
  // Keep that exact text available in a disclosure, beside the structured citations.
  const sourceSeparator = '\n\nالمصادر:\n'
  const sourceStart = assistant && message.citations.length ? message.content.indexOf(sourceSeparator) : -1
  const answerText = sourceStart > 0 ? message.content.slice(0, sourceStart) : message.content
  const sourceText = sourceStart > 0 ? message.content.slice(sourceStart + sourceSeparator.length) : ''
  return (
    <article className={`message-row ${assistant ? 'assistant-row' : 'user-row'}`} aria-label={assistant ? 'إجابة ناطق' : 'سؤالك'}>
      <div className={`avatar ${assistant ? 'assistant-avatar' : 'user-avatar'}`} aria-hidden="true">{assistant ? <Brand compact /> : <Icon name="user" />}</div>
      <div className="message-content">
        <div className={`message-bubble ${assistant ? 'assistant-bubble' : 'user-bubble'}`}>
          {assistant && <div className="answer-label"><span className="answer-brand">ناطق</span><span className={message.isDemo ? 'demo-answer-label' : 'answer-status'} data-answer-status={message.status}>{message.isDemo ? 'إجابة تجريبية' : statusLabels[message.status ?? ''] ?? 'استجابة من الكتاب'}</span></div>}
          {message.via === 'voice' && <span className="via-voice"><Icon name="mic" />{assistant ? 'رد صوتي' : 'سؤال صوتي'}</span>}
          <p className="answer-text" dir="auto">{assistant && !message.isDemo && message.citations.length
            ? withPageMarks(answerText, message.citations, selected ? activeSourceId : null, (sourceId) => onCitation(message.id, sourceId))
            : answerText}</p>
          {assistant && listen && answerText.trim() && <div className="listen-row">
            <button className={`listen-button ${listen.phase}`} aria-pressed={listen.phase === 'playing'}
              aria-label={listen.phase === 'loading' ? 'إلغاء تجهيز الصوت' : listenLabels[listen.phase]}
              onClick={() => listen.onToggle(answerText)}>
              <Icon name={listen.phase === 'playing' ? 'stop' : 'speaker'} /><span>{listenLabels[listen.phase]}</span>
            </button>
            {listen.error && <span className="listen-error" role="alert">{listen.error}</span>}
          </div>}
          {sourceText && <details className="answer-source-text"><summary>النصوص المرفقة بالإجابة</summary><p dir="auto">{sourceText}</p></details>}
          {message.citations.length > 0 && <div className="citations">
            <div className="citations-heading"><span><Icon name="book" />المراجع:</span>{message.citations.length > 1 && <button className="text-button" aria-expanded={expanded} aria-controls={citationListId} onClick={() => { setShowAll(!expanded); onSelect(message.id) }}>{expanded ? 'عرض أقل' : 'عرض الكل'} <span>({message.citations.length})</span></button>}</div>
            {message.citations.slice(0, 1).map(({ id, source }) => (
              <button key={id} className={`citation ${selected && activeSourceId === source.id ? 'is-active' : ''}`} onClick={() => onCitation(message.id, source.id)} aria-label={`عرض المرجع${source.isDemo ? ' التجريبي' : ''} ${source.title || id}${source.page != null ? `، صفحة ${source.page}` : ''}`}>
                <span>{!source.isDemo && <bdi className="citation-reference">{id}</bdi>}{source.title || id}{source.page != null && source.page !== '' && <span className="citation-detail"> · ص {source.page}</span>}</span><Icon name="external" />
              </button>
            ))}
            <div id={citationListId} hidden={!expanded}>
              {message.citations.slice(1).map(({ id, source }) => (
                <button key={id} className={`citation ${selected && activeSourceId === source.id ? 'is-active' : ''}`} onClick={() => onCitation(message.id, source.id)} aria-label={`عرض المرجع${source.isDemo ? ' التجريبي' : ''} ${source.title || id}${source.page != null ? `، صفحة ${source.page}` : ''}`}>
                  <span>{!source.isDemo && <bdi className="citation-reference">{id}</bdi>}{source.title || id}{source.page != null && source.page !== '' && <span className="citation-detail"> · ص {source.page}</span>}</span><Icon name="external" />
                </button>
              ))}
            </div>
          </div>}
        </div>
        <time dateTime={message.createdAt}>{timeFormat.format(new Date(message.createdAt))}</time>
      </div>
    </article>
  )
}
