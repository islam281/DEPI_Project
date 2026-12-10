import { forwardRef } from 'react'
import type { SourceMetadata } from '../types'
import { Icon } from './Icon'

export const SourcesPanel = forwardRef<HTMLElement, {
  sources: SourceMetadata[]; activeId: string | null; expanded: boolean
  onToggle: () => void; onSelect: (id: string) => void; demo?: boolean; context?: string
}>(function SourcesPanel({ sources, activeId, expanded, onToggle, onSelect, demo = false, context = 'مراجع الإجابة المحددة' }, ref) {
  const active = sources.find((source) => source.id === activeId)
  return (
    <aside ref={ref} className={`sources-panel ${expanded ? 'is-expanded' : ''}`} aria-label="المصادر والمراجع">
      <div className="sources-heading">
        <h2><Icon name="book" />المصادر والمراجع</h2>
        <span className="source-count" aria-label={`${sources.length} مراجع`}>{sources.length.toLocaleString('ar-EG')}</span>
        <button className="sources-toggle icon-button" aria-label={expanded ? 'طي المصادر والمراجع' : 'توسيع المصادر والمراجع'} aria-expanded={expanded} aria-controls="source-list" onClick={onToggle}><Icon name="chevron" /></button>
      </div>
      <div id="source-list" className="sources-body">
        <div className="sources-context"><span className="status-dot" />{context}{demo && <span>تجريبية</span>}</div>
        {sources.length ? <div className="source-list">{sources.map((source) => (
          <button key={source.id} data-source-id={source.id} className={`source-card ${source.id === activeId ? 'is-active' : ''}`} aria-pressed={source.id === activeId} onClick={() => onSelect(source.id)}>
            <Icon name="file" />
            <span className="source-details"><strong>{source.title || 'مرجع'}</strong>{source.author && <span>{source.author}</span>}</span>
            {source.page !== null && source.page !== undefined && source.page !== '' && <span className="page-badge">ص {source.page}</span>}
          </button>
        ))}</div> : <div className="sources-empty"><Icon name="file" /><p>المعرفة تبدأ بسؤال</p><span>هنا تظهر مراجع الإجابة عند توفرها.</span></div>}
        {/* The cited passage of the selected source is shown open; a page link appears only when the data has one. */}
        {active && (active.excerpt || active.content) && <details key={active.id} className="source-evidence" open>
          <summary>المقطع المستشهد به{active.page != null && active.page !== '' ? ` · ص ${active.page}` : ''}</summary>
          <p dir="auto">{active.excerpt || active.content}</p></details>}
        {active?.url && <a className="source-document-link" href={active.url} target="_blank" rel="noopener noreferrer">افتح الصفحة<Icon name="external" /></a>}
        <p className="sources-disclaimer"><Icon name="info" />{demo ? 'أمثلة توضيحية؛ ليست مصادر مسترجعة من الكتب.' : 'تظهر هنا المراجع المستشهد بها في الإجابة فقط.'}</p>
      </div>
      <div className="sidebar-note"><span className="note-line" /><Icon name="book" /><p>إجابات أوضح.<br /><strong>معرفة أقرب.</strong></p><span>مساحتك للسؤال والاكتشاف</span></div>
    </aside>
  )
})
