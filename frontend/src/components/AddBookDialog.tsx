import { useEffect, useRef, useState, type FormEvent } from 'react'
import type { UploadJob, UploadLimits, UploadStage } from '../types'
import type { UploadPhase } from '../hooks/useBookUpload'
import { Icon } from './Icon'

const stageLabels: Record<UploadStage, string> = {
  uploading: 'رفع الملف', saving: 'حفظ الملف والتحقق منه', queued: 'في الانتظار', registering: 'تسجيل الكتاب',
  extracting: 'استخراج النص من الصفحات', preparing: 'تجهيز نموذج الفهرسة', indexing: 'فهرسة مقاطع الكتاب',
  finalizing: 'إضافة الكتاب للمكتبة', ready: 'الكتاب جاهز', failed: 'تعذّر التجهيز',
}
const countUnits: Partial<Record<UploadStage, string>> = { extracting: 'صفحة', indexing: 'مقطع' }

function megabytes(bytes: number) { return `${Math.round(bytes / (1024 * 1024))} ميجابايت` }

export function AddBookDialog({ open, onClose, phase, job, uploadFraction, error, limits, onStart, onCancelUpload, onClear, onOpenBook }: {
  open: boolean; onClose: () => void; phase: UploadPhase; job: UploadJob | null; uploadFraction: number
  error: string; limits: UploadLimits | null; onStart: (file: File, title: string) => void
  onCancelUpload: () => void; onClear: () => void; onOpenBook: (bookId: string) => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [title, setTitle] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [formError, setFormError] = useState('')

  useEffect(() => {
    const dialog = dialogRef.current
    if (open && !dialog?.open) dialog?.showModal()
    else if (!open && dialog?.open) dialog.close()
  }, [open])

  function submit(event: FormEvent) {
    event.preventDefault()
    const cleanTitle = title.trim().replace(/\s+/g, ' ')
    if (cleanTitle.length < 2 || cleanTitle.length > 120) { setFormError('اكتب عنوانًا للكتاب من 2 إلى 120 حرفًا.'); return }
    if (!file) { setFormError('اختر ملف الكتاب أولًا.'); return }
    if (!/\.(pdf|json)$/i.test(file.name)) { setFormError('ارفع ملف PDF أو JSON مجهّز فقط.'); return }
    if (limits?.maxBytes && file.size > limits.maxBytes) { setFormError(`حجم الملف أكبر من ${megabytes(limits.maxBytes)}.`); return }
    setFormError('')
    onStart(file, cleanTitle)
  }

  function startAnother() { setTitle(''); setFile(null); setFormError(''); onClear() }

  const showForm = phase === 'idle' || phase === 'failed'
  const stage: UploadStage = phase === 'uploading' ? 'uploading' : job?.stage ?? 'queued'
  const percent = phase === 'uploading' ? Math.round(uploadFraction * 100) : phase === 'ready' ? 100 : job?.percent ?? 0
  const unit = countUnits[stage]

  return (
    <dialog ref={dialogRef} className="about-dialog add-book-dialog" aria-labelledby="add-book-title" onCancel={onClose} onClose={onClose} onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
      <div className="about-content">
        <button className="icon-button dialog-close" aria-label="إغلاق نافذة إضافة كتاب" onClick={onClose}><Icon name="close" /></button>
        <span className="eyebrow">مكتبة ناطق</span>
        <h2 id="add-book-title">إضافة كتاب</h2>

        {showForm && <form className="add-book-form" onSubmit={submit} noValidate>
          <label htmlFor="book-title">عنوان الكتاب</label>
          <input id="book-title" value={title} maxLength={120} autoComplete="off" onChange={(event) => setTitle(event.target.value)} placeholder="مثال: سيرة ابن هشام" />
          <label htmlFor="book-file">ملف الكتاب</label>
          <input id="book-file" type="file" accept=".pdf,.json,application/pdf,application/json" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
          <p className="upload-hint">
            PDF نصي أو ملف JSON مجهّز بالصفحات
            {limits?.maxBytes ? ` · حتى ${megabytes(limits.maxBytes)}` : ''}
            {limits?.maxPages ? ` · حتى ${limits.maxPages} صفحة` : ''}.
            ملفات PDF المصوّرة (بدون نص) غير مدعومة حاليًا.
          </p>
          {limits && !limits.enabled && <p className="upload-error" role="alert"><Icon name="alert" />إضافة الكتب غير متاحة حاليًا.</p>}
          {(formError || error) && <p className="upload-error" role="alert"><Icon name="alert" />{formError || error}</p>}
          <button className="primary-button" type="submit" disabled={limits?.enabled === false}><Icon name="upload" />ابدأ الرفع</button>
        </form>}

        {!showForm && <div className="upload-progress" aria-live="polite">
          {job && <p className="upload-book-title"><Icon name="book" />{job.title}</p>}
          <div className="upload-stage"><span>{stageLabels[stage]}</span><strong>{percent}%</strong></div>
          <div className="progress-track" role="progressbar" aria-label="تقدم تجهيز الكتاب" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
            <div className={phase === 'ready' ? 'progress-fill done' : 'progress-fill'} style={{ width: `${percent}%` }} />
          </div>
          {unit && job && job.total > 0 && <p className="upload-count">{job.done} من {job.total} {unit}</p>}
          {stage === 'preparing' && <p className="upload-count">قد تأخذ هذه الخطوة وقتًا في أول مرة.</p>}
          {phase === 'uploading' && <button className="secondary-button" onClick={onCancelUpload}>إلغاء الرفع</button>}
          {phase === 'processing' && <p className="upload-hint">يمكنك إغلاق النافذة؛ سيكتمل التجهيز على الخادم وتظهر النتيجة هنا.</p>}
          {phase === 'ready' && job && <>
            <p className="upload-success"><Icon name="info" />أُضيف الكتاب للمكتبة ويمكنك سؤاله الآن.</p>
            <button className="primary-button" onClick={() => { onOpenBook(job.bookId); startAnother(); onClose() }}>اسأل هذا الكتاب<Icon name="arrow" /></button>
            <button className="secondary-button" onClick={startAnother}>إضافة كتاب آخر</button>
          </>}
        </div>}
      </div>
    </dialog>
  )
}
