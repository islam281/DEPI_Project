import { useEffect, useRef } from 'react'
import { Brand } from './Brand'
import { Icon } from './Icon'

export function AboutDialog({ open, onClose, demo = false }: { open: boolean; onClose: () => void; demo?: boolean }) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (open && !dialog?.open) dialog?.showModal()
    else if (!open && dialog?.open) dialog.close()
  }, [open])

  return (
    <dialog ref={dialogRef} className="about-dialog" aria-labelledby="about-title" onCancel={onClose} onClose={onClose} onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
      <div className="about-content">
        <button className="icon-button dialog-close" aria-label="إغلاق عن المنصة" onClick={onClose}><Icon name="close" /></button>
        <Brand />
        <span className="eyebrow">المعرفة تبدأ بسؤال</span>
        <h2 id="about-title">مساحة للحوار.<br /><span>وخطوة أقرب للمعرفة.</span></h2>
        <p>ناطق تجربة عربية للتعلّم، تجمع السؤال والإجابة والمراجع في مساحة واحدة بسيطة وواضحة.</p>
        <div className="about-demo"><Icon name="info" /><p>{demo ? 'أنت تستخدم نسخة تجريبية مستقلة. الردود محفوظة مسبقًا، وأسماء المراجع وأرقام الصفحات أمثلة توضيحية وليست نتائج بحث في كتب حقيقية.' : 'اختر كتابًا من القائمة وابدأ بسؤالك. تُعرض الإجابة النهائية ومراجعها كما يرسلها الخادم، ويمكنك تحديد أي مرجع لمراجعة بياناته والمقتطف المتاح منه.'}</p></div>
        {demo && <details className="demo-tools"><summary>تجربة حالات الواجهة</summary><p>اكتب «اختبار الخطأ» لتجربة رسالة التعذّر وإعادة المحاولة. اسأل عن أي موضوع آخر لمشاهدة إجابة بلا مراجع.</p></details>}
        <button className="primary-button" onClick={onClose}>ابدأ المحادثة<Icon name="arrow" /></button>
      </div>
    </dialog>
  )
}
