# عقد ربط الوكيل

1. لم يوجد خادم `FastAPI` في ملفات المشروع الحالية. الملف القديم `else/app.py` تجربة استرجاع؛ لم يُعدّل.

2. الحزمة تصدّر مصنع واجهة اختياريًا. لا تنشئ خادمًا أو عميل نموذج عند الاستيراد:

```python
from src.agentic.api import create_router
from src.agentic.service import AgentService
```

3. المسار المقترح، ويمكن تغييره عند تركيب الواجهة:

```text
POST /api/agent/answer
```

4. جسم الطلب:

```json
{
  "question": "من هو صلاح الدين الأيوبي؟",
  "book_id": "salah_al_din",
  "session_id": "lesson-1"
}
```

5. حقول الرد الحالية محفوظة:

```text
book_id, book_title, question, session_id,
answer, answer_with_sources, status,
citations, sources, cited_sources, checks
```

6. يعرض الرد النهائي والمراجع المسموح بها فقط. التدقيق الداخلي ومرشح الإجابة وتعليمات النموذج تبقى خارج واجهة المستخدم. الإجابة الجزئية تحمل الحالة الحالية والتنبيه الجزئي، ولا تُعرض كنجاح جودة كامل.

7. حالات التشغيل الموجودة محفوظة، ومنها:

```text
answered, partial_answer, insufficient_evidence,
grounding_failed, answer_quality_failed, validation_error, quality_error,
conversational, out_of_scope
```

8. أخطاء النقل أو الإدخال تستعمل:

| الرمز | المعنى |
|---|---|
| `404` | كتاب غير مسجل |
| `422` | طلب أو جلسة غير صالحة |
| `429` | توقف عند حصة المزود دون إعادة تلقائية |
| `503` | تعذر التشغيل؛ لا تُعرض رسالة الاستثناء الداخلية |
| `504` | استثناء مهلة صريح |

9. تنشئ دورة حياة التطبيق كائن خدمة واحدًا لكل عملية وتغلقه عند الإيقاف. المثال التالي مقترح تركيب فقط؛ لم يعدّل ملف تطبيق خارجي:

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.agentic.api import create_router
from src.agentic.service import AgentService

service = AgentService()

@asynccontextmanager
async def lifespan(app):
    try:
        yield
    finally:
        service.close()

app = FastAPI(lifespan=lifespan)
app.include_router(create_router(service))
```

10. مسار الطلب متزامن ويُنفّذ في مجمع مهام الإطار. الخدمة تقفل الوصول المشترك للمدير والنماذج؛ الاختيار آمن لكنه يسلسل العمل داخل العملية. لا تضف مهلات تلغي الطلب ظاهريًا وتترك طلب المزود يعمل دون تتبع الاستهلاك.

11. مهلة مزود الشبكة تأتي من عميل النموذج المحقون أو الإعداد الأصلي؛ لا يُفترض أن مهلة البوابة تلغي الاستدلال. عند ضبط الخادم لاحقًا، اضبط مهلة الطلب والبوابة وفق زمن الاختبارات، وحدّ التوازي وطابور الانتظار. لا توجد إعادة تلقائية بعد الحصة أو حد تطبيق موزع ضمن هذه الهجرة.

12. الجلسات مؤقتة داخل العملية ومعزولة حسب الكتاب. تعدد العمال يحتاج توجيه جلسة ثابتًا أو قرار ذاكرة لاحقًا؛ لم تُضف قاعدة بيانات أو ذاكرة دائمة.

13. اختيار كتاب آخر لا يرفع حصة المزود. الخدمة توقف بقية الكتب بعد خطأ حصة؛ لا تُنشئ خدمة جديدة تلقائيًا لتجاوز ذلك.
