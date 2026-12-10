# ناطق (NATEQ)

ناطق مساعد عربي بيشتغل على كتاب واحد في المرة. ترفع الكتاب، وتسأل بالعربي كتابة أو بالصوت، والإجابة بتطلع من الكتاب ده بس، ومعاها الصفحة والفقرة اللي جت منها كل معلومة. ولو الكتاب مفيهوش إجابة، ناطق بيقول كده صراحة بدل ما يخمّن.

النسخة الإنجليزية: [README.md](README.md).

## ناطق إيه بالظبط

ناطق **single-agent LangGraph workflow**، مش multi-agent ومش autonomous agent:

- graph واحد بخطوات ثابتة: route ← rewrite ← retrieve ← write ← check citations ← judge ← (repair مرة واحدة) ← quality check ← answer.
- الـretrieval **إجباري** في كل سؤال عن الكتاب. الـtool call بيتبني في الكود، والموديل مايقدرش يتخطاه.
- كل output من أي موديل لازم يبقى JSON مطابق لـschema صارمة.
- موديل تاني (الـjudge) بيراجع كل معلومة قصاد الفقرات المستشهد بيها، ومعاه guards ثابتة في الكود. مسموح بـrepair مرة واحدة بس، وغير كده الإجابة بتطلع جزئية أو رفض صريح.

## المميزات

- شات بإجابات موثقة برقم الصفحة، وأسئلة على فصل معيّن من وضع القراءة
- رفع كتب من الواجهة (PDF فيه طبقة نص، أو JSON مجهز)، مع اكتشاف الفصول وشريط تقدّم
- وضع قراءة للنص الأصلي فصل بفصل
- صوت: تسأل بصوتك (speech-to-text)، وتسمع الإجابة بصوت عربي محلي، ووضع محادثة صوتية من غير إيدين
- ذاكرة طويلة المدى (المرحلة الأولى) بمفتاح شخصي: المحادثات ومكان القراءة والتفضيلات على كل أجهزتك. الذاكرة بتتحفظ بس، والـagent لسه مش بيستخدمها في الإجابات.

## المعمارية

```text
الكتاب (PDF / JSON)
  ← صفحات ← فصول (من شكل الـPDF، من غير موديل) ← parent chunks ‏2000 حرف ← child chunks ‏400 حرف
  ← Chroma (vectors من BAAI/bge-m3) + Arabic BM25
السؤال
  ← LangGraph agent: route ← rewrite ← retrieval إجباري
       الـretrieval: أعلى 20 dense + لحد 5 من BM25 ← cross-encoder ← أفضل 5 فقرات
                     ← focused parent context (‏4500 حرف كحد أقصى)
  ← writer LLM (RAGAnswer) ← فحص الـcitations ← guards + judge LLM ← repair مرة واحدة ← quality check
  ← الإجابة + المصادر
```

| الطبقة | التقنية |
| --- | --- |
| الواجهة | React 19 وTypeScript وVite |
| الـBackend | FastAPI وPydantic وUvicorn |
| الـAgent | LangGraph وLangChain |
| الـRetrieval | Chroma و`BAAI/bge-m3` وArabic BM25 (`rank-bm25`) و`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| الموديلات | OpenAI (الكتابة والتحكيم) أو Groq (`openai/gpt-oss-120b`، الافتراضي في الكود) |
| الصوت | speech-to-text من OpenAI أو Groq، وصوت tiny-voca العربي مع تشكيل CATT (محلي) |
| الذاكرة | SQLite (`data/memory/memory.sqlite`) |

## المتطلبات

- Python 3.13 (النسخة اللي اتختبرت)
- Node.js ‏20.19 أو أحدث (عشان Vite 7)
- مفتاح OpenAI و/أو مفتاح Groq
- رام كفاية لتحميل موديلات البحث والترتيب والصوت على الـCPU

## الإعداد لأول مرة

1. اعمل environment ونزّل مكتبات Python:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt -r requirements-backend.txt
   ```

2. اعمل ملف الإعدادات الخاص بيك وحط فيه المفاتيح:

   ```powershell
   Copy-Item .env.example .env
   ```

   ماترفعش `.env` على git أبدًا. المفاتيح بيقراها السيرفر بس.

3. نزّل مكتبات الواجهة:

   ```powershell
   cd frontend
   npm install
   ```

4. الموديلات:
   - `BAAI/bge-m3` والـcross-encoder بيتحملوا لوحدهم في `models/` أول مرة.
   - موديل الصوت مش بيتحمل لوحده. حط فولدر `tiny-voca-arabic-code-switching` جوه `models/` (أو حدد مكانه بـ`NATEQ_TTS_MODEL_DIR`). من غيره «اسمع الإجابة» مش هتشتغل، وباقي ناطق شغال عادي.

## الإعدادات

كل الإعدادات environment variables في `.env`، و`.env.example` فيه كل الخيارات بالشرح. أهمها:

| المتغير | وظيفته |
| --- | --- |
| `OPENAI_API_KEY` و`GROQ_API_KEY` | مفاتيح الـproviders (على السيرفر بس) |
| `NATEQ_LLM_PROVIDER` و`NATEQ_LLM_MODEL` | موديل الكتابة (routing وrewriting وgeneration). الافتراضي Groq |
| `NATEQ_JUDGE_PROVIDER` و`NATEQ_JUDGE_MODEL` | موديل منفصل للتحكيم. لو مش متحدد، موديل الكتابة بيحكم |
| `NATEQ_ESCALATION_MODEL` | موديل أقوى لإعادة المحاولة (اختياري). لو مش متحدد: مقفول |
| `NATEQ_ANSWER_CACHE` | cache للإجابات المقبولة. الافتراضي `cache/answers.sqlite`، و`0` بيقفله |
| `NATEQ_STT_PROVIDER` و`NATEQ_STT_MODEL` | تحويل الصوت لنص (الافتراضي OpenAI `gpt-transcribe`) |
| `NATEQ_TTS_DIACRITIZER_MODEL` و`NATEQ_TTS_VOICE` | موديل التشكيل والصوت في الإجابات المسموعة |
| `NATEQ_BACKEND_*` | حدود ومفاتيح الـbackend (الرفع والصوت والذاكرة وعرض الواجهة المبنية) |

الإعداد اللي قسناه وبنستخدمه:

```dotenv
NATEQ_LLM_PROVIDER=openai
NATEQ_LLM_MODEL=gpt-6.1-terra
NATEQ_JUDGE_PROVIDER=openai
NATEQ_JUDGE_MODEL=gpt-6-luna
```

## الكتب

الكتب محلية ومش على git (`data/books/`). تقدر تضيف كتاب من صفحة الرفع في الواجهة، أو من سطر الأوامر:

```powershell
python run.py --add-book "D:\Books\book.pdf" --book my_book --title "عنوان الكتاب"
python run.py --list-books
```

الـPDF لازم يبقى فيه طبقة نص (مفيش OCR). رقم الصفحة في المصادر هو رقم صفحة ملف الـPDF، وممكن يختلف عن الرقم المطبوع في الكتاب. الفهرس بيتبني مع أول سؤال وبيتعاد استخدامه بعد كده.

## التشغيل

**وقت التطوير** (اتنين terminal):

```powershell
# Terminal 1: الـbackend على http://127.0.0.1:8000
python -B -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2: الواجهة على http://127.0.0.1:5173 (بتحوّل /api لبورت 8000)
cd frontend
npm run dev
```

**بورت واحد** (للموبايل والتابلت عن طريق `tailscale serve`): ابني الواجهة بـ`npm run build`، وخلي `NATEQ_BACKEND_SERVE_FRONTEND=true`، وشغّل الـbackend بس. التفاصيل في [docs/PHONE_ACCESS_AR.md](docs/PHONE_ACCESS_AR.md). استخدم `tailscale serve` بس، **مش** `tailscale funnel`، لأن الـfunnel بيفتح ناطق ورصيد مفاتيحك لأي حد على النت.

**من سطر الأوامر:**

```powershell
python run_agentic.py --list-books
python run_agentic.py --book my_book --question "سؤالك هنا"
```

## الاختبارات

```powershell
# اختبارات الـbackend والـagent (بموديلات وهمية، من غير أي API مدفوع)
python -m pytest

# الواجهة
cd frontend
npm run typecheck
npm run lint
npx playwright install   # أول مرة بس
npm test
```

الاختبارات الأوتوماتيك بتتأكد إن الكود شغال صح، لكن مش بتقيس جودة الإجابات. جودة الإجابات بتتقاس لوحدها بالـscripts اللي في `scripts/` (زي `judge_eval.py` و`compare_generation.py`)، ودي بتكلم موديلات حقيقية وبتتكلف فلوس.

## الأمان

- مفاتيح الـAPI على السيرفر بس، عمرها ما تبقى في متغيرات `VITE_` أو في الواجهة أو الردود أو الـlogs.
- كل ميزة ليها rate limit خاص بيها، وكل request بيتفحص بشكل صارم.
- الـlogs فيها أكواد وأحجام وأوقات بس، عمرها ما تحتوي نص السؤال أو الصوت.
- مفتاح الذاكرة 100 bit عشوائي، والسيرفر بيخزن الـSHA-256 بتاعه بس.

## الحدود المعروفة

حوالي 22 ثانية لكل إجابة مكتوبة، ومفيش OCR، وworker واحد ومفيش حسابات مستخدمين، ومجموعات التقييم صغيرة. وفيه guards اتبنت من أخطاء على كتاب واحد. القائمة الكاملة في [docs/KNOWN_LIMITATIONS_AR.md](docs/KNOWN_LIMITATIONS_AR.md).

## توثيق أكتر

- [AGENTIC_USAGE_AR.md](AGENTIC_USAGE_AR.md): استخدام الـagent
- [AGENTIC_API_CONTRACT.md](AGENTIC_API_CONTRACT.md): شكل الرد بتاع الـagent
- [docs/PHONE_ACCESS_AR.md](docs/PHONE_ACCESS_AR.md): الموبايل والتابلت
- [docs/KNOWN_LIMITATIONS_AR.md](docs/KNOWN_LIMITATIONS_AR.md): الحدود المعروفة
