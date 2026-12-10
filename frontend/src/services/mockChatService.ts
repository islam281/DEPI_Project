import type { ChatRequest, ChatResponse, ChatService, Citation, Message } from '../types'

// All bibliographic metadata and page numbers below are illustrative, not retrieved evidence.
const sampleSources = [
  { id: 'demo-salah', title: 'صلاح الدين الأيوبي', author: 'نموذج مرجع تجريبي', page: 13, isDemo: true },
  { id: 'demo-life', title: 'حياة صلاح الدين', author: 'نموذج مرجع تجريبي', page: 27, isDemo: true },
  { id: 'demo-state', title: 'الدولة الأيوبية', author: 'نموذج مرجع تجريبي', page: 41, isDemo: true },
]

const citations: Citation[] = sampleSources.map((source) => ({ id: `cite-${source.id}`, source }))

export const suggestedQuestions = [
  'أين ولد صلاح الدين الأيوبي؟',
  'ماذا تعرف عن الدولة الأيوبية؟',
  'كيف أستخدم ناطق؟',
]

const sampleAnswer = 'وُلد صلاح الدين الأيوبي في مدينة تكريت سنة 532 هـ (1138 م)، وهي مدينة تقع على نهر دجلة في شمال العراق حاليًا.'

export function createDemoConversation(): Message[] {
  const createdAt = new Date().toISOString()
  return [
    { id: 'welcome-question', role: 'user', content: suggestedQuestions[0], createdAt, citations: [] },
    { id: 'welcome-answer', role: 'assistant', content: sampleAnswer, createdAt, citations, isDemo: true },
  ]
}

function wait(signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer)
      reject(new DOMException('Request cancelled', 'AbortError'))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', abort)
      resolve()
    }, 950)
    if (signal?.aborted) abort()
    else signal?.addEventListener('abort', abort, { once: true })
  })
}

export const mockChatService: ChatService = {
  async listBooks() {
    return [{ id: 'demo-history', title: 'كتاب تاريخ — بيانات تجريبية', isDefault: true },
      { id: 'demo-second', title: 'كتاب آخر — بيانات تجريبية', isDefault: false }]
  },
  async sendMessage(request: ChatRequest, signal?: AbortSignal): Promise<ChatResponse> {
    await wait(signal)
    const question = request.question.trim()
    if (!question) throw new Error('Empty question')
    // Explicit demo controls make error and no-source states reproducible without a server.
    if (question === 'اختبار الخطأ') throw new Error('Simulated demo failure')

    const historical = /صلاح|تكريت|الأيوب|الايوبي|أيوبي/.test(question)
    const help = /استخدم|أستخدم|ناطق|مرحبا|مرحبًا|السلام/.test(question)
    let content = 'هذه نسخة توضيحية، ولا أبحث في الكتب حاليًا. جرّب السؤال «أين ولد صلاح الدين الأيوبي؟» لمشاهدة مثال على إجابة ومراجع تفاعلية.'
    if (historical) {
      content = /دولة|الدولة/.test(question)
        ? 'أسّس صلاح الدين الدولة الأيوبية في القرن السادس الهجري، وامتد حكمها إلى مصر والشام. هذا نص توضيحي لعرض شكل الإجابة؛ المراجع المرفقة أمثلة وليست أدلة مسترجعة.'
        : sampleAnswer
    } else if (help) {
      content = 'أهلًا بك في ناطق. اكتب سؤالك في الأسفل واضغط إرسال. يمكنك اختيار أي مرجع أسفل الإجابة لإبرازه في قائمة المصادر، والتبديل بين المظهر الليلي والنهاري. كل الردود هنا أمثلة تجريبية محفوظة مسبقًا.'
    }

    return {
      sessionId: request.sessionId,
      status: historical || help ? 'answered' : 'insufficient_evidence',
      message: {
        id: crypto.randomUUID(), role: 'assistant', content,
        createdAt: new Date().toISOString(),
        citations: historical ? citations : [], isDemo: true,
      },
    }
  },
}
