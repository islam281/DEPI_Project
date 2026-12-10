import { test, expect, type Page, type Route } from '@playwright/test'

const books = [{ book_id: 'book_a', title: 'كتاب الاختبار الأول', is_default: true },
  { book_id: 'book_b', title: 'كتاب الاختبار الثاني', is_default: false }]
type Payload = { question: string; book_id: string; session_id: string }

function responseFor(request: Payload, status = 'answered') {
  const cited = ['answered', 'partial_answer'].includes(status)
  const sources = [9, 27].map((page, index) => ({ reference: `E${index + 1}`, title: `مصدر اختبار ${index + 1}`,
    page_number: page, book_id: request.book_id, document_id: request.book_id,
    file_name: 'book.pdf', excerpt: `مقتطف فعلي ضمن استجابة الاختبار ${index + 1}`, content: 'نص دليل الاختبار' }))
  return { book_id: request.book_id, book_title: 'كتاب الاختبار', question: request.question,
    session_id: request.session_id, sessionId: request.session_id, status, next_request_after: 0,
    answer: 'إجابة اختبار من الخادم.', answer_with_sources: 'إجابة اختبار من الخادم.',
    citations: cited ? ['E1', 'E2'] : [], sources: cited ? sources : [], cited_sources: cited ? sources : [],
    checks: { structural: true, semantic: true, quality: status === 'answered' },
    message: { id: crypto.randomUUID(), role: 'assistant', content: 'إجابة اختبار من الخادم.',
      createdAt: new Date().toISOString(), isDemo: false,
      citations: cited ? sources.map((source, index) => ({ id: source.reference, source: {
        id: `source-${index + 1}`, title: source.title, page: source.page_number as number | string | null,
        author: null, isDemo: false, book_id: request.book_id, reference_id: source.reference,
        excerpt: source.excerpt, content: source.content, file_name: source.file_name,
      } })) : [],
    },
  }
}

async function installBooks(page: Page) {
  await page.route('**/api/books', (route) => route.fulfill({ json: books }))
}
async function start(page: Page) {
  await page.goto('/')
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('book_a')
}
async function send(page: Page, question = 'سؤال عربي') {
  await page.getByRole('textbox').fill(question)
  await page.getByRole('textbox').press('Enter')
}
async function newChat(page: Page) {
  if (await page.getByRole('button', { name: 'فتح القائمة' }).isVisible()) await page.getByRole('button', { name: 'فتح القائمة' }).click()
  await page.getByRole('button', { name: 'محادثة جديدة', exact: true }).click()
}
async function fulfill(route: Route) { await route.fulfill({ json: responseFor(route.request().postDataJSON() as Payload) }) }

test.beforeEach(async ({ page }) => { await installBooks(page) })

test('production starts empty, loads registered books once, and never sends an automatic chat', async ({ page }) => {
  const requests: string[] = []
  page.on('request', (request) => { if (request.url().includes('/api/')) requests.push(new URL(request.url()).pathname) })
  await start(page)
  await expect(page.locator('[data-chat-mode]')).toHaveAttribute('data-chat-mode', 'live')
  await expect(page.getByRole('article')).toHaveCount(0)
  await expect(page.locator('.source-card')).toHaveCount(0)
  expect(requests).toEqual(['/api/books'])
  await expect(page.locator('.demo-answer-label')).toHaveCount(0)
})

test('actual HTTP schema is rendered with loading, citations, excerpts, and no duplicate submission', async ({ page }, testInfo) => {
  const requests: Payload[] = []
  await page.route('**/api/chat', async (route) => {
    requests.push(route.request().postDataJSON() as Payload)
    await new Promise((resolve) => setTimeout(resolve, 200))
    await fulfill(route)
  })
  await start(page)
  await send(page)
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('status')).toBeVisible()
  await expect(page.getByRole('button', { name: 'جارٍ إعداد الإجابة' })).toBeDisabled()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toContainText('إجابة اختبار من الخادم.')
  expect(requests).toHaveLength(1)
  expect(requests[0].book_id).toBe('book_a')
  await expect(page.locator('.source-card')).toHaveCount(2)
  await page.getByRole('button', { name: 'عرض الكل' }).click()
  await page.getByRole('button', { name: 'عرض المرجع مصدر اختبار 2، صفحة 27' }).click()
  await expect(page.locator('[data-source-id="source-2"]')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('[data-source-id="source-2"]')).toBeFocused()
  await page.locator('.source-evidence summary').click()
  await expect(page.locator('.source-evidence')).toContainText('استجابة الاختبار 2')
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.screenshot({ path: `qa/integration-${testInfo.project.name}-fixture.png`, fullPage: true })
})

test('session survives follow-up and reload; new chat and book switches create isolated sessions', async ({ page }) => {
  await page.clock.install()
  const requests: Payload[] = []
  await page.route('**/api/chat', async (route) => { requests.push(route.request().postDataJSON()); await fulfill(route) })
  await start(page)
  await send(page, 'أول سؤال')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await page.clock.runFor(15100)
  await send(page, 'سؤال متابعة')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  expect(requests[1].session_id).toBe(requests[0].session_id)
  await page.reload()
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('book_a')
  await send(page, 'بعد إعادة التحميل')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  expect(requests[2].session_id).toBe(requests[0].session_id)
  await newChat(page)
  await page.clock.runFor(15100)
  await send(page, 'محادثة جديدة')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  expect(requests[3].session_id).not.toBe(requests[0].session_id)
  await page.getByLabel('الكتاب', { exact: true }).selectOption('book_b')
  await expect(page.getByRole('article')).toHaveCount(0)
  await expect(page.locator('.source-card')).toHaveCount(0)
  await page.clock.runFor(15100)
  await send(page, 'كتاب آخر')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  expect(requests[4].book_id).toBe('book_b')
  expect(requests[4].session_id).not.toBe(requests[3].session_id)
})

for (const status of ['partial_answer', 'insufficient_evidence', 'grounding_failed', 'out_of_scope']) {
  test(`domain status ${status} remains a normal answer`, async ({ page }) => {
    await page.route('**/api/chat', (route) => route.fulfill({ json: responseFor(route.request().postDataJSON(), status) }))
    await start(page)
    await send(page)
    await expect(page.locator('[data-answer-status]')).toHaveAttribute('data-answer-status', status)
    await expect(page.getByRole('alert')).toHaveCount(0)
    await expect(page.locator('.source-card')).toHaveCount(status === 'partial_answer' ? 2 : 0)
  })
}

for (const [code, status] of [['provider_rate_limited', 429], ['rate_limited', 429], ['unknown_book', 404],
  ['session_expired', 410], ['agent_busy', 503], ['agent_unavailable', 503], ['agent_timeout', 504], ['internal_error', 500]] as const) {
  test(`technical failure ${code} never becomes a fabricated answer`, async ({ page }) => {
    let requests = 0
    await page.route('**/api/chat', (route) => { requests++; return route.fulfill({ status, json: { error: { code, message: 'SECRET_INTERNAL_TRACE' } } }) })
    await start(page)
    await send(page)
    await expect(page.locator(`[data-error-code="${code}"]`)).toBeVisible()
    await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(0)
    await expect(page.locator('.source-card')).toHaveCount(0)
    await expect(page.getByRole('alert')).not.toContainText('SECRET')
    expect(requests).toBe(1)
    if (code === 'provider_rate_limited') {
      await newChat(page)
      await page.getByRole('textbox').fill('لا تعاود الاتصال')
      await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeDisabled()
      expect(requests).toBe(1)
    }
  })
}

test('offline network and malformed JSON do not fall back to demo data', async ({ page }) => {
  await page.clock.install()
  await page.route('**/api/chat', (route) => route.abort('failed'))
  await start(page)
  await send(page)
  await expect(page.locator('[data-error-code="network_error"]')).toBeVisible()
  await expect(page.getByRole('button', { name: 'إعادة المحاولة', exact: true })).toHaveCount(0)
  await page.route('**/api/chat', (route) => route.fulfill({ contentType: 'application/json', body: '{invalid' }))
  await page.clock.runFor(15100)
  await send(page, 'رد غير صالح')
  await expect(page.locator('[data-error-code="invalid_response"]')).toBeVisible()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(0)
})

test('optional pages, metadata, duplicate references, and unsafe URLs are handled safely', async ({ page }) => {
  await page.route('**/api/chat', (route) => {
    const body = responseFor(route.request().postDataJSON())
    body.message.citations[0].source.page = null
    body.message.citations[1].source.page = '١٢–١٣'
    Object.assign(body.message.citations[0].source, { file_name: 'C:\\private\\book.pdf', url: 'javascript:alert(1)' })
    body.message.citations.push(body.message.citations[0])
    return route.fulfill({ json: body })
  })
  await start(page)
  await send(page)
  await expect(page.locator('.source-card')).toHaveCount(2)
  await expect(page.locator('.source-card').first().locator('.page-badge')).toHaveCount(0)
  await expect(page.locator('.source-card').last()).toContainText('١٢–١٣')
  await expect(page.locator('.source-document-link')).toHaveCount(0)
  await expect(page.locator('body')).not.toContainText('private')
})

test('cross-book response or mismatched citation is rejected', async ({ page }) => {
  await page.route('**/api/chat', (route) => {
    const body = responseFor(route.request().postDataJSON())
    body.message.citations[0].source.book_id = 'book_b'
    return route.fulfill({ json: body })
  })
  await start(page)
  await send(page)
  await expect(page.locator('[data-error-code="invalid_response"]')).toBeVisible()
  await expect(page.locator('.source-card')).toHaveCount(0)
})

test('cancellation on reset or switching books cannot leak a stale answer', async ({ page }) => {
  await page.clock.install()
  let firstRequest = true
  await page.route('**/api/chat', async (route) => {
    const body = responseFor(route.request().postDataJSON())
    if (firstRequest) { firstRequest = false; await new Promise((resolve) => setTimeout(resolve, 700)); body.message.content = body.answer = 'STALE_ANSWER' }
    await route.fulfill({ json: body }).catch(() => {})
  })
  await start(page)
  await send(page, 'طلب قديم')
  await expect(page.getByRole('status')).toBeVisible()
  await page.getByLabel('الكتاب', { exact: true }).selectOption('book_b')
  await page.clock.runFor(15100)
  await send(page, 'طلب جديد')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.locator('body')).not.toContainText('STALE_ANSWER')
})

test('catalog failure is visible and can recover without sending questions', async ({ page }) => {
  await page.route('**/api/books', (route) => route.abort('failed'))
  await page.goto('/')
  await expect(page.getByRole('button', { name: 'إعادة تحميل الكتب' })).toBeVisible()
  await page.getByRole('textbox').fill('مسودة محفوظة')
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeDisabled()
  await installBooks(page)
  await page.getByRole('button', { name: 'إعادة تحميل الكتب' }).click()
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('book_a')
  await expect(page.getByRole('textbox')).toHaveValue('مسودة محفوظة')
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeEnabled()
})

test('theme and mobile references still work with API-backed messages', async ({ page }, testInfo) => {
  await page.route('**/api/chat', fulfill)
  await start(page)
  await send(page)
  await expect(page.locator('.source-card')).toHaveCount(2)
  await page.getByRole('button', { name: 'تفعيل المظهر النهاري' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  if (testInfo.project.name === 'mobile') {
    await page.getByRole('button', { name: 'طي المصادر والمراجع' }).click()
    await expect(page.locator('#source-list')).not.toBeVisible()
    await page.getByRole('button', { name: 'عرض المرجع مصدر اختبار 1، صفحة 9' }).click()
    await expect(page.locator('#source-list')).toBeVisible()
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.screenshot({ path: `qa/integration-${testInfo.project.name}-light-fixture.png`, fullPage: true })
})

test('client timeout ends waiting without a retry or fabricated response', async ({ page }) => {
  await page.clock.install()
  let requests = 0
  await page.route('**/api/chat', async () => { requests++; await new Promise(() => {}) })
  await start(page)
  await send(page)
  await expect(page.getByRole('status')).toBeVisible()
  await page.clock.runFor(195100)
  await expect(page.locator('[data-error-code="request_timeout"]')).toBeVisible()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(0)
  expect(requests).toBe(1)
})

test('removing the selected catalog book clears its conversation and sources', async ({ page }) => {
  await page.route('**/api/chat', fulfill)
  await start(page)
  await send(page)
  await expect(page.locator('.source-card')).toHaveCount(2)
  await page.route('**/api/books', (route) => route.fulfill({ json: [books[1]] }))
  await page.getByRole('button', { name: 'تحديث قائمة الكتب' }).click()
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('book_b')
  await expect(page.getByRole('article')).toHaveCount(0)
  await expect(page.locator('.source-card')).toHaveCount(0)
})

test('API text is escaped and source links accept only safe public HTTPS URLs', async ({ page }) => {
  await page.route('**/api/chat', (route) => {
    const body = responseFor(route.request().postDataJSON())
    body.answer = body.message.content = '<img src=x onerror="window.apiXss=true">'
    Object.assign(body.message.citations[0].source, { url: 'https://example.org/book.pdf' })
    Object.assign(body.message.citations[1].source, { url: 'https://127.0.0.1/private.pdf' })
    return route.fulfill({ json: body })
  })
  await start(page)
  await send(page)
  await expect(page.locator('.answer-text').last()).toHaveText('<img src=x onerror="window.apiXss=true">')
  expect(await page.evaluate(() => 'apiXss' in window)).toBe(false)
  const link = page.getByRole('link', { name: 'فتح المصدر' })
  await expect(link).toHaveAttribute('href', 'https://example.org/book.pdf')
  await expect(link).toHaveAttribute('rel', 'noopener noreferrer')
  await page.locator('[data-source-id="source-2"]').click()
  await expect(page.getByRole('link', { name: 'فتح المصدر' })).toHaveCount(0)
})

test('formatted source appendix remains available without hiding the actual answer', async ({ page }) => {
  await page.route('**/api/chat', (route) => {
    const body = responseFor(route.request().postDataJSON())
    body.answer = body.message.content = 'الإجابة النهائية.\n\nالمصادر:\n[E1] نص المصدر كما أرسله الخادم.'
    return route.fulfill({ json: body })
  })
  await start(page)
  await send(page)
  await expect(page.locator('.answer-text').last()).toHaveText('الإجابة النهائية.')
  await page.locator('.answer-source-text summary').click()
  await expect(page.locator('.answer-source-text p')).toHaveText('[E1] نص المصدر كما أرسله الخادم.')
  await expect(page.locator('.citation-reference').first()).toHaveText('E1')
})

test('collapsing citations keeps the selected first source visible', async ({ page }) => {
  await page.route('**/api/chat', fulfill)
  await start(page)
  await send(page)
  await expect(page.locator('.source-card')).toHaveCount(2)
  await page.getByRole('button', { name: 'عرض الكل' }).click()
  await page.locator('.citation').nth(1).click()
  await page.getByRole('button', { name: 'عرض أقل' }).click()
  await expect(page.locator('[data-source-id="source-1"]')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('[data-source-id="source-1"]')).toBeInViewport({ ratio: .95 })
})

for (const retryAfter of [2, 25]) {
test(`minute limit waits with only the typing indicator before retrying after ${retryAfter}`, async ({ page }) => {
  await page.clock.install()
  const requests: Payload[] = []
  await page.route('**/api/chat', (route) => {
    requests.push(route.request().postDataJSON())
    if (requests.length === 1) return route.fulfill({ status: 429, headers: { 'Retry-After': String(retryAfter) },
      json: { error: { code: 'provider_rate_limited', rate_limit: { scope: 'minute' } } } })
    return fulfill(route)
  })
  await start(page)
  await send(page, 'سؤال توقّف مؤقتًا')
  const wait = retryAfter  // Only the server's Retry-After; no fixed floor.
  await expect(page.getByRole('status')).toContainText('ناطق بيجهّز الإجابة من الكتاب')
  await expect(page.getByRole('button', { name: 'تحديث قائمة الكتب' })).toBeEnabled()
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(page.locator('body')).not.toContainText(/السؤال محفوظ|الخدمة ما زالت غير متاحة|الإرسال متاح بعد|تقدر تكمل المحادثة بعد/)
  await page.getByRole('textbox').fill('متابعة يدوية')
  await expect(page.getByRole('button', { name: 'جارٍ إعداد الإجابة' })).toBeDisabled()
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('textbox')).toHaveValue('متابعة يدوية')
  expect(requests).toHaveLength(1)
  await page.clock.runFor((wait - 1) * 1000)
  await expect(page.getByRole('button', { name: 'جارٍ إعداد الإجابة' })).toBeDisabled()
  await expect(page.getByRole('alert')).toHaveCount(0)
  await page.clock.runFor(1100)
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  expect(requests).toHaveLength(2)
  expect(requests[1].question).toBe(requests[0].question)
  expect(requests[0].session_id).toBe(requests[1].session_id)
  expect(requests[0].book_id).toBe(requests[1].book_id)
  await expect(page.getByRole('article', { name: 'سؤالك' })).toHaveCount(1)
  await expect(page.getByRole('textbox')).toHaveValue('متابعة يدوية')
  await expect(page.getByRole('status')).toHaveCount(0)
  await page.clock.runFor(15100)
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeEnabled()
  expect(requests).toHaveLength(2)
})
}

for (const action of ['new_chat', 'book', 'reload', 'catalog']) {
  test(`pending automatic retry is cancelled by ${action}`, async ({ page }) => {
    await page.clock.install()
    let requests = 0
    await page.route('**/api/chat', (route) => {
      requests++
      return route.fulfill({ status: 429, headers: { 'Retry-After': '2' },
        json: { error: { code: 'provider_rate_limited', rate_limit: { scope: 'minute' } } } })
    })
    await start(page)
    await send(page)
    await expect(page.getByRole('status')).toContainText('ناطق بيجهّز الإجابة من الكتاب')
    await expect(page.getByRole('button', { name: 'تحديث قائمة الكتب' })).toBeEnabled()
    await page.clock.runFor(2100)
    await expect.poll(() => requests).toBe(2)
    await expect(page.getByRole('status')).toContainText('ناطق بيجهّز الإجابة من الكتاب')
    await expect(page.getByRole('button', { name: 'تحديث قائمة الكتب' })).toBeEnabled()
    if (action === 'new_chat') await newChat(page)
    if (action === 'book') await page.getByLabel('الكتاب', { exact: true }).selectOption('book_b')
    if (action === 'reload') {
      await page.reload()
      await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('book_a')
    }
    if (action === 'catalog') {
      await page.getByRole('button', { name: 'تحديث قائمة الكتب' }).click()
      await expect(page.getByLabel('الكتاب', { exact: true })).toBeEnabled()
    }
    await expect(page.getByRole('status')).toHaveCount(0)
    await expect(page.getByRole('alert')).toHaveCount(0)
    await page.clock.runFor(100000)
    expect(requests).toBe(2)
  })
}

test('repeated minute limits keep waiting silently until the answer arrives', async ({ page }, testInfo) => {
  await page.clock.install()
  const requests: Payload[] = []
  const waits = [2, 25, 2]
  await page.route('**/api/chat', (route) => {
    requests.push(route.request().postDataJSON())
    if (requests.length > waits.length) return fulfill(route)
    return route.fulfill({ status: 429, headers: { 'Retry-After': String(waits[requests.length - 1]) },
      json: { error: { code: 'provider_rate_limited', rate_limit: { scope: 'minute' } } } })
  })
  await start(page)
  await send(page, 'من هو عثمان بن عفان؟')
  await expect(page.getByRole('status')).toContainText('ناطق بيجهّز الإجابة من الكتاب')
  await page.getByRole('textbox').fill('مسودة السؤال التالي')
  for (let index = 0; index < waits.length; index++) {
    await expect.poll(() => requests.length).toBe(index + 1)
    await expect(page.getByRole('button', { name: 'تحديث قائمة الكتب' })).toBeEnabled()
    await expect(page.getByRole('alert')).toHaveCount(0)
    await expect(page.getByRole('status')).toHaveCount(1)
    await expect(page.getByRole('button', { name: 'جارٍ إعداد الإجابة' })).toBeDisabled()
    await expect(page.getByRole('button', { name: 'إعادة المحاولة', exact: true })).toHaveCount(0)
    await expect(page.locator('body')).not.toContainText(/السؤال محفوظ|الخدمة ما زالت غير متاحة|وصلت الخدمة لحد استخدام مؤقت|الإرسال متاح بعد/)
    await page.getByRole('textbox').press('Enter')
    const wait = waits[index]
    await page.clock.runFor((wait - 1) * 1000)
    expect(requests).toHaveLength(index + 1)
    if (index === 1) await page.screenshot({ path: `qa/silent-wait-${testInfo.project.name}.png`, fullPage: true })
    await page.clock.runFor(1100)
  }
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.getByRole('article', { name: 'سؤالك' })).toHaveCount(1)
  await expect(page.getByRole('textbox')).toHaveValue('مسودة السؤال التالي')
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(page.getByRole('status')).toHaveCount(0)
  expect(requests).toHaveLength(4)
  expect(requests.every((payload) => JSON.stringify(payload) === JSON.stringify(requests[0]))).toBe(true)
  await page.clock.runFor(100000)
  expect(requests).toHaveLength(4)
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeEnabled()
})

for (const [retryAfter, attempts] of [[2, 4], [70, 2]]) {
  test(`persistent provider quota stops silent retries within the budget with wait ${retryAfter}`, async ({ page }) => {
    await page.clock.install()
    let requests = 0
    await page.route('**/api/chat', (route) => {
      requests++
      return route.fulfill({ status: 429, headers: { 'Retry-After': String(retryAfter) },
        json: { error: { code: 'provider_rate_limited', rate_limit: { scope: 'minute' } } } })
    })
    await start(page)
    await send(page)
    for (let index = 1; index < attempts; index++) {
      await expect(page.getByRole('button', { name: 'تحديث قائمة الكتب' })).toBeEnabled()
      await expect(page.getByRole('status')).toHaveCount(1)
      await expect(page.getByRole('alert')).toHaveCount(0)
      await page.clock.runFor(retryAfter * 1000 + 100)
      await expect.poll(() => requests).toBe(index + 1)
    }
    await expect(page.locator('[data-error-code="provider_retry_exhausted"]')).toBeVisible()
    await expect(page.getByRole('status')).toHaveCount(0)
    await expect(page.getByRole('alert')).toContainText('توقفت المحاولات التلقائية')
    await expect(page.getByRole('article', { name: 'سؤالك' })).toHaveCount(1)
    await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(0)
    await page.clock.runFor(300000)
    expect(requests).toBe(attempts)
    await expect(page.getByRole('button', { name: 'إعادة المحاولة', exact: true })).toBeEnabled()
  })
}

for (const failure of ['daily', 'unknown', 'invalid_deadline', 'network']) {
  test(`silent waiting stops and reports ${failure} after a temporary quota`, async ({ page }) => {
    await page.clock.install()
    let requests = 0
    await page.route('**/api/chat', (route) => {
      requests++
      if (requests > 1 && failure === 'network') return route.abort('failed')
      return route.fulfill({ status: 429, headers: { 'Retry-After': requests > 1 && failure === 'invalid_deadline' ? 'invalid' : '2' },
        json: { error: { code: 'provider_rate_limited', rate_limit: { scope: requests === 1 || failure === 'invalid_deadline' ? 'minute' : failure } } } })
    })
    await start(page)
    await send(page)
    await expect(page.getByRole('status')).toContainText('ناطق بيجهّز الإجابة من الكتاب')
    await expect(page.getByRole('button', { name: 'تحديث قائمة الكتب' })).toBeEnabled()
    await page.clock.runFor(15100)
    await expect(page.getByRole('alert')).toBeVisible()
    if (failure === 'daily') await expect(page.getByRole('alert')).toContainText('حد الاستخدام اليومي')
    await expect(page.getByRole('status')).toHaveCount(0)
    await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(0)
    await page.clock.runFor(100000)
    expect(requests).toBe(2)
  })
}

test('minute limit without a valid deadline never schedules an automatic request', async ({ page }) => {
  await page.clock.install()
  let requests = 0
  await page.route('**/api/chat', (route) => {
    requests++
    return route.fulfill({ status: 429, headers: { 'Retry-After': 'invalid' },
      json: { error: { code: 'provider_rate_limited', rate_limit: { scope: 'minute' } } } })
  })
  await start(page)
  await send(page)
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(page.getByRole('status')).toHaveCount(0)
  await page.clock.runFor(100000)
  expect(requests).toBe(1)
  await page.getByRole('textbox').fill('سؤال آخر')
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeDisabled()
})

for (const scope of ['daily', 'unknown']) {
  test(`provider ${scope} limit stays blocked even with a short retry header`, async ({ page }) => {
    await page.clock.install()
    let requests = 0
    await page.route('**/api/chat', (route) => {
      requests++
      return route.fulfill({ status: 429, headers: { 'Retry-After': '2' },
        json: { error: { code: 'provider_rate_limited', rate_limit: { scope } } } })
    })
    await start(page)
    await send(page)
    await expect(page.getByRole('alert')).toBeVisible()
    await page.clock.runFor(100000)
    await newChat(page)
    await page.getByRole('textbox').fill('ممنوع إعادة الإرسال')
    await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeDisabled()
    expect(requests).toBe(1)
  })
}

test('successful answer allows the next question at once despite legacy refill metadata', async ({ page }) => {
  await page.clock.install()
  const requests: Payload[] = []
  await page.route('**/api/chat', (route) => {
    const payload = route.request().postDataJSON() as Payload
    requests.push(payload)
    const body = responseFor(payload)
    body.next_request_after = 60
    return route.fulfill({ json: body })
  })
  await start(page)
  await send(page, 'السؤال الأول')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.getByRole('alert')).toHaveCount(0)
  await page.getByRole('textbox').fill('السؤال الثاني')
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeEnabled()
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  expect(requests).toHaveLength(2)
  expect(requests[0].session_id).toBe(requests[1].session_id)
})

test('sending is blocked only while an answer is being prepared', async ({ page }) => {
  let release: () => void = () => {}
  let requests = 0
  await page.route('**/api/chat', async (route) => {
    requests++
    if (requests === 1) await new Promise<void>((resolve) => { release = resolve })
    return fulfill(route)
  })
  await start(page)
  await send(page, 'سؤال طويل')
  await expect(page.getByRole('status')).toBeVisible()
  await page.getByRole('textbox').fill('سؤال أثناء الانتظار')
  await expect(page.getByRole('button', { name: 'جارٍ إعداد الإجابة' })).toBeDisabled()
  await page.getByRole('textbox').press('Enter')
  expect(requests).toBe(1)
  release()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeEnabled()
  await newChat(page)
  await page.getByLabel('الكتاب', { exact: true }).selectOption('book_b')
  await send(page, 'كتاب آخر مباشرة')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  expect(requests).toBe(2)
})

test('refreshing the book list during an answer keeps the answer', async ({ page }) => {
  let release: () => void = () => {}
  let catalogLoads = 0
  await page.route('**/api/books', (route) => { catalogLoads++; return route.fulfill({ json: books }) })
  await page.route('**/api/chat', async (route) => {
    await new Promise<void>((resolve) => { release = resolve })
    return fulfill(route)
  })
  await start(page)
  await send(page, 'سؤال أثناء التحديث')
  await expect(page.getByRole('status')).toBeVisible()
  const refresh = page.getByRole('button', { name: 'تحديث قائمة الكتب' })
  await expect(refresh).toBeEnabled()
  await refresh.click()
  await expect.poll(() => catalogLoads).toBe(2)
  await expect(page.getByRole('status')).toBeVisible()
  release()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('book_a')
})

test('technical errors without a server wait allow retry at once', async ({ page }) => {
  let requests = 0
  await page.route('**/api/chat', (route) => {
    requests++
    if (requests === 1) return route.fulfill({ status: 503, json: { error: { code: 'agent_busy' } } })
    return fulfill(route)
  })
  await start(page)
  await send(page)
  await expect(page.locator('[data-error-code="agent_busy"]')).toBeVisible()
  await expect(page.getByRole('button', { name: 'إعادة المحاولة', exact: true })).toBeEnabled()
  await page.getByRole('button', { name: 'إعادة المحاولة', exact: true }).click()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  expect(requests).toBe(2)
})

test('a server Retry-After on a technical error still blocks sending for that long', async ({ page }) => {
  await page.clock.install()
  let requests = 0
  await page.route('**/api/chat', (route) => {
    requests++
    if (requests === 1) return route.fulfill({ status: 503, headers: { 'Retry-After': '5' }, json: { error: { code: 'agent_busy' } } })
    return fulfill(route)
  })
  await start(page)
  await send(page)
  await expect(page.locator('[data-error-code="agent_busy"]')).toBeVisible()
  await expect(page.getByRole('button', { name: 'إعادة المحاولة', exact: true })).toBeDisabled()
  await page.clock.runFor(5100)
  await expect(page.getByRole('button', { name: 'إعادة المحاولة', exact: true })).toBeEnabled()
  expect(requests).toBe(1)
})
