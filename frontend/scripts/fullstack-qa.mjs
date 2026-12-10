// Actual browser -> Vite proxy -> Uvicorn -> injected test or actual AgentService.
import { spawn } from 'node:child_process'
import { readFile, writeFile, mkdir, rm } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'node:net'
import { chromium, expect } from '@playwright/test'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const frontend = path.join(root, 'frontend')
const live = process.env.NATEQ_INTEGRATION_LIVE === '1'
const mode = live ? 'live' : 'http-fixture'
const frontendPort = Number(process.env.NATEQ_QA_FRONTEND_PORT || 5175)
const frontendOrigin = `http://127.0.0.1:${frontendPort}`
const results = path.join(root, 'docs/integration')
const screenshotDir = path.join(results, 'screenshots')
await mkdir(screenshotDir, { recursive: true })
const report = { mode, outcome: 'running', answers: [], consoleErrors: [], networkErrorVerified: false, screenshots: [] }
const responseRecords = []
const owned = []
let browser

function launch(executable, args, cwd, env) {
  const child = spawn(executable, args, { cwd, env: { ...process.env, ...env }, stdio: 'ignore', windowsHide: true })
  child.on('error', () => {})
  owned.push(child)
  return child
}

async function ready(url, child) {
  const until = Date.now() + 45000
  while (Date.now() < until) {
    if (child.exitCode !== null || child.killed) throw new Error('Owned QA server exited before readiness')
    try { if ((await fetch(url, { signal: AbortSignal.timeout(1000) })).ok) return } catch { /* bounded startup wait */ }
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
  throw new Error('QA server readiness timed out')
}

try {
  for (const port of [8011, frontendPort]) {
    await new Promise((resolve, reject) => {
      const probe = createServer()
      probe.once('error', () => reject(new Error(`QA port ${port} is already in use; no existing server was stopped`)))
      probe.listen(port, '127.0.0.1', () => probe.close(resolve))
    })
  }
  const backend = launch(process.env.NATEQ_PYTHON || 'python', ['-B', '-m', 'uvicorn', 'integration_http_app:create_integration_app',
    '--factory', '--app-dir', path.join(root, 'tests/backend'), '--host', '127.0.0.1', '--port', '8011',
    '--no-proxy-headers', '--no-access-log', '--log-level', 'critical'], root,
  { PYTHONDONTWRITEBYTECODE: '1', PYTHONIOENCODING: 'utf-8', NATEQ_INTEGRATION_LIVE: live ? '1' : '0',
    NATEQ_GROQ_PRIOR_TOKENS: process.env.NATEQ_GROQ_PRIOR_TOKENS || '6832', OMP_NUM_THREADS: '2', MKL_NUM_THREADS: '2',
    LANGSMITH_TRACING: 'false', LANGCHAIN_TRACING_V2: 'false' })
  await ready('http://127.0.0.1:8011/api/health', backend)
  const web = launch(process.execPath, [path.join(frontend, 'node_modules/vite/bin/vite.js'),
    '--host', '127.0.0.1', '--port', String(frontendPort), '--strictPort', '--configLoader', 'native'], frontend,
  { VITE_CHAT_MODE: 'live', VITE_API_BASE_URL: '/api', NATEQ_BACKEND_PROXY_TARGET: 'http://127.0.0.1:8011' })
  await ready(frontendOrigin, web)
  browser = await chromium.launch({ channel: 'msedge', headless: true, args: ['--disable-gpu', '--renderer-process-limit=2'] })
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, locale: 'ar-EG', reducedMotion: 'reduce' })
  let intentionalNetworkError = false
  page.on('console', (message) => {
    if (message.type() === 'error' && !intentionalNetworkError) report.consoleErrors.push(message.text())
  })
  page.on('pageerror', (error) => report.consoleErrors.push(error.name))
  const frontendRequests = []
  page.on('request', (request) => frontendRequests.push(request.url()))
  await page.goto(frontendOrigin, { waitUntil: 'networkidle' })
  await expect(page.locator('[data-chat-mode]')).toHaveAttribute('data-chat-mode', 'live')
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue('salah_al_din', { timeout: 30000 })
  await expect(page.getByRole('article')).toHaveCount(0)
  await page.evaluate(() => document.fonts.ready)

  async function send(question) {
    const count = report.answers.length
    const responsePromise = page.waitForResponse((response) => response.url().endsWith('/api/chat') && response.request().method() === 'POST', { timeout: live ? 900000 : 10000 })
    await page.getByRole('textbox').fill(question)
    await page.getByRole('textbox').press('Enter')
    const response = await responsePromise
    const body = await response.json()
    const request = response.request().postDataJSON()
    responseRecords.push({ request, httpStatus: response.status(), response: body })
    const timing = response.request().timing()
    const backend = /app;dur=([\d.]+)/.exec(response.headers()['server-timing'] ?? '')
    report.answers.push({ question, httpStatus: response.status(), status: body.status,
      citations: body.citations ?? [], sourceCount: body.cited_sources?.length ?? 0,
      frontendRequestMs: Number(timing.responseEnd.toFixed(3)), backendProcessingMs: backend ? Number(backend[1]) : null })
    if (response.status() !== 200) throw new Error(`Chat failed with safe HTTP status ${response.status()}`)
    await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(count + 1)
    const displayed = await page.getByRole('article', { name: 'إجابة ناطق' }).last().evaluate((node) => {
      const answer = node.querySelector('.answer-text')?.textContent ?? ''
      const sources = node.querySelector('.answer-source-text p')?.textContent
      return sources === undefined || sources === null ? answer : `${answer}\n\nالمصادر:\n${sources}`
    })
    expect(displayed).toBe(body.answer)
    await expect(page.locator('.source-card')).toHaveCount(new Set(body.message.citations.map((item) => item.source.id)).size)
    return body
  }

  async function screenshot(name) {
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await expect(page.getByRole('textbox')).toBeInViewport()
    const filename = `${mode}-${name}.png`
    await page.screenshot({ path: path.join(screenshotDir, filename), fullPage: true })
    report.screenshots.push(filename)
  }

  const first = await send('أين ولد صلاح الدين الأيوبي؟')
  expect(first.message.isDemo).toBe(false)
  if (first.message.citations.length) {
    await page.locator('.citation').first().click()
    await expect(page.locator('.source-card[aria-pressed="true"]')).toHaveCount(1)
  }
  await screenshot('desktop-dark')
  await page.getByRole('button', { name: 'تفعيل المظهر النهاري' }).click()
  await screenshot('desktop-light')
  await page.getByRole('button', { name: 'تفعيل المظهر الليلي' }).click()
  await page.setViewportSize({ width: 390, height: 844 })
  if (first.message.citations.length) {
    await page.getByRole('button', { name: 'طي المصادر والمراجع' }).click()
    await expect(page.locator('#source-list')).not.toBeVisible()
    await page.locator('.citation').first().click()
    await expect(page.locator('#source-list')).toBeVisible()
  }
  await screenshot('mobile-dark')
  const followUp = await send('وفي أي سنة وُلد؟')
  const third = await send(live ? 'ما توقعات الطقس غدًا في القاهرة؟' : 'سؤال خارج نطاق الاختبار')
  const [a, b, c] = responseRecords.map((record) => record.request)
  report.sameSessionForFollowUp = a.session_id === b.session_id && b.session_id === c.session_id
  expect(report.sameSessionForFollowUp).toBe(true)
  report.multipleCitationsObserved = [first, followUp].some((body) => body.citations.length > 1)
  report.outOfScopeObserved = third.status === 'out_of_scope'
  if (live) expect(report.outOfScopeObserved).toBe(true)
  report.chatRequestsBeforeError = frontendRequests.filter((url) => url.endsWith('/api/chat')).length
  expect(report.chatRequestsBeforeError).toBe(3)
  intentionalNetworkError = true
  await page.route('**/api/chat', (route) => route.abort('failed'))
  await page.getByRole('textbox').fill('اختبار انقطاع الاتصال')
  await page.getByRole('textbox').press('Enter')
  await expect(page.locator('[data-error-code="network_error"]')).toBeVisible()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(3)
  report.networkErrorVerified = true
  report.directProviderCallsFromBrowser = frontendRequests.filter((url) => !url.startsWith(frontendOrigin)).length
  expect(report.directProviderCallsFromBrowser).toBe(0)
  expect(report.consoleErrors).toEqual([])
  report.outcome = 'passed'
} catch (error) {
  report.outcome = 'failed'
  report.failure = error instanceof Error ? error.message.slice(0, 400) : 'QA failed'
  process.exitCode = 1
} finally {
  await browser?.close()
  for (const child of owned.reverse()) {
    if (child.exitCode === null) {
      const exited = new Promise((resolve) => child.once('exit', resolve))
      child.kill()
      await Promise.race([exited, new Promise((resolve) => setTimeout(resolve, 5000))])
    }
  }
  if (live) {
    try {
      const server = JSON.parse(await readFile(path.join(results, 'live-server-results.json'), 'utf8'))
      report.usage = server.usage
      const runtimeRoot = path.resolve(root, 'tests/backend/.runtime') + path.sep
      const runtime = path.resolve(server.runtime_directory)
      if (runtime.startsWith(runtimeRoot) && /^[a-f0-9]{32}$/.test(path.basename(runtime))) await rm(runtime, { recursive: true, force: false })
    } catch { report.runtimeCleanupNeedsCheck = true }
  }
  await writeFile(path.join(results, `${mode}-browser-results.json`), JSON.stringify(report, null, 2))
  await writeFile(path.join(results, `${mode}-recorded-responses.json`), JSON.stringify(responseRecords, null, 2))
  console.log(JSON.stringify(report, null, 2))
}
