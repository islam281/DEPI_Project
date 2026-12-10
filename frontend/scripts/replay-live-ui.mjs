// Visual QA from an unchanged, previously captured real API response. No AI calls.
import { spawn } from 'node:child_process'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium, expect } from '@playwright/test'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const records = JSON.parse(await readFile(path.join(root, 'docs/integration/live-recorded-responses.json'), 'utf8'))
const first = records.find((record) => record.httpStatus === 200)
const quota = records.find((record) => record.httpStatus === 429)
if (!first) throw new Error('No recorded real response available; no network inference was attempted')
const registry = JSON.parse(await readFile(path.join(root, 'data/books.json'), 'utf8'))
const books = Object.entries(registry.books).map(([id, book]) => ({ book_id: id, title: book.title, is_default: id === registry.default_book }))
const output = path.join(root, 'docs/integration')
const screenshotDir = path.join(output, 'screenshots')
await mkdir(screenshotDir, { recursive: true })
const report = { mode: 'unchanged-recorded-real-response', outcome: 'running', newGroqCalls: 0, screenshots: [] }
const server = spawn(process.execPath, [path.join(root, 'frontend/node_modules/vite/bin/vite.js'), 'preview',
  '--host', '127.0.0.1', '--port', '4176', '--strictPort', '--configLoader', 'native'],
{ cwd: path.join(root, 'frontend'), stdio: 'ignore', windowsHide: true })
let browser
try {
  for (let attempt = 0; attempt < 60; attempt++) {
    if (server.exitCode !== null) throw new Error('Recorded-response preview failed to start')
    try { if ((await fetch('http://127.0.0.1:4176', { signal: AbortSignal.timeout(500) })).ok) break } catch { /* bounded readiness */ }
    if (attempt === 59) throw new Error('Recorded-response preview timed out')
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
  browser = await chromium.launch({ channel: 'msedge', headless: true })
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, locale: 'ar-EG', reducedMotion: 'reduce' })
  await page.addInitScript((session) => sessionStorage.setItem('nateq-guest-session', JSON.stringify(session)),
    { bookId: first.request.book_id, sessionId: first.request.session_id })
  await page.route('**/api/books', (route) => route.fulfill({ json: books }))
  await page.route('**/api/chat', (route) => route.fulfill({ json: first.response }))
  await page.goto('http://127.0.0.1:4176')
  await expect(page.getByLabel('الكتاب', { exact: true })).toHaveValue(first.request.book_id)
  await page.getByRole('textbox').fill(first.request.question)
  await page.getByRole('textbox').press('Enter')
  const article = page.getByRole('article', { name: 'إجابة ناطق' })
  await expect(article).toHaveCount(1)
  const reconstructed = await article.evaluate((node) => {
    const answer = node.querySelector('.answer-text')?.textContent ?? ''
    const appendix = node.querySelector('.answer-source-text p')?.textContent
    return appendix == null ? answer : `${answer}\n\nالمصادر:\n${appendix}`
  })
  expect(reconstructed).toBe(first.response.answer)
  report.completeReturnedTextPreserved = true
  report.citations = first.response.citations
  await expect(page.locator('.source-card')).toHaveCount(first.response.message.citations.length)
  await page.evaluate(() => document.fonts.ready)
  async function shot(name) {
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await expect(page.getByRole('textbox')).toBeInViewport()
    const filename = `recorded-real-${name}.png`
    await page.screenshot({ path: path.join(screenshotDir, filename), fullPage: true })
    report.screenshots.push(filename)
  }
  await shot('desktop-dark')
  await page.getByRole('button', { name: 'تفعيل المظهر النهاري' }).click()
  await shot('desktop-light')
  await page.getByRole('button', { name: 'تفعيل المظهر الليلي' }).click()
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('button', { name: 'طي المصادر والمراجع' }).click()
  await page.locator('.citation').first().click()
  await expect(page.locator('#source-list')).toBeVisible()
  if (first.response.citations.length > 1) {
    await page.getByRole('button', { name: 'عرض الكل' }).click()
    await page.locator('.citation').nth(1).click()
    await expect(page.locator('.source-card[aria-pressed="true"]')).toContainText(first.response.message.citations[1].source.title)
    await page.getByRole('button', { name: 'عرض أقل' }).click()
  }
  await shot('mobile-dark')
  await expect(page.getByRole('link', { name: 'فتح المصدر' })).toHaveCount(0)
  report.noInventedDocumentLinks = true
  if (quota) {
    await page.route('**/api/chat', (route) => route.fulfill({ status: 429, json: quota.response }))
    await page.getByRole('textbox').fill(quota.request.question)
    await page.getByRole('textbox').press('Enter')
    await expect(page.locator('[data-error-code="provider_rate_limited"]')).toBeVisible()
    report.recordedProviderErrorDisplayed = true
    await shot('mobile-quota-error')
  }
  report.outcome = 'passed'
} catch (error) {
  report.outcome = 'failed'
  report.failure = error instanceof Error ? error.message.slice(0, 400) : 'Recorded response QA failed'
  process.exitCode = 1
} finally {
  await browser?.close()
  server.kill()
  await writeFile(path.join(output, 'replay-ui-results.json'), JSON.stringify(report, null, 2))
  console.log(JSON.stringify(report, null, 2))
}
