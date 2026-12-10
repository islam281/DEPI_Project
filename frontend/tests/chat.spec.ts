import { test, expect, type Page } from '@playwright/test'

async function newChat(page: Page) {
  const menu = page.getByRole('button', { name: 'فتح القائمة' })
  if (await menu.isVisible()) await menu.click()
  await page.getByRole('button', { name: 'محادثة جديدة', exact: true }).click()
}

async function openAbout(page: Page) {
  const menu = page.getByRole('button', { name: 'فتح القائمة' })
  if (await menu.isVisible()) await menu.click()
  await page.getByRole('button', { name: 'عن المنصة', exact: true }).click()
}

async function expectNoOverflow(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  const composer = page.getByRole('textbox', { name: 'اكتب سؤالك هنا' })
  await expect(composer).toBeInViewport()
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeInViewport()
}

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await page.evaluate(() => document.fonts.ready)
})

test('reference layout, local assets, RTL, and dark screenshot', async ({ page }, testInfo) => {
  await expect(page).toHaveTitle(/NATEQ/)
  await expect(page.locator('html')).toHaveAttribute('dir', 'rtl')
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toContainText('مدينة تكريت')
  await expect(page.locator('.source-card')).toHaveCount(3)
  await expect(page.locator('.demo-answer-label')).toHaveText('إجابة تجريبية')
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeDisabled()
  await expect(page.getByRole('article', { name: 'سؤالك' })).toBeInViewport({ ratio: 1 })
  await expectNoOverflow(page)
  const sidebar = await page.locator('.sources-panel').boundingBox()
  const history = await page.locator('.chat-history').boundingBox()
  expect(sidebar).not.toBeNull()
  expect(history).not.toBeNull()
  if (testInfo.project.name === 'mobile') expect(sidebar!.y).toBeGreaterThan(history!.y)
  else expect(sidebar!.x).toBeLessThan(history!.x)
  await page.screenshot({ path: `qa/${testInfo.project.name}-dark.png`, fullPage: true })
})

test('theme changes every panel and persists across reload', async ({ page }, testInfo) => {
  await page.getByRole('button', { name: 'تفعيل المظهر النهاري' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await expect(page.getByRole('button', { name: 'تفعيل المظهر الليلي' })).toHaveAttribute('aria-pressed', 'true')
  await expectNoOverflow(page)
  await page.screenshot({ path: `qa/${testInfo.project.name}-light.png`, fullPage: true })
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await page.getByRole('button', { name: 'تفعيل المظهر الليلي' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
})

test('composer rejects whitespace, sends with Enter, and announces loading', async ({ page }) => {
  const input = page.getByRole('textbox')
  await input.fill('   ')
  await expect(page.getByRole('button', { name: 'إرسال السؤال' })).toBeDisabled()
  await input.fill('أين ولد صلاح الدين؟')
  await input.press('Enter')
  await expect(input).toHaveValue('')
  await expect(page.getByRole('status')).toContainText('بيجهّز الإجابة')
  await expect(page.getByRole('button', { name: 'جارٍ إعداد الإجابة' })).toBeDisabled()
  await expect(page.getByRole('article', { name: 'سؤالك' }).last()).toContainText('أين ولد صلاح الدين؟')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  await expect(page.getByRole('status')).toHaveCount(0)
  await expect(page.locator('.source-card')).toHaveCount(3)
  await expect(input).toBeFocused()
})

test('Shift+Enter preserves a newline and input is plain text', async ({ page }) => {
  const input = page.getByRole('textbox')
  await input.fill('مرحبًا')
  await input.press('Shift+Enter')
  await input.press('End')
  await input.pressSequentially('<script>window.xss=true</script>')
  await expect(page.getByRole('article', { name: 'سؤالك' })).toHaveCount(1)
  expect(await input.inputValue()).toContain('\n')
  await page.getByRole('button', { name: 'إرسال السؤال' }).click()
  await expect(page.getByRole('article', { name: 'سؤالك' }).last()).toContainText('<script>')
  expect(await page.evaluate(() => 'xss' in window)).toBe(false)
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
})

test('citations select and highlight their matching source without duplicates', async ({ page }) => {
  await page.getByRole('button', { name: 'عرض الكل' }).click()
  await page.getByRole('button', { name: 'عرض المرجع التجريبي حياة صلاح الدين، صفحة 27' }).click()
  const life = page.locator('[data-source-id="demo-life"]')
  await expect(life).toHaveAttribute('aria-pressed', 'true')
  await expect(life).toBeFocused()
  await expect(page.locator('.source-card[aria-pressed="true"]')).toHaveCount(1)
  await expect(page.locator('.citation.is-active')).toContainText('حياة صلاح الدين')
  await page.locator('[data-source-id="demo-state"]').click()
  await expect(page.locator('.citation.is-active')).toContainText('الدولة الأيوبية')
  await expect(page.locator('.source-card')).toHaveCount(3)
})

test('sources follow the answer and previous references remain selectable', async ({ page }) => {
  await page.getByRole('textbox').fill('كيف أستخدم ناطق؟')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  await expect(page.locator('.source-card')).toHaveCount(0)
  await page.getByRole('button', { name: 'عرض الكل' }).click()
  await expect(page.locator('.source-card')).toHaveCount(3)
})

test('new conversation clears state and suggested question works', async ({ page }) => {
  await newChat(page)
  await expect(page.getByRole('heading', { name: 'كل معرفة تبدأ بسؤال.' })).toBeVisible()
  await expect(page.getByRole('article')).toHaveCount(0)
  await expect(page.locator('.source-card')).toHaveCount(0)
  await expect(page.getByRole('textbox')).toBeFocused()
  await page.getByRole('button', { name: 'أين ولد صلاح الدين الأيوبي؟', exact: true }).click()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.locator('.source-card')).toHaveCount(3)
})

test('error is recoverable and retry does not duplicate the question', async ({ page }) => {
  await page.getByRole('textbox').fill('اختبار الخطأ')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('alert')).toContainText('تعذّر إعداد الإجابة')
  await page.getByRole('button', { name: 'إعادة المحاولة' }).click()
  await expect(page.getByRole('status')).toBeVisible()
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(page.getByRole('article', { name: 'سؤالك' })).toHaveCount(2)
  await page.getByRole('textbox').fill('أين ولد صلاح الدين؟')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('new conversation cancels a pending response without leaking it into the next session', async ({ page }) => {
  await page.getByRole('textbox').fill('صلاح الدين')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('status')).toBeVisible()
  await newChat(page)
  await page.getByRole('button', { name: 'كيف أستخدم ناطق؟', exact: true }).click()
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(1)
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toContainText('أهلًا بك')
  await expect(page.locator('.source-card')).toHaveCount(0)
  await expect(page.getByRole('article', { name: 'سؤالك' })).toHaveCount(1)
})

test('about navigation opens an accessible modal and Escape closes it', async ({ page }) => {
  await openAbout(page)
  await expect(page.getByRole('dialog')).toBeVisible()
  await expect(page.getByRole('dialog')).toContainText('الردود محفوظة مسبقًا')
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).not.toBeVisible()
})

test('long Arabic and English messages do not cause horizontal overflow', async ({ page }) => {
  await page.getByRole('textbox').fill(`سؤال طويل ${'NATEQ'.repeat(250)}`)
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  await expectNoOverflow(page)
  const log = page.getByRole('log')
  expect(await log.evaluate((node) => node.scrollWidth <= node.clientWidth)).toBe(true)
})

test('mobile sources collapse and expand; citations reopen them', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'mobile', 'Mobile-specific interaction')
  await page.getByRole('button', { name: 'عرض الكل' }).click()
  const toggle = page.getByRole('button', { name: 'طي المصادر والمراجع' })
  await toggle.click()
  await expect(page.locator('#source-list')).not.toBeVisible()
  await page.getByRole('button', { name: 'عرض المرجع التجريبي حياة صلاح الدين، صفحة 27' }).click()
  await expect(page.locator('#source-list')).toBeVisible()
  await expect(page.locator('[data-source-id="demo-life"]')).toHaveAttribute('aria-pressed', 'true')
  await expectNoOverflow(page)
})

test('mobile menu supports Escape and outside click', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'mobile', 'Mobile-specific interaction')
  await page.getByRole('button', { name: 'فتح القائمة' }).click()
  await expect(page.getByRole('navigation', { name: 'القائمة الرئيسية' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button', { name: 'فتح القائمة' })).toBeFocused()
  await page.getByRole('button', { name: 'فتح القائمة' }).click()
  await page.getByRole('textbox').click()
  await expect(page.getByRole('navigation', { name: 'القائمة الرئيسية' })).toHaveCount(0)
})

test('keyboard-sized mobile viewport keeps the composer visible', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'mobile', 'Mobile-specific interaction')
  await page.setViewportSize({ width: 390, height: 460 })
  await page.getByRole('textbox').fill('سؤال أثناء فتح لوحة المفاتيح')
  await expectNoOverflow(page)
})

test('demo never requests a backend or external service', async ({ page }) => {
  const unexpectedRequests: string[] = []
  page.on('request', (request) => {
    const url = new URL(request.url())
    if (url.origin !== 'http://127.0.0.1:4173' || /\/api\//.test(url.pathname)) unexpectedRequests.push(request.url())
  })
  await page.reload()
  await page.getByRole('textbox').fill('صلاح الدين')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByRole('article', { name: 'إجابة ناطق' })).toHaveCount(2)
  expect(unexpectedRequests).toEqual([])
})

test('text colors retain readable contrast in both themes', async ({ page }) => {
  for (const theme of ['dark', 'light']) {
    if (theme === 'light') await page.getByRole('button', { name: 'تفعيل المظهر النهاري' }).click()
    const ratios = await page.evaluate(() => {
      const rootStyle = getComputedStyle(document.documentElement)
      const luminance = (color: string) => {
        const rgb = color.trim().startsWith('#')
          ? color.trim().slice(1).match(/../g)!.map((part) => parseInt(part, 16))
          : color.match(/[\d.]+/g)!.slice(0, 3).map(Number)
        const channels = rgb.map((value) => {
          const channel = value / 255
          return channel <= .04045 ? channel / 12.92 : ((channel + .055) / 1.055) ** 2.4
        })
        return channels[0] * .2126 + channels[1] * .7152 + channels[2] * .0722
      }
      const contrast = (foreground: string, background: string) => {
        const a = luminance(foreground), b = luminance(background)
        return (Math.max(a, b) + .05) / (Math.min(a, b) + .05)
      }
      const pairs = [
        ['--text', '--card-highlight'], ['--muted', '--card'],
        ['--faint', '--bg'], ['--accent-ink', '--card-highlight'],
      ]
      const results = pairs.map(([text, bg]) => ({
        label: `${text} on ${bg}`,
        ratio: contrast(rootStyle.getPropertyValue(text), rootStyle.getPropertyValue(bg)),
      }))
      const bubble = getComputedStyle(document.querySelector('.user-bubble')!)
      for (const background of bubble.backgroundImage.match(/rgb\([^)]+\)/g) ?? []) {
        results.push({ label: `User text on ${background}`, ratio: contrast(bubble.color, background) })
      }
      return results
    })
    for (const result of ratios) expect(result.ratio, `${theme}: ${result.label}`).toBeGreaterThanOrEqual(4.5)
  }
})
