import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests/integration', workers: 1, timeout: 30000,
  expect: { timeout: 7000 },
  reporter: [['list'], ['json', { outputFile: process.env.NATEQ_TEST_REPORT || '../docs/integration/frontend-results.json' }]],
  use: { baseURL: 'http://127.0.0.1:4174', browserName: 'chromium', channel: 'msedge', locale: 'ar-EG',
    reducedMotion: 'reduce', trace: 'retain-on-failure', screenshot: 'only-on-failure' },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } },
  ],
  webServer: { command: 'npm run preview -- --configLoader native --port 4174 --strictPort', url: 'http://127.0.0.1:4174', reuseExistingServer: false },
})
