import { defineConfig } from '@playwright/test';

const server = process.env.CDP_TEST_URL ?? 'http://127.0.0.1:5173';
export default defineConfig({
  testDir: 'tests/browser',
  outputDir: '../output/frontend-v2/playwright',
  timeout: 60000,
  workers: 1,
  use: {
    baseURL: server,
    viewport: { width: 1440, height: 1000 },
    launchOptions: { executablePath: process.env.CDP_CHROMIUM_PATH },
    screenshot: 'only-on-failure',
  },
  webServer: process.env.CDP_TEST_URL ? undefined : {
    command: 'npm run dev', url: server + '/ui-v2/', reuseExistingServer: true, timeout: 30000,
  },
});
