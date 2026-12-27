import { defineConfig, devices } from '@playwright/test'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(
  new URL('..', import.meta.url),
)

const backendCommand =
  process.platform === 'win32'
    ? '.venv\\Scripts\\python.exe run_e2e_server.py'
    : '.venv/bin/python run_e2e_server.py'

export default defineConfig({
  testDir: './e2e',

  fullyParallel: false,

  workers: 1,

  retries: 0,

  timeout: 90000,

  expect: {
    timeout: 15000,
  },

  reporter: [
    ['list'],
    ['html', { open: 'never' }],
  ],

  use: {
    baseURL: 'http://127.0.0.1:5174',

    headless: true,

    screenshot: 'only-on-failure',

    trace: 'retain-on-failure',
  },

  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
      },
    },
  ],

  webServer: [
    {
      command: backendCommand,
      cwd: root,
      url: 'http://127.0.0.1:8001/api/v1/health',
      reuseExistingServer: false,
      timeout: 120000,
    },
    {
      command: 'npm run dev -- --port 5174',
      url: 'http://127.0.0.1:5174',
      reuseExistingServer: false,
      timeout: 120000,
      env: {
        BOOKAI_API_TARGET: 'http://127.0.0.1:8001',
      },
    },
  ],
})