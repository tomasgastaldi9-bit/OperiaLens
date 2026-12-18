import { defineConfig } from '@playwright/test';

process.env.OPERIA_API_TOKEN ??= 'synthetic-only-e2e-backend-token';
process.env.OPERIA_WEB_PASSWORD ??= 'synthetic-only-e2e-web-password';
process.env.OPERIA_WEB_USER ??= 'reviewer';
const api = 'http://127.0.0.1:3100';
const web = 'http://127.0.0.1:3101';

export default defineConfig({
  testDir: './tests', workers: 1, timeout: 60000,
  use: {
    baseURL: web,
    httpCredentials: {username: process.env.OPERIA_WEB_USER, password: process.env.OPERIA_WEB_PASSWORD},
    launchOptions: {executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE},
    viewport: {width: 1440, height: 980},
  },
  webServer: [
    {command: (process.env.OPERIA_TEST_PYTHON ?? '.venv/bin/python') +
      ' -m uvicorn operia.serving.api:app --host 127.0.0.1 --port 3100 --no-access-log',
      cwd: '..', url: api + '/ready', env: {
        OPERIA_WORKERS: '1', OPERIA_REVIEW_NUMBER_LABEL: '1', OPERIA_REVIEW_NUMBER_HEADER: '1',
      }, timeout: 30000},
    {command: 'PORT=3101 HOSTNAME=127.0.0.1 node .next/standalone/server.js', url: web, timeout: 30000,
      env: {OPERIA_API_URL: api, NEXT_TELEMETRY_DISABLED: '1'}},
    {command: 'PORT=3102 HOSTNAME=127.0.0.1 node .next/standalone/server.js', url: 'http://127.0.0.1:3102', timeout: 30000,
      env: {OPERIA_API_URL: 'http://127.0.0.1:3199', NEXT_TELEMETRY_DISABLED: '1'}},
  ],
});
