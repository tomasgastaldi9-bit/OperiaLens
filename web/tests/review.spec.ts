import { expect, test, type Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { request as httpRequest } from 'node:http';
import { mkdir } from 'node:fs/promises';
import { FIELDS, LABELS, LIMIT } from '../lib/contract';

const digital = 'public/samples/digital-invoice.pdf';
const scanned = 'public/samples/scanned-invoice.pdf';

async function screenshot(page: Page, name: string) {
  if (!process.env.OPERIA_CAPTURE_DIR) return;
  await mkdir(process.env.OPERIA_CAPTURE_DIR, {recursive: true});
  await page.screenshot({path: process.env.OPERIA_CAPTURE_DIR + '/' + name + '.png', fullPage: true});
}

async function choose(page: Page, filename: string) {
  await page.getByLabel('Invoice file').setInputFiles(filename);
  await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
}

async function checkGeometry(page: Page) {
  const preview = page.getByAltText('Original document rendered for OCR');
  const overlay = page.getByTestId('evidence');
  await expect(overlay).toBeVisible();
  const paper = await preview.boundingBox();
  const evidence = await overlay.boundingBox();
  expect(paper).not.toBeNull();
  expect(evidence).not.toBeNull();
  // In the authored fixture the total begins around (370, 350) in the OCR frame.
  expect((evidence!.x - paper!.x) / paper!.width).toBeCloseTo(370 / 760, 1);
  expect((evidence!.y - paper!.y) / paper!.height).toBeCloseTo(350 / 510, 1);
  return evidence!.width;
}

test('real digital PDF review and guarded JSON/CSV export', async ({page}) => {
  await page.goto('/review');
  await expect(page.getByText('Service ready')).toBeVisible();
  await expect(page.getByRole('button', {name: 'Extract fields'})).toBeDisabled();
  await screenshot(page, 'workspace');
  await page.getByRole('button', {name: 'Digital PDF'}).click();
  await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
  const reply = page.waitForResponse(response => response.url().endsWith('/api/extract'));
  await page.getByRole('button', {name: 'Extract fields'}).click();
  const response = await reply;
  expect(response.status()).toBe(200);
  const model = await response.json();
  expect(model.original.engine).toBe('tesseract');
  expect(response.headers()['x-request-id']).toBe(model.original.request_id);
  await expect(page.getByRole('textbox', {name: 'Total value', exact: true})).toHaveValue('27.00');
  await expect(page.getByText('No answer', {exact: true})).toBeVisible();
  const width = await checkGeometry(page);
  await screenshot(page, 'review');
  await page.getByRole('button', {name: 'Zoom in'}).click();
  expect(await checkGeometry(page)).toBeGreaterThan(width);
  await screenshot(page, 'zoom');
  await expect(page.getByRole('button', {name: 'Export JSON'})).toBeDisabled();

  const reviewed = Object.fromEntries(FIELDS.map(field => [field, {value: model.original.fields[field].value, verified: true}]));
  const unchecked = await page.request.post('/api/export', {data: {...model,
    reviewed: {...reviewed, supplier: {value: null, verified: false}}, format: 'json', confirmed: true}});
  expect(unchecked.status()).toBe(422);
  const tampered = await page.request.post('/api/export', {data: {...model,
    original: {...model.original, request_id: 'modified'}, reviewed, format: 'json', confirmed: true}});
  expect(tampered.status()).toBe(422);

  for (const field of FIELDS) await page.getByLabel('Verify ' + LABELS[field], {exact: true}).check();
  await page.getByLabel('I confirm my review of all seven fields.').check();
  await page.getByRole('textbox', {name: 'Total value', exact: true}).fill('30.00');
  await expect(page.getByLabel('Verify Total', {exact: true})).not.toBeChecked();
  await expect(page.getByRole('button', {name: 'Export JSON'})).toBeDisabled();
  await expect(page.getByTestId('evidence')).toHaveCount(0);
  await page.getByLabel('Verify Total', {exact: true}).check();
  await page.getByLabel('I confirm my review of all seven fields.').check();
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Export JSON'}).click();
  const download = await downloadPromise;
  const result = JSON.parse(await readFile(await download.path(), 'utf8'));
  expect(result.original.fields.total.value).toBe('27.00');
  expect(result.human_review.fields.total).toEqual({
    corrected: true, value: '30.00', evidence_box: null, verified: true,
  });
  expect(result.human_review.fields.supplier).toMatchObject({value: null, verified: true});
  const csvPromise = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Export CSV'}).click();
  const csv = await csvPromise;
  expect(await readFile(await csv.path(), 'utf8')).toContain('"total","27.00","30.00","true","true"');
});

test('scanned PDF OCR and responsive evidence at two zoom levels', async ({page}) => {
  await page.setViewportSize({width: 390, height: 844});
  await page.goto('/review');
  await choose(page, scanned);
  await page.getByRole('button', {name: 'Extract fields'}).click();
  await expect(page.getByRole('textbox', {name: 'Total value', exact: true})).toHaveValue('27.00');
  const width = await checkGeometry(page);
  await page.getByRole('button', {name: 'Zoom out'}).click();
  expect(await checkGeometry(page)).toBeLessThan(width);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await screenshot(page, 'mobile');
});

test('auth, invalid media, invalid document and upload limits', async ({page}) => {
  expect((await fetch('http://127.0.0.1:3101/api/ready')).status).toBe(401);
  await page.goto('/review');
  expect((await page.request.get('/api/metrics')).status()).toBe(404);
  expect((await page.request.post('/api/preview', {data: Buffer.from('bad'),
    headers: {'content-type': 'text/plain'}})).status()).toBe(415);
  expect((await page.request.post('/api/preview', {data: Buffer.alloc(LIMIT + 1),
    headers: {'content-type': 'application/pdf'}})).status()).toBe(413);
  const credentials = Buffer.from(process.env.OPERIA_WEB_USER + ':' + process.env.OPERIA_WEB_PASSWORD).toString('base64');
  const chunkedStatus = await new Promise<number | undefined>((resolve, reject) => {
    const post = httpRequest('http://127.0.0.1:3101/api/preview', {
      method: 'POST', headers: {Authorization: 'Basic ' + credentials,
        'Content-Type': 'application/pdf', 'Transfer-Encoding': 'chunked'},
    }, response => { response.resume(); resolve(response.statusCode); });
    post.on('error', reject);
    post.write(Buffer.alloc(LIMIT));
    post.end(Buffer.of(0));
  });
  expect(chunkedStatus).toBe(413);
  await page.getByLabel('Invoice file').setInputFiles({name: 'invalid.pdf', mimeType: 'application/pdf', buffer: Buffer.from('bad')});
  await expect(page.getByRole('region', {name: 'Document'}).getByRole('alert')).toContainText('could not read this file');
  await screenshot(page, 'invalid');
  await page.getByLabel('Invoice file').setInputFiles({name: 'large.pdf', mimeType: 'application/pdf', buffer: Buffer.alloc(LIMIT + 1)});
  await expect(page.getByRole('region', {name: 'Document'}).getByRole('alert')).toHaveText('This document exceeds the size limit.');
});

test('service unavailable and actual worker saturation with manual retry', async ({page}) => {
  await page.goto('http://127.0.0.1:3102/review');
  await expect(page.getByText('Service unavailable')).toBeVisible();
  await page.getByLabel('Invoice file').setInputFiles(digital);
  await expect(page.getByRole('region', {name: 'Document'}).getByRole('alert')).toContainText('service is unavailable');
  await page.goto('/review');
  await choose(page, digital);
  const blocker = httpRequest('http://127.0.0.1:3100/v1/extract', {
    method: 'POST', headers: {Authorization: 'Bearer ' + process.env.OPERIA_API_TOKEN,
      'Content-Type': 'application/pdf', 'Content-Length': '300'},
  });
  blocker.on('error', () => {});
  blocker.write('%PDF-');
  try {
    await expect.poll(async () => {
      const response = await fetch('http://127.0.0.1:3100/metrics', {
        headers: {Authorization: 'Bearer ' + process.env.OPERIA_API_TOKEN},
      });
      return (await response.json()).active;
    }).toBe(1);
    const pending = page.waitForResponse(response => response.url().endsWith('/api/extract'));
    await page.getByRole('button', {name: 'Extract fields'}).click();
    const saturated = await pending;
    expect(saturated.status()).toBe(503);
    expect(saturated.headers()['retry-after']).toBe('1');
    await expect(page.getByRole('region', {name: 'Document'}).getByRole('alert')).toContainText('service is busy');
    await expect(page.getByRole('button', {name: /Retry in/})).toBeDisabled();
  } finally { blocker.destroy(); }
  await page.getByRole('button', {name: 'Retry extraction'}).click();
  await expect(page.getByRole('textbox', {name: 'Total value', exact: true})).toHaveValue('27.00');
});

test('rotation, EXIF orientation and TIFF use the server raster', async ({page}) => {
  await page.goto('/review');
  for (const [file, portrait] of [
    ['rotated.pdf', true], ['oriented.jpg', true], ['single-page.tiff', false],
  ] as const) {
    await choose(page, 'tests/fixtures/' + file);
    const ratio = await page.getByAltText('Original document rendered for OCR').evaluate(
      (image: HTMLImageElement) => image.naturalWidth / image.naturalHeight,
    );
    expect(ratio > 1).toBe(!portrait);
  }
});

test('a delayed real OCR response cannot mutate a replacement document', async ({page}) => {
  await page.goto('/review');
  await choose(page, digital);
  let release!: () => void;
  let received!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const realReply = new Promise<void>(resolve => { received = resolve; });
  await page.route('**/api/extract', async route => {
    const response = await route.fetch();
    expect(response.status()).toBe(200);
    received();
    await gate;
    await route.fulfill({response}).catch(() => {});
  });
  try {
    await page.getByRole('button', {name: 'Extract fields'}).click();
    await realReply;
    await choose(page, scanned);
    await expect(page.getByText('scanned-invoice.pdf', {exact: true})).toBeVisible();
  } finally {
    release();
    await page.unrouteAll({behavior: 'wait'});
  }
  await expect(page.getByRole('textbox', {name: 'Total value', exact: true})).toHaveCount(0);
  await expect(page.getByRole('button', {name: 'Extract fields'})).toBeEnabled();
});
