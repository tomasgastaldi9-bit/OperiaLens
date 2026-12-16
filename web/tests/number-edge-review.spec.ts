import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import sharp from 'sharp';
import { FIELDS, LABELS } from '../lib/contract';
import edgeReview from '../lib/invoice-edge-review.json';

async function clippedInvoice() {
  const image = await sharp(Buffer.from(
    '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="510">' +
    '<rect width="760" height="510" fill="white"/>' +
    '<g font-family="DejaVu Sans" font-size="23" fill="black">' +
    '<text x="25" y="46">INVOICE</text>' +
    '<text x="776" y="117" text-anchor="end">Invoice number: INV-00917</text>' +
    '</g></svg>',
  )).png().toBuffer();
  return {name: 'edge-invoice.png', mimeType: 'image/png', buffer: image};
}

test('edge review keeps a real OCR number editable and requires verification again after editing', async ({page}) => {
  const invoice = await clippedInvoice();
  await page.goto('/review?numberEdgeReview=1');
  await page.getByLabel('Invoice file').setInputFiles(invoice);
  await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
  const response = page.waitForResponse(reply => reply.url().endsWith('/api/extract'));
  await page.getByRole('button', {name: 'Extract fields'}).click();
  const model = await (await response).json();
  const number = page.getByRole('textbox', {name: 'Invoice number value', exact: true});
  const note = page.getByText('The number is close to the image edge.', {exact: false});
  const verify = page.getByLabel('Verify Invoice number', {exact: true});
  const confirm = page.getByLabel('I confirm my review of all seven fields.');
  const exportJson = page.getByRole('button', {name: 'Export JSON'});
  const original = model.original.fields.invoice_number;
  expect(760 - original.evidence_box[2]).toBeLessThanOrEqual(edgeReview.rightMargin);
  await expect(number).toHaveValue('INV-0091');
  await expect(note).toBeVisible();
  await expect(verify).not.toBeChecked();
  for (const field of FIELDS.filter(name => name !== 'invoice_number')) {
    await page.getByLabel('Verify ' + LABELS[field], {exact: true}).check();
  }
  await expect(confirm).toBeDisabled();
  await expect(exportJson).toBeDisabled();
  const reviewed = Object.fromEntries(FIELDS.map(field => [field, {
    value: model.original.fields[field].value, verified: field !== 'invoice_number',
  }]));
  expect((await page.request.post('/api/export', {
    data: {...model, reviewed, confirmed: true, format: 'json'},
  })).status()).toBe(422);
  await number.focus();
  await expect(page.getByTestId('evidence')).toBeVisible();
  await verify.check();
  await expect(note).toHaveCount(0);
  await confirm.check();
  await number.fill('INV-00917');
  await expect(note).toBeVisible();
  await expect(verify).not.toBeChecked();
  await expect(exportJson).toBeDisabled();
  await expect(page.getByTestId('evidence')).toHaveCount(0);
  await verify.check();
  await confirm.check();
  const download = page.waitForEvent('download');
  await exportJson.click();
  const artifact = JSON.parse(await readFile(await (await download).path(), 'utf8'));
  expect(artifact.original.fields.invoice_number.value).toBe('INV-0091');
  expect(artifact.human_review.fields.invoice_number).toEqual({
    value: 'INV-00917', evidence_box: null, corrected: true, verified: true,
  });

  await page.goto('/review');
  await page.getByLabel('Invoice file').setInputFiles(invoice);
  await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
  await page.getByRole('button', {name: 'Extract fields'}).click();
  await expect(number).toHaveValue('INV-0091');
  await expect(note).toHaveCount(0);
});

test('scripted correction works with the edge notice enabled and disabled', async ({page}, testInfo) => {
  const invoice = await clippedInvoice();
  const samples: Record<'on' | 'off', number[]> = {on: [], off: []};
  const notice = page.getByText('The number is close to the image edge.', {exact: false});
  for (const mode of ['off', 'on', 'on', 'off', 'off', 'on', 'on', 'off', 'off', 'on', 'on', 'off'] as const) {
    await page.goto(mode === 'on' ? '/review?numberEdgeReview=1' : '/review');
    await page.getByLabel('Invoice file').setInputFiles(invoice);
    await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
    await page.getByRole('button', {name: 'Extract fields'}).click();
    const field = page.getByRole('textbox', {name: 'Invoice number value', exact: true});
    await expect(field).toHaveValue('INV-0091');
    await expect(notice).toHaveCount(mode === 'on' ? 1 : 0);
    for (const field of FIELDS.filter(name => name !== 'invoice_number')) {
      await page.getByLabel('Verify ' + LABELS[field], {exact: true}).check();
    }
    const start = performance.now();
    await field.fill('INV-00917');
    await page.getByLabel('Verify Invoice number', {exact: true}).check();
    await page.getByLabel('I confirm my review of all seven fields.').check();
    await expect(page.getByRole('button', {name: 'Export JSON'})).toBeEnabled();
    samples[mode].push(Math.round(performance.now() - start));
  }
  await testInfo.attach('scripted-edit-to-export-ready-ms', {body: JSON.stringify(samples), contentType: 'application/json'});
  console.log('scripted-edit-to-export-ready-ms', JSON.stringify(samples));
});
