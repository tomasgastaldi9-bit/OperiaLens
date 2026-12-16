import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import sharp from 'sharp';
import { FIELDS, LABELS } from '../lib/contract';

async function invoiceLabelAt(right: number) {
  const image = await sharp(Buffer.from(
    '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="510">' +
    '<rect width="760" height="510" fill="white"/>' +
    '<g font-family="DejaVu Sans" font-size="23" fill="black">' +
    '<text x="25" y="46">INVOICE</text>' +
    '<text x="' + right + '" y="117" text-anchor="end">Invoice number:</text>' +
    '</g></svg>',
  )).png().toBuffer();
  return {name: 'label-only.png', mimeType: 'image/png', buffer: image};
}

test('recognized label guides manual entry without proposing an invoice number', async ({page}) => {
  await page.goto('/review?numberEdgeReview=1');
  const field = page.getByRole('textbox', {name: 'Invoice number value'});
  const verify = page.getByLabel('Verify Invoice number', {exact: true});
  const generic = page.getByText('The invoice number label was found.', {exact: false});
  const edge = page.getByText('Check the right edge of the image.', {exact: false});
  for (const [right, expected, note] of [
    [290, 'invoice_number_label_found', generic],
    [759, 'invoice_number_check_right_edge', edge],
  ] as const) {
    await page.getByLabel('Invoice file').setInputFiles(await invoiceLabelAt(right));
    await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
    const response = page.waitForResponse(reply => reply.url().endsWith('/api/extract'));
    await page.getByRole('button', {name: 'Extract fields'}).click();
    const original = (await (await response).json()).original.fields.invoice_number;
    expect(original).toMatchObject({value: null, evidence_box: null, state: 'abstained', abstention_reason: expected});
    await expect(field).toHaveValue('');
    await expect(note).toBeVisible();
    await expect(verify).not.toBeChecked();
  }
  await field.fill('INV-0128');
  await expect(edge).toBeVisible();
  for (const name of FIELDS) await page.getByLabel('Verify ' + LABELS[name], {exact: true}).check();
  await expect(edge).toHaveCount(0);
  await page.getByLabel('I confirm my review of all seven fields.').check();
  const download = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Export JSON'}).click();
  const artifact = JSON.parse(await readFile(await (await download).path(), 'utf8'));
  expect(artifact.original.fields.invoice_number).toMatchObject({value: null, evidence_box: null});
  expect(artifact.human_review.fields.invoice_number).toEqual({
    value: 'INV-0128', evidence_box: null, corrected: true, verified: true,
  });
});
