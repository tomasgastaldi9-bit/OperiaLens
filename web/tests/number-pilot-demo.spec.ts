import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { FIELDS, LABELS } from '../lib/contract';

test('built-in number examples use OCR, preserve evidence and export reviewed edits', async ({page}) => {
  await page.goto('/review');
  const examples = page.getByRole('region', {name: 'Invoice number examples'});
  await expect(examples).toHaveCount(0);
  await page.goto('/review?numberEdgeReview=1');
  await expect(examples).toBeVisible();
  await expect(page.getByText('Service ready', {exact: true})).toBeVisible();
  const field = page.getByRole('textbox', {name: 'Invoice number value', exact: true});
  const verify = page.getByLabel('Verify Invoice number', {exact: true});
  const exportJson = page.getByRole('button', {name: 'Export JSON'});

  async function extract(name: string) {
    await examples.getByRole('button', {name, exact: true}).click();
    await expect(page.getByRole('button', {name: 'Extract fields'})).toBeEnabled();
    await page.getByRole('button', {name: 'Extract fields'}).click();
    await expect(field).toBeVisible();
  }

  await extract('Recoverable number');
  await expect(field).toHaveValue('INV-09018');
  await field.focus();
  await expect(page.getByTestId('evidence')).toBeVisible();
  await field.fill('INV-09019');
  await expect(exportJson).toBeDisabled();
  await expect(page.getByTestId('evidence')).toHaveCount(0);
  for (const key of FIELDS) await page.getByLabel('Verify ' + LABELS[key], {exact: true}).check();
  await page.getByLabel('I confirm my review of all seven fields.').check();
  const jsonFile = page.waitForEvent('download');
  await exportJson.click();
  const result = JSON.parse(await readFile(await (await jsonFile).path(), 'utf8'));
  expect(result.original.fields.invoice_number).toMatchObject({value: 'INV-09018', decision_source: 'rule'});
  expect(result.original.fields.invoice_number.evidence_box).toHaveLength(4);
  expect(result.human_review.fields.invoice_number).toEqual({
    value: 'INV-09019', evidence_box: null, corrected: true, verified: true,
  });
  const csvFile = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Export CSV'}).click();
  expect(await readFile(await (await csvFile).path(), 'utf8')).toContain(
    '"invoice_number","INV-09018","INV-09019","true","true"',
  );

  await extract('Cropped number');
  await expect(field).toHaveValue('');
  await expect(page.getByText('Check the right edge of the image.', {exact: false})).toBeVisible();
  await expect(verify).not.toBeChecked();
  await expect(exportJson).toBeDisabled();
  await extract('Complete number near the edge');
  await expect(field).toHaveValue('INV-09020');
  await expect(page.getByText('The number is close to the image edge.', {exact: false})).toBeVisible();
  await expect(verify).not.toBeChecked();
  await expect(exportJson).toBeDisabled();
});
