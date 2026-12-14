import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { FIELDS, LABELS } from '../lib/contract';

test('local pilot CSV records one row only after a successful reviewed export', async ({page}) => {
  test.skip(!process.env.OPERIA_PILOT_TEST_FILE, 'Requires a coded pilot document and pilot build');
  const enabled = process.env.OPERIA_REVIEW_DATE_REREAD === '1';
  const mode = enabled ? 'on' : 'off';
  await page.goto('/review?datePilot=' + mode);
  const csvButton = page.getByRole('button', {name: 'Download pilot CSV'});
  await expect(csvButton).toBeDisabled();
  await page.getByLabel('Invoice file').setInputFiles(process.env.OPERIA_PILOT_TEST_FILE!);
  await expect(page.getByAltText('Original document rendered for OCR')).toBeVisible();
  await page.getByRole('button', {name: 'Extract fields'}).click();
  const date = page.getByRole('textbox', {name: 'Invoice date value', exact: true});
  await expect(date).toHaveValue(enabled ? '2016-04-23' : '');
  if (!enabled) await date.fill('2016-04-23');
  await page.getByLabel('Verify Invoice date', {exact: true}).check();
  await expect(csvButton).toBeDisabled();
  for (const field of FIELDS) await page.getByLabel('Verify ' + LABELS[field], {exact: true}).check();
  await page.getByLabel('I confirm my review of all seven fields.').check();
  for (let attempt = 0; attempt < 2; attempt++) {
    const pending = page.waitForEvent('download');
    await page.getByRole('button', {name: 'Export JSON'}).click();
    await pending;
    await expect(page.getByText('1 exported cases recorded', {exact: false})).toBeVisible();
  }
  const pending = page.waitForEvent('download');
  await csvButton.click();
  const csv = await pending;
  const [header, row, end] = (await readFile(await csv.path(), 'utf8')).split('\n');
  expect(header).toBe('case_id,mode,extraction_ms,review_ms,total_ms,suggested,edited,exported_date');
  const [caseId, recordedMode, extraction, review, total, suggested, edited, exported] = row.split(',');
  expect([caseId, recordedMode, suggested, edited, exported, end])
    .toEqual(['A01', mode, enabled ? '1' : '0', enabled ? '0' : '1', '2016-04-23', '']);
  expect(Number(extraction)).toBeGreaterThan(0);
  expect(Number(review)).toBeGreaterThanOrEqual(0);
  expect(Number(total)).toBe(Number(extraction) + Number(review));
});
