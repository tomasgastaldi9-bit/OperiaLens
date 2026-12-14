import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { FIELDS, LABELS } from '../lib/contract';

type Fixture = {
  file: string;
  case: 'agreement' | 'disagreement' | 'ambiguous';
  expected: string | null;
  region: [number, number, number, number] | null;
};

const directory = process.env.OPERIA_DATE_REVIEW_FIXTURES;
const enabled = process.env.OPERIA_REVIEW_DATE_REREAD === '1';

test('date suggestion, evidence and reviewed exports with the actual OCR worker', async ({page}, testInfo) => {
  test.skip(!directory, 'Requires the local date review fixtures');
  test.setTimeout(120000);
  const fixtures = JSON.parse(await readFile(join(directory!, 'manifest.json'), 'utf8')) as Fixture[];
  expect(fixtures).toHaveLength(8);
  const measurements = [];

  for (const fixture of fixtures) {
    await page.goto('/review');
    await expect(page.getByText('Service ready')).toBeVisible();
    await page.getByLabel('Invoice file').setInputFiles(join(directory!, fixture.file));
    const preview = page.getByAltText('Original document rendered for OCR');
    await expect(preview).toBeVisible();
    const reply = page.waitForResponse(response => response.url().endsWith('/api/extract'));
    const start = performance.now();
    await page.getByRole('button', {name: 'Extract fields'}).click();
    const response = await reply;
    expect(response.ok()).toBe(true);
    await expect(page.getByText('0 of 7 fields verified', {exact: true})).toBeVisible();
    const extractionMs = Math.round(performance.now() - start);
    const suggested = enabled && fixture.case === 'agreement' ? fixture.expected : null;

    const date = page.getByRole('textbox', {name: 'Invoice date value', exact: true});
    await expect(date).toHaveValue(suggested ?? '');
    await page.getByRole('button', {name: 'Invoice date', exact: true}).click();
    const overlay = page.getByTestId('evidence');
    if (suggested !== null) {
      await expect(overlay).toBeVisible();
      const paper = (await preview.boundingBox())!;
      const highlighted = (await overlay.boundingBox())!;
      const [left, top, right, bottom] = fixture.region!;
      const centerX = (highlighted.x + highlighted.width / 2 - paper.x) / paper.width * 760;
      const centerY = (highlighted.y + highlighted.height / 2 - paper.y) / paper.height * 510;
      expect(centerX).toBeGreaterThanOrEqual(left);
      expect(centerX).toBeLessThanOrEqual(right);
      expect(centerY).toBeGreaterThanOrEqual(top);
      expect(centerY).toBeLessThanOrEqual(bottom);
    } else {
      await expect(overlay).toHaveCount(0);
    }

    const entered = fixture.expected !== suggested;
    if (entered) {
      await date.fill(fixture.expected ?? '');
      await expect(overlay).toHaveCount(0);
    }
    const exportButton = page.getByRole('button', {name: 'Export JSON'});
    await expect(exportButton).toBeDisabled();
    for (const field of FIELDS) await page.getByLabel('Verify ' + LABELS[field], {exact: true}).check();
    await page.getByLabel('I confirm my review of all seven fields.').check();
    const pending = page.waitForEvent('download');
    await exportButton.click();
    const download = await pending;
    const exported = JSON.parse(await readFile(await download.path(), 'utf8'));
    expect(exported.original.fields.date.value).toBe(suggested);
    if (suggested !== null) expect(exported.original.fields.date.evidence_box).not.toBeNull();
    expect(exported.human_review.fields.date).toEqual({
      value: fixture.expected, verified: true, corrected: entered,
      evidence_box: entered ? null : exported.original.fields.date.evidence_box,
    });
    measurements.push({fixture: fixture.file, case: fixture.case, suggestion: suggested !== null,
      dateEntry: entered, exportMatches: exported.human_review.fields.date.value === fixture.expected, extractionMs});
  }
  await testInfo.attach('date-review-measurements', {
    body: JSON.stringify({enabled, measurements}),
    contentType: 'application/json',
  });
});
