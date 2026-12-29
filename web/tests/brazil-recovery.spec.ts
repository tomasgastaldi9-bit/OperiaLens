import {execFileSync} from 'node:child_process';
import {expect, test} from '@playwright/test';

test('opt-in DANFSe recovery puts the original number and evidence in review', async ({page}) => {
  test.skip(process.env.OPERIA_REVIEW_NUMBER_BRAZIL !== '1', 'Run with the Python recovery pilot enabled.');
  const sample = JSON.parse(execFileSync(process.env.OPERIA_TEST_PYTHON ?? '.venv/bin/python', ['-c', [
    'import base64, json, sys',
    'sys.path.insert(0, "tests")',
    'from brazil_fixture import fixture',
    'image, truth = fixture("danfse")',
    'print(json.dumps(dict(image=base64.b64encode(image).decode(), **truth)))',
  ].join('\n')], {cwd: '..', encoding: 'utf8'}));

  await page.goto('/review');
  await expect(page.getByText('Service ready')).toBeVisible();
  await page.getByLabel('Invoice file').setInputFiles({
    name: 'synthetic-danfse.png', mimeType: 'image/png', buffer: Buffer.from(sample.image, 'base64'),
  });
  const preview = page.getByAltText('Original document rendered for OCR');
  await expect(preview).toBeVisible();
  const reply = page.waitForResponse(response => response.url().endsWith('/api/extract'));
  await page.getByRole('button', {name: 'Extract fields'}).click();
  const response = await reply;
  expect(response.status()).toBe(200);
  const number = (await response.json()).original.fields.invoice_number;
  expect(number.value).toBe(sample.number);
  expect(number.state).toBe('review_required');
  const [x0, y0, x1, y1] = number.evidence_box;
  const [a0, b0, a1, b1] = sample.box;
  const intersection = Math.max(0, Math.min(x1, a1) - Math.max(x0, a0))
    * Math.max(0, Math.min(y1, b1) - Math.max(y0, b0));
  const union = (x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - intersection;
  expect(intersection / union).toBeGreaterThanOrEqual(0.35);

  await expect(page.getByRole('textbox', {name: 'Invoice number value'})).toHaveValue(sample.number);
  await expect(page.getByLabel('Verify Invoice number')).not.toBeChecked();
  await page.getByRole('button', {name: 'Invoice number', exact: true}).click();
  const overlay = page.getByTestId('evidence');
  await expect(overlay).toBeVisible();
  const pageBox = await preview.boundingBox();
  const overlayBox = await overlay.boundingBox();
  expect((overlayBox!.x - pageBox!.x) / pageBox!.width).toBeCloseTo(x0 / 760, 2);
  expect((overlayBox!.y - pageBox!.y) / pageBox!.height).toBeCloseTo(y0 / 510, 2);
});
