import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';

const require = createRequire(new URL('../../web/package.json', import.meta.url));
const { chromium } = require('playwright');
const [source, output, split = 'development'] = process.argv.slice(2);
if (!['development', 'reserved', 'confirmation', 'localization', 'margin'].includes(split)) throw new Error('Unknown split');
const checksum = '9b9fdd5f83b9e1bb9311f9046e61770f1ee979b502b955afd4047dfb4e3e769d';
const contents = await readFile(source);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
if (hash(contents) !== checksum) throw new Error('Unexpected source bytes');
const rows = contents.toString('utf8').trim().split('\n').map(line => JSON.parse(line));
const hasZero = row => /(?:^|[-/])0\d/.test(row.labels.entities.invoice_number);
const layouts = [...new Set(rows.map(row => row.layout))].sort();
if (layouts.length !== 5 || new Set(rows.map(row => row.id)).size !== 200) throw new Error('Unexpected corpus');
const bounds = split === 'reserved' ? [6, 10] : [0, 6];
const strata = layouts.flatMap(layout => [false, true].map(po => rows
  .filter(row => row.layout === layout && Boolean(row.labels.entities.po_number) === po)
  .sort((a, b) => Number(hasZero(b)) - Number(hasZero(a)) || hash(a.id).localeCompare(hash(b.id)))));
const used = new Set(strata.flatMap(stratum => stratum.slice(0, 10).map(row => row.id)));
const remaining = layouts.map(layout => rows
  .filter(row => row.layout === layout && !used.has(row.id))
  .sort((a, b) => hash(a.id).localeCompare(hash(b.id))));
const slices = { confirmation: [0, 8], localization: [8, 16], margin: [16, 20] };
const selected = slices[split] ? remaining.flatMap(group => group.slice(...slices[split]))
  : strata.flatMap(stratum => stratum.slice(...bounds));
const expectedCount = slices[split] ? 5 * (slices[split][1] - slices[split][0]) : (bounds[1] - bounds[0]) * 10;
if (selected.length !== expectedCount) {
  throw new Error('Unexpected cohort size');
}
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ?? '/usr/bin/chromium',
});
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 900 }, javaScriptEnabled: false });
  await page.route('**/*', route => route.abort());
  const manifest = [];
  for (const row of selected) {
    if (!/^syn-inv-\d+$/.test(row.id)) throw new Error('Unexpected document ID');
    const { invoice_number: expected, po_number: purchaseOrder } = row.labels.entities;
    await page.setContent(row.html, { waitUntil: 'load' });
    const region = await page.evaluate(value => {
      const iterator = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      const boxes = [];
      while (iterator.nextNode()) {
        const node = iterator.currentNode;
        const start = node.textContent.indexOf(value);
        if (start < 0) continue;
        const range = document.createRange();
        range.setStart(node, start);
        range.setEnd(node, start + value.length);
        const rect = range.getBoundingClientRect();
        if (rect.width && rect.height) boxes.push([rect.left, rect.top, rect.right, rect.bottom]);
      }
      if (boxes.length !== 1) throw new Error('Expected one visible invoice number');
      return boxes[0];
    }, expected);
    const file = row.id + '.png';
    const image = await page.screenshot({ path: join(output, file), fullPage: true });
    manifest.push({ id: row.id, file, layout: row.layout, expected, purchaseOrder, leadingZero: hasZero(row),
      region, sha256: hash(image) });
  }
  await writeFile(join(output, 'manifest.json'), JSON.stringify({ checksum, chromium: browser.version(), documents: manifest }, null, 2) + '\n');
} finally {
  await browser.close();
}
