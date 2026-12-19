const { readFile } = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const DOCUMENTS = [
  'es-ticketbai-credit-note.adjustment.es',
  'es-verifactu-credit-note.adjustment.es',
];

async function render() {
  const [source, output] = process.argv.slice(2);
  if (!source || !output) throw new Error('Pass the pinned GOBL HTML checkout and an existing output directory');
  const browser = await chromium.launch({ executablePath: '/usr/bin/chromium' });
  try {
    const page = await browser.newPage({ viewport: { width: 980, height: 1320 } });
    await page.route('**/*', route => route.abort());
    const styles = await Promise.all(['envelope', 'invoice'].map(name =>
      readFile(path.join(source, 'assets', 'styles', name + '.css'), 'utf8')));
    for (const name of DOCUMENTS) {
      const filename = path.join(source, 'examples', 'out', name + '.html');
      const html = await readFile(filename, 'utf8');
      // Keep the source layout and local CSS with no external resources or embedded scripts.
      const staticHtml = html.replace(/<link[^>]*>/gi, '').replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '');
      await page.setContent(staticHtml, { waitUntil: 'domcontentloaded', timeout: 10000 });
      await page.addStyleTag({ content: styles.join('\n') });
      const code = await page.locator('header .title-group h2.code').first().evaluate(element => {
        const range = document.createRange();
        range.selectNodeContents(element);
        const { left, top, right, bottom } = range.getBoundingClientRect();
        return { text: element.textContent.trim(), pixels: [left, top, right, bottom] };
      });
      await page.screenshot({ path: path.join(output, name + '.png'), animations: 'disabled' });
      console.log(JSON.stringify({ id: name, ...code }));
    }
  } finally {
    await browser.close();
  }
}

render().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
