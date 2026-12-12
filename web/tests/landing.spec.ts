import { expect, test } from '@playwright/test';


test('public demo and private invoice workspace', async ({browser, baseURL}) => {
  const context = await browser.newContext({baseURL, httpCredentials: []});
  const page = await context.newPage();
  const {request} = context;
  expect((await request.get('/review')).status()).toBe(401);
  expect((await request.get('/api/ready')).status()).toBe(401);
  for (const width of [390,1440]) {
    await page.setViewportSize({width, height: 900});
    await page.goto('/');
    await expect(page.locator('link[rel=canonical]')).toHaveAttribute('href','https://lens.operia.website');
    await expect(page.getByRole('link',{name:'Ingresar'})).toHaveAttribute('href','/review');
    await page.getByText('Probar demo').click();
    const dialog = page.getByRole('dialog');
    await dialog.getByRole('button',{name:/Proveedor/}).click();
    await expect(dialog.locator('mark[data-lit=true]')).toHaveText('Northstar');
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBe(width);
  }
  await context.close();
});
