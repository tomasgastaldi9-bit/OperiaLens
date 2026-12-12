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

test('scan follows motion preferences and can be paused', async ({page}) => {
  await page.emulateMedia({reducedMotion:'no-preference'});
  await page.goto('/');
  const beam = page.locator('.laser');
  await expect(beam).toHaveCSS('animation-name','sweep');
  await page.getByRole('button',{name:'Pausar escaneo'}).click();
  await expect(beam).toHaveCSS('animation-play-state','paused');
  await expect(page.locator('.tag0')).toHaveCSS('animation-play-state','paused');
  await page.getByRole('button',{name:'Reanudar escaneo'}).click();
  await expect(beam).toHaveCSS('animation-play-state','running');
  await page.emulateMedia({reducedMotion:'reduce'});
  await expect(page.locator('.scanToggle')).toBeHidden();
  expect(await page.locator('.art').evaluate(el=>el.getAnimations({subtree:true}).length)).toBe(0);
});
