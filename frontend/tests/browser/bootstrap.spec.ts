import { expect, test } from '@playwright/test';

const origin = process.env.CDP_S1_LAB_URL;
const token = process.env.CDP_S1_LAB_ADMIN_TOKEN;
const password = process.env.CDP_S1_LAB_DATABASE_PASSWORD;

test('configures an empty isolated PostgreSQL from the Studio and locks its connection', async ({ page, request }, info) => {
  test.skip(!origin || !token || !password, 'Requires a fresh S1 isolation environment and synthetic credentials');
  if (!origin || !token || !password) return;
  expect(new URL(origin).hostname).toBe('127.0.0.1');
  expect(new URL(origin).port).toBe('28194');
  const before = await request.get(origin + '/api/v1/setup/status');
  expect(await before.json()).toMatchObject({ state: 'SETUP_REQUIRED', configured: false });

  await page.goto(origin + '/ui-v2/#/knowledge-bases');
  await expect(page).toHaveURL(/#\/setup$/);
  await expect(page.getByRole('heading', { name: 'PostgreSQL 首次设置' })).toBeVisible();
  await expect(page.getByLabel('Host / Endpoint')).toHaveCount(0);
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  await page.getByLabel('管理 Token').fill(token);
  await page.getByRole('button', { name: '解锁', exact: true }).click();

  await page.getByLabel('Host / Endpoint').fill('pg');
  await page.getByLabel('Database Name').fill('s1_empty');
  await page.getByLabel('Username').fill('s1_app');
  const passwordField = page.getByLabel(/^Password/);
  await passwordField.fill('s1-deliberately-invalid');
  await page.getByRole('combobox', { name: 'SSL Mode' }).click();
  await page.getByRole('option', { name: 'disable' }).click();
  await page.getByRole('button', { name: '测试连接' }).click();
  await expect(page.getByText('PostgreSQL 用户名或密码错误。')).toBeVisible();
  await expect(page.getByLabel('Database Name')).toHaveValue('s1_empty');
  await expect(passwordField).toHaveValue('');

  await passwordField.fill(password);
  await page.getByRole('button', { name: '测试连接' }).click();
  await expect(page.getByText('目标 Revision 20261211_0016')).toBeVisible();
  expect(JSON.stringify(await page.evaluate(() => [localStorage, sessionStorage, location.href]))).not.toContain(password);
  await page.screenshot({ path: info.outputPath('01-setup.png'), mask: [passwordField] });
  await page.getByRole('button', { name: '保存并初始化' }).click();
  const dialog = page.getByRole('dialog', { name: '保存并初始化' });
  await expect(dialog).toBeVisible();
  await page.screenshot({ path: info.outputPath('02-confirm.png'), mask: [passwordField] });
  const initialize = page.waitForResponse((response) => response.url().endsWith('/setup/postgres/initialize'));
  await dialog.getByRole('button', { name: '保存并初始化' }).click();
  const finished = await initialize;
  const ready = await finished.json();
  expect(ready).toMatchObject({ database_ready: true, business_ready: false, revision: '20261211_0016' });
  await expect(page.getByRole('link', { name: 'Document RAG Studio' })).toBeVisible();
  await page.goto(origin + '/ui-v2/#/settings/infrastructure');
  await page.getByRole('button', { name: /^PostgreSQL/ }).click();
  for (const [name, value] of Object.entries({ 连接状态: '已连接', 初始化状态: '已初始化', 配置方式: '启动配置' })) {
    const field = page.getByLabel(name, { exact: true });
    await expect(field).toHaveValue(value);
    await expect(field).toHaveAttribute('readonly', '');
  }
  await expect(page.getByLabel('Username', { exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: '测试当前配置', exact: true })).toBeVisible();
  await page.screenshot({ path: info.outputPath('03-locked.png') });
});
