import { expect, test } from '@playwright/test';

const origin = process.env.CDP_S4_LAB_URL;
const admin = process.env.CDP_S1_LAB_ADMIN_TOKEN;

test('persists managed Provider settings and keeps credential drafts local to the form', async ({ page }, info) => {
  test.skip(!origin || !admin, 'Requires the dedicated S4 PostgreSQL and HTTPS fixtures');
  expect(origin).toBe('http://127.0.0.1:28195');
  if (!origin || !admin) return;
  await page.goto(origin + '/ui-v2/#/models/providers');
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  await page.getByLabel('管理 Token').fill(admin);
  await page.getByRole('button', { name: '解锁', exact: true }).click();
  await expect(page.getByRole('button', { name: /^Local LlamaSwap/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /^DeepSeek/ })).toBeVisible();
  await expect(page.getByText(/下载.*Patch|宿主机 Apply/)).toHaveCount(0);
  const cardLabel = page.getByRole('button', { name: /^SiliconFlow/ });
  await cardLabel.click();
  const card = cardLabel.locator('xpath=ancestor::*[contains(@class,"MuiAccordion-root")]');
  const timeout = card.getByLabel('请求超时（秒）');
  const original = await timeout.inputValue();
  const changed = original === '23' ? '24' : '23';
  await timeout.fill(changed);
  await card.getByRole('button', { name: '测试草稿' }).click();
  await expect(card.getByText(/返回 \d+ 个模型/)).toBeVisible();
  await timeout.fill(original);
  await expect(card.getByText(/返回 \d+ 个模型/)).toHaveCount(0);
  await timeout.fill(changed);
  const saved = page.waitForResponse((response) => response.url().endsWith('/settings/provider-runtime/cloud')
    && response.request().method() === 'PUT' && response.ok());
  await card.getByRole('button', { name: '保存', exact: true }).click();
  await saved;
  await page.reload();
  await cardLabel.click();
  await expect(timeout).toHaveValue(changed);
  await expect(card.getByText('凭据已设置', { exact: true })).toBeVisible();
  await expect(card.locator('input[type="password"]')).toHaveCount(0);
  await card.getByRole('button', { name: '测试当前配置' }).click();
  await expect(card.getByText('连接正常')).toBeVisible();
  await page.screenshot({ path: info.outputPath('provider-saved.png'), fullPage: true });
});
