import { expect, test } from '@playwright/test';

const origin = process.env.CDP_S61_LAB_URL;
const token = process.env.CDP_S1_LAB_ADMIN_TOKEN;

test('MinerU switches parser backends without changing the active draft target', async ({ page }) => {
  test.skip(!origin || !token, 'Requires the disposable S6.1 stack after Bootstrap');
  expect(origin).toBe('http://127.0.0.1:28194');
  await page.goto(origin + '/ui-v2/#/settings/infrastructure');
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  await page.getByLabel('管理 Token').fill(token!);
  await page.getByRole('button', { name: '解锁', exact: true }).click();
  const title = page.getByRole('button', { name: /^MinerU/ });
  const card = title.locator('xpath=ancestor::*[contains(@class,"MuiAccordion-root")]');
  const backend = card.getByRole('combobox', { name: 'Backend' });
  const url = card.getByLabel(/VLM Server URL/);
  const probe = card.getByRole('button', { name: '测试草稿' });
  const save = card.getByRole('button', { name: '保存', exact: true });
  await title.click();
  await expect(title).toContainText('未配置');
  await expect(backend).toHaveText('pipeline');
  await expect(url).toHaveCount(0);
  await card.getByLabel('Endpoint（HTTP / HTTPS）').fill('http://parser:18080');
  await card.getByText('启用此服务', { exact: true }).click();
  await probe.click();
  await expect(card.getByText(/解析能力尚未验证/)).toBeVisible();
  await save.click();
  await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
  await expect(title).toContainText('已配置');
  await expect(title).not.toContainText(/r\d+/);
  const resource = origin + '/api/v1/settings/infrastructure-runtime/mineru';
  expect(await (await page.request.get(resource)).json()).toMatchObject({ revision: 1, settings: { backend: 'pipeline', vlm_server_url: null } });
  await card.getByText('启用此服务', { exact: true }).click();
  await expect(card.getByText(/草稿停用/)).toBeVisible();
  await expect(title).toContainText('已配置');
  await card.getByText('启用此服务', { exact: true }).click();
  await expect(card.getByText(/未保存修改/)).toHaveCount(0);
  await backend.click();
  await page.getByRole('option', { name: 'vlm-http-client' }).click();
  await expect(probe).toBeDisabled();
  await url.fill('http://unauthorized:8080');
  await probe.click();
  await expect(card.getByText(/未获得部署授权/)).toBeVisible();
  await url.fill('http://vlm:8080');
  await probe.click();
  await expect(card.getByText(/VLM 模型列表可读/)).toBeVisible();
  const sent = page.waitForRequest(req => req.method() === 'PUT' && req.url() === resource);
  await save.click();
  expect((await sent).postDataJSON()).toMatchObject({ expected_revision: 1, settings: {
    backend: 'vlm-http-client', vlm_server_url: 'http://vlm:8080',
  } });
  await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
  expect(await (await page.request.get(resource)).json()).toMatchObject({ revision: 2, settings: {
    backend: 'vlm-http-client', vlm_server_url: 'http://vlm:8080/',
  } });
  await expect(title).toContainText('已配置');
  await expect(title).not.toContainText(/r\d+/);
  await page.reload();
  await title.click();
  await expect(backend).toHaveText('vlm-http-client');
  await expect(url).toHaveValue('http://vlm:8080/');
  await card.getByRole('button', { name: '测试当前配置' }).click();
  await expect(card.getByText('连接正常')).toBeVisible();
  await expect(card.getByText(/文档解析能力尚未验证/)).toBeVisible();
  await card.getByRole('button', { name: '配置历史' }).click();
  await expect(page.getByText(/backend · pipeline → vlm-http-client/)).toBeVisible();
  await page.getByRole('button', { name: '载入 r1 为恢复草稿' }).click();
  await expect(backend).toHaveText('pipeline');
  await expect(url).toHaveCount(0);
  await card.getByRole('button', { name: '取消' }).click();
  await expect(backend).toHaveText('vlm-http-client');
});
