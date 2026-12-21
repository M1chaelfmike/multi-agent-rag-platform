import { expect, test, type Page, type Locator } from '@playwright/test';

const origin = process.env.CDP_S5_LAB_URL;
const token = process.env.CDP_S1_LAB_ADMIN_TOKEN;
test.skip(!origin || !token, 'Requires the S5 disposable two-replica TLS stack after bootstrap.spec');
test.describe.configure({ mode: 'serial', timeout: 180000 });

async function login(page: Page, path: string) {
  expect(origin).toBe('http://127.0.0.1:28194');
  await page.goto(origin + '/ui-v2/#/' + path);
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  await page.getByLabel('管理 Token').fill(token!);
  await page.getByRole('button', { name: '解锁', exact: true }).click();
  await expect(page.getByText(/下载.*Patch|宿主机 Apply/)).toHaveCount(0);
}

async function replace(page: Page, card: Locator, label: string, value: string) {
  await card.getByRole('combobox', { name: new RegExp(label + ' 操作') }).click();
  await page.getByRole('option', { name: '替换', exact: true }).click();
  await card.getByLabel('新 ' + label).fill(value);
}

async function open(page: Page, name: string) {
  const title = page.getByRole('button', { name: new RegExp('^' + name) });
  await title.click();
  return { title, card: title.locator('xpath=ancestor::*[contains(@class,"MuiAccordion-root")]') };
}

test('S5 Infrastructure tests on A and initializes and saves on B', async ({ page }, info) => {
  await login(page, 'settings/infrastructure');
  await expect(page.getByText('未配置', { exact: true })).toHaveCount(3);
  const modelList = await page.request.get(origin + '/api/v1/models?include_hidden=true');
  expect((await modelList.json()).models).toEqual([]);
  // Send the original requests, including cookie and Origin, to the peer.
  const peerRequests: string[] = [];
  await page.route('**/settings/infrastructure-runtime/**', async route => {
    const req = route.request();
    if (req.method() !== 'PUT' && !req.url().endsWith('initialize-resources')) return route.continue();
    const response = await route.fetch({ url: req.url().replace(':28194/', ':28196/'), timeout: 90000 });
    console.log('B', req.method(), new URL(req.url()).pathname, response.status());
    peerRequests.push(req.url());
    await route.fulfill({ response });
  });
  for (const [service, url] of [['MinIO', 'https://objects:9000'], ['Milvus', 'https://vectors:19530'], ['MinerU', 'https://parser:18080']]) {
    const { title, card } = await open(page, service);
    const endpoint = card.getByLabel('Endpoint（HTTP / HTTPS）');
    await endpoint.fill(url);
    await card.getByRole('button', { name: '取消' }).click();
    await expect(endpoint).toHaveValue('');
    await endpoint.fill(url);
    if (service === 'MinIO') {
      await card.getByLabel('原始文件 Bucket').fill('cdp-s5-originals');
      await card.getByLabel('处理产物 Bucket').fill('cdp-s5-artifacts');
      await card.getByLabel('图片及 Caption Bucket').fill('cdp-s5-assets');
      await replace(page, card, 'Access Key', 's5-test-admin');
      await replace(page, card, 'Secret Key', 's5-isolated-only-minio-pass');
    } else if (service === 'Milvus') {
      await card.getByLabel('业务数据库').fill('cdp_s5_vectors');
      await replace(page, card, 'Token', 'root:Milvus');
    }
    await card.getByText('启用此服务', { exact: true }).click();
    const save = card.getByRole('button', { name: '保存', exact: true });
    await expect(save).toBeDisabled();
    await card.getByRole('button', { name: '测试草稿' }).click();
    if (service !== 'MinerU') {
      await card.getByRole('button', { name: '初始化专属资源' }).click({ timeout: 30000 });
      await page.getByRole('button', { name: '确认创建' }).click();
      await expect(card.getByRole('button', { name: '初始化专属资源' })).toHaveCount(0, { timeout: 60000 });
      await card.getByRole('button', { name: '测试草稿' }).click();
    }
    await expect(save).toBeEnabled({ timeout: 30000 });
    await save.click();
    await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
    await expect(title).toContainText('已配置', { timeout: 30000 });
    await expect(title).not.toContainText(/r\d+/);
    expect(await (await page.request.get(origin + '/api/v1/settings/infrastructure-runtime/' + service.toLowerCase())).json()).toMatchObject({ revision: 1 });
    await expect(card.locator('input[type=password]')).toHaveCount(0);
    await card.getByRole('button', { name: '测试当前配置' }).click();
    await expect(card.getByText('连接正常')).toBeVisible({ timeout: 20000 });
  }
  expect(peerRequests).toHaveLength(5);
  await page.screenshot({ path: info.outputPath('saved.png'), fullPage: true });
});

test('S5 Providers and revision history', async ({ page }, info) => {
  await login(page, 'models/providers');
  async function checkRevision(display_name: string, revision: number) {
    const list = await page.request.get(origin + '/api/v1/settings/provider-runtime');
    expect((await list.json()).providers).toContainEqual(expect.objectContaining({ display_name, revision, state: 'enabled' }));
  }
  for (const [service, url] of [['Local LlamaSwap','https://local-s4:8443/v1'], ['SiliconFlow','https://cloud-s4:8443/v1'], ['DeepSeek','https://deepseek-s4:8443']]) {
    const { title, card } = await open(page, service);
    await expect(title).toContainText('未配置');
    await card.getByLabel('Endpoint', { exact: true }).fill(url);
    if (service !== 'Local LlamaSwap') await replace(page, card, 'API Key', 's4-fixture-alpha');
    await card.getByText('启用 Provider', { exact: true }).click();
    await card.getByRole('button', { name: '测试草稿' }).click();
    await expect(card.getByText(/返回 \d+ 个模型/)).toBeVisible();
    const save = card.getByRole('button', { name: '保存', exact: true });
    await save.click();
    await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
    await expect(title).toContainText('已配置');
    await checkRevision(service, 1);
    await expect(title).not.toContainText(/r\d+/);
    await expect(card.locator('input[type=password]')).toHaveCount(0);
    if (service === 'SiliconFlow') {
      await card.getByLabel('请求超时（秒）').fill('23');
      await save.click();
      await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
      await expect(title).toContainText('已配置');
      await checkRevision(service, 2);
      await expect(title).not.toContainText(/r\d+/);
      await card.getByRole('button', { name: '配置历史' }).click();
      const dialog = page.getByRole('dialog');
      await dialog.getByLabel('按版本号查询').fill('1');
      await expect(dialog.getByText(/api_key REPLACE/)).toBeVisible();
      await expect(dialog).not.toContainText('s4-fixture-alpha');
      await dialog.getByRole('button', { name: '载入 r1 为恢复草稿' }).click();
      await save.click();
      await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
      await expect(title).toContainText('已配置');
      await checkRevision(service, 3);
      await expect(title).not.toContainText(/r\d+/);
      await card.getByRole('button', { name: '配置历史' }).click();
      await expect(dialog.getByText(/恢复自 r1/)).toBeVisible();
      await page.screenshot({ path: info.outputPath('history.png') });
      await dialog.getByRole('button', { name: '关闭' }).click();
    }
  }
});
