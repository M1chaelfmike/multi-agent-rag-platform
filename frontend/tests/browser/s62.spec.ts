import { expect, test, type Page, type Locator } from '@playwright/test';

const origin = process.env.CDP_S62_LAB_URL;
const admin = process.env.CDP_S1_LAB_ADMIN_TOKEN;
test.skip(!origin || !admin, 'Requires the isolated S6.2 stack after Bootstrap and MinerU tests');
test.describe.configure({ mode: 'serial', timeout: 150000 });

async function login(page: Page, path: string) {
  expect(origin).toBe('http://127.0.0.1:28194');
  await page.goto(origin + '/ui-v2/#/' + path);
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  await page.getByLabel('管理 Token').fill(admin!);
  await page.getByRole('button', { name: '解锁', exact: true }).click();
  await expect(page.locator('.MuiAccordionSummary-root').first()).toBeVisible();
}

function service(page: Page, name: string) {
  const title = page.getByRole('button', { name: new RegExp('^' + name) });
  const card = title.locator('xpath=ancestor::*[contains(@class,"MuiAccordion-root")]');
  const button = (label: string) => card.getByRole('button', { name: label, exact: true });
  return { title, card, button };
}

async function replace(card: Locator, label: string, secret: string) {
  await card.getByRole('combobox', { name: new RegExp(label + ' 操作') }).click();
  await card.page().getByRole('option', { name: '替换', exact: true }).click();
  await card.getByLabel('新 ' + label).fill(secret);
}

async function shot(page: Page, name: string) {
  await page.waitForTimeout(350);
  for (const title of await page.locator('.MuiAccordionSummary-root').all()) await expect(title).not.toContainText(/r\d+/);
  const problems = await page.evaluate(() => {
    const visible = [...document.querySelectorAll<HTMLElement>('.MuiAccordion-root button')].filter(b =>
      b.checkVisibility({ checkVisibilityCSS: true }) && !b.closest('.MuiCollapse-hidden'));
    const rects = visible.map(b => b.getBoundingClientRect()).filter(r => r.height && r.width);
    return {
      scroll: document.documentElement.scrollWidth > innerWidth,
      overlap: rects.some((a, i) => rects.slice(i + 1).some(b =>
        Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1)),
    };
  });
  expect(problems).toEqual({ scroll: false, overlap: false });
  await page.screenshot({ path: test.info().outputPath(name + '.png'), fullPage: true, animations: 'disabled',
    mask: [page.locator('input[type=password]:visible')] });
}

test('four cards, read-only diagnostics and real storage provisioning', async ({ page }) => {
  await login(page, 'settings/infrastructure');
  await expect(page.locator('.MuiAccordionSummary-root')).toHaveCount(4);
  await expect(page.getByText('未配置', { exact: true })).toHaveCount(2);
  const pg = service(page, 'PostgreSQL');
  await pg.title.click();
  await expect(pg.card.locator('input[readonly]')).toHaveCount(6);
  await expect(pg.card.locator('input[type=password],input[type=checkbox]')).toHaveCount(0);
  await expect(pg.button('保存')).toHaveCount(0);
  await pg.button('测试当前配置').click();
  await expect(pg.card.getByText('连接正常')).toBeVisible();
  await shot(page, '02-postgresql');
  await pg.title.click();
  for (const [name, url] of [['MinIO', 'http://objects:9000'], ['Milvus', 'http://vectors:19530']]) {
    const { title, card, button } = service(page, name);
    await title.click();
    await expect(card.getByText(/未保存修改/)).toHaveCount(0);
    await card.getByLabel('Endpoint（HTTP / HTTPS）').fill(url);
    if (name === 'MinIO') {
      await card.getByLabel('原始文件 Bucket').fill('s62-originals');
      await card.getByLabel('处理产物 Bucket').fill('s62-artifacts');
      await card.getByLabel('图片及 Caption Bucket').fill('s62-assets');
      await replace(card, 'Access Key', 's62-user');
      await replace(card, 'Secret Key', 's62-disposable-objects');
    } else {
      await card.getByLabel('业务数据库').fill('s62_vectors');
      await replace(card, 'Token', 'root:Milvus');
    }
    await card.getByText('启用此服务').click();
    await expect(button('保存')).toBeDisabled();
    await button('测试草稿').click();
    await button('初始化专属资源').click({ timeout: 30000 });
    await page.getByRole('button', { name: '确认创建' }).click();
    await expect(card.getByText(/资源已初始化/)).toBeVisible({ timeout: 60000 });
    await button('测试草稿').click();
    await button('保存').click({ timeout: 30000 });
    await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
    await expect(title).toContainText('已配置');
    await expect(card.getByText('未测试')).toBeVisible();
    await expect(card.locator('input[type=password]')).toHaveCount(0);
    await button('测试当前配置').click();
    await expect(card.getByText('连接正常')).toBeVisible({ timeout: 30000 });
    await shot(page, name === 'MinIO' ? '03-minio' : '04-milvus');
    await title.click();
  }
  await shot(page, '01-collapsed');
});

test('MinerU revision conflict preserves draft until reload and never copies a successful test', async ({ page }) => {
  await login(page, 'settings/infrastructure');
  const { title, card, button } = service(page, 'MinerU');
  await title.click();
  const url = card.getByLabel(/VLM Server URL/);
  await expect(url).toHaveValue('http://vlm:8080/');
  await expect(button('初始化专属资源')).toHaveCount(0);
  await url.fill('http://vlm:8080');
  await expect(card.getByText(/未保存修改/)).toHaveCount(0);
  await button('测试当前配置').click();
  await expect(card.getByText('连接正常')).toBeVisible();
  await shot(page, '06-vlm');
  await card.getByText('启用此服务').click();
  await expect(title).toContainText('已配置');
  await shot(page, '07-unsaved');
  await button('取消').click();
  await url.fill('http://unauthorized:8080');
  await button('测试草稿').click();
  await expect(card.getByText('连接失败')).toBeVisible();
  await shot(page, '08-failed');
  await button('取消').click();
  await card.getByRole('combobox', { name: 'Backend' }).click();
  await page.getByRole('option', { name: 'pipeline' }).click();
  await expect(url).toHaveCount(0);
  await button('测试草稿').click();
  await expect(button('保存')).toBeEnabled();
  const endpoint = origin + '/api/v1/settings/infrastructure-runtime/mineru';
  const before = await (await page.request.get(endpoint)).json();
  expect(before.settings).toMatchObject({ backend: 'vlm-http-client', vlm_server_url: 'http://vlm:8080/' });
  const data = { expected_revision: before.revision, settings: { ...before.settings, enabled: false }, credentials: {} };
  const peer = await page.request.put(endpoint, { data, headers: { Origin: origin! } });
  expect(peer.status()).toBe(200);
  await button('保存').click();
  await expect(card.getByText(/配置已更新/)).toBeVisible();
  await expect(card.getByRole('combobox', { name: 'Backend' })).toHaveText('pipeline');
  await button('重新加载').click();
  await expect(title).toContainText('已停用');
  await expect(url).toHaveValue('http://vlm:8080/');
  await expect(card.getByText('未测试')).toBeVisible();
  await button('配置历史').click();
  await page.getByRole('button', { name: '载入 r1 为恢复草稿' }).click();
  await button('测试草稿').click();
  await button('保存').click();
  await expect(card.getByText('保存成功')).toBeVisible();
  await expect(card.getByRole('combobox', { name: 'Backend' })).toHaveText('pipeline');
  await shot(page, '05-pipeline');
  await button('配置历史').click();
  await expect(page.getByRole('dialog')).toContainText('恢复自 r1');
  await shot(page, '10-history');
  await page.getByRole('button', { name: '关闭' }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  await shot(page, '11-narrow');
});

test('Provider states, synthetic TLS probes, credential actions and history', async ({ page }) => {
  await login(page, 'models/providers');
  for (const [name, endpoint] of [['Local LlamaSwap','https://local-s4:8443/v1'], ['SiliconFlow','https://cloud-s4:8443/v1'], ['DeepSeek','https://deepseek-s4:8443']]) {
    const { title, card, button } = service(page, name);
    await title.click();
    await expect(title).toContainText('未配置');
    await card.getByLabel('Endpoint', { exact: true }).fill(endpoint);
    await replace(card, 'API Key', 's4-fixture-alpha');
    await card.getByText('启用 Provider').click();
    await button('测试草稿').click();
    await expect(card.getByText(/模型能力需独立验证/)).toBeVisible();
    await card.getByLabel('请求超时（秒）').fill('25');
    await expect(card.getByText('测试结果已失效')).toBeVisible();
    await button('保存').click();
    await expect(card.getByText('保存成功')).toBeVisible();
    await expect(card.getByText('未测试')).toBeVisible();
    await expect(title).toContainText('已配置');
    await expect(card.locator('input[type=password]')).toHaveCount(0);
    await replace(card, 'API Key', 's62-cancel-me');
    await button('取消').click();
    await expect(card.locator('input[type=password]')).toHaveCount(0);
    await card.getByLabel('请求超时（秒）').fill('26');
    await button('保存').click();
    await expect(card.getByText('保存成功')).toBeVisible();
    if (name === 'Local LlamaSwap') {
      await card.getByRole('combobox', { name: 'API Key 操作' }).click();
      await page.getByRole('option', { name: '清除' }).click();
      await button('保存').click();
      await expect(card.getByText('保存成功')).toBeVisible();
      await expect(card.getByText('凭据未设置')).toBeVisible();
    }
    await button('测试当前配置').click();
    await expect(card.getByText('连接正常')).toBeVisible();
    await button('配置历史').click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toContainText('api_key REPLACE');
    await expect(dialog).toContainText('api_key KEEP');
    if (name === 'Local LlamaSwap') await expect(dialog).toContainText('api_key CLEAR');
    await expect(dialog).not.toContainText('s4-fixture-alpha');
    await page.getByRole('button', { name: '关闭' }).click();
    if (name !== 'DeepSeek') await title.click();
  }
  await shot(page, '09-providers');
});

test('after restart the same services remain readable and stale Provider saves require reload', async ({ page }) => {
  await login(page, 'settings/infrastructure');
  for (const [name, revision] of [['MinIO', 1], ['Milvus', 1], ['MinerU', 4]] as const) {
    const { title, card, button } = service(page, name);
    await title.click();
    await expect(card.getByText('未测试')).toBeVisible();
    const response = page.waitForResponse(r => r.url().endsWith('/' + name.toLowerCase() + '/test-current'));
    await button('测试当前配置').click();
    expect(await (await response).json()).toMatchObject({ revision });
    await expect(card.getByText('连接正常')).toBeVisible();
    await title.click();
  }
  await page.goto(origin + '/ui-v2/#/models/providers');
  const { title, card, button } = service(page, 'SiliconFlow');
  await title.click();
  const timeout = card.getByLabel('请求超时（秒）');
  await expect(timeout).toHaveValue('26');
  await timeout.fill('31');
  const path = origin + '/api/v1/settings/provider-runtime';
  const previous = (await (await page.request.get(path)).json()).providers.find((p: {id: string}) => p.id === 'cloud');
  expect(previous.revision).toBe(2);
  const peer = await page.request.put(path + '/cloud', { headers: { Origin: origin! }, data: {
    expected_revision: previous.revision, settings: { ...previous.settings, timeout_seconds: 28 }, credentials: { api_key: { action: 'KEEP' } },
  } });
  expect(peer.status()).toBe(200);
  const rejected = page.waitForResponse(r => r.url().endsWith('/cloud/impact'));
  await button('保存').click();
  expect((await rejected).status()).toBe(409);
  await expect(timeout).toHaveValue('31');
  await expect(card.getByText('保存成功')).toHaveCount(0);
  await button('重新加载').click();
  await expect(timeout).toHaveValue('28');
  await button('配置历史').click();
  await page.getByRole('button', { name: '载入 r1 为恢复草稿' }).click();
  await expect(card.locator('input[type=password]')).toHaveCount(0);
  await button('保存').click();
  await expect(card.getByText('保存成功')).toBeVisible();
  await expect(timeout).toHaveValue('25');
  await button('配置历史').click();
  await expect(page.getByRole('dialog')).toContainText('恢复自 r1');
  await shot(page, '12-provider-history');
});
