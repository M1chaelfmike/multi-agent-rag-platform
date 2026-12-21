import { expect, test, type Page } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { URL } from 'node:url';

const fixture = process.env.CDP_V3_FIXTURE_URL;
const token = process.env.CDP_S6_ADMIN_TOKEN;
const site = '/ui-v2/#/';
const shots = resolve(process.cwd(), process.env.CDP_SCREENSHOTS_DIR ?? '../output/v4_1/screenshots');
test.skip(!fixture || !token, 'Requires disposable YAML API and PostgreSQL with a fixture admin session');
test.beforeEach(async ({ baseURL }) => {
  expect(process.env.CDP_V412_ISOLATED_BROWSER, 'Explicit disposable V4.1.2 fixture approval required').toBe('1');
  expect(baseURL).toBe(fixture);
  expect(['18181', '28182']).not.toContain(new URL(fixture!).port);
});

async function unlock(page: Page) {
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByLabel('管理 Token').fill(token!);
  await dialog.getByRole('button', { name: '解锁', exact: true }).click();
  await expect(page.getByText(/管理员已解锁/)).toBeVisible();
}

async function screenshot(page: Page, name: string) {
  await mkdir(shots, { recursive: true });
  await page.screenshot({ path: resolve(shots, name + '.png'), animations: 'disabled' });
}

test('secondary routes, refresh, active navigation and legacy bookmark', async ({ page }) => {
  await page.goto(site + 'models');
  await expect(page).toHaveURL(/#\/models\/registry$/);
  await expect(page.getByRole('navigation').getByRole('link', { name: '模型中心' })).toHaveAttribute('aria-current', 'page');
  await expect(page.getByTestId(/^canonical-model-/)).toHaveCount(0);
  await unlock(page);
  await page.getByRole('button', { name: '全部折叠' }).click();
  await expect(page.getByRole('button', { name: /DeepSeek \(deepseek\)/ })).toHaveAttribute('aria-expanded', 'false');
  await page.getByRole('button', { name: '全部展开' }).click();
  await expect(page.getByRole('button', { name: /DeepSeek \(deepseek\)/ })).toHaveAttribute('aria-expanded', 'true');
  await page.getByRole('button', { name: '全部折叠' }).click();
  await screenshot(page, 'v4-1-registry');
  await page.getByRole('navigation').getByRole('button', { name: '系统设置' }).click();
  await page.getByRole('navigation').getByRole('link', { name: '基础设施' }).click();
  await page.reload();
  await expect(page.getByRole('navigation').getByRole('link', { name: '基础设施' })).toHaveAttribute('aria-current', 'page');
  await expect(page.getByRole('heading', { name: '基础设施' })).toBeVisible();
  await page.setViewportSize({ width: 660, height: 860 });
  await page.getByRole('navigation').getByRole('button', { name: '系统设置' }).click();
  await page.getByRole('menuitem', { name: '工作流模型配置' }).click();
  await expect(page).toHaveURL(/#\/agent\/workflows$/);
});

test('settings preview is revisioned, authenticated and unapplied', async ({ page }) => {
  await page.goto(site + 'settings/infrastructure');
  expect((await page.request.get('/api/v1/settings/infrastructure')).status()).toBe(401);
  await unlock(page);
  // Bootstrap owns the database target. Its UI cannot submit a different host.
  const pg = page.getByRole('button', { name: /^PostgreSQL/ });
  await pg.click();
  for (const [name, value] of Object.entries({ 连接状态: '已连接', 初始化状态: '已初始化', 配置方式: '启动配置' })) {
    const field = page.getByRole('textbox', { name, exact: true });
    await expect(field).toHaveValue(value);
    await expect(field).not.toBeEditable();
  }
  await page.getByRole('button', { name: '测试当前配置' }).click();
  await expect(page.getByText('连接正常', { exact: true })).toBeVisible();
  await pg.click();
  for (const name of ['MinIO', 'Milvus', 'MinerU', 'Local LlamaSwap']) {
    if (name === 'Local LlamaSwap') await page.goto(site + 'models/providers');
    const title = page.getByRole('button', { name: new RegExp('^' + name) });
    await title.click();
    const card = title.locator('xpath=ancestor::*[contains(@class,"MuiAccordion-root")]');
    const response = page.waitForResponse((res) => res.url().endsWith('/test-current'));
    await card.getByRole('button', { name: '测试当前配置' }).click();
    expect((await response).ok()).toBeTruthy();
    await expect(card.getByText('连接正常', { exact: true })).toBeVisible();
    if (name === 'Local LlamaSwap') await screenshot(page, 'v4-1-provider-management');
    await title.click();
  }
  // Use an editable YAML field to exercise revisioned preview without applying it.
  await page.goto(site + 'settings/worker');
  const readWorker = async () => (await page.request.get('/api/v1/settings/worker')).json();
  const before = await readWorker();
  const poll = page.getByLabel('队列轮询间隔（秒）');
  if (!await poll.isVisible()) await page.getByRole('button', { name: /^Worker 配置/ }).click();
  const previous = await poll.inputValue();
  await poll.fill(Number(previous) === 2 ? '3' : '2');
  await page.getByRole('button', { name: '校验并预览差异' }).click();
  await expect(page.getByText('已校验 · 等待宿主机应用配置', { exact: true })).toBeVisible();
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: '下载配置 Patch' }).click();
  expect((await download).suggestedFilename()).toBe('cdp-config-candidate.json');
  await screenshot(page, 'v4-1-settings-preview');
  const after = await readWorker();
  expect(after.revision).toBe(before.revision);
  expect(after.fields).toEqual(before.fields);
  expect(await page.evaluate((secret) => Object.values(localStorage).includes(secret), token!)).toBe(false);
  await page.goto(site + 'settings/diagnostics');
  // Managed Workers publish instance heartbeats, including while on standby.
  const providers = await (await page.request.get('/api/v1/settings/provider-runtime')).json();
  for (const id of ['deepseek', 'cloud']) {
    expect(providers.providers.find((p: { id: string }) => p.id === id)).toMatchObject({ revision: 0 });
  }
  await page.getByRole('button', { name: '检查依赖' }).click();
  await expect(page.getByText('Worker 心跳 · 依赖就绪', { exact: true })).toBeVisible({ timeout: 60000 });
  const { worker } = await (await page.request.get('/api/v1/settings/worker-status')).json();
  expect(worker).toMatchObject({ config_consistency: 'matched', status: 'healthy' });
  expect(worker.worker_shared_digest).toBeTruthy();
  expect(worker.worker_shared_digest).toBe(worker.api_shared_digest);
  await expect(page.getByRole('row').filter({ hasText: 'worker' }).filter({ hasText: 'validated_unapplied' }).first()).toBeVisible();
  await screenshot(page, 'v4-1-diagnostics');
});

test('register Chat, add independent Vision, explicitly verify and save a node profile', async ({ page }) => {
  await page.goto(site + 'models/registry');
  await unlock(page);
  // A fresh synthetic Local model is required. Never auto-adopt a historical Caption-only identity.
  const apiName = 's6-v412-workflow-chat';
  await page.getByRole('button', { name: '新增模型' }).click();
  let dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: 'Provider' }).click();
  await page.getByRole('option', { name: /Local LlamaSwap/ }).click();
  await dialog.getByRole('combobox', { name: '模型类型' }).click();
  await page.getByRole('option', { name: 'Chat', exact: true }).click();
  await dialog.getByRole('textbox', { name: 'API Model ID' }).fill(apiName);
  await dialog.getByRole('textbox', { name: '显示名称' }).fill('S6 V412 Workflow Chat');
  await dialog.getByRole('button', { name: '保存', exact: true }).click();
  await expect(dialog).toHaveCount(0);
  const model = page.locator(`[data-model-api-name="${apiName}"]`);
  await expect(model).toHaveCount(1);
  await model.getByRole('button', { name: '添加能力' }).click();
  dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: '扩展能力' }).click();
  await page.getByRole('option', { name: 'Vision', exact: true }).click();
  await dialog.getByRole('button', { name: '保存', exact: true }).click();
  await expect(dialog).toHaveCount(0);
  await expect(model.getByRole('button', { name: /^Chat，待验证/ })).toBeVisible();
  await expect(model.getByRole('group', { name: '模型能力' }).getByRole('button', { name: /^Vision，/ })).toBeVisible();
  for (const capability of ['Chat', 'Vision']) {
    await model.getByRole('button', { name: new RegExp(`^${capability}，`) }).click();
    dialog = page.getByRole('dialog');
    await expect(dialog.getByRole('heading')).toContainText(`验证 ${capability}`);
    await dialog.getByRole('button', { name: '确认验证' }).click();
    await expect(dialog.getByText('验证通过', { exact: true })).toBeVisible({ timeout: 20000 });
    await dialog.getByRole('button', { name: '关闭', exact: true }).click();
    await expect(model.getByRole('button', { name: new RegExp(`^${capability}，验证通过`) })).toBeVisible();
  }
  if (await model.getByRole('button', { name: '启用模型', exact: true }).count()) {
    await model.getByRole('button', { name: '启用模型', exact: true }).click();
    await page.getByRole('dialog').getByRole('button', { name: '确认启用模型' }).click();
  }
  await expect(model.getByRole('button', { name: '停用模型', exact: true })).toBeVisible();
  await expect(model).toHaveCount(1);
  await screenshot(page, 'v4-1-multi-capability');
  await page.goto(site + 'models/observations');
  await page.getByRole('combobox', { name: '读取模型审计事件' }).click();
  await page.getByRole('option', { name: /S6 V412 Workflow Chat/ }).click();
  dialog = page.getByRole('dialog');
  await expect(dialog.getByText('验证通过', { exact: true })).toBeVisible();
  await dialog.getByRole('button', { name: 'Vision（历史 Caption 记录）' }).click();
  await expect(dialog.getByText('验证通过', { exact: true })).toBeVisible();
  await dialog.getByRole('button', { name: '关闭', exact: true }).click();
  await page.goto(site + 'agent/node-model-profiles');
  await page.getByRole('link', { name: 'Fixture Workflow A' }).click();
  await expect(page.getByText('无需模型')).toBeVisible();
  await page.getByRole('row').filter({ hasText: 'primary · Chat' }).getByRole('button', { name: '配置' }).click();
  await page.getByRole('combobox', { name: /^模型(?: |$)/ }).click();
  await page.getByRole('option', { name: /S6 V412 Workflow Chat \/ local/ }).click();
  await page.getByRole('spinbutton', { name: 'Max Tokens' }).fill('32');
  await page.getByRole('button', { name: '校验配置' }).click();
  await expect(page.getByText('配置校验通过')).toBeVisible();
  await screenshot(page, 'v4-1-profile-editor');
  await page.getByRole('button', { name: '保存并启用' }).click();
  await expect(page.getByText('配置就绪', { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByRole('row').filter({ hasText: 'primary · Chat' })).toContainText('配置就绪');
  await screenshot(page, 'v4-1-node-profiles');
  await page.getByRole('link', { name: '全部工作流模型配置' }).click();
  await page.getByRole('link', { name: 'Fixture Workflow B' }).click();
  await expect(page.getByRole('row').filter({ hasText: 'primary · Chat' })).toContainText('未配置');
  await expect(page.getByText('review · Chat')).toHaveCount(0);
});
