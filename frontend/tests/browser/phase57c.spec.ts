import { expect, test } from '@playwright/test';

test('基础设施查看、草稿、版本和系统诊断', async ({ page }) => {
  const status = { source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true };
  const minio = { enabled: true, endpoint: 'https://storage.example.test', originals_bucket: 'originals', artifacts_bucket: 'artifacts', assets_bucket: 'images', timeout_seconds: 15 };
  const configs: Record<string, object> = {
    minio, milvus: { enabled: true, endpoint: 'http://vector.example.test:19530', database: 'documents', timeout_seconds: 15 },
    mineru: { enabled: true, endpoint: 'https://parse.example.test', backend: 'vlm-http-client', vlm_server_url: 'https://vlm.example.test',
      timeout_seconds: 90, poll_interval_seconds: 3, task_timeout_seconds: 900 },
  };
  const audit = { actor: 'SA-001', service: 'infrastructure.minio', timestamp: '2026-12-18T09:15:00+08:00',
    credential_fields: ['access_key'], actions: { access_key: 'unchanged' }, config_revision: '2' };
  let revision = 2;
  let conflict = false;
  const unexpected: string[] = [];
  const probes: string[] = [];
  page.on('pageerror', e => unexpected.push(e.message));
  await page.route('**/*', async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname.replace(/^\/api\/v1/, '');
    const reply = (json: object) => route.fulfill({ json });
    if (path.startsWith('/ui-v2/') || path.startsWith('/@')) return route.continue();
    if (path === '/auth/session') return reply({ principal_id: 'mock', employee_id: 'SA-001', name: '演示管理员', role: 'SUPER_ADMIN' });
    if (path === '/setup/status') return reply(status);
    if (path === '/settings/database-status') return reply({ ...status, revision: '20261218_0039', server_version: 170011 });
    if (path === '/settings/audit') return reply({ items: [
      { ...audit, id: 'audit-2', operation: 'resource_initialize_finished', success: false, error_code: 'INFRASTRUCTURE_RESOURCE_MISSING' },
      { ...audit, id: 'audit-1', operation: 'resource_initialize_started', success: true },
      { ...audit, id: 'audit-0', operation: 'future_operation', success: true },
    ] });
    if (path === '/settings/provider-runtime') return reply({ providers: [{ id: 'local', revision: 1, schema_version: 2, settings: { enabled: true } }] });
    if (path === '/settings/dynamic-config/infrastructure.minio/history') return reply([2, 1].map(r => ({
      revision: r, schema_version: 2, actor: audit.actor, changed_at: audit.timestamp, changes: { timeout_seconds: { before: 10, after: 15 } },
      credential_actions: {}, settings: minio,
    })));
    if (path === '/settings/dynamic-config/check-readiness') return reply({
      services: { minio: { revision, connected: false, code: 'INFRASTRUCTURE_CONNECTION_FAILED' }, milvus: { connected: true, revision: 2 },
        mineru: { connected: true, revision: 2 }, local: { connected: true, revision: 1 } },
      default_models: { knowledge_base: 'available', vlm_caption: 'available' },
      dependencies_ready: { worker: true, upload: false, parse: false, caption: false, index: false, vector_search: true },
    });
    const match = path.match(/^\/settings\/infrastructure-runtime\/(minio|mineru|milvus)(.*)$/);
    if (match) {
      const [, name, suffix] = match;
      if (suffix) probes.push(path);
      if (suffix === '/test-current' && name === 'minio') return route.fulfill({ status: 502, json: { detail: 'INFRASTRUCTURE_CONNECTION_FAILED' } });
      if (suffix === '/test-current') return reply({ revision: 2 });
      if (suffix === '/test') return reply({ proof: 'mock', missing: [] });
      if (req.method() === 'PUT') {
        expect(req.postDataJSON().expected_revision).toBe(revision);
        if (conflict) return route.fulfill({ status: 409, json: { detail: 'CONFIGURATION_REVISION_CONFLICT' } });
        configs[name] = req.postDataJSON().settings;
        revision++;
      }
      return reply({ revision: name === 'minio' ? revision : 2, schema_version: 2, settings: configs[name],
        credentials: name === 'minio' ? { access_key: 'configured', secret_key: 'configured' } : {} });
    }
    if (path.startsWith('/settings/') || path.startsWith('/setup/')) unexpected.push(path);
    return reply({});
  });
  const shot = async (name: string) => {
    await page.mouse.move(1, 1);
    await page.waitForTimeout(400);
    await page.screenshot({ path: '../docs/assets/phase5/phase57c-' + name + '.png', animations: 'disabled' });
  };
  const button = (name: string) => page.getByRole('button', { name, exact: true });
  const click = (name: string) => button(name).click({ timeout: 5000 });
  await page.goto('/ui-v2/#/settings/infrastructure');
  const names = ['PostgreSQL', 'MinIO', 'Milvus', 'MinerU'];
  for (const name of names) await expect(button('展开' + name)).toHaveAttribute('aria-expanded', 'false');
  await expect(page.getByText('已启用', { exact: true })).toHaveCount(3);
  expect(probes).toEqual([]);
  await shot('collapsed');
  for (const name of names) {
    await click('展开' + name);
    await expect(page.locator('dl:visible')).toHaveCount(1);
    await expect(page.locator('input:visible')).toHaveCount(0);
    await shot(name);
    if (name === 'MinerU') {
      await click('编辑');
      await shot('mineru-edit');
      await page.getByRole('combobox', { name: '解析后端' }).click();
      await page.getByRole('option', { name: 'pipeline' }).click();
      await expect(page.getByLabel('VLM 服务地址')).toHaveCount(0);
      await click('取消');
    }
    await click('收起' + name);
    await expect(page.locator('dl:visible')).toHaveCount(0);
  }
  await click('展开MinIO');
  await click('测试连接');
  await expect(page.getByText('最近测试失败')).toBeVisible();
  await shot('failed');
  await click('配置历史');
  await expect(page.getByText(/载入 r1/)).toBeVisible();
  await shot('history');
  await page.getByText(/载入 r1/).click();
  await expect(page.getByText(/已载入历史草稿/)).toBeVisible();
  await click('取消');
  await click('编辑');
  await shot('minio-edit');
  const replace = async () => {
    await page.getByRole('combobox', { name: 'Secret Key 操作' }).click();
    await page.getByRole('option', { name: '替换' }).click();
  };
  await replace();
  await page.getByLabel('新 Secret Key').fill('discard-me');
  await page.getByLabel('服务地址', { exact: true }).fill('https://draft.example.test');
  await click('取消');
  await expect(page.getByText(minio.endpoint, { exact: true })).toBeVisible();
  await click('编辑');
  await replace();
  await expect(page.getByLabel('新 Secret Key')).toHaveValue('');
  await click('取消');
  await click('编辑');
  const timeout = page.getByLabel('请求超时（秒）');
  await timeout.fill('20');
  await click('测试草稿');
  await expect(page.getByText('连接正常')).toBeVisible();
  await expect(page.getByText('最近测试失败')).toBeVisible();
  await timeout.fill('21');
  await expect(page.getByText('测试结果已失效')).toBeVisible();
  await expect(button('保存')).toBeDisabled();
  await click('测试草稿');
  await click('保存');
  await expect(page.getByText('r3', { exact: true })).toBeVisible();
  await click('编辑');
  await page.getByLabel('启用此服务').click();
  conflict = true;
  await click('保存');
  await expect(button('重新加载')).toBeVisible();
  await click('重新加载');
  await expect(button('编辑')).toBeEnabled();
  conflict = false;
  await click('编辑');
  await page.getByLabel('启用此服务').click();
  await click('保存');
  await expect(page.getByText('已停用', { exact: true })).toBeVisible();
  await click('编辑');
  await page.getByLabel('启用此服务').click();
  await click('测试草稿');
  await click('保存');
  await expect(page.getByText('r5', { exact: true })).toBeVisible();
  await page.goto('/ui-v2/#/settings/diagnostics');
  await click('检查依赖');
  await expect(page.getByText('上传 · 等待依赖')).toBeVisible();
  await expect(page.getByText('开始初始化资源')).toBeVisible();
  await expect(page.getByText('资源初始化完成')).toBeVisible();
  await expect(page.getByText('future_operation')).toBeVisible();
  await page.getByRole('row').filter({ hasText: 'Milvus' }).getByRole('button').click();
  await expect(page.getByText('服务不可用', { exact: true })).toBeVisible();
  await shot('diagnostics');
  await button('详情').first().click();
  await expect(page.getByText('INFRASTRUCTURE_RESOURCE_MISSING')).toBeVisible();
  await shot('audit');
  await click('关闭');
  await page.setViewportSize({ width: 390, height: 844 });
  const fits = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await fits();
  configs.minio = { ...minio, endpoint: 'https://' + 'long-address-'.repeat(14) + '.example.test' };
  await page.goto('about:blank');
  await page.goto('/ui-v2/#/settings/infrastructure');
  await click('展开MinIO');
  await expect(page.getByText(/long-address/)).toBeVisible();
  await shot('narrow');
  await fits();
  expect(unexpected).toEqual([]);
});
