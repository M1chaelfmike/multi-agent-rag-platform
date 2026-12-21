import { expect, test } from '@playwright/test';

test('文档处理与任务执行', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  const status = { source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true };
  const now = '2026-12-18T09:00:00Z';
  const policy = { settings: { target_stage: 'PUBLISHED', analyze_images: true }, revision: 3, maximum_open_stage: 'PUBLISHED' };
  await page.route('**/*', async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname.replace(/^\/api\/v1/, '');
    const reply = (json: object) => route.fulfill({ json });
    if (path.startsWith('/ui-v2/') || path.startsWith('/@')) return route.continue();
    if (path === '/auth/session') return reply({ principal_id: 'mock', employee_id: 'SA-001', name: '演示管理员', role: 'SUPER_ADMIN' });
    if (path === '/setup/status') return reply(status);
    if (path === '/settings/processing-defaults') {
      if (req.method() === 'PUT') {
        expect(req.postDataJSON().expected_revision).toBe(3);
        policy.settings = req.postDataJSON().settings;
        policy.revision++;
      }
      return reply(policy);
    }
    if (path === '/settings/worker-status') return reply({
      checked_at: now, worker: {
        status: 'healthy', instance_count: 1, last_heartbeat_at: now, heartbeat_ttl_seconds: 15,
        config_consistency: 'matched', basis_label: '实例心跳', reason: 'instance_heartbeat_fresh',
        instances: [{ worker_id: 'v5-document-01', role: 'active', activity: 'idle', heartbeat_at: now, fresh: true }],
      }, tasks: { available: true, scope: 'v5_document_update_jobs', waiting_claim: 3, running: 1, failed: 2,
        waiting_retry: 0, expired_lease: 0, failed_scope_note: '失败任务手动重试后直接进入待处理队列。' },
    });
    if (path.startsWith('/settings/')) errors.push(path);
    return reply({});
  });
  const shot = async (name: string) => {
    await page.mouse.move(1, 1);
    await page.waitForTimeout(350);
    await page.screenshot({ path: '../docs/assets/phase5/phase57d-' + name + '.png', animations: 'disabled', fullPage: true });
  };
  const click = (name: string) => page.getByRole('button', { name, exact: true }).click();
  await page.goto('/ui-v2/#/settings/processing');
  await expect(page.getByText('默认处理流程')).toBeVisible();
  await shot('processing');
  await click('编辑');
  await page.getByText('默认分析图片').click();
  await expect(page.getByText('跳过', { exact: true })).toBeVisible();
  await shot('edit');
  const select = async (name: string) => {
    await page.getByRole('combobox').click();
    await page.getByRole('option', { name }).click();
  };
  await select('图片分析');
  await expect(page.getByText(/以图片分析为目标/)).toBeVisible();
  await expect(page.getByRole('button', { name: '保存' })).toBeDisabled();
  await shot('validation');
  await select('文档切分');
  await shot('chunk');
  await click('保存');
  await expect(page.getByText('版本 4')).toBeVisible();
  await page.setViewportSize({ width: 390, height: 940 });
  await shot('narrow');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/ui-v2/#/settings/worker');
  await expect(page.locator('[data-worker-stat="waiting_claim"]')).toContainText('3');
  await shot('worker');
  await page.locator('summary').click();
  await expect(page.getByText(/v5-document-01/)).toBeVisible();
  await shot('advanced');
  await page.setViewportSize({ width: 390, height: 940 });
  await shot('worker-narrow');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect(errors).toEqual([]);
});
