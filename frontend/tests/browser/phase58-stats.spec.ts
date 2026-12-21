import { expect, test } from '@playwright/test';

test('统计与明细仅展示实际尝试的安全元数据', async ({ page }) => {
  const unexpected: string[] = [];
  const requests: URL[] = [];
  const model = { model_id: 'chat-01', model_name: '示例对话模型', provider_id: 'local', provider_name: '示例服务商',
    purpose: 'chat', verification: false };
  const metrics = { requests: 2, successes: 1, average_ms: 420, input_tokens: 128, output_tokens: 32,
    total_tokens: 160, input_known: 1, output_known: 1, total_known: 1 };
  const attempt = { ...model, actor_id: 'demo', logical_id: 'request-001', batch_id: 'batch-01', job_id: 'job-01',
    resource_id: 'resource-01', estimated: false };
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    const path = url.pathname.replace(/^\/api\/v1/, '');
    if (url.origin === new URL(page.url() === 'about:blank' ? url : page.url()).origin &&
      (path.startsWith('/ui-v2/') || path.startsWith('/@'))) return route.continue();
    const reply = (json: object) => route.fulfill({ json });
    if (path === '/setup/status') return reply({ source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true });
    if (path === '/auth/session') return reply({ principal_id: 'demo', role: 'SUPER_ADMIN', employee_id: 'demo', name: 'Demo' });
    if (path === '/models/admin/session') return reply({ authenticated: true, actor: 'demo', auth_mode: 'identity' });
    if (path === '/models/registry') return reply({ models: [], schema_version: 1, preview_only: false });
    if (path === '/model-calls') {
      requests.push(url);
      return reply({ summary: { ...metrics, groups: 1, logical_requests: 1 }, usage: [{ ...model, ...metrics }],
        items: [
          { ...attempt, ...metrics, called_at: '2026-12-18T03:21:09Z', attempt_id: 'attempt-02', retry_count: 1, success: true, latency_ms: 540 },
          { ...attempt, called_at: '2026-12-18T03:21:07Z', attempt_id: 'attempt-01', retry_count: 0, success: false,
            latency_ms: 300, error_code: 'PROVIDER_TIMEOUT', total_tokens: null },
        ] });
    }
    unexpected.push(path);
    return route.abort();
  });
  await page.clock.setFixedTime(new Date('2026-12-18T04:00:00Z'));
  await page.goto('/ui-v2/#/models/observations');
  await expect(page.getByText('模型使用统计', { exact: true })).toBeVisible();
  await expect(page.getByText('未知', { exact: true })).toBeVisible();
  await expect(page.getByText('覆盖 1 / 2', { exact: true })).toHaveCount(2);
  await expect(page.getByText('模型配置操作审计')).toBeVisible();
  const capture = (suffix: string) => page.screenshot({ animations: 'disabled', fullPage: true,
    path: '../docs/assets/phase5/phase58-stats' + suffix + '.png' });
  await capture('');
  await page.getByRole('button', { name: '详情' }).last().click();
  await expect(page.getByText('PROVIDER_TIMEOUT')).toBeVisible();
  await capture('-detail');
  await page.getByRole('button', { name: '关闭' }).click();
  await page.getByLabel('服务商', { exact: true }).fill('local');
  await page.getByRole('button', { name: '查询', exact: true }).click();
  await expect.poll(() => requests.at(-1)?.searchParams.get('provider')).toBe('local');
  expect(unexpected).toEqual([]);
});
