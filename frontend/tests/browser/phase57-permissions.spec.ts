import { expect, test } from '@playwright/test';

const restricted = [
  '/models', '/models/registry', '/models/providers', '/models/defaults', '/models/observations',
  '/agent/node-model-profiles', '/agent/workflows', '/agent/workflows/example/1',
  '/settings/infrastructure', '/settings/processing', '/settings/worker', '/settings/chunking',
  '/settings/diagnostics', '/retrieval/settings',
];

for (const initial of ['USER', 'ADMIN', 'SUPER_ADMIN'] as const) {
  test(`system management navigation and deep links for ${initial}`, async ({ page }) => {
    let role: string = initial;
    const unexpected: string[] = [];
    const calls: string[] = [];
    const errors: string[] = [];
    const status = { source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true };
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
    await page.route('**/*', async route => {
      const { pathname } = new URL(route.request().url());
      if (pathname.startsWith('/ui-v2/') || pathname.startsWith('/@')) return route.continue();
      const path = pathname.replace(/^\/api\/v1/, '');
      const reply = (json: object) => route.fulfill({ json });
      if (path === '/setup/status') return reply(status);
      if (path === '/auth/session') return reply({ principal_id: 'mock-' + role, role, employee_id: 'test', name: 'Test' });
      calls.push(path);
      if (role === 'SUPER_ADMIN') {
        if (path === '/models/admin/session') return reply({ authenticated: true, actor: 'mock', auth_mode: 'identity' });
        if (path === '/agent/workflows') return reply({ workflows: [
          { graph_key: 'example', graph_version: '1', title: '测试工作流', description: '测试', kind: 'registered', nodes: [] },
        ] });
        if (path === '/models/registry') return reply({ models: [], schema_version: 1, preview_only: false });
        if (path === '/providers') return reply({ providers: [] });
        if (path === '/settings/database-status') return reply({ ...status, revision: 'private-revision', server_version: 170011 });
        if (path === '/settings/provider-runtime') return reply({ providers: [] });
        if (path.startsWith('/settings/infrastructure-runtime/')) return reply({ revision: 0, credentials: {} });
        if (path === '/settings/audit') return reply({ items: [] });
      }
      unexpected.push(path);
      return route.fulfill({ status: 403, json: {} });
    });
    const group = (name: string) => page.getByRole('button', { name, exact: true });
    const hidden = async () => {
      await expect(page).toHaveURL(/#\/$/);
      await expect(group('系统设置')).toHaveCount(0);
      await expect(group('模型')).toHaveCount(0);
      await expect(group('Agent')).toHaveCount(0);
      await expect(page.getByRole('link', { name: '工作流模型配置' })).toHaveCount(0);
      await expect(page.getByRole('link', { name: '智能工作台' })).toHaveCount(role === 'ADMIN' ? 1 : 0);
      await expect(page.getByRole('link', { name: '用户管理' })).toHaveCount(role === 'ADMIN' ? 1 : 0);
      await expect(page.getByText(/private-revision/)).toHaveCount(0);
    };
    await page.goto('/ui-v2/#/models/registry');
    if (initial === 'SUPER_ADMIN') {
      await expect(group('系统设置')).toBeVisible();
      await expect(group('模型')).toBeVisible();
      await expect(page.getByText('没有符合条件的模型。')).toBeVisible();
      await expect.poll(() => calls).toContain('/models/registry');
      await expect(group('Agent')).toHaveCount(0);
      await expect(page.getByRole('link', { name: '智能工作台' })).toHaveCount(1);
      await group('系统设置').click();
      await page.getByRole('link', { name: '工作流模型配置', exact: true }).click();
      await expect(page).toHaveURL(/#\/agent\/workflows$/);
      await expect(page.getByRole('link', { name: '测试工作流' })).toBeVisible();
      await page.goto('/ui-v2/#/agent/node-model-profiles');
      await expect(page).toHaveURL(/#\/agent\/workflows$/);
      await page.getByRole('link', { name: '系统诊断', exact: true }).click();
      await expect(page.getByText('PostgreSQL')).toBeVisible();
      await expect(page.getByText(/private-revision/)).toBeVisible();
      await expect.poll(() => calls).toContain('/settings/audit');
      role = 'ADMIN';
      await page.evaluate(() => window.dispatchEvent(new Event('visibilitychange')));
      await hidden();
    } else {
      await hidden();
      await group('检索').click();
      await expect(page.getByRole('navigation').getByRole('link', { name: '检索实验台' })).toBeVisible();
      await expect(page.getByRole('link', { name: '检索设置' })).toHaveCount(0);
      for (const path of restricted) {
        await page.goto('/ui-v2/#' + path);
        await hidden();
      }
      expect(calls).toEqual([]);
    }
    expect(unexpected).toEqual([]);
    expect(errors).toEqual([]);
  });
}
