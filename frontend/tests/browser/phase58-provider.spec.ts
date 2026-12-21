import { expect, test } from '@playwright/test';

test('服务商摘要、只读查看、编辑和取消', async ({ page }) => {
  const providers = ['local', 'cloud', 'deepseek', 'dashscope'].map((id, index) => ({
    id, display_name: ['Local LlamaSwap', 'SiliconFlow', 'DeepSeek', '阿里云百炼'][index],
    revision: 3, schema_version: 2, credentials: { api_key: 'configured' },
    settings: { endpoint: 'https://' + id + '.example.test/v1', enabled: index < 2, timeout_seconds: 90 },
  }));
  await page.route('**/*', async route => {
    const path = new URL(route.request().url()).pathname.replace(/^\/api\/v1/, '');
    if (path.startsWith('/ui-v2/') || path.startsWith('/@')) return route.continue();
    const reply = (json: object) => route.fulfill({ json });
    if (path === '/auth/session') return reply({ principal_id: 'mock', employee_id: 'SA-001', name: '演示管理员', role: 'SUPER_ADMIN' });
    if (path === '/setup/status') return reply({ source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true });
    if (path === '/settings/provider-runtime') return reply({ providers });
    if (path === '/models/registry') return reply({ schema_version: 1, preview_only: false,
      models: ['local', 'local', 'cloud'].map(provider_id => ({ provider_id })) });
    if (path === '/settings/provider-runtime/local/test-current') return reply({ revision: 3, model_count: 8 });
    return reply({});
  });
  await page.goto('/ui-v2/#/models/providers');
  await expect(page.getByText('本地 · 已注册模型 2')).toBeVisible();
  await expect(page.getByRole('button', { name: /^展开/ })).toHaveCount(4);
  const capture = (state: string) => page.screenshot({
    path: '../docs/assets/phase5/phase58-provider-' + state + '.png', animations: 'disabled', fullPage: true,
  });
  await capture('default');
  await page.getByRole('button', { name: '展开Local LlamaSwap' }).click();
  await expect(page.getByRole('link', { name: '查看对应模型' })).toHaveAttribute('href', /models\/registry\?provider=local$/);
  await expect(page.getByLabel('Endpoint')).toHaveCount(0);
  await page.getByRole('button', { name: '测试连接' }).click();
  await expect(page.getByText('最近测试成功')).toBeVisible();
  await expect(page.getByText('本地 · 已注册模型 2')).toBeVisible();
  await page.getByRole('button', { name: '编辑', exact: true }).click();
  await page.getByLabel('请求超时（秒）').fill('45');
  await capture('edit');
  await page.getByRole('button', { name: '取消' }).click();
  await expect(page.getByText('90', { exact: true }).first()).toBeVisible();
});
