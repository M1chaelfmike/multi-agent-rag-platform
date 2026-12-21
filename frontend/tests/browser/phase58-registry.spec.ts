import { expect, test } from '@playwright/test';

test('模型管理、独立验证、影响范围和四项默认用途', async ({ page }) => {
  const evidence = (status = 'verified') => ({ status, source_registry_id: 'chat', can_verify: true, checked_at: '2026-12-17T09:20:00Z' });
  const providers = ['local','cloud'].map((id, index) => ({
    id, display_name: index ? 'SiliconFlow' : '本地推理服务', enabled: true,
    capabilities: ['chat','vlm_caption','embedding','reranker'],
  }));
  const models = [['chat','Qwen VL'],['embedding','BGE M3'],['reranker','BGE Reranker'],['chat','Qwen Plus']].map(([model_type, display_name], i) => ({
    id: String(i), identity_id: String(i), model_type, display_name, provider_id: i < 2 ? 'local' : 'cloud',
    api_model_name: display_name.toLowerCase().replaceAll(' ', '-'), configured_enabled: true, visible: true,
    lifecycle_state: 'enabled', row_version: 1, migration_issues: [], usable_for_existing: true, addable_features: [],
    configuration: { model_revision: 'v1', context_tokens: 8192 }, base_verification: evidence(),
    features: model_type === 'chat' ? { vision: evidence(i ? 'unsupported' : 'verified'), reasoning: evidence(),
      tool_calling: i ? evidence() : { ...evidence('failed'), error: '工具调用响应格式不符合要求' },
      json_object: evidence(), streaming: evidence() } : {},
  }));
  const binding = (index: number) => ({ model: { display_name: models[index].display_name, provider: models[index].provider_id }, status: 'available', reason: '可用' });
  const calls: string[] = [];
  const catalogs: string[] = [];
  await page.route('**/*', route => {
    const path = new URL(route.request().url()).pathname.replace(/^\/api\/v1/, '');
    if (path.startsWith('/ui-v2/') || path.startsWith('/@')) return route.continue();
    if (route.request().method() !== 'GET') calls.push(path);
    const reply = (json: object) => route.fulfill({ json });
    if (path === '/auth/session') return reply({ principal_id: 'mock', employee_id: 'SA-001', name: '演示管理员', role: 'SUPER_ADMIN' });
    if (path === '/setup/status') return reply({ source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true });
    if (path === '/models/admin/session') return reply({ authenticated: true, configured: true });
    if (path.includes('/catalog/')) {
      catalogs.push(path);
      return reply({ models: ['qwen-vl-next', 'qwen-3', 'bge-m3'] });
    }
    if (path === '/providers') return reply({ providers });
    if (path === '/models/registry') return reply({ models, preview_only: false, schema_version: 1 });
    if (path === '/models/registry/defaults') return reply({ chat: binding(0), vlm_caption: binding(0), knowledge_base: { embedding: binding(1), reranker: binding(2) } });
    if (path.endsWith('/disable-impact')) return reply({ dry_run: true, model_id: '1', capability: 'embedding', row_version: 1,
      impact_digest: 'a'.repeat(64), counts: { active_vector_indexes: 3 }, bound_knowledge_bases: [], warnings: [],
      references: { documents: 15, embedding_builds: 18, index_versions: 4, profiles: 2 }, blocked_capabilities: ['embedding'], preserved_capabilities: [], global_default_slots: ['embedding'] });
    return reply({});
  });
  const capture = (state: string) => page.screenshot({
    path: '../docs/assets/phase5/phase58-reg-' + state + '.png', animations: 'disabled', fullPage: true,
  });
  await page.goto('/ui-v2/#/models/registry');
  const name = page.getByRole('button', { name: 'Qwen VL' });
  await expect(name).toBeVisible();
  await capture('table');
  await page.getByRole('button', { name: /注册模型/ }).click();
  await expect(page.getByLabel('API Model ID')).toBeVisible();
  expect(catalogs).toEqual([]);
  await page.getByRole('button', { name: '获取目录' }).click();
  await expect(page.getByText(/目录共 3 个模型/)).toBeVisible();
  await page.getByLabel('API Model ID').click();
  await page.getByRole('option', { name: 'qwen-vl-next' }).click();
  await expect(page.getByLabel('显示名称')).toHaveValue('qwen-vl-next');
  expect(catalogs).toEqual(['/models/registry/catalog/local']);
  await capture('register');
  await page.getByText('取消').click();
  await name.click();
  await expect(page.getByText('基本信息')).toBeVisible();
  await capture('details');
  await page.getByRole('tab', { name: '能力验证' }).click();
  await expect(page.getByText(/工具调用响应/)).toBeVisible();
  await capture('failed');
  await page.getByRole('button', { name: '关闭', exact: true }).click();
  await page.getByLabel('停用模型').nth(1).click();
  await expect(page.getByText('文档：15')).toBeVisible();
  await capture('impact');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(390);
  await capture('mobile');
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/ui-v2/#/models/defaults');
  await expect(page.getByText('文本重排 Reranker')).toBeVisible();
  await capture('defaults');
  expect(calls).toEqual([]);
});
