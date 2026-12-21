import { expect, test } from '@playwright/test';
import type { Algorithm, Settings } from '../../src/api/chunking';

const registry: Algorithm[] = [{
  strategy_id: 'cdp_native', display_name: 'CDP Native V2', available: true,
  strategy_revision: '1+s7.9f1.2', identity: { tokenizer: 'test-offline' }, description: '按最终检索文本计量',
  config_fields: {
    min_tokens: { default: 120, minimum: 1, maximum: 1536 },
    target_tokens: { default: 768, minimum: 1, maximum: 1536 },
    max_tokens: { default: 1536, minimum: 1, maximum: 1536 },
    overlap_tokens: { default: 32, minimum: 0, maximum: 1535 },
  },
}];

test('SA settings, ADMIN run defaults and USER retrieval with Native V2', async ({ page }) => {
  let role = 'SUPER_ADMIN';
  let revision = 0;
  let settings: Settings = { default_strategy: 'cdp_native', strategies: Object.fromEntries(registry.map(i =>
    [i.strategy_id, { enabled: true, params: Object.fromEntries(Object.entries(i.config_fields).map(([k, v]) => [k, v.default])) }])) };
  const snapshots = [settings];
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error' && !message.text().includes('409')) errors.push(message.text()); });
  let submitted: unknown;
  let conflict = false;
  await page.route('**/*', async route => {
    const { pathname } = new URL(route.request().url());
    if (pathname.startsWith('/ui-v2/') || pathname.startsWith('/@')) return route.continue();
    const path = pathname.replace(/^\/api\/v1/, '');
    const reply = (json: object) => route.fulfill({ json });
    if (path === '/setup/status') return reply({ source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true });
    if (path === '/auth/session') return reply({ principal_id: 'mock-' + role, role, employee_id: 'test', name: 'Test' });
    if (path === '/settings/chunking' && role === 'SUPER_ADMIN') {
      if (route.request().method() === 'PUT') {
        if (conflict) return route.fulfill({ status: 409, json: { detail: 'CONFIGURATION_REVISION_CONFLICT' } });
        settings = route.request().postDataJSON().settings;
        snapshots.push(settings);
        revision++;
      }
      return reply({ registry, settings, revision });
    }
    if (path === '/settings/chunking/history') return reply(snapshots.slice(1).map((value, idx) => ({
      revision: idx + 1, changed_at: '2026-12-18T08:00:00Z', actor: 'test',
      changes: {
        ...(snapshots[idx].default_strategy !== value.default_strategy ? { default_strategy: {
          before: snapshots[idx].default_strategy, after: value.default_strategy,
        } } : {}),
        strategies: { before: snapshots[idx].strategies, after: value.strategies },
      },
    })).reverse());
    if (path === '/v5/retrieval/console/options') return reply({
      knowledge_bases: [], embedding_profiles: [{ profile_key: 'sample', display_name: '本地测试模型',
        provider: 'local', model: 'sample', dimension: 8, metric: 'cosine' }],
      chunkers: registry.map(({ strategy_id, display_name, strategy_revision }) => ({ strategy_id, display_name, strategy_revision })),
    });
    if (path === '/v5/tasks/chains') return reply({ total: 1, maximum_open_stage: 'CHUNK',
      stats: { pending_start: 1, queued: 0, running: 0, failed: 0, succeeded: 0 },
      items: [{ document_id: 'doc', document_code: 'DOC-01', document_name: '设备维护手册.md', extension: 'md',
        chain_key: 'doc:v1', source_version_id: 'v1', source_version_label: 'V1', upload_target_stage: 'CHUNK',
        target_stage: 'CHUNK', current_stage: 'UPLOAD', status: 'pending_start', run_count: 0, latest_run: null,
        can_start: true, updated_at: '2026-12-18T08:00:00Z' }] });
    if (path === '/v5/tasks/runs/start') {
      submitted = route.request().postDataJSON();
      return reply({ run: { run_id: 'run' }, action: 'start' });
    }
    if (path === '/chunking/strategies') return reply(registry.filter(i => settings.strategies[i.strategy_id].enabled)
      .map(i => ({ strategy_id: i.strategy_id, display_name: i.display_name, config_fields: i.config_fields,
        strategy_rev: i.strategy_revision, is_default: settings.default_strategy === i.strategy_id })));
    errors.push(path);
    return route.fulfill({ status: 403, json: {} });
  });
  const shot = async (name: string) => {
    await page.waitForTimeout(350);
    await page.screenshot({ path: (process.env.CDP_SCREENSHOT_DIR ?? '../docs/assets/phase5') + '/phase57-' + name + '.png', animations: 'disabled' });
  };
  const button = (name: string) => page.getByRole('button', { name, exact: true });
  await page.goto('/ui-v2/#/settings/chunking');
  await expect(page.getByRole('table', { name: '文档切分策略' })).toBeVisible();
  for (const width of [375, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }
  await shot('chunking');
  for (const item of registry) {
    await button(item.display_name + ' 参数设置').click();
    await expect(button('恢复默认参数')).toBeVisible();
    await shot(item.strategy_id);
    if (item.strategy_id === 'cdp_native') {
      await page.getByRole('spinbutton').last().fill('1200');
      await expect(button('保存')).toBeDisabled();
      await expect(page.getByText(/重叠必须小于目标长度/)).toBeVisible();
      await shot('invalid');
      await button('取消').click();
      await expect(page.getByText('放弃未保存的参数？')).toBeVisible();
      await page.getByRole('dialog').getByRole('button', { name: '取消' }).click();
      await button('恢复默认参数').click();
      await page.getByRole('spinbutton').nth(1).fill('950');
      await button('保存').click();
      await expect.poll(() => settings.strategies.cdp_native.params.target_tokens).toBe(950);
    } else await button('取消').click();
  }
  await expect(page.getByRole('radio')).toHaveCount(0);
  await expect(page.getByRole('switch')).toHaveCount(0);
  expect(settings.default_strategy).toBe('cdp_native');
  expect(settings.strategies.cdp_native.enabled).toBe(true);
  await button('CDP Native V2 参数设置').click();
  await page.getByRole('spinbutton').nth(1).fill('960');
  await button('保存').click();
  await expect.poll(() => settings.strategies.cdp_native.params.target_tokens).toBe(960);
  await button('配置历史').click();
  await expect(button('恢复').first()).toBeDisabled();
  await expect(page.getByText(/768 → 950/)).toBeVisible();
  await shot('history');
  await button('恢复').last().click();
  await expect(page.getByText('恢复配置 R1？')).toBeVisible();
  await button('取消').click();
  await button('关闭').click();
  conflict = true;
  await button('CDP Native V2 参数设置').click();
  await button('恢复默认参数').click();
  await button('保存').click();
  await expect(page.getByText(/配置已被其他管理员更新/)).toBeVisible();
  role = 'ADMIN';
  await page.goto('about:blank');
  await page.goto('/ui-v2/#/tasks');
  await button('启动').click();
  await expect(page.getByText(/使用 CDP Native V2/)).toBeVisible();
  await expect(page.getByLabel('自定义本次切分策略与参数')).toHaveCount(0);
  await expect(page.getByText(/Recursive Text Splitter|Token Window Splitter/)).toHaveCount(0);
  await shot('task');
  await button('确认执行').click();
  await expect.poll(() => submitted).toMatchObject({ document_id: 'doc', target_stage: 'CHUNK' });
  expect(submitted).not.toHaveProperty('chunkers');
  role = 'USER';
  await page.goto('about:blank');
  await page.goto('/ui-v2/#/retrieval');
  await expect(page.getByLabel('切分策略')).toHaveValue('CDP Native V2 · 1+s7.9f1.2');
  await expect(page.getByLabel('切分策略')).not.toBeEditable();
  await shot('user');
  expect(errors).toEqual([]);
});
