import { expect, test, type APIRequestContext, type Page } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import type { Chunk, KnowledgeBase, LibraryDocument, Page as ApiPage, ProcessingRun, RunContent } from '../../src/api/types';

const site = '/ui-v2/#/';
const shots = resolve(process.cwd(), process.env.CDP_SCREENSHOTS_DIR ?? '../output/frontend-v2/screenshots');
const writeAttempts: string[] = [];

async function screenshot(page: Page, name: string) {
  await mkdir(shots, { recursive: true });
  await page.screenshot({ path: resolve(shots, name + '.png'), animations: 'disabled', fullPage: false });
}
async function read<T>(request: APIRequestContext, path: string): Promise<T> {
  const result = await request.get('/api/v1' + path);
  expect(result.ok(), path).toBeTruthy();
  return result.json() as Promise<T>;
}
async function fixture(request: APIRequestContext, minChunks = 1) {
  const libraries = await read<ApiPage<KnowledgeBase>>(request, '/knowledge-bases?status=active&limit=3');
  for (const kb of libraries.items) {
    const docs = await read<ApiPage<LibraryDocument>>(request, '/knowledge-bases/' + kb.id + '/documents?limit=1');
    for (const doc of docs.items) {
      const runs = await read<ApiPage<ProcessingRun>>(request, '/processing-runs?limit=2&status=completed&document_id=' + doc.id);
      for (const run of runs.items) {
        const result = await request.get('/api/v1/processing-runs/' + run.id + '/content');
        if (result.ok()) {
          const content = await result.json() as RunContent;
          if ((content.chunk_builds[0]?.chunk_count ?? 0) >= minChunks) return { kb, doc, run, content };
        }
      }
    }
  }
  throw new Error('浏览器真实读取测试需要至少一个有完成记录和 Chunk 的活动知识库。');
}
test.beforeEach(async ({ page }) => {
  writeAttempts.length = 0;
  await page.route('**/api/v1/**', async (route) => {
    if (route.request().method() === 'GET') await route.continue();
    else { writeAttempts.push(route.request().url()); await route.abort(); }
  });
});
test.afterEach(() => expect(writeAttempts).toEqual([]));

test('changing chunks replaces the ID and preview without accumulating rows', async ({ page, request }) => {
  const { doc, run, content } = await fixture(request, 3);
  const build = content.chunk_builds[0];
  const { items } = await read<{ items: Chunk[] }>(request, '/processing-runs/' + run.id + '/chunk-builds/' + build.id + '/chunks?limit=3');
  const [first, second, third] = items;
  await page.goto(site + 'documents/' + doc.id + '?tab=chunks&run=' + run.id);
  const details = page.locator('.split-chunks > :last-child');
  await expect(details.locator('.copy-id')).toHaveText([first.id]);

  for (const chunk of [second, third, first]) {
    const number = chunk.chunk_index + 1;
    await page.locator('.split-chunks').getByRole('button', { name: new RegExp('^#' + number + '\\s') }).click();
    await expect(details.getByRole('heading', { name: 'Chunk #' + number, exact: true })).toBeVisible();
    await expect(details.locator('.copy-id')).toHaveText([chunk.id]);
    await expect(details.getByRole('button', { name: '复制标识' })).toHaveCount(1);
    await expect(details.locator('.md-preview')).toHaveCount(1);
    await expect(details.locator('.md-preview')).not.toBeEmpty();
  }
});

test('caption regeneration submits a different model and language and opens the new run', async ({ page, request }) => {
  const { doc, run } = await fixture(request);
  const draft = 'dddddddd-dddd-4ddd-8ddd-dddddddddddd';
  const original = { provider: 'cloud', model: 'original-vision', purpose: 'vlm_caption', status: 'unchecked', enabled: true };
  const selected = { provider: 'local', model: 'another-vision', purpose: 'vlm_caption', status: 'unchecked', enabled: true };
  let sent: unknown;
  await page.route('**/api/v1/models', (route) => route.fulfill({ json: { models: [original, selected] } }));
  await page.route('**/api/v1/processing-runs/' + run.id, (route) => route.fulfill({
    json: { ...run, model_config: original, caption_regeneration_image_count: 6 },
  }));
  await page.route('**/api/v1/processing-runs/' + run.id + '/regenerate-captions', (route) => {
    expect(route.request().method()).toBe('POST');
    sent = route.request().postDataJSON();
    return route.fulfill({ status: 202, json: { run_id: draft, source_run_id: run.id, status: 'queued' } });
  });
  await page.route('**/api/v1/processing-runs/' + draft, (route) => route.fulfill({
    json: { ...run, id: draft, status: 'queued', model_config: {
      ...selected, caption_language: 'en', regenerated_from_run_id: run.id,
    } },
  }));
  await page.goto(site + 'documents/' + doc.id + '?tab=markdown&run=' + run.id);
  await page.getByRole('button', { name: '重新生成图片解读' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: 'VLM Provider / Model' }).click();
  await page.getByRole('option', { name: 'Local / another-vision' }).click();
  await dialog.getByRole('combobox', { name: '解读语言' }).click();
  await page.getByRole('option', { name: '英文', exact: true }).click();
  await dialog.getByRole('button', { name: '提交重新生成' }).click();
  await expect(page).toHaveURL(new RegExp('run=' + draft));
  expect(sent).toMatchObject({ provider: 'local', model: 'another-vision', language: 'en', request_id: expect.any(String) });
  await expect(page.getByText('正在生成新的图片解读')).toBeVisible();
  await page.getByRole('button', { name: '查看原处理版本' }).click();
  await expect(page).toHaveURL(new RegExp('run=' + run.id));
  await expect(page.locator('.md-preview')).not.toBeEmpty();
});

test('real backend reads, resource routes, tabs and desktop layouts', async ({ page, request }) => {
  const { kb, doc, run, content } = await fixture(request);
  const scope = 'knowledge-bases/' + kb.id;
  await page.goto(site);
  await expect(page.getByRole('heading', { name: '概览', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: '最近的 PDF 处理' })).toBeVisible();
  await expect(page.locator('table tbody tr').first()).toBeVisible();
  await screenshot(page, '01-overview');

  await page.getByRole('button', { name: '知识库', exact: true }).click();
  await page.getByRole('link', { name: '知识库列表', exact: true }).click();
  await expect(page.getByRole('heading', { name: '知识库', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: kb.name, exact: true })).toBeVisible();
  await screenshot(page, '02-knowledge-bases');
  await page.getByRole('heading', { name: kb.name, exact: true }).getByRole('link').click();
  await expect(page).toHaveURL(new RegExp(scope + '$'));
  await expect(page.getByRole('heading', { name: '库内文档' })).toBeVisible();
  await expect(page.locator('table tbody tr').first()).toBeVisible();
  await screenshot(page, '03-knowledge-base-details');

  await page.getByRole('button', { name: '上传 PDF' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await screenshot(page, '04-upload-wizard');
  await page.locator('input[type=file]').setInputFiles([
    { name: 'layout-a.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4') },
    { name: 'layout-b.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4') },
  ]);
  await expect(page.getByText('layout-b.pdf')).toBeVisible();
  await page.getByRole('button', { name: '移除 layout-b.pdf' }).click();
  await expect(page.getByText('layout-b.pdf')).toHaveCount(0);
  await page.getByRole('button', { name: '下一步' }).click();
  await expect(page.getByText('高级选项')).toBeVisible();
  await screenshot(page, '04b-upload-configuration');
  await page.getByRole('button', { name: '取消', exact: true }).click();

  await page.goto(site + scope + '/documents/' + doc.id + '?run=' + run.id);
  await expect(page.getByRole('heading', { name: '文件元数据' })).toBeVisible();
  await page.getByRole('tab', { name: 'Markdown' }).click();
  await expect(page.locator('.md-preview')).not.toBeEmpty();
  await screenshot(page, '05-document-markdown');
  await page.getByRole('button', { name: 'Markdown 原文' }).click();
  expect((await page.locator('.markdown-source').textContent())?.trim()).toBe(content.markdown.trim());
  await page.getByRole('button', { name: '渲染视图' }).click();
  const image = page.locator('.md-preview img').first();
  if (await image.count()) {
    await image.scrollIntoViewIfNeeded();
    await expect.poll(() => image.evaluate((element: HTMLImageElement) => element.naturalWidth)).toBeGreaterThan(0);
    await image.click();
    await expect(page.getByRole('dialog').getByRole('heading', { name: '图片预览' })).toBeVisible();
    await screenshot(page, '05b-document-image');
    await page.getByRole('dialog').getByRole('button', { name: '关闭' }).click();
  }

  await page.getByRole('tab', { name: 'Chunks' }).click();
  await expect(page.getByRole('heading', { name: 'Chunk 列表' })).toBeVisible();
  await expect(page.locator('.split-chunks .md-preview')).not.toBeEmpty();
  await expect(page.locator('.split-chunks .md-preview')).toHaveCount(1);
  await screenshot(page, '06-document-chunks');
  if (content.chunk_builds.length > 1) {
    const build = content.chunk_builds[1];
    await page.getByRole('combobox', { name: 'ChunkBuild 版本' }).click();
    await page.getByRole('option', { name: new RegExp(build.id.slice(0, 8)) }).click();
    await expect(page).toHaveURL(new RegExp('build=' + build.id));
    await expect(page.locator('.split-chunks .md-preview')).not.toBeEmpty();
    await page.reload();
    await expect(page.getByRole('combobox', { name: 'ChunkBuild 版本' })).toContainText(build.id.slice(0, 8));
    await page.goBack();
    await expect(page).not.toHaveURL(new RegExp('build=' + build.id));
    await page.goForward();
    await expect(page).toHaveURL(new RegExp('build=' + build.id));
  }
  await page.getByRole('tab', { name: '向量索引' }).click();
  await expect(page.getByRole('heading', { name: '活动 Embedding 与索引' })).toBeVisible();
  await page.getByRole('tab', { name: '处理记录' }).click();
  await expect(page.getByRole('heading', { name: '历史处理记录' })).toBeVisible();

  await page.goto(site + 'tasks?kb=' + kb.id + '&run=' + run.id);
  await expect(page.getByText('任务详情', { exact: true })).toBeVisible();
  await expect(page.getByRole('listitem').filter({ hasText: 'MinerU 解析' })).toBeVisible();
  await page.getByRole('button', { name: '关闭任务详情' }).click();
  await screenshot(page, '07-tasks');

  await page.goto(site + 'models');
  await expect(page.getByRole('heading', { name: '模型中心', exact: true })).toBeVisible();
  // Read-only regression cannot unlock via POST. Verify either the explicit gate
  // or an already authenticated deployment's canonical view.
  const admin = await read<{ authenticated: boolean; configured: boolean }>(page.request, '/models/admin/session');
  if (admin.authenticated) {
    await expect(page.getByRole('button', { name: '刷新模型目录' })).toBeVisible();
  } else {
    await expect(page.getByText('请先解锁管理会话，查看统一模型目录。')).toBeVisible();
    await expect(page.getByTestId(/^canonical-model-/)).toHaveCount(0);
  }
  await screenshot(page, '08-models');

  for (const width of [1280, 1440, 1920]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.goto(site + 'retrieval?kb=' + kb.id);
    await expect(page.getByRole('heading', { name: '检索设置' })).toBeVisible();
    expect(await page.locator('body').evaluate((element) => element.scrollWidth)).toBeLessThanOrEqual(width);
    await screenshot(page, '09-retrieval-' + width);
    for (const route of ['knowledge-bases', scope, 'documents', 'tasks', 'models']) {
      await page.goto(site + route);
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
      expect(await page.locator('body').evaluate((element) => element.scrollWidth)).toBeLessThanOrEqual(width);
    }
  }
});

test('mocked auto-index upload sends the opt-in and links to the task centre', async ({ page, request }) => {
  const { kb } = await fixture(request);
  let payload = '';
  await page.route('**/api/v1/studio/upload-limits', (route) => route.fulfill({
    json: { max_files: 10, max_size_mb: 50, auto_index_supported: true },
  }));
  await page.route('**/api/v1/documents/upload', async (route) => {
    expect(route.request().method()).toBe('POST');
    payload = route.request().postData() ?? '';
    await route.fulfill({ status: 201, json: { batch_id: 'test-upload', total_documents: 1, processing_status: 'queued' } });
  });
  await page.goto(site + 'knowledge-bases/' + kb.id);
  await page.getByRole('button', { name: '上传 PDF' }).click();
  await page.locator('input[type=file]').setInputFiles({ name: 'sample.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4') });
  await page.getByRole('button', { name: '下一步' }).click();
  await page.getByRole('checkbox', { name: '解析完成后自动创建向量索引' }).check();
  await page.getByRole('button', { name: '下一步' }).click();
  await expect(page.getByText('1 个 PDF → ' + kb.name)).toBeVisible();
  await page.getByRole('button', { name: '提交上传' }).click();
  await expect(page.getByText('已接收 1 份 PDF', { exact: false })).toBeVisible();
  expect(payload).toContain('name="vlm_config"');
  expect(payload).toContain('name="auto_index"');
  expect(payload).toContain('filename="sample.pdf"');
  await page.getByRole('link', { name: '查看任务中心' }).click();
  await expect(page).toHaveURL(new RegExp('tasks\\?kb=' + kb.id));
});

test('mocked stale search, backend interruption and unavailable models', async ({ page, request }) => {
  const { kb, doc, content } = await fixture(request);
  const build = content.chunk_builds[0];
  let finishSlow: () => void = () => undefined;
  const slowFinished = new Promise<void>((done) => { finishSlow = done; });
  await page.route('**/api/v1/knowledge-bases/*/search', async (route) => {
    const body = route.request().postDataJSON() as { query: string };
    const slow = body.query === 'Slow first query';
    if (slow) await new Promise((done) => setTimeout(done, 850));
    const match = {
      chunk_id: 'sample-result', document_id: doc.id, chunk_build_id: build.id, chunk_index: 0,
      rank: 1, vector_rank: 1, vector_score: 0.827, rerank_score: null, text: body.query, heading_path: [body.query],
      block_kinds: ['paragraph'], source_start_line: 1, source_end_line: 5,
    };
    try {
      await route.fulfill({ status: 200, json: { matches: [match], result: 'SEARCHED', candidate_count: 1, ready_index_count: 1, reranker: null } });
    } finally {
      if (slow) finishSlow();
    }
  });
  await page.goto(site + 'retrieval?kb=' + kb.id);
  const form = page.getByRole('textbox', { name: '查询文本' });
  await form.fill('Slow first query');
  const firstSent = page.waitForRequest('**/api/v1/knowledge-bases/*/search');
  await page.getByRole('button', { name: '执行检索' }).click();
  await firstSent;
  await form.fill('Fast second query');
  await page.getByRole('button', { name: /执行查询|执行检索/ }).click();
  await expect(page.getByRole('button', { name: /Fast second query/ })).toBeVisible();
  await slowFinished;
  await expect(page.getByRole('button', { name: /Slow first query/ })).toHaveCount(0);
  await screenshot(page, '10-retrieval-simulated-results');

  // This scenario deliberately simulates a read-only admin session and registry failure state.
  await page.route('**/api/v1/models/admin/session', (route) => route.fulfill({ json: { configured: true, authenticated: true, actor: 'fixture', auth_mode: 'session' } }));
  await page.route('**/api/v1/models/registry', (route) => route.fulfill({ json: { schema_version: 1, preview_only: false, models: [{
    id: 'offline-id', identity_id: 'offline-identity', provider_id: 'local', api_model_name: 'simulated-offline-model', display_name: 'simulated-offline-model',
    model_type: 'embedding', visible: true, lifecycle_state: 'disabled', row_version: 1, base_verification: { status: 'unavailable', source_registry_id: 'offline-id' },
    legacy_caption_registry_id: null, migration_issues: [], configuration: {}, origin: 'user', configured_enabled: false, selectable: false, usable_for_existing: false,
    provider_error: 'MODEL_PROBE_FAILED', addable_features: [], features: {},
  }] } }));
  await page.goto(site + 'models');
  await page.reload();
  await expect(page.getByRole('button', { name: /^Embedding，验证不可用/ })).toBeVisible();
  await page.route('**/api/v1/knowledge-bases?**', (route) => route.abort('connectionrefused'));
  await page.goto(site + 'knowledge-bases');
  await expect(page.getByRole('alert').filter({ hasText: '无法连接后端' })).toBeVisible();
  await screenshot(page, '11-simulated-network-error');
});

test('hybrid exposes the actual ranked stages and timings', async ({ page, request }) => {
  const { kb, doc, content } = await fixture(request);
  await page.route('**/api/v1/knowledge-bases/*/search', async (route) => {
    expect(route.request().postDataJSON()).toMatchObject({ mode: 'hybrid', keyword_top_k: 10, rrf_k: 60 });
    await route.fulfill({ json: {
      mode: 'hybrid', result: 'SEARCHED', candidate_count: 1, ready_index_count: 1, reranker: null,
      timings_ms: { keyword: 9, fusion: 0.13, total: 12 },
      matches: [{
        chunk_id: 'sparse-hit', chunk_index: 0, chunk_build_id: content.chunk_builds[0].id, document_id: doc.id,
        rank: 1, keyword_rank: 1, keyword_score: 2.25, fusion_rank: 1, fusion_score: 0.0164, rerank_score: null,
        text: 'EMW-240', heading_path: ['Device setup'], block_kinds: ['paragraph'], source_start_line: 2, source_end_line: 3,
      }],
    } });
  });
  await page.goto(site + 'retrieval?kb=' + kb.id);
  await page.getByRole('combobox', { name: '召回策略' }).click();
  await page.getByRole('option', { name: '混合 RRF' }).click();
  await page.getByRole('textbox', { name: '查询文本' }).fill('EMW-240');
  await page.getByRole('button', { name: '执行检索' }).click();
  await expect(page.getByText('BM25 2.2500')).toBeVisible();
  await expect(page.getByText('RRF 0.0164')).toBeVisible();
  await expect(page.getByText(/总耗时 12 ms/)).toBeVisible();
  await expect(page.getByText(/COSINE/)).toHaveCount(0);
});

test('simulated comparison keeps paired parameters and resets on knowledge base switch', async ({ page, request }) => {
  const { kb, doc, content } = await fixture(request);
  const other = { ...kb, id: '11111111-1111-4111-8111-111111111111', name: '隔离测试知识库' };
  const embedding = { provider: 'local', model: 'comparison-embedding', dimension: 1024, purpose: 'embedding', paired_reranker: 'comparison-reranker', enabled: true, status: 'verified' };
  const reranker = { provider: 'local', model: 'comparison-reranker', purpose: 'reranker', enabled: true, status: 'verified' };
  await page.route('**/api/v1/knowledge-bases?**', (route) => route.fulfill({ json: { items: [kb, other], offset: 0, limit: 15, total: 2 } }));
  await page.route('**/api/v1/knowledge-bases/' + other.id, (route) => route.fulfill({ json: other }));
  await page.route('**/api/v1/knowledge-bases/*/embedding', (route) => route.fulfill({
    json: { binding: route.request().url().includes(other.id) ? null : embedding, indexed_documents: 1, rebuild: null },
  }));
  await page.route('**/api/v1/knowledge-bases/*/vector-indexes', (route) => route.fulfill({ json: { items: [] } }));
  await page.route('**/api/v1/models', (route) => route.fulfill({ json: { models: [embedding, reranker] } }));
  const received: { query: string; final_top_k: number; candidate_top_k: number; reranker?: { provider: string; model: string } }[] = [];
  await page.route('**/api/v1/knowledge-bases/*/search', (route) => {
    const body = route.request().postDataJSON();
    received.push(body);
    return route.fulfill({ json: {
      matches: [{
        chunk_id: 'comparison-result', chunk_index: 2, chunk_build_id: content.chunk_builds[0].id, document_id: doc.id,
        rank: 1, vector_rank: body.reranker ? 3 : 1, vector_score: 0.782, rerank_score: body.reranker ? 0.524 : null,
        heading_path: ['检索命中示例'], block_kinds: ['paragraph'], source_start_line: 10, source_end_line: 24, text: '供浏览器对比测试使用的模拟文本。',
      }],
      result: 'SEARCHED', candidate_count: 1, ready_index_count: 1, reranker: body.reranker ?? null,
    } });
  });
  await page.goto(site + 'retrieval?kb=' + kb.id);
  await page.getByRole('combobox', { name: '检索模式' }).click();
  await page.getByRole('option', { name: '对比两种模式' }).click();
  await expect(page.getByText('配对 Reranker · Local / comparison-reranker')).toBeVisible();
  await page.getByRole('textbox', { name: '查询文本' }).fill('compare');
  await page.getByRole('button', { name: '执行检索' }).click();
  await expect(page.getByText('上升 2', { exact: true })).toBeVisible();
  expect(received).toHaveLength(2);
  expect(received.find((item) => item.reranker)).toMatchObject({
    query: 'compare', candidate_top_k: 10, final_top_k: 5, reranker: { provider: 'local', model: 'comparison-reranker' },
  });
  await screenshot(page, '12-retrieval-simulated-compare');
  await page.getByRole('combobox', { name: '知识库' }).click();
  await page.getByRole('option', { name: other.name }).click();
  await expect(page.getByRole('textbox', { name: '查询文本' })).toHaveValue('');
  await expect(page.getByText('等待查询', { exact: true })).toBeVisible();
  await expect(page.getByText('检索命中示例', { exact: true })).toHaveCount(0);
});

test('simulated knowledge base and document management sends only the selected operations', async ({ page, request }) => {
  const { kb, doc } = await fixture(request);
  const created = { ...kb, id: '22222222-2222-4222-8222-222222222222', name: '浏览器测试知识库' };
  const calls: string[] = [];
  let createdVisible = false;
  await page.route('**/api/v1/knowledge-bases?**', (route) => route.fulfill({
    json: { items: createdVisible ? [created, kb] : [kb], total: createdVisible ? 2 : 1, offset: 0, limit: 12 },
  }));
  await page.route('**/api/v1/knowledge-bases', (route) => {
    expect(route.request().method()).toBe('POST');
    expect(route.request().postDataJSON()).toMatchObject({ name: created.name });
    calls.push('create-kb');
    createdVisible = true;
    return route.fulfill({ status: 201, json: created });
  });
  await page.route('**/api/v1/knowledge-bases/' + created.id, (route) => {
    if (route.request().method() === 'PATCH') {
      const change = route.request().postDataJSON();
      expect(change.description).toBe('模拟说明');
      calls.push('update-kb');
      return route.fulfill({ json: { ...created, ...change } });
    }
    expect(route.request().method()).toBe('DELETE');
    calls.push('delete-kb');
    createdVisible = false;
    return route.fulfill({ status: 204 });
  });
  const membership = '/knowledge-bases/' + kb.id + '/documents/' + doc.id;
  await page.route('**/api/v1' + membership, (route) => {
    calls.push(route.request().method() === 'PUT' ? 'attach-doc' : 'detach-doc');
    if (route.request().method() === 'PUT') return route.fulfill({ json: { kb_id: kb.id, document_id: doc.id, created: false } });
    expect(route.request().method()).toBe('DELETE');
    return route.fulfill({ status: 204 });
  });
  await page.route('**/api/v1/documents/' + doc.id, (route) => {
    if (route.request().method() === 'GET') return route.continue();
    expect(route.request().method()).toBe('PATCH');
    expect(route.request().postDataJSON()).toMatchObject({ title: '模拟文档标题' });
    calls.push('patch-doc');
    return route.fulfill({ json: { ...doc, title: '模拟文档标题' } });
  });
  await page.goto(site + 'knowledge-bases');
  await page.getByRole('button', { name: '创建知识库' }).click();
  await page.getByRole('textbox', { name: '名称' }).fill(created.name);
  await page.getByRole('combobox', { name: 'Embedding Provider' }).click();
  await page.getByRole('option', { name: 'Local', exact: true }).click();
  for (const label of ['Embedding Model', 'Reranker Model']) {
    await page.getByRole('combobox', { name: label }).click();
    await page.getByRole('option').filter({ hasNotText: /选择模型|使用默认/ }).first().click();
  }
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await expect(page.getByRole('heading', { name: created.name })).toBeVisible();
  await page.getByRole('button', { name: '更多操作 ' + created.name }).click();
  await page.getByRole('menuitem', { name: '编辑知识库' }).click();
  await page.getByRole('textbox', { name: '描述' }).fill('模拟说明');
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await page.getByRole('button', { name: '更多操作 ' + created.name }).click();
  await page.getByRole('menuitem', { name: '删除知识库' }).click();
  await expect(page.getByText('全局文档及其 PDF 处理历史会保留。', { exact: false })).toBeVisible();
  await page.getByRole('dialog').getByRole('button', { name: '删除知识库' }).click();
  await expect(page.getByRole('heading', { name: created.name })).toHaveCount(0);

  await page.goto(site + 'knowledge-bases/' + kb.id);
  await page.getByRole('button', { name: '添加已有文档' }).click();
  const name = doc.title ?? doc.original_filename ?? doc.id;
  await page.getByRole('dialog').getByRole('combobox', { name: '文档' }).click();
  await page.getByRole('option', { name, exact: true }).and(page.locator(`[data-value="${doc.id}"]`)).click();
  await page.getByRole('button', { name: '添加到知识库' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  const menu = page.getByRole('button', { name: '文档操作 ' + name });
  await menu.click();
  await page.getByRole('menuitem', { name: '编辑文档' }).click();
  await page.getByRole('textbox', { name: '标题' }).fill('模拟文档标题');
  await page.getByRole('button', { name: '保存文档' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await menu.click();
  await page.getByRole('menuitem', { name: '移出知识库' }).click();
  await page.getByRole('button', { name: '解除关联' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(calls).toEqual(['create-kb', 'update-kb', 'delete-kb', 'attach-doc', 'patch-doc', 'detach-doc']);
});

test('simulated indexing and retry preserve run, binding and replacement scopes', async ({ page, request }) => {
  const { kb, doc, run } = await fixture(request);
  const base = 'knowledge-bases/' + kb.id;
  const binding = { provider: 'local', model: 'source-embedding', dimension: 1024 };
  const target = { provider: 'local', model: 'target-embedding', dimension: 1024, purpose: 'embedding', enabled: true, status: 'verified' };
  const index = { id: 'existing-index', vector_scope_id: 'existing-scope', document_id: doc.id, chunk_count: 20, status: 'ready', model_config: binding };
  const events: string[] = [];
  await page.route('**/api/v1/' + base + '/embedding', (route) => route.fulfill({
    json: { binding, indexed_documents: 1, rebuild: null },
  }));
  await page.route('**/api/v1/' + base + '/embedding/rebuild', (route) => {
    expect(route.request().postDataJSON()).toEqual({ provider: target.provider, model: target.model });
    events.push('rebuild');
    return route.fulfill({ status: 202, json: { id: 'mock-rebuild', status: 'queued', target } });
  });
  await page.route('**/api/v1/' + base + '/vector-indexes/compatibility', (route) => {
    expect(route.request().postDataJSON()).toEqual({ run_id: run.id });
    events.push('compatibility');
    return route.fulfill({ json: { state: 'rebuild_required', index } });
  });
  await page.route('**/api/v1/' + base + '/vector-index-jobs', (route) => {
    if (route.request().method() === 'GET') return route.fulfill({ json: { items: [] } });
    expect(route.request().postDataJSON()).toEqual({ run_id: run.id, replaces_scope_id: index.vector_scope_id });
    events.push('replace');
    return route.fulfill({ status: 202, json: { result: 'QUEUED' } });
  });
  await page.route('**/api/v1/models', (route) => route.fulfill({ json: { models: [target] } }));
  await page.route('**/api/v1/processing-runs/' + run.id + '/retry', (route) => {
    events.push('retry');
    return route.fulfill({ status: 202, json: { run_id: run.id, status: 'queued' } });
  });
  await page.goto(site + base + '/documents/' + doc.id + '?tab=indexes');
  await page.getByRole('combobox', { name: '已完成的处理记录' }).click();
  await page.getByRole('option', { name: new RegExp(run.id.slice(0, 8)) }).click();
  await page.getByRole('button', { name: '检查兼容性' }).click();
  await page.getByRole('button', { name: '替换索引' }).click();
  expect(events).toEqual(['compatibility']);
  await page.getByRole('button', { name: '提交替换' }).click();
  await expect(page.getByText('索引任务已排队。')).toBeVisible();

  await page.goto(site + base + '/indexing');
  await page.getByRole('combobox', { name: '候选 Embedding 模型' }).click();
  await page.getByRole('option', { name: 'Local / target-embedding' }).click();
  await page.getByRole('button', { name: '提交安全重建' }).click();
  expect(events).toEqual(['compatibility', 'replace']);
  await page.getByRole('button', { name: '提交重建', exact: true }).click();
  await expect(page.getByText('已提交 Embedding 配置变更。')).toBeVisible();

  await page.route('**/api/v1/processing-runs/' + run.id, (route) => route.fulfill({
    json: { ...run, status: 'failed', can_retry: true, current_stage: 'mineru', error_message: '模拟解析失败' },
  }));
  await page.goto(site + 'tasks?run=' + run.id);
  await page.reload();
  await page.getByRole('button', { name: '断点重试' }).click();
  await expect(page.getByText('已提交断点重试。')).toBeVisible();
  expect(events).toEqual(['compatibility', 'replace', 'rebuild', 'retry']);
});
