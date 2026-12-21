import { expect, test, type APIRequestContext, type Page } from '@playwright/test';
import type { EmbeddingState, IndexJob, KnowledgeBase, Page as ApiPage, ProcessingRun, RegisteredModel, SearchResult, VectorIndex } from '../../src/api/types';

const fixtureUrl = process.env.CDP_V3_FIXTURE_URL;
const pdf = process.env.CDP_V3_FIXTURE_PDF;
const site = '/ui-v2/#/';
const retrievalBinding = process.env.CDP_S4_FIXTURE === '1';
test.skip(!fixtureUrl || !pdf, 'Requires the disposable V3 Docker services and generated PDF');

async function api<T>(request: APIRequestContext, path: string): Promise<T> {
  const response = await request.get('/api/v1' + path);
  expect(response.ok(), await response.text()).toBeTruthy();
  return response.json() as Promise<T>;
}

async function createLibrary(page: Page, name: string, local = false): Promise<KnowledgeBase> {
  await page.goto(site + 'knowledge-bases');
  await page.getByRole('button', { name: '创建知识库' }).click();
  await page.getByRole('textbox', { name: '名称' }).fill(name);
  if (retrievalBinding && local) {
    await page.getByRole('combobox', { name: 'Embedding Provider' }).click();
    await page.getByRole('option', { name: 'Local', exact: true }).click();
  }
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeEnabled();
  const [response] = await Promise.all([
    page.waitForResponse((response) => response.url().endsWith('/api/v1/knowledge-bases') && response.request().method() === 'POST'),
    page.getByRole('button', { name: '保存', exact: true }).click(),
  ]);
  expect(response.status(), await response.text()).toBe(201);
  return response.json() as Promise<KnowledgeBase>;
}

async function bind(page: Page, id: string) {
  await page.goto(site + 'knowledge-bases/' + id + '/indexing');
  await page.getByRole('combobox', { name: '候选 Embedding 模型' }).click();
  await page.getByRole('option', { name: /Local \/ qwen3-embedding-0.6b/ }).click();
  await page.getByRole('button', { name: '保存 Embedding 绑定' }).click();
  await expect(page.getByText('已提交 Embedding 配置变更。')).toBeVisible();
}

test('V3 browser workflow through PostgreSQL, MinIO and Milvus', async ({ page, request, baseURL }) => {
  test.setTimeout(180000);
  expect(baseURL).toBe(fixtureUrl);
  expect(fixtureUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
  const start = await api<ApiPage<KnowledgeBase>>(request, '/knowledge-bases?limit=1');
  expect(start.total, 'A fresh fixture database is required before writing').toBe(0);

  const v1 = await request.get('/ui/');
  const v2 = await request.get('/ui-v2/');
  expect(v1.ok()).toBeTruthy();
  expect(v2.ok()).toBeTruthy();
  const asset = (await v2.text()).match(/src="(\/ui-v2\/assets\/[^"]+)"/)?.[1];
  expect(asset).toBeTruthy();
  const bundle = await request.get(asset!);
  expect(bundle.status()).toBe(200);
  expect(bundle.headers()['cache-control']).toContain('immutable');

  const kb = await createLibrary(page, 'V3 isolated primary', true);
  const primaryBinding = await api<EmbeddingState>(request, '/knowledge-bases/' + kb.id + '/embedding');
  if (primaryBinding.binding) {
    const binding = primaryBinding;
    expect(binding.binding).toMatchObject({ provider: 'local', fingerprint_version: 2 });
    expect(binding.reranker_binding?.model?.provider).toBe('local');
    await page.goto(site + 'knowledge-bases/' + kb.id + '/indexing');
  } else await bind(page, kb.id);
  await page.getByRole('button', { name: '上传 PDF' }).click();
  await page.locator('input[type=file]').setInputFiles(pdf!);
  await page.getByRole('button', { name: '下一步' }).click();
  await page.getByRole('combobox', { name: 'VLM Provider / Model' }).click();
  await page.getByRole('option', { name: /Local \/ qwen3.5-4b/ }).click();
  await page.getByRole('checkbox', { name: '解析完成后自动创建向量索引' }).check();
  await page.getByRole('button', { name: '下一步' }).click();
  await page.getByRole('button', { name: '提交上传' }).click();
  await expect(page.getByText(/已接收 1 份 PDF/)).toBeVisible();

  const runsPath = '/processing-runs?limit=5&kb_id=' + kb.id;
  await expect.poll(async () => (await api<ApiPage<ProcessingRun>>(request, runsPath)).items[0]?.status,
    { timeout: 40000 }).toBe('completed');
  const run = (await api<ApiPage<ProcessingRun>>(request, runsPath)).items[0];
  const runPath = '/processing-runs/' + run.id;
  const detail = () => api<ProcessingRun>(request, runPath);
  await expect.poll(async () => (await detail()).auto_index?.[0]?.status, { timeout: 25000 }).toBe('failed');
  const initial = (await detail()).auto_index![0];
  expect(initial.job_id).toBeTruthy();

  await page.goto(site + 'tasks?run=' + run.id);
  await expect(page.getByText(/图片进度 1\/1/)).toBeVisible();
  await expect(page.getByText(/MinerU.* ms/)).toBeVisible();
  await page.getByRole('button', { name: '重试自动索引' }).click();
  await expect.poll(async () => (await detail()).auto_index?.[0]?.retrieval_ready, { timeout: 40000 }).toBe(true);
  const active = (await detail()).auto_index![0];
  expect(active.job_id).not.toBe(initial.job_id);
  expect((await detail()).attempt_count).toBe(run.attempt_count);
  const index = await api<IndexJob>(request, '/vector-index-jobs/' + active.job_id);
  expect(index.timings_ms).toEqual(expect.objectContaining({
    embedding: expect.any(Number), milvus_write: expect.any(Number), milvus_verify: expect.any(Number),
  }));

  const document = site + 'documents/' + run.document_id;
  await page.goto(document + '?tab=markdown&run=' + run.id);
  await expect(page.getByText(/A blue bar representing the calibration signal/)).toBeVisible();
  await page.goto(document + '?tab=chunks&run=' + run.id);
  await expect(page.getByRole('heading', { name: 'Chunk #1', exact: true })).toBeVisible();

  const searchPath = '/knowledge-bases/' + kb.id + '/search';
  await page.goto(site + 'knowledge-bases/' + kb.id + '/retrieval');
  await page.getByRole('textbox', { name: '查询文本' }).fill('EMW-240');
  for (const [choice, score] of [['向量', 'COSINE'], ['关键词 BM25', 'BM25'], ['混合 RRF', 'RRF']] as const) {
    await page.getByRole('combobox', { name: '召回策略' }).click();
    await page.getByRole('option', { name: choice, exact: true }).click();
    await page.getByRole('button', { name: '执行检索' }).click();
    await expect(page.getByText(new RegExp('^' + score + ' [0-9]')).first()).toBeVisible();
    await expect(page.getByText(/总耗时 .* ms/)).toBeVisible();
  }
  await page.getByRole('combobox', { name: '检索模式' }).click();
  await page.getByRole('option', { name: '对比两种模式' }).click();
  await page.getByRole('button', { name: '执行检索' }).click();
  await expect(page.getByRole('heading', { name: '重排序结果' })).toBeVisible();
  await expect(page.getByText(/^Rerank [0-9]/).first()).toBeVisible();

  const other = await createLibrary(page, 'V3 isolated secondary');
  const otherPath = '/knowledge-bases/' + other.id;
  const secondaryBinding = await api<EmbeddingState>(request, otherPath + '/embedding');
  if (secondaryBinding.binding) {
    const expectedProvider = retrievalBinding ? 'cloud' : 'local';
    expect(secondaryBinding.binding.provider).toBe(expectedProvider);
    expect(secondaryBinding.reranker_binding?.model?.provider).toBe(expectedProvider);
    await page.goto(site + 'knowledge-bases/' + other.id + '/indexing');
  } else await bind(page, other.id);
  await page.getByRole('tab', { name: '文档' }).click();
  await page.getByRole('button', { name: '添加已有文档' }).click();
  await page.getByRole('dialog').getByRole('combobox', { name: '文档' }).click();
  await page.getByRole('option', { name: /v3-fixture/ }).click();
  await page.getByRole('button', { name: '添加到知识库' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  const secondaryJob = await request.post('/api/v1/knowledge-bases/' + other.id + '/vector-index-jobs', { data: { run_id: run.id } });
  expect(secondaryJob.status(), await secondaryJob.text()).toBe(202);
  const second = (await secondaryJob.json()).job as IndexJob;
  await expect.poll(async () => (await api<IndexJob>(request, '/vector-index-jobs/' + second.id)).status, { timeout: 35000 }).toBe('completed');

  let supersededScope: string | undefined;
  if (retrievalBinding) {
    const before = await api<EmbeddingState>(request, otherPath + '/embedding');
    const indexes = await api<{ items: VectorIndex[] }>(request, otherPath + '/vector-indexes');
    supersededScope = indexes.items[0].vector_scope_id;
    const models = (await api<{ models: RegisteredModel[] }>(request, '/models')).models;
    const localEmbed = models.find((model) => model.provider === 'local' && model.purpose === 'embedding' && model.default)!;
    const localRank = models.find((model) => model.provider === 'local' && model.purpose === 'reranker' && model.default)!;
    const alternate = models.find((model) => model.model === 'fixture-cloud-alternate-reranker')!;
    await page.goto(site + 'knowledge-bases/' + other.id + '/indexing');
    await page.getByRole('combobox', { name: '默认 Reranker' }).click();
    await page.getByRole('option', { name: 'Fixture Cloud Ranker' }).click();
    await page.getByRole('button', { name: '保存 Reranker 绑定' }).click();
    await expect.poll(async () => (await api<EmbeddingState>(request, otherPath + '/embedding')).reranker_binding?.model_id).toBe(alternate.id);
    const after = await api<EmbeddingState>(request, otherPath + '/embedding');
    expect(after.binding).toEqual(before.binding);
    expect(after.rebuild).toBeNull();
    expect(await api(request, otherPath + '/vector-indexes')).toEqual(indexes);
    const search = await request.post('/api/v1' + otherPath + '/search', { data: { query: 'EMW-240', mode: 'hybrid', rerank_mode: 'default' } });
    expect(search.ok(), await search.text()).toBeTruthy();
    expect((await search.json()).reranker.registry_id).toBe(alternate.id);
    const mismatch = await request.post('/api/v1' + otherPath + '/search', { data: { query: 'EMW-240', rerank_mode: 'override', reranker_model_id: localRank.id } });
    expect(mismatch.status()).toBe(409);
    const rebuild = await request.post('/api/v1' + otherPath + '/embedding/rebuild', { data: {
      embedding_model_id: localEmbed.id, reranker_model_id: localRank.id,
    } });
    expect(rebuild.status(), await rebuild.text()).toBe(202);
    await expect.poll(async () => (await api<EmbeddingState>(request, otherPath + '/embedding')).rebuild?.status, { timeout: 40000 }).toBe('completed');
    const rebuilt = await api<EmbeddingState>(request, otherPath + '/embedding');
    expect(rebuilt.binding).toMatchObject({ provider: 'local', registry_id: localEmbed.id });
    expect(rebuilt.reranker_binding?.model_id).toBe(localRank.id);
    const updated = await api<{ items: VectorIndex[] }>(request, otherPath + '/vector-indexes');
    expect(updated.items[0].vector_scope_id).not.toBe(indexes.items[0].vector_scope_id);
    expect(updated.items[0].collection_name).not.toBe(indexes.items[0].collection_name);
  }

  await page.goto(site + 'knowledge-bases/' + kb.id);
  await page.getByRole('button', { name: /文档操作 .*v3-fixture/ }).click();
  await page.getByRole('menuitem', { name: '移出知识库' }).click();
  await page.getByRole('button', { name: '解除关联' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);

  const search = async (path: string) => {
    const response = await request.post('/api/v1' + path, { data: { query: 'EMW-240', mode: 'hybrid' } });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json() as Promise<SearchResult>;
  };
  expect((await search(searchPath)).matches).toEqual([]);
  expect((await search('/knowledge-bases/' + other.id + '/search')).matches[0].document_id).toBe(run.document_id);
  await page.goto(document);
  await page.getByRole('button', { name: '查看删除预检' }).click();
  await expect(page.getByText('关联知识库 1 · 可检索索引 1')).toBeVisible();

  await page.goto(site);
  await expect(page.getByRole('heading', { name: '任务运行摘要' })).toBeVisible();
  await expect(page.getByText(/待处理 PDF 0 · 已完成 1/)).toBeVisible();
  await page.goto(site + 'models/observations');
  await expect(page.getByRole('heading', { name: '调用统计' })).toBeVisible();
  const caption = await api<{ items: { successful_images: number; prompt_tokens: number; completion_tokens: number }[] }>(
    request, '/studio/model-observations');
  expect(caption.items).toEqual([expect.objectContaining({ successful_images: 1, prompt_tokens: 12, completion_tokens: 9 })]);

  const audit = await api<{ issues: { kind: string; scope?: string }[] }>(request, '/studio/storage-audit');
  expect([...new Set(audit.issues.map((issue) => issue.kind))]).toEqual(['vectors_without_active_index_in_sample']);
  if (supersededScope) expect(audit.issues.some((issue) => issue.scope === supersededScope)).toBeTruthy();
});
