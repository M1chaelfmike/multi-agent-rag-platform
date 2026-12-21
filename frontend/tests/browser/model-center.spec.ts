import { expect, test, type APIRequestContext, type Page } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { URL } from 'node:url';
import type { CanonicalDefaultsResponse } from '../../src/api/canonicalModelTypes';
import type { EmbeddingState, IndexJob, KnowledgeBase, Page as ApiPage, ProcessingRun, SearchResult, VectorIndex } from '../../src/api/types';

const fixtureUrl = process.env.CDP_V3_FIXTURE_URL;
const adminToken = process.env.CDP_S6_ADMIN_TOKEN;
const site = '/ui-v2/#/';
const shots = resolve(process.cwd(), process.env.CDP_SCREENSHOTS_DIR ?? '../output/v4/s6/screenshots');

test.skip(!fixtureUrl || !adminToken, 'Requires isolated V4 S6 Docker stack and admin token');

async function screenshot(page: Page, name: string) {
  await mkdir(shots, { recursive: true });
  await page.screenshot({ path: resolve(shots, name + '.png'), animations: 'disabled', fullPage: false });
}

async function apiGet<T>(request: APIRequestContext, path: string): Promise<T> {
  const response = await request.get('/api/v1' + path);
  expect(response.ok(), await response.text()).toBeTruthy();
  return response.json() as Promise<T>;
}

async function openModel(page: Page, apiName: string) {
  const row = page.locator(`[data-model-api-name="${apiName}"]`);
  await expect(row).toBeVisible();
  return row;
}

test('S6 real-backend Model Center lifecycle: draft -> verify -> enable -> default -> KB -> index -> search -> switch reranker', async ({ page, request, baseURL }) => {
  expect(process.env.CDP_V412_ISOLATED_BROWSER, 'Explicit disposable V4.1.2 fixture approval required').toBe('1');
  expect(baseURL).toBe(fixtureUrl);
  expect(['18181', '28182']).not.toContain(new URL(fixtureUrl!).port);
  test.setTimeout(180000);
  await page.setViewportSize({ width: 1440, height: 1000 });

  // 1. Open Model Center in locked read-only state and confirm provider groups & zero localStorage secrets.
  await page.goto(site + 'models');
  await expect(page.getByRole('heading', { name: '模型中心', exact: true })).toBeVisible();
  await expect(page.getByText('请先解锁管理会话，查看统一模型目录。')).toBeVisible();
  await expect(page.getByTestId(/^canonical-model-/)).toHaveCount(0);
  await expect(page.getByRole('button', { name: '新增模型', exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => window.localStorage.length)).toBe(0);

  // 2. Unlock admin session via same-origin HttpOnly cookie dialog.
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  const unlockDialog = page.getByRole('dialog');
  await unlockDialog.getByLabel('管理 Token').fill(adminToken!);
  await unlockDialog.getByRole('button', { name: '解锁', exact: true }).click();
  await expect(page.getByText(/管理员已解锁/)).toBeVisible();
  await expect(page.getByRole('button', { name: /Local LlamaSwap \(local\)/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /SiliconFlow \(cloud\)/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /DeepSeek \(deepseek\)/ })).toBeVisible();
  await expect(page.locator('#canonical-provider-deepseek').getByText('Provider 已停用')).toBeVisible();
  // Admin credential must NEVER be persisted in localStorage.
  expect(await page.evaluate(() => window.localStorage.length)).toBe(0);

  // 3. Add a custom Local Embedding model draft (must NOT auto-verify).
  const customEmbedApi = 's6-custom-local-embedding';
  const customEmbedName = 'S6 Custom Local Embedding';
  await page.getByRole('button', { name: '新增模型', exact: true }).click();
  let dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: 'Provider' }).click();
  await page.getByRole('option', { name: /Local LlamaSwap/ }).click();
  await dialog.getByRole('combobox', { name: '模型类型' }).click();
  await page.getByRole('option', { name: 'Embedding', exact: true }).click();
  await dialog.getByRole('textbox', { name: '显示名称' }).fill(customEmbedName);
  await dialog.getByRole('textbox', { name: 'API Model ID' }).fill(customEmbedApi);
  await dialog.getByRole('button', { name: '保存', exact: true }).click();
  await expect(dialog).toHaveCount(0);

  const embedRow = await openModel(page, customEmbedApi);
  await expect(embedRow).toBeVisible();
  await expect(embedRow.getByRole('button', { name: /^Embedding，待验证/ })).toBeVisible();
  await expect(embedRow.getByRole('button', { name: '启用模型', exact: true })).toBeDisabled();
  await embedRow.getByRole('button', { name: /^Embedding，/ }).click();
  await page.getByRole('button', { name: '确认验证' }).click();
  await expect(page.getByRole('dialog').getByText('验证通过', { exact: true })).toBeVisible({ timeout: 20000 });
  await page.getByRole('dialog').getByRole('button', { name: '关闭', exact: true }).click();
  await expect(embedRow.getByRole('button', { name: /^Embedding，验证通过/ })).toBeVisible();
  await embedRow.getByRole('button', { name: /^Embedding，验证通过/ }).hover();
  await expect(page.getByRole('tooltip')).toContainText('Dimension: 1024');
  // Successful verification may enable a draft under an already enabled identity.
  if (await embedRow.getByRole('button', { name: '启用模型', exact: true }).count()) {
    await embedRow.getByRole('button', { name: '启用模型', exact: true }).click();
    await page.getByRole('dialog').getByRole('button', { name: '确认启用模型' }).click();
  }
  await expect(embedRow.getByRole('button', { name: '停用模型', exact: true })).toBeVisible();

  // Also add, verify, and enable a custom Local Reranker for later independent reranker switch.
  const customRankerApi = 's6-custom-local-reranker';
  const customRankerName = 'S6 Custom Local Reranker';
  await page.getByRole('button', { name: '新增模型', exact: true }).click();
  dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: 'Provider' }).click();
  await page.getByRole('option', { name: /Local LlamaSwap/ }).click();
  await dialog.getByRole('combobox', { name: '模型类型' }).click();
  await page.getByRole('option', { name: 'Reranker', exact: true }).click();
  await dialog.getByRole('textbox', { name: '显示名称' }).fill(customRankerName);
  await dialog.getByRole('textbox', { name: 'API Model ID' }).fill(customRankerApi);
  await dialog.getByRole('button', { name: '保存', exact: true }).click();
  await expect(dialog).toHaveCount(0);

  const rankerRow = await openModel(page, customRankerApi);
  await expect(rankerRow).toBeVisible();
  await rankerRow.getByRole('button', { name: /^Reranker，/ }).click();
  await page.getByRole('button', { name: '确认验证' }).click();
  await expect(page.getByRole('dialog').getByText('验证通过', { exact: true })).toBeVisible({ timeout: 20000 });
  await page.getByRole('dialog').getByRole('button', { name: '关闭', exact: true }).click();
  await expect(rankerRow.getByRole('button', { name: /^Reranker，验证通过/ })).toBeVisible();
  if (await rankerRow.getByRole('button', { name: '启用模型', exact: true }).count()) {
    await rankerRow.getByRole('button', { name: '启用模型', exact: true }).click();
    await page.getByRole('dialog').getByRole('button', { name: '确认启用模型' }).click();
  }
  await expect(rankerRow.getByRole('button', { name: '停用模型', exact: true })).toBeVisible();

  // Save an explicit global E/R pair; keep a different existing Reranker for the later KB switch.
  const defaults = await apiGet<CanonicalDefaultsResponse>(page.request, '/models/registry/defaults');
  const initialRanker = defaults.candidates.reranker.find((item) => item.provider_id === 'local' && item.api_model_name !== customRankerApi);
  expect(initialRanker, 'Fixture requires an existing verified Local Reranker').toBeTruthy();
  await page.goto(site + 'models/defaults');
  await page.getByRole('button', { name: '编辑知识库默认模型' }).click();
  dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: 'Embedding 模型' }).click();
  await page.getByRole('option', { name: `local / ${customEmbedName} (${customEmbedApi})`, exact: true }).click();
  await dialog.getByRole('combobox', { name: 'Reranker 模型' }).click();
  await page.getByRole('option', { name: `local / ${initialRanker!.display_name} (${initialRanker!.api_model_name})`, exact: true }).click();
  await dialog.getByRole('button', { name: '保存', exact: true }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByTestId('canonical-default-knowledge_base')).toContainText(customEmbedName);
  const boundDefaults = await apiGet<CanonicalDefaultsResponse>(page.request, '/models/registry/defaults');
  expect(boundDefaults.knowledge_base.embedding?.canonical_model_id).toBe(defaults.candidates.embedding.find((item) => item.api_model_name === customEmbedApi)?.model_id);
  expect(boundDefaults.knowledge_base.reranker?.canonical_model_id).toBe(initialRanker!.model_id);

  // Audit remains in the observation page, not on every model row.
  await page.goto(site + 'models/observations');
  await page.getByRole('combobox', { name: '读取模型审计事件' }).click();
  await page.getByRole('option', { name: new RegExp(customEmbedName) }).click();
  const eventsDialog = page.getByRole('dialog');
  await expect(eventsDialog.getByText('新增草稿', { exact: true })).toBeVisible();
  await expect(eventsDialog.getByText('验证通过', { exact: true })).toBeVisible();
  await eventsDialog.getByRole('button', { name: '关闭', exact: true }).click();
  await expect(eventsDialog).toHaveCount(0);

  // Capture real Model Center screenshot.
  await page.goto(site + 'models/registry');
  await screenshot(page, 's6-01-model-center');

  // 5. Create a new KB selecting Local -> automatically uses the newly set default custom embedding!
  await page.goto(site + 'knowledge-bases');
  await page.getByRole('button', { name: '创建知识库' }).click();
  await page.getByRole('textbox', { name: '名称' }).fill('S6 Model Center E2E KB');
  await page.getByRole('combobox', { name: 'Embedding Provider' }).click();
  await page.getByRole('option', { name: 'Local', exact: true }).click();
  await expect(page.getByText(new RegExp(customEmbedName))).toBeVisible();
  const [kbRes] = await Promise.all([
    page.waitForResponse((res) => res.url().endsWith('/api/v1/knowledge-bases') && res.request().method() === 'POST'),
    page.getByRole('button', { name: '保存', exact: true }).click(),
  ]);
  expect(kbRes.status(), await kbRes.text()).toBe(201);
  const s6Kb = await kbRes.json() as KnowledgeBase;

  const kbStateBefore = await apiGet<EmbeddingState>(request, '/knowledge-bases/' + s6Kb.id + '/embedding');
  expect(kbStateBefore.binding).toMatchObject({ provider: 'local', model: customEmbedApi, dimension: 1024 });

  // 6. Attach existing processed fixture document & index it under the new KB's custom embedding.
  const runs = await apiGet<ApiPage<ProcessingRun>>(request, '/processing-runs?status=completed&limit=5');
  expect(runs.items.length).toBeGreaterThan(0);
  const completedRun = runs.items[0];
  await page.goto(site + 'knowledge-bases/' + s6Kb.id);
  await page.getByRole('button', { name: '添加已有文档' }).click();
  await page.getByRole('dialog').getByRole('combobox', { name: '文档' }).click();
  await page.getByRole('option', { name: /v3-fixture/ }).first().click();
  await page.getByRole('button', { name: '添加到知识库' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);

  const indexRes = await request.post('/api/v1/knowledge-bases/' + s6Kb.id + '/vector-index-jobs', {
    data: { run_id: completedRun.id },
  });
  expect(indexRes.status(), await indexRes.text()).toBe(202);
  const indexJob = (await indexRes.json()).job as IndexJob;
  await expect.poll(
    async () => (await apiGet<IndexJob>(request, '/vector-index-jobs/' + indexJob.id)).status,
    { timeout: 40000 },
  ).toBe('completed');

  const indexesBefore = await apiGet<{ items: VectorIndex[] }>(request, '/knowledge-bases/' + s6Kb.id + '/vector-indexes');
  expect(indexesBefore.items).toHaveLength(1);

  // Capture real Knowledge Base & Indexing screenshot.
  await page.goto(site + 'knowledge-bases/' + s6Kb.id + '/indexing');
  await expect(page.getByText(customEmbedApi)).toBeVisible();
  await screenshot(page, 's6-02-kb-binding-indexing');

  // 7. Search in Retrieval Lab (Hybrid + default Reranker) and capture screenshot.
  await page.goto(site + 'knowledge-bases/' + s6Kb.id + '/retrieval');
  await page.getByRole('combobox', { name: '召回策略' }).click();
  await page.getByRole('option', { name: '混合 RRF', exact: true }).click();
  await page.getByRole('combobox', { name: '检索模式' }).click();
  await page.getByRole('option', { name: '召回 + Reranker', exact: true }).click();
  await page.getByRole('textbox', { name: '查询文本' }).fill('EMW-240');
  await page.getByRole('button', { name: '执行检索' }).click();
  await expect(page.getByText(/^Rerank [0-9]/).first()).toBeVisible({ timeout: 20000 });
  await expect(page.getByText(new RegExp('Embedding: Local / ' + customEmbedApi))).toBeVisible();
  await expect(page.getByText(/总耗时 .* ms/)).toBeVisible();
  await screenshot(page, 's6-03-retrieval-lab');

  // 8. Switch KB default Reranker independently (zero index rebuild!) and re-verify search uses the new Reranker.
  await page.goto(site + 'knowledge-bases/' + s6Kb.id + '/indexing');
  await page.getByRole('combobox', { name: '默认 Reranker' }).click();
  await page.getByRole('option', { name: customRankerName, exact: true }).click();
  await page.getByRole('button', { name: '保存 Reranker 绑定' }).click();
  await expect(page.getByText('已更新默认 Reranker 绑定。')).toBeVisible({ timeout: 10000 });
  await expect(page.getByText(new RegExp('Reranker · ' + customRankerName))).toBeVisible({ timeout: 10000 });
  await expect.poll(
    async () => (await apiGet<EmbeddingState>(request, '/knowledge-bases/' + s6Kb.id + '/embedding')).reranker_binding?.model?.model,
  ).toBe(customRankerApi);

  const indexesAfter = await apiGet<{ items: VectorIndex[] }>(request, '/knowledge-bases/' + s6Kb.id + '/vector-indexes');
  expect(indexesAfter.items[0].vector_scope_id).toBe(indexesBefore.items[0].vector_scope_id);

  const searchAfter = await request.post('/api/v1/knowledge-bases/' + s6Kb.id + '/search', {
    data: { query: 'EMW-240', mode: 'hybrid', rerank_mode: 'default' },
  });
  expect(searchAfter.ok(), await searchAfter.text()).toBeTruthy();
  const searchBody = await searchAfter.json() as SearchResult;
  expect(searchBody.reranker?.model).toBe(customRankerApi);

  // 8b. S7 Supplement: Disable bound Reranker via read-only impact preflight dialog -> verify
  // backend blocks rerank, base search explicitly shows degraded un-reranked UI, and re-enable restores KB.
  await page.goto(site + 'models');
  const rankerRowForDisable = await openModel(page, customRankerApi);
  await expect(rankerRowForDisable).toBeVisible();
  await rankerRowForDisable.getByRole('button', { name: '停用模型', exact: true }).click();
  const disableDialog = page.getByRole('dialog');
  await expect(disableDialog.getByText(/影响预检版本/)).toBeVisible();
  await expect(disableDialog.getByText('绑定知识库：1', { exact: true })).toBeVisible();
  await expect(disableDialog.getByText(/S6 Model Center E2E KB/)).toBeVisible();
  await expect(disableDialog.getByRole('button', { name: '确认停用模型' })).toBeDisabled();
  await disableDialog.getByRole('checkbox', { name: '我已核对当前影响范围并确认操作' }).check();
  await disableDialog.getByRole('button', { name: '确认停用模型', exact: true }).click();
  await expect(disableDialog).toHaveCount(0);
  await expect(rankerRowForDisable.getByRole('button', { name: '启用模型', exact: true })).toBeVisible();

  // Direct backend rerank_mode=default call MUST be rejected with structured MODEL_DISABLED.
  const blockedRerank = await request.post('/api/v1/knowledge-bases/' + s6Kb.id + '/search', {
    data: { query: 'EMW-240', mode: 'hybrid', rerank_mode: 'default' },
  });
  expect(blockedRerank.status()).toBe(409);
  const blockedPayload = await blockedRerank.json();
  expect(blockedPayload.detail).toMatchObject({
    code: 'MODEL_DISABLED',
    capability: 'reranker',
    affected_operation: 'rerank',
  });

  // In Retrieval Lab UI, base Hybrid search still works and explicitly marks degraded un-reranked results.
  await page.goto(site + 'knowledge-bases/' + s6Kb.id + '/retrieval');
  await expect(page.getByText('Reranker 已停用/不可用')).toBeVisible();
  await page.getByRole('combobox', { name: '召回策略' }).click();
  await page.getByRole('option', { name: '混合 RRF', exact: true }).click();
  await page.getByRole('textbox', { name: '查询文本' }).fill('EMW-240');
  await page.getByRole('button', { name: '执行检索' }).click();
  await expect(page.getByText('已降级 · 未重排（Reranker 不可用）')).toBeVisible({ timeout: 20000 });
  await expect(page.getByText(/已降级为无 Reranker 基础检索（未重排）/)).toBeVisible();

  // Re-enable Reranker and verify KB binding and Hybrid+Reranker recover cleanly.
  await page.goto(site + 'models');
  const rankerRowForEnable = await openModel(page, customRankerApi);
  await rankerRowForEnable.getByRole('button', { name: '启用模型', exact: true }).click();
  await page.getByRole('dialog').getByRole('button', { name: '确认启用模型' }).click();
  await expect(rankerRowForEnable.getByRole('button', { name: '停用模型', exact: true })).toBeVisible();
  const recoveredSearch = await request.post('/api/v1/knowledge-bases/' + s6Kb.id + '/search', {
    data: { query: 'EMW-240', mode: 'hybrid', rerank_mode: 'default' },
  });
  expect(recoveredSearch.ok(), await recoveredSearch.text()).toBeTruthy();
  const recoveredBody = await recoveredSearch.json() as SearchResult;
  expect(recoveredBody.reranked).toBe(true);
  expect(recoveredBody.reranker_degraded).toBe(false);
  expect(recoveredBody.reranker?.model).toBe(customRankerApi);

  // 9. Lock admin session and verify read-only mode restored cleanly.
  await page.goto(site + 'models');
  await page.getByRole('button', { name: '锁定管理会话' }).click();
  await expect(page.getByRole('button', { name: '解锁管理操作' })).toBeVisible();
  await expect(page.getByTestId(/^canonical-model-/)).toHaveCount(0);
  expect(await page.evaluate(() => window.localStorage.length)).toBe(0);
});
