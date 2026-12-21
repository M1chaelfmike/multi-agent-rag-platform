import { expect, test } from '@playwright/test';

test('narrow USER console keeps the authorized source identity and distinct Hybrid ranks', async ({ page, baseURL }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const unexpected: string[] = [];
  const searches: unknown[] = [];
  const modes = ['lexical', 'hybrid'];
  const defaults = { modes, default_mode: 'hybrid', dense_top_k: 22, lexical_top_k: 18,
    fusion_top_k: 15, top_n: 5, rrf_k: 20, rerank: false, min_rerank_score: null };
  const profile = { profile_key: 'profile', provider: 'mock', model: 'example', dimension: 8, metric: 'cosine' };
  const chunker = { strategy_id: 'cdp_native', display_name: 'CDP Native V2', strategy_revision: '1+s7.9f1.2' };
  const coverage = { selected_kb_count: 2, authorized_document_count: 1, with_embedding_document_count: 1,
    missing_embedding_document_count: 0, milvus_not_ready_document_count: 0,
    searchable_document_count: 1, no_chunk_build_document_count: 0 };
  page.on('pageerror', error => unexpected.push(error.name));
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.origin !== new URL(baseURL!).origin) return route.abort();
    if (url.pathname.startsWith('/ui-v2/')) return route.continue();
    const path = url.pathname.replace(/^\/api\/v1/, '');
    const reply = (json: object) => route.fulfill({ json });
    if (path === '/setup/status') return reply({ source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true });
    if (path === '/auth/session') return reply({ principal_id: 'reader', role: 'USER', employee_id: 'test', name: 'Test' });
    if (path === '/v5/retrieval/console/options') return reply({
      knowledge_bases: ['first', 'second'].map(id => ({ id, name: '同名资料库', visibility: 'private', confidential: false })),
      embedding_profiles: [profile], chunkers: [chunker],
      default_profile_key: profile.profile_key, modes, defaults, reranker: null,
    });
    if (path === '/v5/retrieval/console/coverage') return reply({ profile, coverage, chunker_id: chunker.strategy_id });
    if (path === '/v5/retrieval/console/search') {
      searches.push(route.request().postDataJSON());
      return reply({ profile, coverage, chunker_id: chunker.strategy_id, actual_mode: 'hybrid',
        diversified: route.request().postDataJSON().diversify_documents === true,
        top_k: 15, top_n: 5, reranked: false, reranker_status: 'not_requested', unique_candidate_count: 1,
        diagnostics: { timings_ms: { total: 29.7 }, before_limit: 1, after_limit: 1, duplicates: 1 },
        items: [{ rank: 1, seq: 2, document_id: 'doc', document_name: '论文.pdf', display_title: '多模态检索研究', text: '证据正文',
          chunk_id: 'c', build_id: 'b', index_version_id: 'i',
          build_strategy_id: chunker.strategy_id, build_strategy_revision: chunker.strategy_revision,
          source_version_id: 'v', source_kb_ids: ['second'], source_kbs: ['同名资料库'], pages: [4], heading_path: ['背景'],
          dense_rank: 6, vector_score: 0.81, lexical_rank: 2, lexical_score: 2.1, rrf_rank: 1, rrf_score: 0.0839 }],
      });
    }
    unexpected.push(path);
    return route.fulfill({ status: 403, json: {} });
  });
  await page.goto('/ui-v2/#/retrieval');
  const libraries = page.getByRole('combobox', { name: '知识库' });
  await libraries.click();
  await page.getByRole('option').first().click();
  if (!await page.getByRole('listbox').isVisible()) await libraries.click();
  await page.getByRole('option').last().click();
  await page.keyboard.press('Escape');
  await page.getByRole('textbox', { name: '查询内容' }).fill('MaxSim');
  const diversity = page.getByLabel('多文档对比');
  await expect(diversity).not.toBeChecked();
  await diversity.check();
  await page.getByRole('button', { name: '开始检索' }).click();
  await expect(page.getByText('证据正文')).toBeVisible();
  await expect(page.getByText('多模态检索研究', { exact: true })).toBeVisible();
  await expect(page.getByText('论文.pdf', { exact: true })).toBeVisible();
  expect(searches).toEqual([expect.objectContaining({ kb_ids: ['first', 'second'], mode: 'hybrid', chunker_id: 'cdp_native',
    diversify_documents: true, top_k: 15, top_n: 5, dense_top_k: 22, lexical_top_k: 18, rrf_k: 20, rerank: false })]);
  await expect(page.getByText('多文档对比', { exact: true })).toHaveCount(2);
  await expect(page.getByRole('link', { name: /查看文档/ })).toHaveAttribute('href', /documents\/doc\?kb_id=second$/);
  await page.getByText('排名与证据来源').click();
  for (const name of ['Dense #6', 'Lexical #2', 'RRF #1', '原文版本 · v']) {
    await expect(page.getByText(name, { exact: false })).toBeVisible();
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect(unexpected).toEqual([]);
});
