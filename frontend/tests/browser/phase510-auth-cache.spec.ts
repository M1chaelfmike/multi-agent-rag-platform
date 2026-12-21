import { expect, test, type Page } from '@playwright/test';

async function mockSession(page: Page, baseURL: string) {
  type Viewer = { principal_id: string; role: 'USER' | 'ADMIN'; can_view_confidential: boolean };
  const first: Viewer = { principal_id: 'A', role: 'ADMIN', can_view_confidential: true };
  const state = {
    viewer: first as Viewer | null, sessionWait: Promise.resolve(), evidenceWait: Promise.resolve(),
    sessions: 0, requests: [] as string[], unexpected: [] as string[],
  };
  const profile = { profile_key: 'profile', provider: 'mock', model: 'example', dimension: 8, metric: 'cosine' };
  const coverage = { selected_kb_count: 1, authorized_document_count: 1, with_embedding_document_count: 1,
    missing_embedding_document_count: 0, milvus_not_ready_document_count: 0,
    searchable_document_count: 1, no_chunk_build_document_count: 0 };
  page.on('pageerror', error => state.unexpected.push(error.name));
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.origin !== new URL(baseURL).origin) return route.abort();
    if (url.pathname.startsWith('/ui-v2/')) return route.continue();
    const path = url.pathname.replace(/^\/api\/v1/, '');
    const reply = (json: object, status = 200) => route.fulfill({ status, json });
    if (path === '/setup/status') return reply({ source: 'bootstrap', state: 'DATABASE_READY', configured: true, database_ready: true });
    if (path === '/auth/session') {
      state.sessions++;
      await state.sessionWait;
      return state.viewer ? reply({ ...state.viewer, name: '员工' + state.viewer.principal_id, employee_id: 'TEST' })
        : reply({ detail: 'SESSION_EXPIRED' }, 401);
    }
    if (path === '/auth/logout' && route.request().method() === 'POST') {
      state.viewer = null;
      return route.fulfill({ status: 204 });
    }
    const viewer = state.viewer;
    const scope = viewer?.principal_id + (viewer?.can_view_confidential ? '保密' : '普通');
    if (viewer && path === '/v5/retrieval/console/options') {
      state.requests.push(scope);
      return reply({ knowledge_bases: [{ id: scope, name: scope + '资料库', visibility: 'private', confidential: viewer.can_view_confidential }],
        embedding_profiles: [profile], chunkers: [{ strategy_id: 'recursive', display_name: 'Recursive', strategy_revision: '1' }],
        default_profile_key: profile.profile_key, reranker: null });
    }
    if (viewer && path === '/v5/retrieval/console/coverage') return reply({ profile, coverage, chunker_id: 'recursive' });
    if (viewer && path === '/v5/retrieval/console/search') {
      await state.evidenceWait;
      return reply({ profile, coverage, chunker_id: 'recursive', top_k: 10, top_n: 10, reranked: false,
        reranker_status: 'not_requested', unique_candidate_count: 1,
        items: [{ rank: 1, seq: 1, document_id: 'doc', document_name: '文档.pdf', text: scope + '证据',
          chunk_id: 'c', build_id: 'b', index_version_id: 'i', source_kb_ids: [scope], source_kbs: [scope + '资料库'],
          vector_score: 0.9, rerank_score: null }] });
    }
    state.unexpected.push(path);
    return reply({}, 403);
  });
  await page.goto('/ui-v2/#/retrieval');
  await expect(page.getByText('员工A', { exact: false })).toBeVisible();
  return state;
}

async function submit(page: Page, scope: string) {
  await page.getByRole('combobox', { name: '知识库' }).click();
  await page.getByRole('option', { name: scope + '资料库' }).click();
  await page.keyboard.press('Escape');
  await page.getByRole('textbox', { name: '查询内容' }).fill(scope + '问题');
  await page.getByRole('button', { name: '开始检索' }).click();
}

const focus = (page: Page) => page.evaluate(() => window.dispatchEvent(new Event('visibilitychange')));

test('clears fresh retrieval data and late responses across confidentiality, principal and role changes', async ({ page, baseURL }) => {
  const state = await mockSession(page, baseURL!);
  await submit(page, 'A保密');
  await expect(page.getByText('A保密证据')).toBeVisible();
  state.viewer = { principal_id: 'A', role: 'ADMIN', can_view_confidential: false };
  await focus(page);
  await expect.poll(() => state.requests.at(-1)).toBe('A普通');
  await expect(page.getByText(/A保密/)).toHaveCount(0);
  await expect(page.getByRole('textbox', { name: '查询内容' })).toHaveValue('');

  let release!: () => void;
  state.evidenceWait = new Promise(resolve => { release = resolve; });
  const sent = page.waitForRequest('**/console/search');
  await submit(page, 'A普通');
  await sent;
  state.viewer = { principal_id: 'B', role: 'ADMIN', can_view_confidential: false };
  await focus(page);
  await expect.poll(() => state.requests.at(-1)).toBe('B普通');
  await expect(page.getByText('员工B', { exact: false })).toBeVisible();
  const returned = page.waitForResponse('**/console/search');
  release();
  await (await returned).finished();
  await expect(page.getByRole('textbox', { name: '查询内容' })).toHaveValue('');
  await expect(page.getByText(/A普通|A保密/)).toHaveCount(0);
  await submit(page, 'B普通');
  await expect(page.getByText('B普通证据')).toBeVisible();
  state.viewer.role = 'USER';
  await focus(page);
  await expect(page.getByRole('link', { name: '用户管理' })).toHaveCount(0);
  await expect(page.getByText('B普通证据')).toHaveCount(0);
  await expect(page.getByRole('textbox', { name: '查询内容' })).toHaveValue('');
  await page.getByRole('button', { name: '退出登录' }).click();
  await expect(page).toHaveURL(/#\/login$/);
  await page.goto('/ui-v2/#/retrieval');
  await expect(page).toHaveURL(/#\/login$/);
  await expect(page.getByText(/A普通|A保密|B普通/)).toHaveCount(0);
  expect(state.unexpected).toEqual([]);
});

test('restored page rechecks the session before redisplaying cached evidence', async ({ page, baseURL }) => {
  const state = await mockSession(page, baseURL!);
  await submit(page, 'A保密');
  await expect(page.getByText('A保密证据')).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true })));
  await expect(page.getByText('A保密证据')).toHaveCount(0);
  state.viewer = null;
  let release!: () => void;
  state.sessionWait = new Promise(resolve => { release = resolve; });
  const before = state.sessions;
  // Simulate the persisted pageshow notification independently of focus and polling.
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })));
  try {
    await expect.poll(() => state.sessions).toBeGreaterThan(before);
    await expect(page.getByText('A保密证据')).toHaveCount(0);
    await expect(page.getByRole('textbox', { name: '查询内容' })).toHaveCount(0);
  } finally { release(); }
  await expect(page).toHaveURL(/#\/login$/);
  await expect(page.getByText(/A保密/)).toHaveCount(0);
  expect(state.unexpected).toEqual([]);
});

test('a second navigation keeps the workspace hidden when an earlier restore completes', async ({ page, baseURL }) => {
  const state = await mockSession(page, baseURL!);
  await expect.poll(() => state.requests.length).toBeGreaterThan(0);
  const count = state.requests.length;
  const transition = (type: 'pagehide' | 'pageshow') => page.evaluate(name =>
    window.dispatchEvent(new PageTransitionEvent(name, { persisted: true })), type);
  let release!: () => void;
  state.sessionWait = new Promise(resolve => { release = resolve; });
  const refresh = page.waitForRequest('**/auth/session');
  await transition('pagehide');
  await transition('pageshow');
  await refresh;
  await transition('pagehide');
  const completed = page.waitForResponse('**/auth/session');
  release();
  await (await completed).finished();
  await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  await expect(page.getByRole('textbox', { name: '查询内容' })).toHaveCount(0);
  expect(state.requests).toHaveLength(count);
  state.viewer = { principal_id: 'B', role: 'USER', can_view_confidential: false };
  await transition('pageshow');
  await expect.poll(() => state.requests.at(-1)).toBe('B普通');
  await expect(page.getByText('员工B', { exact: false })).toBeVisible();
  await expect(page.getByRole('textbox', { name: '查询内容' })).toHaveValue('');
  expect(state.unexpected).toEqual([]);
});
