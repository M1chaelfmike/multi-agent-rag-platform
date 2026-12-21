import { act } from 'react';
import { readFileSync } from 'node:fs';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { createMemoryRouter, MemoryRouter, Route, RouterProvider, Routes, useLocation, useParams } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { knowledgeApi, privateAssetsApi, type KnowledgeLibrary, type PrivateAsset } from '../../src/api/v5Knowledge';
import type { DocumentCard } from '../../src/api/documentManagement';
import { DocumentDetails } from '../../src/features/documents/DocumentDetails';
import { Documents } from '../../src/features/documents/Documents';
import { KnowledgeBases } from '../../src/features/knowledge-bases/KnowledgeBases';
import { KnowledgeBaseWorkspace } from '../../src/features/knowledge-bases/KnowledgeBaseWorkspace';
import { KnowledgeToast } from '../../src/features/knowledge-bases/knowledgeBaseUi';
import { AuthProvider } from '../../src/hooks/useAuth';
import { StudioLayout } from '../../src/layouts/StudioLayout';
import type { AuthSession } from '../../src/api/users';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const session: AuthSession = {
  principal_id: 'principal-1',
  employee_id: 'E1001',
  name: '张三',
  role: 'USER',
};

const adminSession: AuthSession = {
  principal_id: 'admin-1',
  employee_id: 'A1001',
  name: '管理员',
  role: 'ADMIN',
  can_view_confidential: false,
};

const library = (overrides: Partial<KnowledgeLibrary> = {}): KnowledgeLibrary => ({
  kb_id: 'kb-1',
  owner_id: 'principal-1',
  name: '研发知识库',
  slug: '研发知识库',
  description: '研发文档与资料',
  visibility: 'private',
  confidential: false,
  confidentiality: false,
  settings: {},
  state: 'active',
  lifecycle_status: 'active',
  config_rev: 0,
  rev: 3,
  created_at: '2026-12-15T08:00:00Z',
  updated_at: '2026-12-15T09:00:00Z',
  owner_display: '张三',
  document_count: 0,
  ...overrides,
});

const kbDocument = (overrides: Partial<DocumentCard> = {}): DocumentCard => ({
  document_id: 'doc-1', name: '技术报告.pdf', extension: 'pdf', size_bytes: 2048, confidential: false,
  latest_source_revision: 4, updated_at: '2026-12-17T06:00:00Z', upload_state: 'uploaded', linked_kb_count: 2,
  ...overrides,
});

const asset = (overrides: Partial<PrivateAsset> = {}): PrivateAsset => ({
  asset_id: 'asset-1',
  name: '已有文档.pdf',
  file_type: 'pdf',
  size_bytes: 1024,
  ephemeral: false,
  expires_at: null,
  rev: 0,
  owner_display: '张三',
  ...overrides,
});

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });

async function waitFor(check: () => boolean, rounds = 100) {
  for (let index = 0; index < rounds; index += 1) {
    if (check()) return;
    await flush();
  }
  throw new Error('condition was not reached');
}

function setInput(input: HTMLInputElement | HTMLTextAreaElement, value: string) {
  const prototype = input instanceof HTMLTextAreaElement
    ? HTMLTextAreaElement.prototype
    : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(prototype, 'value')!.set!.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

function buttons(text: string, root: ParentNode = document.body) {
  return Array.from(root.querySelectorAll('button')).filter(
    (button) => button.textContent?.trim() === text,
  ) as HTMLButtonElement[];
}

function menuItem(text: string) {
  return Array.from(document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')).find(
    (item) => item.textContent?.includes(text),
  );
}

async function chooseOption(combobox: HTMLElement, label: string) {
  await act(async () => {
    combobox.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
  });
  await waitFor(() => Array.from(document.body.querySelectorAll<HTMLElement>('[role="option"]')).some(
    (option) => option.textContent?.trim() === label,
  ));
  const option = Array.from(document.body.querySelectorAll<HTMLElement>('[role="option"]')).find(
    (candidate) => candidate.textContent?.trim() === label,
  )!;
  await act(async () => option.click());
}

function FileDetailProbe() {
  const { documentId } = useParams();
  const location = useLocation();
  return <div>文件详情页 {documentId}{location.search}</div>;
}

describe('V5 Knowledge Base UI', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  });

  it('uses a fluid resource grid with no fixed card width', () => {
    const css = readFileSync('src/theme/studio.css', 'utf8');
    expect(css).not.toContain('repeat(auto-fill, 280px)');
    expect(css).not.toContain('grid-auto-rows: 176px');
  });

  function renderWorkspace(
    initialEntry = '/knowledge-bases/kb-1',
    user = session,
    client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } }),
  ) {
    return act(async () => {
      root.render(<QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[initialEntry]}>
          <AuthProvider user={user}>
            <Routes>
              <Route path="/knowledge-bases/:kbId" element={<KnowledgeBaseWorkspace />} />
              <Route path="/documents/:documentId" element={<FileDetailProbe />} />
            </Routes>
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>);
    });
  }

  function renderList(
    initialEntry = '/knowledge-bases',
    user = session,
    client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } }),
  ) {
    return act(async () => {
      root.render(<QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[initialEntry]}>
          <AuthProvider user={user}>
            <Routes>
              <Route path="/knowledge-bases" element={<KnowledgeBases />} />
              <Route path="/knowledge-bases/:kbId" element={<div>已进入知识库工作区</div>} />
            </Routes>
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>);
    });
  }

  function renderDocumentRoutes(initialEntry: string) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    return act(async () => {
      root.render(<QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[initialEntry]}>
          <AuthProvider user={session}>
            <Routes>
              <Route path="/documents" element={<Documents />} />
              <Route path="/documents/:documentId" element={<DocumentDetails />} />
            </Routes>
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>);
    });
  }

  it('sends V5 filters, metadata, idempotency and revision contracts without client-chosen ownership', async () => {
    const calls: { url: string; method: string; body?: unknown; headers?: Record<string, string> }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({
        url: String(input),
        method: init?.method ?? 'GET',
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
        headers: init?.headers as Record<string, string> | undefined,
      });
      return json({ batch_id: 'batch-1', kb_document_id: 'doc-1' }, 202);
    }));

    await knowledgeApi.admitDocument('kb-1', { asset_id: 'asset-1', name: '已有文档.pdf' }, 'idem-1');
    const added = calls[0];
    expect(added.url).toBe('/api/v1/knowledge/kb-1/documents');
    expect(added.method).toBe('POST');
    expect(added.headers?.['Idempotency-Key']).toBe('idem-1');
    expect(added.headers?.['X-CDP-CSRF']).toBe('1');
    expect(added.body).toEqual({ asset_id: 'asset-1', name: '已有文档.pdf' });

    await knowledgeApi.removeDocument('kb-1', 'doc-1', 7);
    const removed = calls[1];
    expect(removed.method).toBe('DELETE');
    expect(removed.url).toBe('/api/v1/knowledge/kb-1/documents/doc-1');
    expect(removed.body).toEqual({ rev: 7 });
    expect(removed.headers?.['X-CDP-CSRF']).toBe('1');

    await knowledgeApi.list({
      limit: 10,
      offset: 20,
      q: '报告',
      owner_id: 'owner-2',
      lifecycle_status: 'active',
      visibility: 'public',
      confidentiality: false,
    });
    const filtered = new URL(calls[2].url, 'http://localhost');
    expect(filtered.pathname).toBe('/api/v1/knowledge');
    expect(filtered.searchParams.get('q')).toBe('报告');
    expect(filtered.searchParams.get('owner_id')).toBe('owner-2');
    expect(filtered.searchParams.get('lifecycle_status')).toBe('active');
    expect(filtered.searchParams.get('visibility')).toBe('public');
    expect(filtered.searchParams.get('confidentiality')).toBe('false');

    await knowledgeApi.create({
      name: '新知识库',
      description: '新描述',
      visibility: 'public',
      confidentiality: false,
    });
    expect(calls[3].method).toBe('POST');
    expect(calls[3].body).toEqual({
      name: '新知识库',
      description: '新描述',
      visibility: 'public',
      confidentiality: false,
    });
    expect(calls[3].body).not.toHaveProperty('owner_id');

    await knowledgeApi.update('kb-1', {
      rev: 3,
      name: '更新名称',
      description: null,
      visibility: 'private',
      confidentiality: true,
    });
    expect(calls[4].method).toBe('PATCH');
    expect(calls[4].body).toEqual({
      rev: 3,
      name: '更新名称',
      description: null,
      visibility: 'private',
      confidentiality: true,
    });

    await knowledgeApi.remove('kb-1', 4);
    expect(calls[5].method).toBe('DELETE');
    expect(calls[5].body).toEqual({ rev: 4 });

    await privateAssetsApi.list({ limit: 8, offset: 0, q: '报告', kb_id: 'kb-1' });
    const assetsUrl = new URL(calls[6].url, 'http://localhost');
    expect(assetsUrl.pathname).toBe('/api/v1/private-assets');
    expect(assetsUrl.searchParams.get('q')).toBe('报告');
    expect(assetsUrl.searchParams.get('kb_id')).toBe('kb-1');

    await knowledgeApi.ownerOptions('张');
    const ownerOptionsUrl = new URL(calls[7].url, 'http://localhost');
    expect(ownerOptionsUrl.pathname).toBe('/api/v1/knowledge/owner-options');
    expect(ownerOptionsUrl.searchParams.get('q')).toBe('张');
  });

  it('renders the required cards, real detail fields and ADMIN creation contract', async () => {
    const calls: { url: string; method: string; body?: unknown }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({
        url: String(input),
        method,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
      });
      if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
        return json({
          items: [
            library(),
            library({
              kb_id: 'kb-2',
              name: '已停用库',
              slug: '已停用库',
              state: 'archived',
              lifecycle_status: 'archived',
              rev: 1,
              visibility: 'public',
              confidential: true,
              confidentiality: true,
            }),
            library({
              kb_id: 'kb-3',
              name: '公开普通库',
              slug: '公开普通库',
              visibility: 'public',
              confidential: false,
              confidentiality: false,
              rev: 1,
            }),
            library({
              kb_id: 'kb-4',
              name: '私有保密库',
              slug: '私有保密库',
              visibility: 'private',
              confidential: true,
              confidentiality: true,
              rev: 1,
            }),
          ],
          total: 4,
        });
      }
      if (url.pathname === '/api/v1/knowledge' && method === 'POST') {
        return json(library({ kb_id: 'kb-new', name: '新知识库', slug: '新知识库', rev: 0 }), 201);
      }
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') {
        return json({ items: [], total: 2 });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', adminSession);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);

    const card = container.querySelector('[aria-label="进入知识库 研发知识库"]');
    expect(card?.textContent).toContain('研发文档与资料');
    expect(card?.textContent).toContain('0 个文档');
    expect(card?.textContent).toContain('张三');
    expect(card?.textContent).toMatch(/更新于 \d{4}-\d{2}-\d{2} \d{2}:\d{2}/);
    expect(card?.textContent).not.toContain('文档数');
    expect(card?.textContent).not.toContain('Embedding');
    expect(card?.textContent).not.toContain('Chunker');
    expect(card?.textContent).not.toContain('私有');
    expect(card?.textContent).not.toContain('普通');
    const privateIcon = card?.querySelector<HTMLElement>('[aria-label="私有知识库"]');
    expect(privateIcon?.className).toContain('private');
    expect(privateIcon?.tabIndex).toBe(0);
    expect(card?.querySelector('[aria-label="普通知识库"]')).toBeNull();
    expect(card?.querySelector('[aria-label="保密知识库"]')).toBeNull();
    await act(async () => privateIcon?.focus());
    await waitFor(() => Array.from(document.querySelectorAll<HTMLElement>('[role="tooltip"]'))
      .some((tooltip) => tooltip.textContent?.trim() === '私有知识库'));
    await act(async () => {
      card?.querySelector('.kb-card-description')?.dispatchEvent(
        new MouseEvent('mouseover', { bubbles: true }),
      );
    });
    await waitFor(() => Array.from(document.querySelectorAll<HTMLElement>('[role="tooltip"]'))
      .some((tooltip) => tooltip.textContent?.trim() === '研发文档与资料'));
    const publicCard = container.querySelector('[aria-label="进入知识库 已停用库"]');
    expect(publicCard?.querySelector('[aria-label="公开知识库"]')).not.toBeNull();
    expect(publicCard?.querySelector('[aria-label="保密知识库"]')).not.toBeNull();
    expect(publicCard?.querySelector('[aria-label="已停用知识库"]')).not.toBeNull();
    expect(publicCard?.textContent).not.toContain('公开');
    expect(publicCard?.textContent).not.toContain('保密');
    const publicOrdinary = container.querySelector('[aria-label="进入知识库 公开普通库"]');
    expect(publicOrdinary?.querySelector('[aria-label="公开知识库"]')).not.toBeNull();
    expect(publicOrdinary?.querySelector('[aria-label="普通知识库"]')).toBeNull();
    expect(publicOrdinary?.querySelector('[aria-label="保密知识库"]')).toBeNull();
    const privateConfidential = container.querySelector('[aria-label="进入知识库 私有保密库"]');
    expect(privateConfidential?.querySelector('[aria-label="私有知识库"]')).not.toBeNull();
    expect(privateConfidential?.querySelector('[aria-label="保密知识库"]')).not.toBeNull();

    await act(async () => {
      (container.querySelector('[aria-label="更多操作 研发知识库"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('查看详情')));
    await act(async () => menuItem('查看详情')!.click());
    await waitFor(() => document.body.textContent?.includes('知识库详情') ?? false);
    await waitFor(() => document.body.textContent?.includes('2 个') ?? false);
    expect(document.body.textContent).toContain('有权访问的已关联文档');
    expect(document.body.textContent).toContain('创建时间');
    expect(document.body.textContent).toContain('可见性');
    expect(document.body.textContent).toContain('研发文档与资料');
    expect(document.body.textContent).toContain('私有');
    expect(document.body.textContent).toContain('普通');
    expect(document.body.textContent).toContain('正常');
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    await act(async () => buttons('关闭', dialog)[0].click());

    await act(async () => buttons('创建知识库')[0].click());
    await waitFor(() => document.body.textContent?.includes('创建知识库') && Boolean(document.querySelector('[role="dialog"]')));
    const createDialog = document.querySelector('[role="dialog"]') as HTMLElement;
    const nameInput = createDialog.querySelector('input[required]') as HTMLInputElement;
    const descriptionInput = createDialog.querySelector('textarea') as HTMLTextAreaElement;
    await act(async () => {
      setInput(nameInput, '新知识库');
      setInput(descriptionInput, '新描述');
    });
    await act(async () => buttons('创建知识库', createDialog)[0].click());
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.url === '/api/v1/knowledge'));
    const created = calls.find((call) => call.method === 'POST' && call.url === '/api/v1/knowledge');
    expect(created?.body).toEqual({
      name: '新知识库',
      description: '新描述',
      visibility: 'private',
      confidentiality: false,
    });
  });

  it('renders all 12 records through the responsive card grid without placeholder cards', async () => {
    const items = Array.from({ length: 12 }, (_, index) => library({
      kb_id: `kb-${index + 1}`,
      name: `知识库 ${index + 1}`,
      slug: `知识库 ${index + 1}`,
      visibility: index % 2 === 0 ? 'private' : 'public',
      confidential: index % 3 === 0,
      confidentiality: index % 3 === 0,
    }));
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/owner-options') {
        return json({ items: [] });
      }
      if (url.pathname === '/api/v1/knowledge') {
        return json({ items, total: items.length });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', adminSession);
    await waitFor(() => container.textContent?.includes('知识库 12') ?? false);
    const grid = container.querySelector('.kb-card-grid') as HTMLElement;
    expect(grid.children).toHaveLength(12);
    expect(Array.from(grid.children).every((child) => child.classList.contains('kb-card'))).toBe(true);
    expect(grid.textContent).not.toContain('占位');
  });

  it('uses server-side name search and exposes stop/re-enable as an explicit revisioned transition', async () => {
    let state: KnowledgeLibrary['state'] = 'active';
    const calls: { url: string; method: string; body?: unknown; headers?: Record<string, string> }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({
        url: String(input),
        method,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
        headers: init?.headers as Record<string, string> | undefined,
      });
      if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
        if (url.searchParams.get('q')) return json({ items: [], total: 0 });
        return json({ items: [library({ state })], total: 1 });
      }
      if (url.pathname === '/api/v1/knowledge/owner-options') {
        return json({
          items: [{ label: '张三', owner_id: 'principal-1', owner_status: 'normal' }],
        });
      }
      if (url.pathname === '/api/v1/knowledge/kb-1' && method === 'PATCH') {
        state = 'archived';
        return json(library({ state, lifecycle_status: state, rev: 4 }));
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', adminSession);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    expect(buttons('搜索')).toHaveLength(0);

    let search = container.querySelector('input[placeholder="输入知识库名称或描述"]') as HTMLInputElement;
    await act(async () => setInput(search, '不存在'));
    await act(async () => {
      search.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    await waitFor(() => calls.some((call) => call.url.includes('q=%E4%B8%8D%E5%AD%98%E5%9C%A8')));
    await waitFor(() => container.textContent?.includes('没有符合当前条件的知识库') ?? false);
    await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="清空筛选"]')!.click());
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    search = container.querySelector('input[placeholder="输入知识库名称或描述"]') as HTMLInputElement;
    await act(async () => setInput(search, '研发'));
    await act(async () => (container.querySelector('[aria-label="搜索知识库"]') as HTMLElement).click());
    await waitFor(() => calls.some((call) => call.url.includes('q=%E7%A0%94%E5%8F%91')));
    await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="清空筛选"]')!.click());
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);

    await act(async () => {
      (container.querySelector('[aria-label="更多操作 研发知识库"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('停用知识库')));
    expect(menuItem('删除知识库')?.getAttribute('aria-disabled')).not.toBe('true');
    await act(async () => menuItem('停用知识库')!.click());
    await waitFor(() => calls.some((call) => call.method === 'PATCH'));
    const changed = calls.find((call) => call.method === 'PATCH');
    expect(changed?.url).toBe('/api/v1/knowledge/kb-1');
    expect(changed?.body).toEqual({ rev: 3, state: 'archived' });
    expect(changed?.headers?.['X-CDP-CSRF']).toBe('1');
    await waitFor(() => container.textContent?.includes('知识库已停用') ?? false);
  });

  it('passes combined server filters from the URL and restores the unfiltered list when cleared', async () => {
    const calls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (new URL(url, 'http://localhost').pathname === '/api/v1/knowledge/owner-options') {
        return json({
          items: [{ label: '正常用户', owner_id: 'owner-2', owner_status: 'normal' }],
        });
      }
      return json({ items: [], total: 0 });
    }));
    await renderList(
      '/knowledge-bases?q=%E7%A0%94%E7%A9%B6&owner_id=owner-2&lifecycle_status=archived&visibility=public&confidentiality=true&page=2',
      { ...adminSession, can_view_confidential: true },
    );
    await waitFor(() => calls.some((value) => {
      const url = new URL(value, 'http://localhost');
      return url.pathname === '/api/v1/knowledge'
        && url.searchParams.get('limit') === '12'
        && url.searchParams.get('confidentiality') === 'true';
    }));
    const filtered = calls.map((value) => new URL(value, 'http://localhost')).find((url) =>
      url.pathname === '/api/v1/knowledge'
      && url.searchParams.get('limit') === '12'
      && url.searchParams.get('confidentiality') === 'true',
    )!;
    expect(filtered.searchParams.get('q')).toBe('研究');
    expect(filtered.searchParams.get('owner_id')).toBe('owner-2');
    expect(filtered.searchParams.get('lifecycle_status')).toBe('archived');
    expect(filtered.searchParams.get('visibility')).toBe('public');
    expect(filtered.searchParams.get('offset')).toBe('12');

    const comboboxes = Array.from(container.querySelectorAll<HTMLElement>('[role="combobox"]'));
    expect(comboboxes).toHaveLength(4);
    expect(comboboxes.every((element) => element.getAttribute('aria-disabled') !== 'true')).toBe(true);
    await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label="清空筛选"]')!.click());
    await waitFor(() => calls.map((value) => new URL(value, 'http://localhost')).some((url) =>
      url.pathname === '/api/v1/knowledge'
      && url.searchParams.get('limit') === '12'
      && url.searchParams.get('offset') === '0'
      && !url.searchParams.has('q')
      && !url.searchParams.has('owner_id')
      && !url.searchParams.has('lifecycle_status')
      && !url.searchParams.has('visibility')
      && !url.searchParams.has('confidentiality'),
    ));
  });

  it('forces an ordinary USER to Available and Ordinary despite URL tampering', async () => {
    const calls: URL[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      calls.push(url);
      if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
      return json({ items: [], total: 0 });
    }));
    await renderList(
      '/knowledge-bases?lifecycle_status=archived&confidentiality=true&page=2',
      session,
    );
    await waitFor(() => calls.some((url) => (
      url.pathname === '/api/v1/knowledge'
      && url.searchParams.get('lifecycle_status') === 'active'
      && url.searchParams.get('confidentiality') === 'false'
    )));
    const knowledgeCall = calls.find((url) => url.pathname === '/api/v1/knowledge')!;
    expect(knowledgeCall.searchParams.get('lifecycle_status')).toBe('active');
    expect(knowledgeCall.searchParams.get('confidentiality')).toBe('false');
    const controls = Array.from(container.querySelectorAll<HTMLElement>('.MuiFormControl-root'));
    const lifecycle = controls.find((control) => control.textContent?.includes('状态'))!;
    const confidentiality = controls.find((control) => control.textContent?.includes('保密级别'))!;
    const lifecycleSelect = lifecycle.querySelector<HTMLElement>('[role="combobox"]')!;
    const confidentialitySelect = confidentiality.querySelector<HTMLElement>('[role="combobox"]')!;
    expect(lifecycleSelect.textContent).toContain('可用');
    expect(lifecycleSelect.getAttribute('aria-disabled')).toBe('true');
    expect(confidentialitySelect.textContent).toBe('普通');
    expect(confidentialitySelect.getAttribute('aria-disabled')).toBe('true');
  });

  it('keeps Confidential filtering for qualified USER while lifecycle stays Available', async () => {
    const calls: URL[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      calls.push(url);
      if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
      return json({ items: [], total: 0 });
    }));
    await renderList(
      '/knowledge-bases?lifecycle_status=archived&confidentiality=true',
      {
        ...session,
        principal_id: 'qualified-user',
        can_view_confidential: true,
      },
    );
    await waitFor(() => calls.some((url) => (
      url.pathname === '/api/v1/knowledge'
      && url.searchParams.get('lifecycle_status') === 'active'
      && url.searchParams.get('confidentiality') === 'true'
    )));
    const controls = Array.from(container.querySelectorAll<HTMLElement>('.MuiFormControl-root'));
    const lifecycle = controls.find((control) => control.textContent?.includes('状态'))!;
    const confidentiality = controls.find((control) => control.textContent?.includes('保密级别'))!;
    expect(lifecycle.querySelector('[role="combobox"]')?.getAttribute('aria-disabled')).toBe('true');
    expect(confidentiality.querySelector('[role="combobox"]')?.getAttribute('aria-disabled'))
      .not.toBe('true');
  });

  it('forces ADMIN without confidentiality qualification to Ordinary while retaining lifecycle filters', async () => {
    const calls: URL[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      calls.push(url);
      if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
      return json({ items: [], total: 0 });
    }));
    await renderList('/knowledge-bases?confidentiality=true', adminSession);
    await waitFor(() => calls.some((url) => (
      url.pathname === '/api/v1/knowledge'
      && url.searchParams.get('confidentiality') === 'false'
    )));
    const controls = Array.from(container.querySelectorAll<HTMLElement>('.MuiFormControl-root'));
    const lifecycle = controls.find((control) => control.textContent?.includes('状态'))!;
    const confidentiality = controls.find((control) => control.textContent?.includes('保密级别'))!;
    expect(lifecycle.querySelector('[role="combobox"]')?.getAttribute('aria-disabled'))
      .not.toBe('true');
    expect(confidentiality.querySelector('[role="combobox"]')?.getAttribute('aria-disabled'))
      .toBe('true');
  });

  it('removes cached Private KB cards when an authorization refresh fails', async () => {
    let denied = false;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/owner-options') {
        return json({ items: [] });
      }
      if (url.pathname === '/api/v1/knowledge') {
        if (denied) return json({ detail: 'FORBIDDEN' }, 403);
        return json({
          items: [library({
            name: 'SA 专属私有库',
            slug: 'SA 专属私有库',
            visibility: 'private',
          })],
          total: 1,
        });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
    });
    await renderList('/knowledge-bases', session, client);
    await waitFor(() => container.textContent?.includes('SA 专属私有库') ?? false);
    denied = true;
    await act(async () => {
      await client.invalidateQueries({ queryKey: ['v5-knowledge'] });
    });
    await waitFor(() => container.textContent?.includes('没有权限执行此操作') ?? false);
    expect(container.textContent).not.toContain('SA 专属私有库');
  });

  it('searches owner options on the server and supports keyboard selection and clearing', async () => {
    const calls: string[] = [];
    const normal = {
      label: '张三',
      employee_id: 'E1001',
      owner_id: 'owner-1',
      owner_status: 'normal',
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const raw = String(input);
      calls.push(raw);
      const url = new URL(raw, 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/owner-options') {
        return json({
          items: url.searchParams.get('q')
            ? [normal]
            : [
              normal,
              { label: '账号已删除', owner_id: null, owner_status: 'deleted' },
              { label: '未知账号', owner_id: null, owner_status: 'unknown' },
            ],
        });
      }
      if (url.pathname === '/api/v1/knowledge') return json({ items: [], total: 0 });
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList();
    await waitFor(() => calls.some((call) => call.endsWith('/api/v1/knowledge/owner-options')));

    const ownerInput = container.querySelector(
      'input[placeholder="输入姓名或工号"]',
    ) as HTMLInputElement;
    await act(async () => {
      ownerInput.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
      setInput(ownerInput, 'E1001');
    });
    await waitFor(() => calls.some((call) => {
      const url = new URL(call, 'http://localhost');
      return url.pathname === '/api/v1/knowledge/owner-options'
        && url.searchParams.get('q') === 'E1001';
    }));
    await waitFor(() => Array.from(document.querySelectorAll('[role="option"]')).some(
      (option) => option.textContent?.trim() === '张三（E1001）',
    ));

    await act(async () => {
      ownerInput.dispatchEvent(new KeyboardEvent('keydown', {
        key: 'ArrowDown', code: 'ArrowDown', bubbles: true, cancelable: true,
      }));
    });
    await act(async () => {
      ownerInput.dispatchEvent(new KeyboardEvent('keydown', {
        key: 'Enter', code: 'Enter', bubbles: true, cancelable: true,
      }));
    });
    await waitFor(() => calls.some((call) => {
      const url = new URL(call, 'http://localhost');
      return url.pathname === '/api/v1/knowledge'
        && url.searchParams.get('owner_id') === 'owner-1'
        && !url.searchParams.has('owner_status');
    }));
    await waitFor(() => ownerInput.value === '张三（E1001）');

    const listCalls = calls.filter((call) => new URL(call, 'http://localhost').pathname === '/api/v1/knowledge');
    const beforeClear = listCalls.length;
    await waitFor(() => Boolean(container.querySelector('.MuiAutocomplete-clearIndicator')));
    await act(async () => (container.querySelector('.MuiAutocomplete-clearIndicator') as HTMLElement).click());
    await waitFor(() => {
      const current = calls.filter(
        (call) => new URL(call, 'http://localhost').pathname === '/api/v1/knowledge',
      );
      const latest = new URL(current[current.length - 1], 'http://localhost');
      return current.length > beforeClear
        && !latest.searchParams.has('owner_id')
        && !latest.searchParams.has('owner_status');
    });
  });

  it('aggregates deleted and unknown owners into unique options and sends owner_status filters', async () => {
    const calls: { url: string; method: string }[] = [];
    const deletedIds = [
      '11111111-1111-4111-8111-111111111111',
      '22222222-2222-4222-8222-222222222222',
      '33333333-3333-4333-8333-333333333333',
    ];
    const ownerOptions = {
      items: [
        { label: '正常用户 A', owner_id: 'owner-a', owner_status: 'normal' },
        { label: '正常用户 B', owner_id: 'owner-b', owner_status: 'normal' },
        { label: '账号已删除', owner_id: null, owner_status: 'deleted' },
        { label: '未知账号', owner_id: null, owner_status: 'unknown' },
      ],
    };
    const deletedLibrary = library({
      kb_id: 'kb-deleted',
      name: '已删除归属库',
      slug: '已删除归属库',
      owner_id: null,
      owner_display: '账号已删除',
    });
    const unknownLibrary = library({
      kb_id: 'kb-unknown',
      name: '未知归属库',
      slug: '未知归属库',
      owner_id: null,
      owner_display: '未知账号',
    });
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({ url: String(input), method });
      if (url.pathname === '/api/v1/knowledge/owner-options') return json(ownerOptions);
      if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
        if (url.searchParams.get('owner_status') === 'deleted') {
          return json({ items: [deletedLibrary], total: 1 });
        }
        if (url.searchParams.get('owner_status') === 'unknown') {
          return json({ items: [unknownLibrary], total: 1 });
        }
        return json({ items: [], total: 0 });
      }
      if (url.pathname.endsWith('/documents')) return json({ items: [], total: 0 });
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList();
    await waitFor(() => calls.some((call) => call.url.endsWith('/api/v1/knowledge/owner-options')));
    await waitFor(() => Boolean(container.querySelector('[role="combobox"]')));

    let ownerCombo = container.querySelectorAll<HTMLElement>('[role="combobox"]')[0];
    await act(async () => {
      ownerCombo.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await waitFor(() => document.querySelectorAll('[role="option"]').length >= 4);
    const labels = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
      .map((option) => option.textContent?.trim() ?? '');
    expect(labels.filter((label) => label === '账号已删除')).toHaveLength(1);
    expect(labels.filter((label) => label === '未知账号')).toHaveLength(1);
    expect(labels).toContain('正常用户 A');
    expect(labels).toContain('正常用户 B');
    expect(labels.some((label) => deletedIds.some((id) => label.includes(id)))).toBe(false);
    const deletedOption = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
      .find((option) => option.textContent?.trim() === '账号已删除')!;
    await act(async () => deletedOption.click());
    await waitFor(() => calls.some((call) => {
      const url = new URL(call.url, 'http://localhost');
      return url.pathname === '/api/v1/knowledge'
        && url.searchParams.get('owner_status') === 'deleted'
        && !url.searchParams.has('owner_id');
    }));
    await waitFor(() => container.textContent?.includes('已删除归属库') ?? false);
    expect(container.querySelector('[aria-label="进入知识库 已删除归属库"]')?.textContent).toContain('账号已删除');
    expect(container.textContent).not.toContain(deletedIds[0]);

    await act(async () => {
      (container.querySelector('[aria-label="更多操作 已删除归属库"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('查看详情')));
    await act(async () => menuItem('查看详情')!.click());
    await waitFor(() => document.body.textContent?.includes('知识库详情') ?? false);
    expect(document.body.textContent).toContain('账号已删除');
    expect(document.body.textContent).not.toContain(deletedIds[0]);
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    await act(async () => buttons('关闭', dialog)[0].click());

    ownerCombo = container.querySelectorAll<HTMLElement>('[role="combobox"]')[0];
    await chooseOption(ownerCombo, '未知账号');
    await waitFor(() => calls.some((call) => {
      const url = new URL(call.url, 'http://localhost');
      return url.pathname === '/api/v1/knowledge'
        && url.searchParams.get('owner_status') === 'unknown'
        && !url.searchParams.has('owner_id');
    }));
    await waitFor(() => container.textContent?.includes('未知归属库') ?? false);
    expect(container.textContent).not.toContain('unknown-owner-id');
  });

  it('edits metadata, anchors KB deletion, and restores the KB through real Undo', async () => {
    let deleted = false;
    const calls: { url: string; method: string; body?: unknown; headers?: Record<string, string> }[] = [];
    const editable = library({
      visibility: 'private',
      confidential: false,
      confidentiality: false,
    });
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({
        url: String(input),
        method,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
        headers: init?.headers as Record<string, string> | undefined,
      });
      if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
        return json({ items: deleted ? [] : [editable], total: deleted ? 0 : 1 });
      }
      if (method === 'PATCH') return json({ detail: 'REQUEST_CONFLICT' }, 409);
      if (method === 'DELETE') {
        deleted = true;
        return json({
          ...editable,
          state: 'gone',
          lifecycle_status: 'gone',
          rev: 4,
          deletion_id: 'del-1',
          undo_expires_at: '2026-12-16T23:59:59Z',
        });
      }
      if (url.pathname.endsWith('/deletions/del-1/undo') && method === 'POST') {
        deleted = false;
        return json({ ...editable, rev: 5 });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', adminSession);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);

    await act(async () => {
      (container.querySelector('[aria-label="更多操作 研发知识库"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('编辑知识库')));
    await act(async () => menuItem('编辑知识库')!.click());
    await waitFor(() => Boolean(document.querySelector('[role="dialog"]')));
    let dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    const nameInput = dialog.querySelector('input[required]') as HTMLInputElement;
    const descriptionInput = dialog.querySelector('textarea') as HTMLTextAreaElement;
    await act(async () => {
      setInput(nameInput, '修改名称');
      setInput(descriptionInput, '修改描述');
    });
    await act(async () => buttons('保存修改', dialog)[0].click());
    await waitFor(() => calls.some((call) => call.method === 'PATCH'));
    const patched = calls.find((call) => call.method === 'PATCH');
    expect(patched?.url).toBe('/api/v1/knowledge/kb-1');
    expect(patched?.body).toEqual({
      rev: 3,
      name: '修改名称',
      description: '修改描述',
    });
    await waitFor(() => document.body.textContent?.includes('数据已更新或当前状态不允许该操作') ?? false);
    dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    await act(async () => buttons('取消', dialog)[0].click());

    await act(async () => {
      (container.querySelector('[aria-label="更多操作 研发知识库"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('删除知识库')));
    await act(async () => menuItem('删除知识库')!.click());
    await waitFor(() => document.body.textContent?.includes('确认删除「研发知识库」？') ?? false);
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(document.body.textContent).not.toContain('Milvus 向量及 MinIO 产物均保留');
    await act(async () => buttons('确认删除')[0].click());
    await waitFor(() => calls.filter((call) => call.method === 'DELETE').length === 1);
    const removed = calls.find((call) => call.method === 'DELETE');
    expect(removed?.url).toBe('/api/v1/knowledge/kb-1');
    expect(removed?.body).toEqual({ rev: 3 });
    expect(removed?.headers?.['X-CDP-CSRF']).toBe('1');
    await waitFor(() => !container.querySelector('[aria-label="进入知识库 研发知识库"]'));
    const toast = document.querySelector<HTMLElement>('.MuiSnackbar-anchorOriginTopCenter');
    expect(toast?.textContent).toContain('已删除知识库「研发知识库」');
    const undo = Array.from(toast!.querySelectorAll<HTMLButtonElement>('button')).find(
      (button) => button.textContent?.trim() === '撤销',
    )!;
    await act(async () => undo.click());
    await waitFor(() => calls.some((call) => (
      call.method === 'POST' && call.url.endsWith('/deletions/del-1/undo')
    )));
    await waitFor(() => Boolean(container.querySelector('[aria-label="进入知识库 研发知识库"]')));
    await waitFor(() => document.body.textContent?.includes('已恢复知识库「研发知识库」') ?? false);
  });

  for (const target of [
    { source: false, label: '保密', expected: true },
    { source: true, label: '普通', expected: false },
  ]) {
    it(`lets a confidential ADMIN change Private classification to ${target.label} without changing visibility`, async () => {
      const calls: Array<{ method: string; body?: unknown }> = [];
      let current = library({
        visibility: 'private',
        confidential: target.source,
        confidentiality: target.source,
      });
      vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = new URL(String(input), 'http://localhost');
        const method = init?.method ?? 'GET';
        const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
        calls.push({ method, body });
        if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
        if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
          return json({ items: [current], total: 1 });
        }
        if (url.pathname === '/api/v1/knowledge/kb-1' && method === 'PATCH') {
          current = {
            ...current,
            rev: current.rev + 1,
            confidential: body.confidentiality,
            confidentiality: body.confidentiality,
          };
          return json(current);
        }
        return json({ detail: 'NOT_FOUND' }, 404);
      }));
      await renderList('/knowledge-bases', {
        ...adminSession,
        can_view_confidential: true,
      });
      await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
      await act(async () => {
        (container.querySelector('[aria-label="更多操作 研发知识库"]') as HTMLElement).click();
      });
      await waitFor(() => Boolean(menuItem('编辑知识库')));
      await act(async () => menuItem('编辑知识库')!.click());
      await waitFor(() => Boolean(document.querySelector('[role="dialog"]')));
      const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
      const selects = Array.from(dialog.querySelectorAll<HTMLElement>('[role="combobox"]'));
      expect(selects[0].getAttribute('aria-disabled')).toBe('true');
      expect(selects[1].getAttribute('aria-disabled')).not.toBe('true');
      await chooseOption(selects[1], target.label);
      const updatedDialog = document.querySelector('[role="dialog"]') as HTMLElement;
      await act(async () => buttons('保存修改', updatedDialog)[0].click());
      await waitFor(() => calls.some((call) => call.method === 'PATCH'));
      const patched = calls.find((call) => call.method === 'PATCH');
      expect(patched?.body).toEqual({
        rev: 3,
        name: '研发知识库',
        description: '研发文档与资料',
        confidentiality: target.expected,
      });
      expect(patched?.body).not.toHaveProperty('visibility');
    });
  }

  it('shows the server denial state and hides create from USER', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({ detail: 'FORBIDDEN' }, 403)));
    await renderList();
    await waitFor(() => container.textContent?.includes('没有权限执行此操作') ?? false);
    expect(buttons('创建知识库')).toHaveLength(0);
  });

  it('positions KB toasts at the top center and supports manual close', async () => {
    const onClose = vi.fn();
    await act(async () => root.render(
      <KnowledgeToast
        notice={{ severity: 'success', message: '知识库已更新。' }}
        onClose={onClose}
      />,
    ));
    const toast = document.querySelector<HTMLElement>('.MuiSnackbar-anchorOriginTopCenter');
    expect(toast).not.toBeNull();
    expect(toast?.textContent).toContain('知识库已更新。');
    await act(async () => (
      toast?.querySelector<HTMLButtonElement>('[aria-label="关闭提示"]')?.click()
    ));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('auto-closes KB toasts after five seconds', async () => {
    vi.useFakeTimers();
    try {
      const onClose = vi.fn();
      await act(async () => root.render(
        <KnowledgeToast
          notice={{ severity: 'error', message: '操作失败。' }}
          onClose={onClose}
        />,
      ));
      await act(async () => {
        await Promise.resolve();
        vi.advanceTimersByTime(5000);
      });
      expect(onClose).toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it('fixes ADMIN creation to Private and hides Confidential without qualification', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
      if (url.pathname === '/api/v1/knowledge') return json({ items: [], total: 0 });
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', adminSession);
    await waitFor(() => container.textContent?.includes('还没有知识库') ?? false);
    await act(async () => buttons('创建知识库')[0].click());
    await waitFor(() => Boolean(document.querySelector('[role="dialog"]')));
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    const selects = Array.from(dialog.querySelectorAll<HTMLElement>('[role="combobox"]'));
    expect(selects).toHaveLength(2);
    expect(selects[0].getAttribute('aria-disabled')).toBe('true');
    expect(selects[1].getAttribute('aria-disabled')).toBe('true');
    expect(dialog.textContent).toContain('私有');
    expect(dialog.textContent).toContain('普通');
    expect(dialog.textContent).not.toContain('公开');
  });

  it('lets a confidential ADMIN choose Ordinary or Confidential while keeping visibility Private', async () => {
    const calls: unknown[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
      if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
        return json({ items: [], total: 0 });
      }
      if (url.pathname === '/api/v1/knowledge' && method === 'POST') {
        const body = JSON.parse(String(init?.body));
        calls.push(body);
        return json(library({
          kb_id: 'kb-created',
          visibility: body.visibility,
          confidential: body.confidentiality,
          confidentiality: body.confidentiality,
        }), 201);
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', {
      ...adminSession,
      principal_id: 'admin-conf',
      employee_id: 'A1002',
      can_view_confidential: true,
    });
    await waitFor(() => container.textContent?.includes('还没有知识库') ?? false);
    await act(async () => buttons('创建知识库')[0].click());
    await waitFor(() => Boolean(document.querySelector('[role="dialog"]')));
    let dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    const selects = Array.from(dialog.querySelectorAll<HTMLElement>('[role="combobox"]'));
    expect(selects[0].getAttribute('aria-disabled')).toBe('true');
    expect(selects[1].getAttribute('aria-disabled')).not.toBe('true');
    await chooseOption(selects[1], '保密');
    dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    await act(async () => setInput(dialog.querySelector('input[required]') as HTMLInputElement, '保密库'));
    await act(async () => buttons('创建知识库', dialog)[0].click());
    await waitFor(() => calls.length === 1);
    expect(calls[0]).toEqual({
      name: '保密库',
      description: null,
      visibility: 'private',
      confidentiality: true,
    });
  });

  it('lets SUPER_ADMIN choose Public or Private and Ordinary or Confidential', async () => {
    const calls: unknown[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      if (url.pathname === '/api/v1/knowledge/owner-options') return json({ items: [] });
      if (url.pathname === '/api/v1/knowledge' && method === 'GET') {
        return json({ items: [], total: 0 });
      }
      if (url.pathname === '/api/v1/knowledge' && method === 'POST') {
        const body = JSON.parse(String(init?.body));
        calls.push(body);
        return json(library({
          kb_id: 'kb-sa-created',
          visibility: body.visibility,
          confidential: body.confidentiality,
          confidentiality: body.confidentiality,
        }), 201);
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderList('/knowledge-bases', {
      principal_id: 'super-1',
      employee_id: 'SA000001',
      name: '超级管理员',
      role: 'SUPER_ADMIN',
    });
    await waitFor(() => container.textContent?.includes('还没有知识库') ?? false);
    await act(async () => buttons('创建知识库')[0].click());
    await waitFor(() => Boolean(document.querySelector('[role="dialog"]')));
    let dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    let selects = Array.from(dialog.querySelectorAll<HTMLElement>('[role="combobox"]'));
    expect(selects[0].getAttribute('aria-disabled')).not.toBe('true');
    expect(selects[1].getAttribute('aria-disabled')).not.toBe('true');
    await act(async () => {
      selects[0].dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await waitFor(() => {
      const labels = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
        .map((option) => option.textContent?.trim());
      return labels.includes('公开') && labels.includes('私有');
    });
    const publicOption = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
      .find((option) => option.textContent?.trim() === '公开')!;
    await act(async () => publicOption.click());
    dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    selects = Array.from(dialog.querySelectorAll<HTMLElement>('[role="combobox"]'));
    await act(async () => {
      selects[1].dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await waitFor(() => {
      const labels = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
        .map((option) => option.textContent?.trim());
      return labels.includes('普通') && labels.includes('保密');
    });
    const confidentialOption = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
      .find((option) => option.textContent?.trim() === '保密')!;
    await act(async () => confidentialOption.click());
    dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    await act(async () => setInput(
      dialog.querySelector('input[required]') as HTMLInputElement,
      '超级管理员创建库',
    ));
    await act(async () => buttons('创建知识库', dialog)[0].click());
    await waitFor(() => calls.length === 1);
    expect(calls[0]).toEqual({
      name: '超级管理员创建库',
      description: null,
      visibility: 'public',
      confidentiality: true,
    });
  });

  it('switches between user management and the knowledge module in one authenticated shell', async () => {
    const values = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      clear: () => values.clear(),
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => { values.set(key, String(value)); },
      removeItem: (key: string) => { values.delete(key); },
    });
    Object.defineProperty(window, 'matchMedia', {
      writable: true,
      value: vi.fn().mockImplementation((query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })),
    });
    const router = createMemoryRouter([{
      element: <AuthProvider user={{ ...session, role: 'ADMIN' }}><StudioLayout /></AuthProvider>,
      children: [
        { path: '/users', element: <div>用户管理内容</div> },
        { path: '/knowledge-bases', element: <div>知识库内容</div> },
      ],
    }], { initialEntries: ['/users'] });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    await act(async () => {
      root.render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('用户管理内容') ?? false);
    expect(container.querySelector('[aria-label="用户管理"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="知识库"]')).not.toBeNull();
    expect(container.textContent).not.toContain('索引管理');

    await act(async () => (container.querySelector('[aria-label="知识库"]') as HTMLElement).click());
    await waitFor(() => Array.from(container.querySelectorAll('a')).some((link) => link.textContent?.trim() === '知识库列表'));
    const knowledgeLink = Array.from(container.querySelectorAll<HTMLAnchorElement>('a')).find(
      (link) => link.textContent?.trim() === '知识库列表',
    )!;
    await act(async () => knowledgeLink.click());
    await waitFor(() => container.textContent?.includes('知识库内容') ?? false);

    await act(async () => (container.querySelector('[aria-label="用户管理"]') as HTMLElement).click());
    await waitFor(() => container.textContent?.includes('用户管理内容') ?? false);
  });

  it('clears cached Private KB details when authorization is revoked', async () => {
    let denied = false;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/kb-1') {
        if (denied) return json({ detail: 'NOT_FOUND' }, 404);
        return json(library({ name: 'SA 专属私有库', visibility: 'private' }));
      }
      if (url.pathname === '/api/v1/v5/kb/kb-1/documents') {
        return json({ items: [], total: 0 });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
    });
    await renderWorkspace('/knowledge-bases/kb-1', session, client);
    await waitFor(() => container.textContent?.includes('SA 专属私有库') ?? false);
    denied = true;
    await act(async () => {
      await client.invalidateQueries({ queryKey: ['v5-knowledge'] });
    });
    await waitFor(() => buttons('重试').length === 1);
    expect(container.textContent).not.toContain('SA 专属私有库');
    expect(container.textContent).not.toContain('创建人');
    expect(container.textContent).not.toContain('添加文档');
  });

  it('shows only authorized workspace content and removes only the selected V5 document link after confirmation', async () => {
    const docs = [
      kbDocument(),
      kbDocument({ document_id: 'doc-2', name: '方案.pdf', latest_source_revision: 2, size_bytes: 4096 }),
    ];
    const calls: { url: string; method: string; body?: unknown }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({
        url: String(input),
        method,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
      });
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/v5/kb/kb-1/documents' && method === 'GET') {
        const limit = Number(url.searchParams.get('limit'));
        return json({ items: limit === 1 ? [] : docs, total: docs.length });
      }
      if (method === 'DELETE') return new Response(null, { status: 204 });
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace('/knowledge-bases/kb-1', adminSession);
    await waitFor(() => container.textContent?.includes('技术报告.pdf') ?? false);

    expect(container.textContent).toContain('已关联文档');
    expect(container.textContent).toContain('创建人：张三');
    expect(container.textContent).toContain('文件类型 PDF');
    expect(container.textContent).toContain('文件大小 2.0 KB');
    expect(container.textContent).not.toContain('向量索引');
    expect(container.textContent).not.toContain('检索实验台');
    expect(container.textContent).not.toContain('知识库设置');
    expect(container.textContent).not.toContain('上传 PDF');
    const searchInput = container.querySelector<HTMLInputElement>(
      'input[placeholder="输入文档名称"]',
    )!;
    const toolbar = searchInput.closest('.MuiPaper-root') as HTMLElement;
    expect(buttons('关联已有文档', toolbar)).toHaveLength(1);

    await act(async () => {
      (container.querySelector('[aria-label="文档操作 技术报告.pdf"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('从当前知识库移除')));
    await act(async () => menuItem('从当前知识库移除')!.click());
    await waitFor(() => document.body.textContent?.includes('仅解除当前知识库与文档之间的关联') ?? false);
    expect(document.body.textContent).toContain('全局 Document');
    expect(document.body.textContent).toContain('历史版本');
    expect(document.body.textContent).toContain('Markdown');
    expect(document.body.textContent).toContain('ChunkBuild');
    expect(document.body.textContent).toContain('Embedding');
    expect(document.body.textContent).toContain('不影响该文档与其他知识库的关联');
    await act(async () => buttons('确认移除')[0].click());
    await waitFor(() => calls.some((call) => call.method === 'DELETE'));
    const removed = calls.find((call) => call.method === 'DELETE');
    expect(removed?.url).toBe('/api/v1/v5/documents/doc-1/kb/kb-1');
    expect(removed?.body).toBeUndefined();
    expect(calls.filter(call => call.method === 'DELETE')).toHaveLength(1);

    await waitFor(() => !document.body.textContent?.includes('从知识库移除文档') || !document.querySelector('[role="dialog"]'));
    await act(async () => {
      (container.querySelector('[aria-label="查看文档 技术报告.pdf"]') as HTMLElement).click();
    });
    await waitFor(() => container.textContent?.includes('文件详情页 doc-1?kb_id=kb-1') ?? false);
  });

  it('toggles document retrieval participation from the knowledge-base document menu', async () => {
    const calls: { url: string; method: string; body?: unknown }[] = [];
    const document = {
      document_id: 'doc-1',
      name: '技术报告.pdf',
      extension: 'pdf',
      size_bytes: 2048,
      confidential: false,
      latest_source_revision: 1,
      updated_at: '2026-12-17T06:00:00Z',
      upload_state: 'uploaded',
      linked_kb_count: 0,
      retrieval_enabled: true,
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({
        url: String(input),
        method,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
      });
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/v5/kb/kb-1/documents') {
        return json({ items: [document], total: 1 });
      }
      if (url.pathname === '/api/v1/v5/documents/doc-1/retrieval' && method === 'PATCH') {
        return json({});
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));

    await renderWorkspace('/knowledge-bases/kb-1', adminSession);
    await waitFor(() => container.textContent?.includes('技术报告.pdf') ?? false);
    await act(async () => {
      (container.querySelector('[aria-label="文档操作 技术报告.pdf"]') as HTMLElement).click();
    });
    await waitFor(() => Boolean(menuItem('停用参与检索')));
    await act(async () => menuItem('停用参与检索')!.click());

    await waitFor(() => calls.some((call) =>
      call.url === '/api/v1/v5/documents/doc-1/retrieval' && call.method === 'PATCH'));
    const update = calls.find((call) =>
      call.url === '/api/v1/v5/documents/doc-1/retrieval' && call.method === 'PATCH');
    expect(update?.body).toEqual({ kb_id: 'kb-1', retrieval_enabled: false });
  });

  it('uses server-side document name and file-type filters and pagination', async () => {
    const calls: string[] = [];
    const docs = [kbDocument()];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const raw = String(input);
      calls.push(raw);
      const url = new URL(raw, 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/v5/kb/kb-1/documents') {
        return json({ items: docs, total: docs.length });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace('/knowledge-bases/kb-1?q=%E6%8A%A5%E5%91%8A&file_type=pdf&page=2');
    await waitFor(() => calls.some((value) => {
      const url = new URL(value, 'http://localhost');
      return url.pathname === '/api/v1/v5/kb/kb-1/documents'
        && url.searchParams.get('limit') === '10'
        && url.searchParams.get('extension') === 'pdf';
    }));
    const filtered = calls.map((value) => new URL(value, 'http://localhost')).find((url) =>
      url.pathname === '/api/v1/v5/kb/kb-1/documents'
      && url.searchParams.get('limit') === '10'
      && url.searchParams.get('extension') === 'pdf',
    )!;
    expect(filtered.searchParams.get('q')).toBe('报告');
    expect(filtered.searchParams.get('offset')).toBe('10');
    await waitFor(() => container.textContent?.includes('技术报告.pdf') ?? false);
    expect(container.textContent).toContain('文件类型 PDF');
    expect(container.textContent).toContain('文件大小 2.0 KB');
    expect(buttons('搜索')).toHaveLength(0);
    let search = container.querySelector('input[placeholder="输入文档名称"]') as HTMLInputElement;
    await act(async () => setInput(search, '方案'));
    await act(async () => {
      search.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    await waitFor(() => calls.some((raw) => {
      const url = new URL(raw, 'http://localhost');
      return url.pathname === '/api/v1/v5/kb/kb-1/documents'
        && url.searchParams.get('q') === '方案'
        && url.searchParams.get('offset') === '0';
    }));
    search = container.querySelector('input[placeholder="输入文档名称"]') as HTMLInputElement;
    await act(async () => setInput(search, '技术'));
    await act(async () => (container.querySelector('[aria-label="搜索文档"]') as HTMLElement).click());
    await waitFor(() => calls.some((raw) => {
      const url = new URL(raw, 'http://localhost');
      return url.pathname === '/api/v1/v5/kb/kb-1/documents'
        && url.searchParams.get('q') === '技术';
    }));
  });

  it('does not expose inaccessible documents, asset links or management controls to a USER', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/v5/kb/kb-1/documents') return json({ detail: '无权访问' }, 403);
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace();
    await waitFor(() => buttons('重试').length > 0);
    expect(buttons('关联已有文档')).toHaveLength(0);
    expect(buttons('上传新文档')).toHaveLength(0);
    expect(container.querySelector('[aria-label^="查看文档"]')).toBeNull();
    expect(container.textContent).not.toContain('文件详情页');
  });

  it('links authorized V5 candidates by document and KB id with idempotent outcomes', async () => {
    const assets = [
      kbDocument({ name: '已有文档.pdf', size_bytes: 1024 }),
      kbDocument({ document_id: 'doc-3', name: '说明书.pdf' }),
    ];
    const calls: { url: string; method: string; body?: unknown; headers?: Record<string, string> }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      calls.push({
        url: String(input),
        method,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
        headers: init?.headers as Record<string, string> | undefined,
      });
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/v5/kb/kb-1/documents' && method === 'GET') {
        return json({ items: [], total: 0 });
      }
      if (url.pathname === '/api/v1/v5/kb/kb-1/document-candidates') {
        return json({ items: assets, total: assets.length });
      }
      if (method === 'POST') {
        const doc = url.pathname.split('/')[5];
        return json({ document_id: doc, kb_id: 'kb-1', state: doc === 'doc-1' ? 'linked' : 'already_linked' });
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace('/knowledge-bases/kb-1', adminSession);
    await waitFor(() => buttons('关联已有文档').length === 1);
    await act(async () => buttons('关联已有文档')[0].click());
    await waitFor(() => document.body.textContent?.includes('已有文档.pdf') ?? false);
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    expect(dialog.textContent).toContain('PDF');
    expect(dialog.textContent).toContain('文件大小 1.0 KB');
    expect(dialog.textContent).not.toContain('临时.pdf');
    const search = dialog.querySelector('input[type="text"]:not([disabled])') as HTMLInputElement;
    await act(async () => setInput(search, '已有'));
    await act(async () => buttons('搜索', dialog)[0].click());
    await waitFor(() => calls.some((call) => {
      const url = new URL(call.url, 'http://localhost');
      return url.pathname === '/api/v1/v5/kb/kb-1/document-candidates' && url.searchParams.get('q') === '已有';
    }));
    await waitFor(() => dialog.querySelectorAll('input[type="checkbox"]').length === 2);
    const checkboxes = Array.from(dialog.querySelectorAll<HTMLInputElement>('input[type="checkbox"]'));
    await act(async () => { checkboxes[0].click(); checkboxes[1].click(); });
    await act(async () => buttons('关联所选文档（2）', dialog)[0].click());
    await waitFor(() => document.body.textContent?.includes('已关联 1 个已有文档，另有 1 个此前已关联。') ?? false);
    const posts = calls.filter((call) => call.method === 'POST');
    expect(posts.map(call => call.url)).toEqual(['/api/v1/v5/documents/doc-1/kb/kb-1', '/api/v1/v5/documents/doc-3/kb/kb-1']);
    expect(posts.map(call => call.body)).toEqual([undefined, undefined]);
    expect(posts.every((call) => call.headers?.['X-CDP-CSRF'] === '1')).toBe(true);
    expect(calls.every((call) => !call.url.includes('/upload'))).toBe(true);
  });

  it('routes the file-management list and knowledge documents through the same V5 asset detail identity', async () => {
    const calls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const raw = String(input);
      calls.push(raw);
      const url = new URL(raw, 'http://localhost');
      if (url.pathname === '/api/v1/private-assets') return json({ items: [asset()], total: 1 });
      if (url.pathname === '/api/v1/private-assets/asset-1') return json(asset());
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderDocumentRoutes('/documents?source=v5');
    await waitFor(() => container.textContent?.includes('已有文档.pdf') ?? false);
    expect(container.textContent).toContain('1.0 KB');
    const detailLink = container.querySelector('a[href="/documents/asset-1?source=v5"]') as HTMLAnchorElement;
    expect(detailLink).not.toBeNull();
    await act(async () => detailLink.click());
    await waitFor(() => container.textContent?.includes('文件管理 · V5 原始文件') ?? false);
    expect(container.textContent).toContain('asset-1');
    expect(container.textContent).toContain('1.0 KB');
    expect(calls.some((value) => value.includes('/api/v1/documents'))).toBe(false);
  });
});
