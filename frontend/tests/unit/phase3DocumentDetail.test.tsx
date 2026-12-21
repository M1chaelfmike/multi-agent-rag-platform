import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../../src/api/client';
import {
  documentManagementApi,
  type DocumentAiInfo,
  type DocumentDetail,
  type KBLink,
  type SourceVersion,
} from '../../src/api/documentManagement';
import type { AuthSession } from '../../src/api/users';
import { v5RetrievalApi } from '../../src/api/v5Retrieval';
import { knowledgeApi, type KnowledgeLibraryPage } from '../../src/api/v5Knowledge';
import { DocumentManagementDetailsV3 } from '../../src/features/documents/DocumentManagementDetailsV3';
import { AuthProvider } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const superAdmin: AuthSession = {
  principal_id: 'sa-1',
  employee_id: 'SA000001',
  name: '项目负责人',
  role: 'SUPER_ADMIN',
  can_view_confidential: true,
};

const plainAdmin: AuthSession = {
  principal_id: 'admin-1',
  employee_id: 'A1001',
  name: '普通管理员',
  role: 'ADMIN',
  can_view_confidential: false,
};

const ordinaryUser: AuthSession = {
  principal_id: 'user-1',
  employee_id: 'U1001',
  name: '普通用户',
  role: 'USER',
  can_view_confidential: false,
};

const sampleSource: SourceVersion = {
  source_version_id: 'sv-1',
  revision: 1,
  filename: 'Electrocardiogram-Monitoring-Wearable-Devices-Very-Long-Filename-Review.pdf',
  extension: 'pdf',
  mime_type: 'application/pdf',
  size_bytes: 1572864, // 1.5 MB
  sha256: 'abc123',
  target_stage: 'UPLOAD',
  created_at: '2026-12-17T06:00:00Z',
  current: true,
};

const sampleKbs: KBLink[] = [
  {
    kb_id: '4edff27c-fdbd-45bc-832b-df6b4fb25bf9',
    name: 'PUBLIC',
    slug: 'PUBLIC',
    visibility: 'public',
    kb_confidential: false,
    state: 'active',
  },
  {
    kb_id: 'f7b933ee-5d9d-452a-94f3-8decb5570c44',
    name: 'SASPRIVATE',
    slug: 'SASPRIVATE',
    visibility: 'private',
    kb_confidential: true,
    state: 'active',
  },
];

function makeDetail(overrides: Partial<DocumentDetail> = {}): DocumentDetail {
  return {
    document_id: 'doc-1',
    name: sampleSource.filename,
    extension: 'pdf',
    mime_type: 'application/pdf',
    size_bytes: sampleSource.size_bytes,
    confidential: false,
    latest_source_revision: 1,
    updated_at: '2026-12-17T06:00:00Z',
    upload_state: 'uploaded',
    upload_status: '原始文件已上传，等待后续处理',
    current_source: sampleSource,
    knowledge_bases: sampleKbs,
    permissions: {
      can_manage: true,
      can_manage_confidentiality: true,
      can_delete: true,
    },
    ...overrides,
  };
}

const roots: Root[] = [];
const aiInfo: DocumentAiInfo = {
  title: '可穿戴心电监测综述', description: '<img src=x onerror="run()">原始资料', keywords: ['ECG', '可穿戴设备'],
  protected_fields: [], ai_fields: ['title', 'description', 'keywords'], model: 'deepseek-flash',
  generated_at: '2026-12-20T09:00:00Z', status: 'completed', error: null, revision: 5,
  markdown_version_id: 'md-1', job_id: 'ai-1', can_generate: true, can_edit: true,
};
const hosts: HTMLDivElement[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) act(() => root.unmount());
  for (const host of hosts.splice(0)) host.remove();
  document.body.replaceChildren();
  vi.restoreAllMocks();
});

async function waitFor(predicate: () => boolean, rounds = 100) {
  for (let i = 0; i < rounds; i += 1) {
    if (predicate()) return;
    await act(async () => {
      await new Promise((r) => setTimeout(r, 15));
    });
  }
  throw new Error('Timed out waiting for condition');
}

function buttonByText(label: string, root: ParentNode = document.body) {
  return Array.from(root.querySelectorAll<HTMLButtonElement>('button')).find(
    (btn) => btn.textContent?.includes(label),
  ) ?? null;
}

async function renderDetail({
  user = superAdmin,
  entry = '/documents/doc-1',
  detail = makeDetail(),
  libraries = {
    items: sampleKbs.map((kb) => ({
      kb_id: kb.kb_id,
      name: kb.name,
      slug: kb.slug,
      description: '',
      visibility: kb.visibility as 'public' | 'private',
      confidential: kb.kb_confidential,
      state: kb.state,
      owner_id: 'sa-1',
      owner_name: '项目负责人',
      owner_employee_id: 'SA000001',
      document_count: 1,
      member_count: 1,
      rev: 1,
      updated_at: '2026-12-17T06:00:00Z',
    })),
    total: sampleKbs.length,
    offset: 0,
    limit: 100,
  } as unknown as KnowledgeLibraryPage,
}: {
  user?: AuthSession;
  entry?: string;
  detail?: DocumentDetail;
  libraries?: KnowledgeLibraryPage;
} = {}) {
  const getSpy = vi.spyOn(documentManagementApi, 'get').mockResolvedValue(detail);
  const sourcesSpy = vi.spyOn(documentManagementApi, 'sourceVersions').mockResolvedValue([sampleSource]);
  const historySpy = vi.spyOn(documentManagementApi, 'history').mockResolvedValue([]);
  const listSpy = vi.spyOn(knowledgeApi, 'list').mockResolvedValue(libraries);
  const unlinkSpy = vi.spyOn(documentManagementApi, 'unlinkKb').mockResolvedValue(undefined);
  const linkSpy = vi.spyOn(documentManagementApi, 'linkKb').mockResolvedValue(
    {} as Awaited<ReturnType<typeof documentManagementApi.linkKb>>,
  );
  const retrievalSpy = vi.spyOn(documentManagementApi, 'setRetrievalEnabled')
    .mockResolvedValue(detail);
  vi.spyOn(v5RetrievalApi, 'freshness').mockResolvedValue({
    document_id: detail.document_id,
    current_source_version_id: detail.current_source?.source_version_id,
    completed_stage: 'UPLOAD',
    status: 'CURRENT',
    default_profile: null,
    default_profile_error: null,
    effective_build_count: 0,
    covered_build_count: 0,
    missing_embedding_count: 0,
    milvus_not_ready_count: 0,
    required_kb_count: 1,
    last_updated_at: null,
    latest_refresh_run_number: null,
    latest_refresh_state: null,
    latest_refresh_error: null,
    active_refresh_run_number: null,
    builds: [],
  });

  const host = document.createElement('div');
  document.body.appendChild(host);
  hosts.push(host);
  const root = createRoot(host);
  roots.push(root);
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

  await act(async () => {
    root.render(
      <QueryClientProvider client={queryClient}>
        <AuthProvider user={user}>
          <MemoryRouter initialEntries={[entry]}>
            <Routes>
              <Route path="/documents/:documentId" element={<DocumentManagementDetailsV3 />} />
            </Routes>
          </MemoryRouter>
        </AuthProvider>
      </QueryClientProvider>,
    );
  });

  return { host, queryClient, getSpy, sourcesSpy, historySpy, listSpy, unlinkSpy, linkSpy, retrievalSpy };
}

describe('Phase 3 Document Detail UI refinement', () => {
  it('shows title, original name and separate filename once, with plain text AI fields and no actions for readers', async () => {
    const { host } = await renderDetail({
      user: ordinaryUser, entry: '/documents/doc-1?kb_id=kb-1',
      detail: makeDetail({ name: 'ECG Monitoring Review', display_title: aiInfo.title,
        ai_info: { ...aiInfo, status: 'failed', can_generate: false, can_edit: false } }),
    });
    await waitFor(() => host.querySelector('h1')?.textContent === aiInfo.title);
    expect(host.querySelector('h1')?.nextElementSibling?.textContent).toBe('ECG Monitoring Review');
    expect(host.textContent?.split(sampleSource.filename)).toHaveLength(2);
    const section = host.querySelector('[data-testid="document-description-section"]')!;
    expect(section.textContent).toContain(aiInfo.description);
    expect(section.querySelector('img')).toBeNull();
    expect(section.textContent).toContain('可穿戴设备');
    expect(section.textContent).toContain('deepseek-flash');
    expect(section.textContent).toContain('生成失败');
    expect(section.querySelector('button,a')).toBeNull();
  });

  it('submits only edited fields with the original version and refuses to overwrite a concurrent edit', async () => {
    const update = vi.spyOn(documentManagementApi, 'updateAiInfo').mockRejectedValue(new ApiError(409, 'VERSION_CHANGED'));
    const detail = makeDetail({ display_title: aiInfo.title, ai_info: { ...aiInfo, status: 'running' } });
    const { host, queryClient } = await renderDetail({ user: plainAdmin, detail, entry: '/documents/doc-1?kb_id=kb-1' });
    await waitFor(() => Boolean(host.querySelector('[aria-label="编辑文档信息"]')));
    expect(host.textContent).toContain('生成中');
    expect(buttonByText('重新生成', host)?.disabled).toBe(true);
    act(() => host.querySelector<HTMLButtonElement>('[aria-label="编辑文档信息"]')!.click());
    const input = document.querySelector<HTMLInputElement>('[role="dialog"] input')!;
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, '  人工标题  ');
      input.dispatchEvent(new Event('input', { bubbles: true }));
      queryClient.setQueryData(['phase3-document', 'doc-1', 'kb-1'], {
        ...detail, display_title: '另一次编辑', ai_info: { ...aiInfo, revision: 6 },
      });
    });
    await waitFor(() => host.textContent?.includes('另一次编辑') === true);
    act(() => buttonByText('保存')!.click());
    await waitFor(() => document.body.textContent?.includes('文档或信息已更新') === true);
    expect(update).toHaveBeenCalledWith('doc-1', {
      revision: 5, markdown_version_id: 'md-1', title: '人工标题',
    }, 'kb-1');
    expect(buttonByText('保存')?.disabled).toBe(true);
    expect(update).toHaveBeenCalledTimes(1);
  });

  it('restores one chosen field only on save and makes no model request when all fields are protected', async () => {
    const generate = vi.spyOn(documentManagementApi, 'generateAiInfo');
    const update = vi.spyOn(documentManagementApi, 'updateAiInfo').mockResolvedValue(aiInfo);
    const { host } = await renderDetail({ detail: makeDetail({
      display_title: '人工标题', ai_info: { ...aiInfo, title: '人工标题', protected_fields: ['title', 'description', 'keywords'] },
    }) });
    const edit = () => host.querySelector<HTMLButtonElement>('[aria-label="编辑文档信息"]');
    await waitFor(() => Boolean(edit()));
    expect(buttonByText('重新生成', host)?.disabled).toBe(true);
    expect(host.querySelector('h1')?.nextElementSibling?.textContent).toBe(sampleSource.filename);
    const restoreTitle = () => document.querySelector<HTMLButtonElement>('[aria-label="标题恢复为 AI 结果"]')!.click();
    act(() => edit()!.click());
    act(restoreTitle);
    act(() => buttonByText('取消')!.click());
    expect(update).not.toHaveBeenCalled();
    act(() => edit()!.click());
    act(restoreTitle);
    act(() => buttonByText('保存')!.click());
    await waitFor(() => update.mock.calls.length === 1);
    expect(update).toHaveBeenCalledWith('doc-1', { revision: 5, markdown_version_id: 'md-1', title: null }, undefined);
    expect(generate).not.toHaveBeenCalled();
  });

  it('uses the same batch preview for single regeneration and links to the independent task', async () => {
    const batch = vi.spyOn(documentManagementApi, 'generateAiInfo').mockResolvedValue({
      total: 1, eligible: 1, skipped: 0, items: [{ document_id: 'doc-1', reason: null, job_id: null }],
    });
    const { host } = await renderDetail({
      entry: '/documents/doc-1?kb_id=kb-1', detail: makeDetail({ display_title: aiInfo.title, ai_info: aiInfo }),
    });
    await waitFor(() => !!buttonByText('重新生成', host));
    expect(host.querySelector('a[aria-label="查看 AI 任务"]')?.getAttribute('href')).toBe('/tasks?stage=DOCUMENT_AI&run=ai-1');
    act(() => buttonByText('重新生成', host)!.click());
    await waitFor(() => document.body.textContent?.includes('预计调用模型 1 份') === true);
    expect(batch.mock.calls[0][0]).toEqual({
      document_ids: ['doc-1'], mode: 'regenerate', kb_id: 'kb-1', dry_run: true,
    });
    act(() => buttonByText('取消')!.click());
    expect(batch).toHaveBeenCalledTimes(1);
  });

  it('does not offer restoration without a current AI value or show a stale title as current', async () => {
    const { host } = await renderDetail({ detail: makeDetail({ ai_info: {
      ...aiInfo, status: 'stale', title: null, keywords: null, ai_fields: [], protected_fields: ['description'],
      model: null, generated_at: null,
    } }) });
    await waitFor(() => host.textContent?.includes('已过期') === true);
    expect(host.querySelector('h1')?.textContent).toBe(sampleSource.filename);
    expect(host.textContent?.split(sampleSource.filename)).toHaveLength(2);
    act(() => host.querySelector<HTMLButtonElement>('[aria-label="编辑文档信息"]')!.click());
    expect(document.querySelector('[role="dialog"]')?.textContent).not.toContain('恢复为 AI 结果');
  });

  it('renders six fields without duplicate metadata or unavailable description controls', async () => {
    const { host } = await renderDetail();
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-meta-grid"]')));

    const container = host.querySelector<HTMLElement>('[data-testid="document-detail-container"]');
    expect(container).toBeTruthy();
    expect(getComputedStyle(container!).maxWidth).toBe('960px');

    const headerMeta = host.querySelector<HTMLElement>('[data-testid="document-header-meta"]');
    expect(headerMeta).toBeNull();

    expect(buttonByText('替换原始文件', host)).toBeTruthy();

    const metaGrid = host.querySelector<HTMLElement>('[data-testid="document-meta-grid"]');
    expect(metaGrid?.textContent).toContain('PDF');
    expect(metaGrid?.textContent).not.toContain('application/pdf');
    expect(metaGrid?.textContent).toContain('已上传');
    expect(metaGrid?.textContent).toContain('上传');
    expect(metaGrid?.textContent).not.toContain('暂无处理记录');

    const descSection = host.querySelector<HTMLElement>('[data-testid="document-description-section"]');
    expect(descSection?.textContent).toContain('文档描述');
    expect(descSection?.textContent).toContain('暂无文档描述');
    expect(buttonByText('AI 生成文档描述', host)).toBeNull();
    expect(buttonByText('编辑', host)).toBeNull();
  });

  it('refreshes independent milestones, rejects stale versions and surfaces errors', async () => {
    const { host, queryClient } = await renderDetail();
    const queryKey = ['v5-embedding-freshness', 'doc-1', null];
    const stage = () => host.querySelector('[data-testid="document-meta-grid"]')?.lastElementChild?.textContent;
    await waitFor(() => stage() === '实际完成阶段上传');
    const initial = queryClient.getQueryData<Awaited<ReturnType<typeof v5RetrievalApi.freshness>>>(queryKey)!;
    const api = vi.mocked(v5RetrievalApi.freshness);
    for (const [value, label] of [
      ['CHUNK', 'Chunk'], ['EMBEDDING', '向量计算'], ['MILVUS', '向量入库'], ['PUBLISHED', '向量索引'],
    ] as const) {
      api.mockResolvedValueOnce({ ...initial, completed_stage: value });
      await act(async () => { await queryClient.invalidateQueries({ queryKey }); });
      await waitFor(() => stage() === '实际完成阶段' + label);
    }
    api.mockResolvedValueOnce({ ...initial, current_source_version_id: 'old' });
    await act(async () => { await queryClient.invalidateQueries({ queryKey }); });
    await waitFor(() => stage() === '实际完成阶段阶段获取失败');
    api.mockRejectedValueOnce(new Error('offline'));
    await act(async () => { await queryClient.invalidateQueries({ queryKey }); });
    expect(stage()).toContain('获取失败');
    expect(stage()).not.toContain('暂无处理记录');
  });

  it('links an available library via the add icon', async () => {
    const { host, linkSpy } = await renderDetail({ detail: makeDetail({ knowledge_bases: [] }) });
    const select = () => host.querySelector<HTMLElement>('[role="combobox"][aria-expanded="false"]');
    await waitFor(() => Boolean(select() && select()?.getAttribute('aria-disabled') !== 'true'));
    act(() => { select()!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 })); });
    await waitFor(() => Boolean(document.querySelector('[role="option"]')));
    act(() => document.querySelector<HTMLElement>('[role="option"]')!.click());
    act(() => host.querySelector<HTMLButtonElement>('button[aria-label="关联知识库"]')!.click());
    await waitFor(() => linkSpy.mock.calls.length === 1);
    expect(linkSpy).toHaveBeenCalledWith('doc-1', sampleKbs[0].kb_id);
  });

  it('toggles retrieval participation for a linked knowledge base without unlinking it', async () => {
    const { host, retrievalSpy } = await renderDetail();
    await waitFor(() => Boolean(host.querySelector('input[aria-label="停用检索 PUBLIC"]')));
    const toggle = host.querySelector<HTMLInputElement>('input[aria-label="停用检索 PUBLIC"]')!;
    act(() => toggle.click());
    await waitFor(() => retrievalSpy.mock.calls.length === 1);
    expect(retrievalSpy).toHaveBeenCalledWith(
      'doc-1',
      '4edff27c-fdbd-45bc-832b-df6b4fb25bf9',
      false,
    );
    await waitFor(() => host.textContent?.includes('检索结果已排除该文档') ?? false);
  });

  it('safely renders plain-text description and real completed_stage when returned by backend', async () => {
    const detailWithFields = {
      ...makeDetail(),
      description: '<script>alert("xss")</script>\n第二行说明',
    } as DocumentDetail;
    const { host } = await renderDetail({ detail: detailWithFields });
    await waitFor(() => host.textContent?.includes('第二行说明') ?? false);

    expect(host.querySelector('script')).toBeNull();
    expect(host.textContent).toContain('<script>alert("xss")</script>');
    expect(host.querySelector('[data-testid="document-meta-grid"]')?.textContent).not.toContain('暂无处理记录');
  });

  it('ignores stale legacy choices and defers source versions outside the reading tab', async () => {
    vi.spyOn(documentManagementApi, 'configurations').mockResolvedValue({
      chunkers: [{ strategy_id: 'recursive', version: '1', params: {} } as never],
      embeddings: [],
    });
    const chunks = vi.spyOn(documentManagementApi, 'chunks').mockRejectedValue(new ApiError(409, 'STAGE_LOCKED'));
    const { host, sourcesSpy } = await renderDetail();
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-meta-grid"]')));
    act(() => host.querySelectorAll<HTMLElement>('[role="tab"]')[2].click());
    await waitFor(() => host.textContent?.includes('尚未开放') ?? false);
    expect(chunks.mock.calls.map(call => call[1])).toEqual(['cdp_native']);
    expect(sourcesSpy).not.toHaveBeenCalled();
  });

  it('preserves all 4 tabs and renders Chunk lock notice & History fetch on switch', async () => {
    vi.spyOn(documentManagementApi, 'configurations').mockResolvedValue({
      chunkers: [{ strategy_id: 'cdp_native', version: '1', params: {} } as never],
      embeddings: [],
    });
    vi.spyOn(documentManagementApi, 'chunks').mockRejectedValue(new ApiError(409, 'STAGE_LOCKED'));
    const { host, historySpy } = await renderDetail();
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-meta-grid"]')));

    const tabs = Array.from(host.querySelectorAll<HTMLElement>('[role="tab"]'));
    expect(tabs.map((t) => t.textContent)).toEqual(['文档信息', '原文与 Markdown', 'Chunk', '处理历史', '检索']);

    act(() => tabs[2].click());
    await waitFor(() => host.textContent?.includes('尚未开放') ?? false);

    expect(historySpy).not.toHaveBeenCalled();
    act(() => tabs[3].click());
    await waitFor(() => historySpy.mock.calls.length === 1);
  });

  it('renders SUPER_ADMIN 4-column KB table without UUIDs, shows exhausted selector, and confirms unlink', async () => {
    const { host, unlinkSpy } = await renderDetail();
    await waitFor(() => host.textContent?.includes('知识库归属') ?? false);

    const kbSection = host.querySelector<HTMLElement>('[data-testid="document-kb-membership-section"]');
    const sections = host.querySelectorAll(
      '[data-testid="document-confidentiality-section"], [data-testid="document-embedding-freshness"], [data-testid="document-kb-membership-section"]',
    );
    expect(Array.from(sections, node => node.getAttribute('data-testid'))).toEqual([
      'document-confidentiality-section', 'document-embedding-freshness', 'document-kb-membership-section',
    ]);
    expect(sections[1].textContent).not.toContain('Profile');
    expect(kbSection?.textContent).toContain('PUBLIC');
    expect(kbSection?.textContent).toContain('SASPRIVATE');
    expect(kbSection?.textContent).not.toContain('4edff27c');
    expect(kbSection?.textContent).not.toContain('f7b933ee');
    expect(kbSection?.textContent).toContain('选择知识库');
    expect(kbSection!.querySelector<HTMLButtonElement>('button[aria-label="关联知识库"]')?.disabled).toBe(true);

    const headers = Array.from(kbSection?.querySelectorAll('th') ?? []).map((th) => th.textContent);
    expect(headers).toEqual(['知识库', '保密级别', '参与检索', '操作']);

    const unlinkBtn = kbSection!.querySelector<HTMLButtonElement>('button[aria-label="解除关联 PUBLIC"]');
    expect(unlinkBtn).toBeTruthy();
    act(() => unlinkBtn!.click());
    await waitFor(() => document.body.textContent?.includes('确认解除知识库关联') ?? false);
    expect(document.body.textContent).toContain('PUBLIC');
    expect(unlinkSpy).not.toHaveBeenCalled();

    act(() => buttonByText('确认解除关联')?.click());
    await waitFor(() => unlinkSpy.mock.calls.length === 1);
    expect(unlinkSpy).toHaveBeenCalledWith('doc-1', sampleKbs[0].kb_id);
  });

  it('blocks non-SUPER_ADMIN without kb_id and isolates global KB membership & permissions', async () => {
    const missingCtx = await renderDetail({ user: plainAdmin, entry: '/documents/doc-1' });
    await waitFor(() => missingCtx.host.textContent?.includes('需要知识库上下文') ?? false);
    expect(missingCtx.getSpy).not.toHaveBeenCalled();

    const adminWithCtx = await renderDetail({
      user: plainAdmin,
      entry: '/documents/doc-1?kb_id=4edff27c-fdbd-45bc-832b-df6b4fb25bf9',
      detail: makeDetail({
        knowledge_bases: [],
        permissions: { can_manage: true, can_manage_confidentiality: false, can_delete: false },
      }),
    });
    await waitFor(() => adminWithCtx.host.querySelector('[data-testid="document-meta-grid"]')?.textContent?.includes('PDF') ?? false);
    expect(adminWithCtx.host.querySelector('[data-testid="document-embedding-freshness"]')).toBeTruthy();
    expect(buttonByText('更新 Embedding', adminWithCtx.host)).toBeNull();
    expect(adminWithCtx.host.querySelector('[data-testid="document-kb-membership-section"]')).toBeNull();
    expect(adminWithCtx.listSpy).not.toHaveBeenCalled();
    expect(buttonByText('保密', adminWithCtx.host)).toBeNull();
    expect(buttonByText('普通', adminWithCtx.host)).toBeNull();
    expect(buttonByText('替换原始文件', adminWithCtx.host)).toBeTruthy();

    const userWithCtx = await renderDetail({
      user: ordinaryUser,
      entry: '/documents/doc-1?kb_id=4edff27c-fdbd-45bc-832b-df6b4fb25bf9',
      detail: makeDetail({
        knowledge_bases: [],
        permissions: { can_manage: false, can_manage_confidentiality: false, can_delete: false },
      }),
    });
    await waitFor(() => userWithCtx.host.querySelector('[data-testid="document-meta-grid"]')?.textContent?.includes('PDF') ?? false);
    expect(userWithCtx.host.querySelector('[data-testid="document-embedding-freshness"]')).toBeTruthy();
    expect(buttonByText('更新 Embedding', userWithCtx.host)).toBeNull();
    expect(userWithCtx.host.querySelector('[data-testid="document-kb-membership-section"]')).toBeNull();
    expect(buttonByText('替换原始文件', userWithCtx.host)).toBeNull();
    expect(buttonByText('保密', userWithCtx.host)).toBeNull();
    expect(buttonByText('普通', userWithCtx.host)).toBeNull();
    expect(buttonByText('编辑', userWithCtx.host)).toBeNull();
    expect(buttonByText('AI 生成文档描述', userWithCtx.host)).toBeNull();
    expect(userWithCtx.host.textContent).toContain('暂无文档描述');
    expect(userWithCtx.host.textContent).not.toContain('点击此处输入或使用 AI 生成');
  });

  it('expands reading workspace to 1440px on Tab 1 and shows compact Markdown status when 409/UPLOAD', async () => {
    vi.stubGlobal('URL', Object.assign(URL, {
      createObjectURL: vi.fn(() => 'blob:mock-pdf'),
      revokeObjectURL: vi.fn(),
    }));
    vi.spyOn(documentManagementApi, 'sourceContent').mockResolvedValue(
      new Response(new Blob(['%PDF-1.4\n%%EOF'], { type: 'application/pdf' })),
    );
    vi.spyOn(documentManagementApi, 'markdownVersions').mockRejectedValue(
      new ApiError(409, 'STAGE_LOCKED'),
    );

    const { host, sourcesSpy } = await renderDetail({
      entry: '/documents/doc-1?kb_id=kb-1', detail: makeDetail({ display_title: aiInfo.title, ai_info: aiInfo }),
    });
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-meta-grid"]')));
    const container = host.querySelector<HTMLElement>('[data-testid="document-detail-container"]')!;
    expect(getComputedStyle(container).maxWidth).toBe('960px');

    const tabs = Array.from(host.querySelectorAll<HTMLElement>('[role="tab"]'));
    act(() => tabs[1].click());
    await waitFor(() => Boolean(host.querySelector('[data-testid="markdown-empty-status"]')));
    expect(sourcesSpy).toHaveBeenCalledTimes(1);
    expect(getComputedStyle(container).maxWidth).toBe('1440px');
    expect(host.querySelector('[data-testid="source-markdown-layout"]')?.getAttribute('data-layout')).toBe('split');
    await waitFor(() => Boolean(host.querySelector('iframe[title="原始 PDF"]')));
    expect(host.querySelector<HTMLIFrameElement>('iframe[title="原始 PDF"]')?.src).toContain('#view=FitH');
    const download = host.querySelector<HTMLAnchorElement>('a[download]')!;
    expect(download.download).toBe(sampleSource.filename);
    expect(download.getAttribute('href')).toBe('/api/v1/v5/documents/doc-1/source-versions/sv-1/content?kb_id=kb-1');

    const status = host.querySelector('[data-testid="markdown-empty-status"]');
    expect(status?.textContent).toContain('Markdown');
    expect(status?.textContent).toContain('尚未生成');
    expect(status?.querySelector('.MuiAlert-standardInfo')).toBeNull();

    // Switching back to Tab 0 restores 960px
    act(() => tabs[0].click());
    await waitFor(() => getComputedStyle(container).maxWidth === '960px');
  });

  it('switches to 60/40 split layout when Markdown Artifact exists and distinguishes raw MD source', async () => {
    const mdSource: SourceVersion = {
      ...sampleSource,
      source_version_id: 'sv-md-1',
      filename: 'guide.md',
      extension: 'md',
      mime_type: 'text/markdown',
    };
    vi.spyOn(documentManagementApi, 'sourceContent').mockResolvedValue(
      new Response('# Original MD content', { headers: { 'Content-Type': 'text/markdown' } }),
    );
    vi.spyOn(documentManagementApi, 'markdownVersions').mockResolvedValue([
      {
        markdown_id: 'md-art-1',
        source_version_id: 'sv-md-1',
        source_revision: 1,
        kind: 'direct_md',
        created_at: '2026-12-17T06:05:00Z',
      },
    ]);
    vi.spyOn(documentManagementApi, 'markdownContent').mockResolvedValue('# Parsed Artifact Markdown');

    const { host, sourcesSpy } = await renderDetail({
      detail: makeDetail({
        name: 'guide.md',
        extension: 'md',
        mime_type: 'text/markdown',
        current_source: mdSource,
      }),
    });
    sourcesSpy.mockResolvedValue([mdSource]);
    await waitFor(() => host.querySelector('[data-testid="document-meta-grid"]')?.textContent?.includes('MD') ?? false);

    const tabs = Array.from(host.querySelectorAll<HTMLElement>('[role="tab"]'));
    act(() => tabs[1].click());
    await waitFor(() => Boolean(host.querySelector('[data-testid="markdown-artifact-content"]')));
    expect(host.querySelector('[data-testid="source-markdown-layout"]')?.getAttribute('data-layout')).toBe('split');
    expect(host.textContent).toContain('原始文件（Markdown 原件）');
    expect(host.textContent).toContain('# Original MD content');
    expect(host.textContent).toContain('Parsed Artifact Markdown');
    expect(host.textContent).toContain('渲染视图');
    expect(host.textContent).toContain('Markdown 原文');
  });

  it('distinguishes forbidden history from empty data and reloads on tab return', async () => {
    const { host, historySpy } = await renderDetail();
    historySpy.mockRejectedValueOnce(new ApiError(403, 'private error'));
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-meta-grid"]')));
    const tabs = host.querySelectorAll<HTMLElement>('[role="tab"]');
    act(() => tabs[3].click());
    await waitFor(() => Boolean(host.textContent?.includes('无权查看处理历史')));
    expect(host.textContent).not.toContain('暂无处理历史');
    expect(host.textContent).not.toContain('private error');
    act(() => tabs[0].click());
    act(() => tabs[3].click());
    await waitFor(() => Boolean(host.textContent?.includes('暂无处理历史')));
    expect(historySpy).toHaveBeenCalledTimes(2);
  });

  it('renders vertical history timeline with actors, YYYY-MM-DD HH:mm, newest-first order, and no redundant fields', async () => {
    const { host, historySpy } = await renderDetail();
    historySpy.mockResolvedValue([
      {
        event_id: 'ev-1',
        kind: 'upload',
        state: 'uploaded',
        created_at: '2026-12-17T01:05:00Z',
        parent_id: null,
        actor_type: 'user',
        actor_name: '项目负责人',
        actor_employee_id: 'SA000001',
        detail: { revision: 1, filename: 'secret-name.pdf', target_stage: 'UPLOAD' },
      },
      {
        event_id: 'ev-3',
        kind: 'markdown',
        state: 'completed',
        created_at: '2026-12-17T03:20:00Z',
        parent_id: null,
        actor_type: 'system',
        actor_name: null,
        actor_employee_id: null,
        detail: {},
      },
      {
        event_id: 'ev-2',
        kind: 'replace',
        state: 'uploaded',
        created_at: '2026-12-17T02:10:00Z',
        parent_id: null,
        actor_type: 'deleted',
        actor_name: '账号已删除',
        actor_employee_id: null,
        detail: { revision: 2, filename: 'secret-name-v2.pdf', target_stage: 'UPLOAD' },
      },
      {
        event_id: 'ev-0',
        kind: 'upload',
        state: 'uploaded',
        created_at: '2026-12-16T10:00:00Z',
        parent_id: null,
        detail: {},
      },
    ]);
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-meta-grid"]')));

    const tabs = Array.from(host.querySelectorAll<HTMLElement>('[role="tab"]'));
    act(() => tabs[3].click());
    await waitFor(() => host.querySelectorAll('[data-testid="history-timeline-item"]').length === 4);

    const items = Array.from(host.querySelectorAll<HTMLElement>('[data-testid="history-timeline-item"]'));
    // Newest first: ev-3 (markdown), ev-2 (replace), ev-1 (upload), ev-0 (upload unknown)
    expect(items[0].textContent).toContain('Markdown 生成');
    expect(items[0].textContent).toContain('发起人：系统');
    expect(items[1].textContent).toContain('原始文件替换');
    expect(items[1].textContent).toContain('发起人：账号已删除');
    expect(items[2].textContent).toContain('原始文件上传');
    expect(items[2].textContent).toContain('发起人：项目负责人');
    expect(items[3].textContent).toContain('发起人：未知账号');

    const sectionText = host.querySelector('[data-testid="document-history-section"]')?.textContent ?? '';
    expect(sectionText).toMatch(/\d{4}-\d{2}-\d{2} \d{2}:\d{2}/);
    expect(sectionText).not.toContain('UPLOAD');
    expect(sectionText).toContain('目标阶段：原始文件上传');
    expect(sectionText).not.toContain('SA000001');
    expect(sectionText).not.toContain('secret-name.pdf');
    expect(sectionText).toContain('V1');
    expect(sectionText).toContain('V2');
    expect(sectionText).not.toContain('uploaded');
  });

  it('toggles confidentiality immediately via two buttons for authorized users', async () => {
    const updateSpy = vi.spyOn(documentManagementApi, 'updateConfidentiality').mockResolvedValue(
      makeDetail({ confidential: true }),
    );
    const { host } = await renderDetail();
    await waitFor(() => Boolean(buttonByText('保密', host)));

    const ordBtn = buttonByText('普通', host)!;
    const confBtn = buttonByText('保密', host)!;
    expect(ordBtn.getAttribute('aria-pressed')).toBe('true');
    expect(confBtn.getAttribute('aria-pressed')).toBe('false');

    // Clicking already-active button does not call API
    act(() => ordBtn.click());
    expect(updateSpy).not.toHaveBeenCalled();

    // Clicking opposite button immediately calls API
    act(() => confBtn.click());
    await waitFor(() => updateSpy.mock.calls.length === 1);
    expect(updateSpy).toHaveBeenCalledWith('doc-1', true, undefined);
  });
});
