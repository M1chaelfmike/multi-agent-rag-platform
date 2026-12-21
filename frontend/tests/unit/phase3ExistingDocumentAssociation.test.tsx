import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  documentManagementApi,
  type DocumentCandidate,
  type DocumentCandidatePage,
  type DocumentLinkResult,
} from '../../src/api/documentManagement';
import {
  knowledgeApi,
  type KnowledgeLibrary,
} from '../../src/api/v5Knowledge';
import type { AuthSession } from '../../src/api/users';
import { KnowledgeBaseWorkspace } from '../../src/features/knowledge-bases/KnowledgeBaseWorkspace';
import { AuthProvider } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const admin: AuthSession = {
  principal_id: 'admin-association',
  employee_id: 'A3001',
  name: '关联管理员',
  role: 'ADMIN',
  can_view_confidential: true,
};
const user: AuthSession = {
  principal_id: 'user-association',
  employee_id: 'U3001',
  name: '普通用户',
  role: 'USER',
  can_view_confidential: false,
};

const kb: KnowledgeLibrary = {
  kb_id: 'kb-target',
  owner_id: admin.principal_id,
  name: '目标知识库',
  slug: 'target-kb',
  description: null,
  visibility: 'private',
  confidential: false,
  confidentiality: false,
  state: 'active',
  lifecycle_status: 'active',
  settings: {},
  config_rev: 0,
  rev: 1,
  created_at: '2026-12-17T01:00:00Z',
  updated_at: '2026-12-17T01:00:00Z',
  owner_display: admin.name,
  document_count: 0,
};

const candidates: DocumentCandidate[] = [
  {
    document_id: 'doc-review-uuid',
    name: 'Review Paper.pdf',
    extension: 'pdf',
    size_bytes: 1024 * 1024,
    confidential: false,
    latest_source_revision: 2,
    updated_at: '2026-12-17T02:00:00Z',
  },
  {
    document_id: 'doc-notes-uuid',
    name: 'Notes.md',
    extension: 'md',
    size_bytes: 2048,
    confidential: true,
    latest_source_revision: 1,
    updated_at: '2026-12-17T02:01:00Z',
  },
];

const roots: Root[] = [];
const hosts: HTMLDivElement[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) act(() => root.unmount());
  for (const host of hosts.splice(0)) host.remove();
  document.body.replaceChildren();
  vi.restoreAllMocks();
});

const flush = () => act(async () => {
  await new Promise((resolve) => setTimeout(resolve, 15));
});

async function waitFor(predicate: () => boolean, rounds = 120) {
  for (let index = 0; index < rounds; index += 1) {
    if (predicate()) return;
    await flush();
  }
  throw new Error('condition was not reached');
}

function setInput(input: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  setter?.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

function buttons(text: string, root: ParentNode = document.body) {
  return Array.from(root.querySelectorAll<HTMLButtonElement>('button')).filter(
    (button) => button.textContent?.trim() === text,
  );
}

function dialog() {
  return document.body.querySelector<HTMLElement>('[role="dialog"]');
}

function candidateCheckbox(name: string) {
  return dialog()?.querySelector<HTMLInputElement>(
    `input[aria-label="选择已有文档 ${name}"]`,
  ) ?? null;
}

function mountWorkspace(currentUser: AuthSession = admin) {
  vi.spyOn(knowledgeApi, 'get').mockResolvedValue(kb);
  const list = vi.spyOn(documentManagementApi, 'listByKb').mockImplementation(
    async () => ({ items: [], total: 0 }),
  );
  const candidateQuery = vi.spyOn(documentManagementApi, 'documentCandidates')
    .mockImplementation(async (_kbId, params): Promise<DocumentCandidatePage> => {
      const items = candidates.filter((item) =>
        (!params?.q || item.name.toLowerCase().includes(params.q.toLowerCase()))
        && (!params?.extension || item.extension === params.extension));
      return { items, total: items.length };
    });
  const link = vi.spyOn(documentManagementApi, 'linkKb').mockImplementation(
    async (documentId, kbId): Promise<DocumentLinkResult> => ({
      document_id: documentId,
      kb_id: kbId,
      state: 'linked',
    }),
  );
  const upload = vi.spyOn(documentManagementApi, 'upload');
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  roots.push(root);
  hosts.push(host);
  act(() => {
    root.render(
      <AuthProvider user={currentUser}>
        <QueryClientProvider client={client}>
          <MemoryRouter initialEntries={['/knowledge-bases/kb-target']}>
            <Routes>
              <Route path="/knowledge-bases/:kbId" element={<KnowledgeBaseWorkspace />} />
              <Route path="/documents/upload" element={<div>上传新文档页面</div>} />
            </Routes>
          </MemoryRouter>
        </QueryClientProvider>
      </AuthProvider>,
    );
  });
  return { host, list, candidateQuery, link, upload };
}

describe('Phase 3 existing Document association', () => {
  it('uses the shared title and original name in KB rows and the existing-document picker without detail calls', async () => {
    const get = vi.spyOn(documentManagementApi, 'get');
    const item = { ...candidates[0], display_title: '历史研究综述' };
    const { host, list, candidateQuery } = mountWorkspace();
    list.mockResolvedValue({ items: [{ ...item, linked_kb_count: 1, upload_state: 'uploaded' }], total: 1 });
    candidateQuery.mockResolvedValue({ items: [item], total: 1 });
    await waitFor(() => !!host.querySelector('[aria-label="查看文档 历史研究综述"]'));
    expect(host.textContent).toContain(item.name);
    act(() => buttons('关联已有文档', host)[0].click());
    await waitFor(() => Boolean(candidateCheckbox(item.display_title)));
    expect(dialog()?.textContent).toContain(item.name);
    expect(get).not.toHaveBeenCalled();
  });

  it('previews AI generation in the current KB context and offers no bulk controls to a reader', async () => {
    const page = { items: [{ ...candidates[0], linked_kb_count: 1, upload_state: 'uploaded' as const }], total: 1 };
    const batch = vi.spyOn(documentManagementApi, 'generateAiInfo').mockResolvedValue({
      total: 1, eligible: 0, skipped: 1,
      items: [{ document_id: candidates[0].document_id, reason: 'NO_MARKDOWN', job_id: null }],
    });
    const workspace = mountWorkspace();
    workspace.list.mockResolvedValue(page);
    await waitFor(() => !!workspace.host.querySelector('input[type="checkbox"]'));
    act(() => workspace.host.querySelector<HTMLInputElement>('[aria-label="选择文档 Review Paper.pdf"]')!.click());
    act(() => buttons('生成 AI 信息', workspace.host)[0].click());
    await waitFor(() => dialog()?.textContent?.includes('暂无有效正文') === true);
    expect(batch.mock.calls[0][0]).toEqual({
      kb_id: kb.kb_id, document_ids: [candidates[0].document_id], dry_run: true, mode: 'missing',
    });
    act(() => buttons('取消', dialog()!)[0].click());
    const reader = mountWorkspace(user);
    reader.list.mockResolvedValue(page);
    await waitFor(() => reader.host.textContent?.includes(candidates[0].name) === true);
    expect(reader.host.querySelector('input[type="checkbox"]')).toBeNull();
    expect(reader.host.textContent).not.toContain('生成 AI 信息');
    expect(batch).toHaveBeenCalledTimes(1);
  });

  it('keeps the new upload entry and hides both management entries from USER', async () => {
    const adminWorkspace = mountWorkspace();
    await waitFor(() => adminWorkspace.host.textContent?.includes('上传新文档') ?? false);
    expect(buttons('上传新文档', adminWorkspace.host)).toHaveLength(1);
    expect(buttons('关联已有文档', adminWorkspace.host)).toHaveLength(1);
    expect(buttons('添加文档', adminWorkspace.host)).toHaveLength(0);
    act(() => buttons('上传新文档', adminWorkspace.host)[0].click());
    await waitFor(() => adminWorkspace.host.textContent?.includes('上传新文档页面') ?? false);

    const userWorkspace = mountWorkspace(user);
    await waitFor(() => userWorkspace.host.textContent?.includes('目标知识库') ?? false);
    expect(userWorkspace.host.textContent).not.toContain('上传新文档');
    expect(userWorkspace.host.textContent).not.toContain('关联已有文档');
  });

  it('searches, filters, multi-selects, links existing Documents, refreshes, and hides UUID/KB attribution', async () => {
    const workspace = mountWorkspace();
    await waitFor(() => workspace.host.textContent?.includes('关联已有文档') ?? false);
    act(() => buttons('关联已有文档', workspace.host)[0].click());
    await waitFor(() => document.body.textContent?.includes('Review Paper.pdf') ?? false);
    expect(dialog()?.textContent).toContain('文件大小 1.0 MB · 当前版本 V2');
    expect(dialog()?.textContent).toContain('Ordinary');
    expect(dialog()?.textContent).toContain('Confidential');
    expect(dialog()?.textContent).not.toContain('doc-review-uuid');
    expect(dialog()?.textContent).not.toContain('doc-notes-uuid');

    const search = dialog()!.querySelector<HTMLInputElement>('input[placeholder="输入文件名称"]')!;
    act(() => setInput(search, 'Notes'));
    act(() => buttons('搜索', dialog()!)[0].click());
    await waitFor(() => workspace.candidateQuery.mock.calls.some(
      (call) => call[1]?.q === 'Notes',
    ));
    await waitFor(() => !(dialog()?.textContent?.includes('Review Paper.pdf') ?? false));

    act(() => buttons('重置', dialog()!)[0].click());
    await waitFor(() => dialog()?.textContent?.includes('Review Paper.pdf') ?? false);
    const combobox = dialog()!.querySelector<HTMLElement>('[role="combobox"]')!;
    act(() => combobox.dispatchEvent(new MouseEvent('mousedown', { bubbles: true })));
    await waitFor(() => Array.from(document.querySelectorAll('[role="option"]'))
      .some((option) => option.textContent?.trim() === 'Markdown'));
    act(() => {
      const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
        .find((item) => item.textContent?.trim() === 'Markdown');
      option?.click();
    });
    await waitFor(() => workspace.candidateQuery.mock.calls.some(
      (call) => call[1]?.extension === 'md',
    ));
    await waitFor(() => !(dialog()?.textContent?.includes('Review Paper.pdf') ?? false));

    act(() => buttons('重置', dialog()!)[0].click());
    await waitFor(() => dialog()?.textContent?.includes('Review Paper.pdf') ?? false);

    act(() => candidateCheckbox('Review Paper.pdf')?.click());
    act(() => candidateCheckbox('Notes.md')?.click());
    expect(dialog()?.textContent).toContain('已选择 2 项');
    act(() => candidateCheckbox('Notes.md')?.click());
    expect(dialog()?.textContent).toContain('已选择 1 项');
    act(() => candidateCheckbox('Notes.md')?.click());
    act(() => buttons('清空选择', dialog()!)[0].click());
    expect(dialog()?.textContent).toContain('已选择 0 项');
    act(() => candidateCheckbox('Review Paper.pdf')?.click());
    act(() => candidateCheckbox('Notes.md')?.click());

    workspace.link.mockImplementation(async (documentId, kbId) => ({
      document_id: documentId,
      kb_id: kbId,
      state: documentId === 'doc-notes-uuid' ? 'already_linked' : 'linked',
    }));
    const listCallsBefore = workspace.list.mock.calls.length;
    await act(async () => {
      buttons('关联所选文档（2）', dialog()!)[0].click();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => !dialog());
    expect(workspace.link.mock.calls.map((call) => call[0])).toEqual([
      'doc-review-uuid',
      'doc-notes-uuid',
    ]);
    expect(workspace.upload).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain('已关联 1 个已有文档，另有 1 个此前已关联。');
    await waitFor(() => workspace.list.mock.calls.length > listCallsBefore);
  });

  it('preserves only failed selected items and retries them without reposting successful links', async () => {
    const workspace = mountWorkspace();
    await waitFor(() => workspace.host.textContent?.includes('关联已有文档') ?? false);
    act(() => buttons('关联已有文档', workspace.host)[0].click());
    await waitFor(() => dialog()?.textContent?.includes('Review Paper.pdf') ?? false);
    act(() => candidateCheckbox('Review Paper.pdf')?.click());
    act(() => candidateCheckbox('Notes.md')?.click());
    workspace.link
      .mockResolvedValueOnce({
        document_id: 'doc-review-uuid',
        kb_id: 'kb-target',
        state: 'linked',
      })
      .mockRejectedValueOnce(new Error('关联授权已失效。'))
      .mockResolvedValueOnce({
        document_id: 'doc-notes-uuid',
        kb_id: 'kb-target',
        state: 'linked',
      });

    await act(async () => {
      buttons('关联所选文档（2）', dialog()!)[0].click();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => document.body.textContent?.includes('1 个失败并保留选中') ?? false);
    expect(dialog()?.textContent).toContain('已选择 1 项');
    expect(dialog()?.textContent).toContain('关联授权已失效');

    await act(async () => {
      buttons('关联所选文档（1）', dialog()!)[0].click();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => !dialog());
    expect(workspace.link.mock.calls.map((call) => call[0])).toEqual([
      'doc-review-uuid',
      'doc-notes-uuid',
      'doc-notes-uuid',
    ]);
  });
});
