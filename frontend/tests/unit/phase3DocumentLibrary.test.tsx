import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes, useParams } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { documentManagementApi, type DocumentPage } from '../../src/api/documentManagement';
import type { AuthSession } from '../../src/api/users';
import { DocumentLibraryV3 } from '../../src/features/documents/DocumentLibraryV3';
import { AuthProvider, SuperAdminRoute } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const superAdmin: AuthSession = {
  principal_id: 'sa-1',
  employee_id: 'SA000001',
  name: '项目负责人',
  role: 'SUPER_ADMIN',
  can_view_confidential: true,
};

const adminUser: AuthSession = {
  principal_id: 'admin-1',
  employee_id: 'A1001',
  name: '普通管理员',
  role: 'ADMIN',
  can_view_confidential: false,
};

const samplePage: DocumentPage = {
  items: [
    {
      document_id: 'doc-pdf-1',
      name: 'Very-Long-ECG-Monitoring-Wearable-Devices-Comprehensive-Review-Document.pdf',
      extension: 'pdf',
      size_bytes: 1572864,
      confidential: true,
      latest_source_revision: 2,
      updated_at: '2026-12-17T06:00:00Z',
      linked_kb_count: 3,
      upload_state: 'uploaded',
    },
    {
      document_id: 'doc-md-2',
      name: 'architecture-notes.md',
      extension: 'md',
      size_bytes: 2048,
      confidential: false,
      latest_source_revision: 1,
      updated_at: '2026-12-17T07:00:00Z',
      linked_kb_count: 0,
      upload_state: 'uploaded',
    },
  ],
  total: 2,
};

function DetailStub() {
  const { documentId } = useParams();
  return <div data-testid="detail-route">DETAIL:{documentId}</div>;
}

const roots: Root[] = [];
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

async function renderLibrary({
  user = superAdmin,
  entry = '/documents',
  page = samplePage,
  withGuard = false,
}: {
  user?: AuthSession;
  entry?: string;
  page?: DocumentPage;
  withGuard?: boolean;
} = {}) {
  const listSpy = vi.spyOn(documentManagementApi, 'list').mockResolvedValue(page);
  const removeSpy = vi.spyOn(documentManagementApi, 'remove').mockResolvedValue({
    job_id: 'job-1',
    document_id: 'doc-pdf-1',
    state: 'hiding',
  });
  const replaceSpy = vi.spyOn(documentManagementApi, 'replace').mockResolvedValue({
    document_id: 'doc-pdf-1',
    source_version_id: 'sv-3',
    target_stage: 'UPLOAD',
    upload_state: 'uploaded',
    upload_status: '原始文件已上传，等待后续处理',
  });

  const host = document.createElement('div');
  document.body.appendChild(host);
  hosts.push(host);
  const root = createRoot(host);
  roots.push(root);
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

  const element = withGuard
    ? <SuperAdminRoute><DocumentLibraryV3 /></SuperAdminRoute>
    : <DocumentLibraryV3 />;

  await act(async () => {
    root.render(
      <QueryClientProvider client={queryClient}>
        <AuthProvider user={user}>
          <MemoryRouter initialEntries={[entry]}>
            <Routes>
              <Route path="/" element={<div data-testid="home-route">HOME</div>} />
              <Route path="/documents" element={element} />
              <Route path="/documents/:documentId" element={<DetailStub />} />
            </Routes>
          </MemoryRouter>
        </AuthProvider>
      </QueryClientProvider>,
    );
  });

  return { host, listSpy, removeSpy, replaceSpy };
}

describe('Phase 3 Global Document Library UI refinement', () => {
  it('previews explicit page and all-match IDs with filters, then submits only eligible IDs once', async () => {
    const first = { ...samplePage.items[0], display_title: '监测设备研究', name: '106be099ab22356.pdf' };
    const batch = vi.spyOn(documentManagementApi, 'generateAiInfo').mockImplementation(async body => ({
      total: body.document_ids.length, eligible: 1, skipped: body.document_ids.length - 1,
      items: body.document_ids.map(document_id => ({
        document_id, reason: document_id === first.document_id ? null : 'PROTECTED', job_id: body.dry_run ? null : 'job',
      })),
    }));
    const { host, listSpy } = await renderLibrary({
      entry: '/documents?q=report&linkage=unlinked&confidential=true', page: { items: [first], total: 2 },
    });
    await waitFor(() => host.textContent?.includes(first.display_title) === true);
    const card = host.querySelector('[data-testid="document-card-doc-pdf-1"]')!;
    expect(card.textContent).toContain(first.name);
    const button = (label: string) => [...document.querySelectorAll('button')].find(b => b.textContent === label)!;
    expect(button('生成 AI 信息').disabled).toBe(true);
    act(() => host.querySelector<HTMLInputElement>('[aria-label="选择文档 监测设备研究"]')!.click());
    expect(host.querySelector('[data-testid="detail-route"]')).toBeNull();
    act(() => button('生成 AI 信息').click());
    await waitFor(() => document.body.textContent?.includes('预计调用模型 1 份') === true);
    expect(batch.mock.calls[0][0]).toMatchObject({ document_ids: ['doc-pdf-1'], mode: 'missing', dry_run: true });
    listSpy.mockResolvedValueOnce({ ...samplePage, items: [first, samplePage.items[1]] });
    act(() => document.querySelector<HTMLInputElement>('input[type=radio][value=all]')!.click());
    await waitFor(() => document.body.textContent?.includes('全部字段已人工保护') === true);
    expect(listSpy.mock.calls.at(-1)?.[0]).toEqual({
      q: 'report', linkage: 'unlinked', confidential: true, offset: 0, limit: 100,
    });
    expect(batch.mock.calls[1][0].document_ids).toEqual(['doc-pdf-1', 'doc-md-2']);
    expect(batch.mock.calls.every(([body]) => body.dry_run)).toBe(true);
    expect(document.body.textContent).toContain('跳过 1 份');
    act(() => { button('确认生成').click(); button('确认生成').click(); });
    await waitFor(() => document.body.textContent?.includes('已提交 1 份') === true);
    expect(batch.mock.calls.filter(([body]) => !body.dry_run).map(([body]) => body)).toEqual([
      { mode: 'missing', document_ids: ['doc-pdf-1'], dry_run: false },
    ]);
  });

  it('blocks submission on a repeated fill with zero eligible documents, and previews regeneration separately', async () => {
    const batch = vi.spyOn(documentManagementApi, 'generateAiInfo').mockImplementation(async body => ({
      total: 2, eligible: 0, skipped: 2, items: body.document_ids.map(document_id => ({
        document_id, reason: body.mode === 'missing' ? 'COMPLETE' : 'RESTRICTED', job_id: null,
      })),
    }));
    const { host } = await renderLibrary();
    await waitFor(() => !!host.querySelector('input[type=checkbox]'));
    act(() => host.querySelector<HTMLInputElement>('input[type=checkbox]')!.click());
    const button = (label: string) => [...document.querySelectorAll('button')].find(b => b.textContent === label)!;
    act(() => button('生成 AI 信息').click());
    await waitFor(() => document.body.textContent?.includes('已有完整信息') === true);
    expect(button('确认生成').disabled).toBe(true);
    act(() => document.querySelector<HTMLInputElement>('input[type=radio][value=regenerate]')!.click());
    await waitFor(() => document.body.textContent?.includes('禁止外发') === true);
    expect(button('确认生成').disabled).toBe(true);
    act(() => button('取消').click());
    expect(batch.mock.calls.map(([body]) => [body.mode, body.dry_run])).toEqual([['missing', true], ['regenerate', true]]);
  });

  it('renders unified search bar without standalone lookup button and supports search + filters + clear', async () => {
    const { host, listSpy } = await renderLibrary();
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-card-doc-pdf-1"]')));

    const toolbar = host.querySelector<HTMLElement>('[data-testid="document-library-toolbar"]')!;
    const buttons = Array.from(toolbar.querySelectorAll('button')).map((b) => b.textContent?.trim());
    expect(buttons).not.toContain('查找');
    expect(buttons).not.toContain('仅 0 KB 文档');
    expect(buttons).not.toContain('仅 Confidential');
    expect(buttons).not.toContain('仅 Ordinary');

    const input = host.querySelector<HTMLInputElement>('input[aria-label="搜索文档名称"]')!;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
    act(() => {
      setter?.call(input, 'architecture');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
    act(() => {
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    });
    await waitFor(() => listSpy.mock.calls.some((c) => c[0]?.q === 'architecture'));

    // Select KB linkage = unlinked
    const linkageSelect = host.querySelector<HTMLElement>('[aria-labelledby="kb-linkage-filter-label"]')!;
    act(() => {
      linkageSelect.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await waitFor(() => document.body.textContent?.includes('未关联知识库') ?? false);
    const unlinkedOption = Array.from(document.body.querySelectorAll<HTMLElement>('[role="option"]'))
      .find((el) => el.textContent?.includes('未关联知识库'))!;
    act(() => unlinkedOption.click());
    await waitFor(() => listSpy.mock.calls.some((c) => c[0]?.linkage === 'unlinked'));

    // Select confidentiality = true (Confidential)
    const confSelect = host.querySelector<HTMLElement>('[aria-labelledby="doc-confidential-filter-label"]')!;
    act(() => {
      confSelect.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await waitFor(() => Boolean(document.querySelector('[role="option"][data-value="true"]')));
    const confOption = Array.from(document.body.querySelectorAll<HTMLElement>('[role="option"]'))
      .find((el) => el.textContent?.trim() === '保密')!;
    act(() => confOption.click());
    await waitFor(() => listSpy.mock.calls.some((c) =>
      c[0]?.q === 'architecture' && c[0]?.linkage === 'unlinked' && c[0]?.confidential === true));
    act(() => toolbar.querySelector<HTMLButtonElement>('[aria-label="清空筛选"]')!.click());
    await waitFor(() => input.value === '' && !toolbar.textContent?.includes('未关联知识库'));
    expect(listSpy.mock.calls.at(-1)?.[0]).toMatchObject({
      offset: 0, q: undefined, linkage: undefined, confidential: undefined,
    });
  });

  it('shows document counts and PDF/MD icons, omits unsupported stages, and isolates action clicks from navigation', async () => {
    const { host, removeSpy, replaceSpy } = await renderLibrary();
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-card-doc-pdf-1"]')));

    const pdfCard = host.querySelector<HTMLElement>('[data-testid="document-card-doc-pdf-1"]')!;
    const mdCard = host.querySelector<HTMLElement>('[data-testid="document-card-doc-md-2"]')!;

    expect(pdfCard.querySelector('[data-testid="file-icon-pdf"]')).toBeTruthy();
    expect(mdCard.querySelector('[data-testid="file-icon-md"]')).toBeTruthy();
    expect(pdfCard.textContent).toContain('1.5 MB');
    expect(pdfCard.querySelector('[aria-label="保密文档"]')).toBeTruthy();
    expect(pdfCard.textContent).toContain('知识库 3 个');
    expect(mdCard.textContent).toContain('未关联知识库');
    expect(pdfCard.textContent).toMatch(/更新于 \d{4}-\d{2}-\d{2} \d{2}:\d{2}/);
    expect(pdfCard.textContent).not.toContain('上传于');
    expect(mdCard.querySelector('[aria-label="保密文档"]')).toBeNull();
    expect(pdfCard.textContent).not.toContain('Ordinary');
    expect(pdfCard.textContent).not.toContain('关联 3 个 KB');
    expect(pdfCard.textContent).not.toContain('0 KB 文档');
    expect(pdfCard.textContent).not.toContain('原始文件已上传');
    expect(pdfCard.textContent).not.toContain('UPLOAD');
    expect(pdfCard.textContent).not.toContain('详情与关联');

    // Tooltip on long filename
    const titleNode = Array.from(pdfCard.querySelectorAll('p')).find((p) =>
      p.textContent?.includes('Very-Long-ECG'))!;
    act(() => {
      titleNode.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
    });
    await waitFor(() => Array.from(document.body.querySelectorAll('[role="tooltip"]'))
      .some((t) => t.textContent?.includes('Very-Long-ECG')));

    const openAction = async (name: string) => {
      act(() => pdfCard.parentElement!.querySelector<HTMLButtonElement>('button[aria-label^="更多操作"]')!.click());
      const item = () => Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]'))
        .find(node => node.textContent?.trim() === name);
      await waitFor(() => Boolean(item()));
      act(() => item()!.click());
    };
    await openAction('替换原始文件');
    expect(host.querySelector('[data-testid="detail-route"]')).toBeNull();
    const fileInput = host.querySelector<HTMLInputElement>('input[type="file"]')!;
    const newFile = new File(['%PDF-1.4\nnew\n%%EOF'], 'new.pdf', { type: 'application/pdf' });
    Object.defineProperty(fileInput, 'files', { value: [newFile], configurable: true });
    act(() => fileInput.dispatchEvent(new Event('change', { bubbles: true })));
    await waitFor(() => replaceSpy.mock.calls.length === 1);

    await openAction('删除文档');
    await waitFor(() => document.body.textContent?.includes('全局删除文档？') ?? false);
    expect(host.querySelector('[data-testid="detail-route"]')).toBeNull();
    const confirmDelete = Array.from(document.body.querySelectorAll<HTMLButtonElement>('button'))
      .find((b) => b.textContent?.includes('确认删除'))!;
    act(() => confirmDelete.click());
    await waitFor(() => removeSpy.mock.calls.length === 1);

    // Clicking card body navigates to detail route
    act(() => mdCard.click());
    await waitFor(() => host.querySelector('[data-testid="detail-route"]')?.textContent === 'DETAIL:doc-md-2');
  });

  it('does not turn missing counts into zero or load details for cards', async () => {
    const detail = vi.spyOn(documentManagementApi, 'get');
    const { host, listSpy } = await renderLibrary({
      entry: '/documents?page=2',
      page: { items: [{ ...samplePage.items[0], linked_kb_count: null }], total: 13 },
    });
    await waitFor(() => Boolean(host.querySelector('[data-testid="document-card-doc-pdf-1"]')));
    expect(listSpy.mock.calls[0][0]?.offset).toBe(12);
    expect(host.querySelector('[data-testid="document-card-doc-pdf-1"]')?.textContent).not.toContain('知识库');
    expect(detail).not.toHaveBeenCalled();
  });

  it.each([['/documents', '暂无文档'], ['/documents?q=none', '没有匹配的文档']])(
    'shows the correct empty state for %s', async (entry, message) => {
      const { host } = await renderLibrary({ entry, page: { items: [], total: 0 } });
      await waitFor(() => Boolean(host.textContent?.includes(message)));
    },
  );

  it('blocks ADMIN from accessing global document library', async () => {
    const { host, listSpy } = await renderLibrary({ user: adminUser, withGuard: true });
    await waitFor(() => !host.textContent?.includes('全局文件管理'));
    expect(listSpy).not.toHaveBeenCalled();
  });
});
