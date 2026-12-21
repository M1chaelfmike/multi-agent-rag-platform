import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { KnowledgeLibrary, KnowledgeMember, KnowledgeMemberOption } from '../../src/api/v5Knowledge';
import type { AuthSession } from '../../src/api/users';
import { KnowledgeBaseWorkspace } from '../../src/features/knowledge-bases/KnowledgeBaseWorkspace';
import { AuthProvider } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const owner: AuthSession = {
  principal_id: 'owner-1',
  employee_id: 'E1001',
  name: '张三',
  role: 'USER',
};

const admin: AuthSession = {
  principal_id: 'admin-1',
  employee_id: 'A1001',
  name: '管理员',
  role: 'ADMIN',
};

const superAdmin: AuthSession = {
  principal_id: 'sa-1',
  employee_id: 'SA000001',
  name: '超级管理员',
  role: 'SUPER_ADMIN',
  can_view_confidential: true,
};

const library = (overrides: Partial<KnowledgeLibrary> = {}): KnowledgeLibrary => ({
  kb_id: 'kb-1',
  owner_id: 'owner-1',
  name: '研发知识库',
  slug: '研发知识库',
  description: '私有知识库',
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

const li: KnowledgeMember = {
  grantee_id: '11111111-1111-4111-8111-111111111111',
  employee_id: 'E2001',
  name: '李四',
  role: 'USER',
  status: 'ACTIVE',
  actions: ['view'],
  system_managed: false,
};

const candidate = (overrides: Partial<KnowledgeMemberOption> = {}): KnowledgeMemberOption => ({
  user_id: '22222222-2222-4222-8222-222222222222',
  employee_id: 'E2002',
  name: '王五',
  role: 'USER',
  ...overrides,
});

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });

async function waitFor(check: () => boolean, rounds = 120) {
  for (let index = 0; index < rounds; index += 1) {
    if (check()) return;
    await flush();
  }
  throw new Error('condition was not reached');
}

function buttons(text: string, root: ParentNode = document.body) {
  return Array.from(root.querySelectorAll('button')).filter(
    (button) => button.textContent?.trim() === text,
  ) as HTMLButtonElement[];
}

describe('V5 private knowledge-base members', () => {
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

  async function renderWorkspace(user: AuthSession = owner) {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
    });
    await act(async () => {
      root.render(<QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/knowledge-bases/kb-1']}>
          <AuthProvider user={user}>
            <Routes>
              <Route path="/knowledge-bases/:kbId" element={<KnowledgeBaseWorkspace />} />
            </Routes>
          </AuthProvider>
        </MemoryRouter>
      </QueryClientProvider>);
    });
  }

  it('shows read-only private members to USER with backend identity and roles', async () => {
    const members: KnowledgeMember[] = [
      li,
      { ...li, grantee_id: '33333333-3333-4333-8333-333333333333', employee_id: 'E2003', name: '赵六', status: 'DISABLED' },
      {
        ...li,
        grantee_id: '55555555-5555-4555-8555-555555555555',
        employee_id: 'SA000001',
        name: '超级管理员账号',
        role: 'SUPER_ADMIN',
        system_managed: true,
      },
    ];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') return json({ items: [], total: 0 });
      if (url.pathname === '/api/v1/knowledge/kb-1/members') return json(members);
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace();
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    const tabs = Array.from(container.querySelectorAll('[role="tab"]')).map(
      (tab) => tab.textContent?.trim(),
    );
    expect(tabs).toEqual(['文档', '成员']);

    const membersTab = Array.from(container.querySelectorAll<HTMLElement>('[role="tab"]')).find(
      (tab) => tab.textContent?.trim() === '成员',
    )!;
    await act(async () => membersTab.click());
    await waitFor(() => container.textContent?.includes('李四') ?? false);
    const rows = Array.from(container.querySelectorAll<HTMLElement>('.kb-member-row'));
    const active = rows.find((row) => row.textContent?.includes('李四'))!;
    expect(active.textContent).toContain('工号 E2001');
    expect(active.textContent).toContain('普通用户');
    expect(active.querySelector('[data-role="USER"]')).not.toBeNull();
    expect(active.querySelector('[aria-label="移除成员 李四"]')).toBeNull();
    expect(rows.find((row) => row.textContent?.includes('赵六'))?.textContent).not.toContain('停用');
    expect(rows.find((row) => row.textContent?.includes('超级管理员账号'))?.querySelector(
      '[data-role="SUPER_ADMIN"]',
    )?.textContent).toContain('系统管理员');
    expect(container.textContent).not.toContain('成员状态');
    expect(container.textContent).not.toContain('启用');
    expect(container.textContent).not.toContain('停用');
    expect(buttons('加入成员')).toHaveLength(0);
    expect(container.textContent).not.toContain(li.grantee_id);
  });

  it('renders no member tab or member actions for a public KB', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/kb-1') {
        return json(library({ visibility: 'public', confidential: true, confidentiality: true }));
      }
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') return json({ items: [], total: 0 });
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace();
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    expect(Array.from(container.querySelectorAll('[role="tab"]')).map(
      (tab) => tab.textContent?.trim(),
    )).toEqual([]);
    expect(buttons('加入成员')).toHaveLength(0);
  });

  it('lets an effective ADMIN member manage USERs while protecting ADMIN and SUPER_ADMIN', async () => {
    const members: KnowledgeMember[] = [
      li,
      {
        ...li,
        grantee_id: '66666666-6666-4666-8666-666666666666',
        employee_id: 'A2002',
        name: '其他管理员',
        role: 'ADMIN',
      },
      {
        ...li,
        grantee_id: '55555555-5555-4555-8555-555555555555',
        employee_id: 'SA000001',
        name: '系统管理员',
        role: 'SUPER_ADMIN',
        system_managed: true,
      },
    ];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/v1/knowledge/kb-1') return json(library());
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') return json({ items: [], total: 0 });
      if (url.pathname === '/api/v1/knowledge/kb-1/members') return json(members);
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace(admin);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    expect(Array.from(container.querySelectorAll('[role="tab"]')).map(
      (tab) => tab.textContent?.trim(),
    )).toEqual(['文档', '成员']);
    expect(container.querySelector('[aria-label="知识库更多操作"]')).not.toBeNull();
    const membersTab = Array.from(container.querySelectorAll<HTMLElement>('[role="tab"]')).find(
      (tab) => tab.textContent?.trim() === '成员',
    )!;
    await act(async () => membersTab.click());
    await waitFor(() => container.textContent?.includes('其他管理员') ?? false);
    expect(container.querySelector('[aria-label="知识库更多操作"]')).not.toBeNull();
    expect(buttons('加入成员')).toHaveLength(1);
    expect(container.querySelector('[aria-label="移除成员 李四"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="移除成员 其他管理员"]')).toBeNull();
    expect(container.querySelector('[aria-label="移除成员 系统管理员"]')).toBeNull();
    await act(async () => {
      (container.querySelector('[aria-label="知识库更多操作"]') as HTMLElement).click();
    });
    await waitFor(() => Array.from(document.body.querySelectorAll<HTMLElement>('[role="menuitem"]'))
      .some((item) => item.textContent?.trim() === '删除知识库'));
    expect(Array.from(document.body.querySelectorAll<HTMLElement>('[role="menuitem"]'))
      .some((item) => item.textContent?.trim() === '编辑知识库')).toBe(true);
  });

  it('lets SUPER_ADMIN remove ADMIN and USER while protecting its own system membership', async () => {
    let current = library();
    let members: KnowledgeMember[] = [
      li,
      {
        ...li,
        grantee_id: '66666666-6666-4666-8666-666666666666',
        employee_id: 'A2002',
        name: '其他管理员',
        role: 'ADMIN',
      },
      {
        ...li,
        grantee_id: superAdmin.principal_id,
        employee_id: superAdmin.employee_id,
        name: superAdmin.name,
        role: 'SUPER_ADMIN',
        system_managed: true,
      },
    ];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      if (url.pathname === '/api/v1/knowledge/kb-1' && method === 'GET') return json(current);
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') return json({ items: [], total: 0 });
      if (url.pathname === '/api/v1/knowledge/kb-1/members' && method === 'GET') return json(members);
      if (url.pathname.endsWith('/66666666-6666-4666-8666-666666666666') && method === 'PUT') {
        current = { ...current, rev: current.rev + 1 };
        members = members.filter((member) => member.grantee_id !== '66666666-6666-4666-8666-666666666666');
        return json(current);
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace(superAdmin);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    const membersTab = Array.from(container.querySelectorAll<HTMLElement>('[role="tab"]')).find(
      (tab) => tab.textContent?.trim() === '成员',
    )!;
    await act(async () => membersTab.click());
    await waitFor(() => container.textContent?.includes('其他管理员') ?? false);
    expect(container.querySelector('[aria-label="移除成员 李四"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="移除成员 其他管理员"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="移除成员 超级管理员"]')).toBeNull();
    const roleChips = Array.from(container.querySelectorAll<HTMLElement>('[data-role]'));
    expect(roleChips.find((chip) => chip.dataset.role === 'SUPER_ADMIN')).not.toBeUndefined();
    expect(roleChips.find((chip) => chip.dataset.role === 'ADMIN')).not.toBeUndefined();
    expect(roleChips.find((chip) => chip.dataset.role === 'USER')).not.toBeUndefined();
    await act(async () => {
      (container.querySelector('[aria-label="移除成员 其他管理员"]') as HTMLElement).click();
    });
    await waitFor(() => document.body.textContent?.includes('确认删除「其他管理员」？') ?? false);
    await act(async () => buttons('确认删除')[0].click());
    await waitFor(() => document.body.textContent?.includes('已移除成员「其他管理员」') ?? false);
    expect(Array.from(document.body.querySelectorAll('button')).some(
      (button) => button.textContent?.trim() === '撤销',
    )).toBe(true);
  });

  it('batch-adds members, anchors removal confirmation, and restores a USER through real Undo', async () => {
    let current = library();
    let members: KnowledgeMember[] = [li];
    let finishUndo: (() => void) | null = null;
    const options: KnowledgeMemberOption[] = [
      candidate(),
      candidate({ user_id: '44444444-4444-4444-8444-444444444444', employee_id: 'E2004', name: '钱七' }),
      candidate({ user_id: '77777777-7777-4777-8777-777777777777', employee_id: 'E2005', name: '孙八' }),
    ];
    const calls: Array<{ path: string; method: string; body?: unknown; q: string | null }> = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
      calls.push({ path: url.pathname, method, body, q: url.searchParams.get('q') });
      if (url.pathname === '/api/v1/knowledge/kb-1' && method === 'GET') return json(current);
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') return json({ items: [], total: 0 });
      if (url.pathname === '/api/v1/knowledge/kb-1/members' && method === 'GET') return json(members);
      if (url.pathname === '/api/v1/knowledge/kb-1/member-options') {
        const q = (url.searchParams.get('q') ?? '').toLowerCase();
        return json({
          items: options.filter((item) => (
            !q || item.name.toLowerCase().includes(q) || item.employee_id.toLowerCase().includes(q)
          )),
        });
      }
      if (url.pathname === '/api/v1/knowledge/kb-1/members/batch' && method === 'POST') {
        current = { ...current, rev: body.rev + 1 };
        for (const userId of body.user_ids as string[]) {
          const selected = options.find((item) => item.user_id === userId)!;
          members = [
            ...members.filter((item) => item.grantee_id !== userId),
            {
              grantee_id: userId,
              employee_id: selected.employee_id,
              name: selected.name,
              role: selected.role,
              status: 'ACTIVE',
              actions: ['view', 'add'],
              system_managed: false,
            },
          ];
        }
        return json(current);
      }
      if (url.pathname.startsWith('/api/v1/knowledge/kb-1/members/') && method === 'PUT') {
        const userId = url.pathname.split('/').pop()!;
        current = { ...current, rev: body.rev + 1 };
        members = members.filter((item) => item.grantee_id !== userId);
        return json(current);
      }
      if (url.pathname.endsWith('/undo') && method === 'POST') {
        const userId = url.pathname.split('/').slice(-2)[0];
        const selected = options.find((item) => item.user_id === userId)!;
        await new Promise<void>((resolve) => {
          finishUndo = resolve;
        });
        current = { ...current, rev: body.rev + 1 };
        members = [
          ...members.filter((item) => item.grantee_id !== userId),
          {
            grantee_id: userId,
            employee_id: selected.employee_id,
            name: selected.name,
            role: selected.role,
            status: 'ACTIVE',
            actions: ['view', 'add'],
            system_managed: false,
          },
        ];
        return json(current);
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));

    await renderWorkspace(admin);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    const membersTab = Array.from(container.querySelectorAll<HTMLElement>('[role="tab"]')).find(
      (tab) => tab.textContent?.trim() === '成员',
    )!;
    await act(async () => membersTab.click());
    await waitFor(() => container.textContent?.includes('李四') ?? false);
    await act(async () => buttons('加入成员')[0].click());
    await waitFor(() => Boolean(document.querySelector('[role="dialog"]')));
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    await waitFor(() => dialog.textContent?.includes('王五') ?? false);
    expect(dialog.textContent).not.toContain('李四');
    expect(dialog.textContent).toContain('普通用户');
    const choices = Array.from(dialog.querySelectorAll<HTMLElement>('[role="checkbox"]'));
    expect(choices).toHaveLength(3);
    for (const choice of choices) {
      await act(async () => choice.click());
    }
    expect(dialog.textContent).toContain('已选择 3 人');
    await act(async () => buttons('加入成员 (3)', dialog)[0].click());
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path.endsWith('/batch')));
    const addedCall = calls.find((call) => call.path.endsWith('/batch'))!;
    expect(addedCall.body).toEqual({
      rev: 3,
      user_ids: options.map((option) => option.user_id),
    });
    await waitFor(() => !document.querySelector('[role="dialog"]'));
    await waitFor(() => Boolean(container.querySelector('[aria-label="移除成员 王五"]')));

    const removeButton = container.querySelector('[aria-label="移除成员 王五"]') as HTMLElement;
    await act(async () => removeButton.click());
    await waitFor(() => document.body.textContent?.includes('确认删除「王五」？') ?? false);
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(document.body.textContent).not.toContain('不删除用户账户、知识库或文档');
    await act(async () => buttons('确认删除')[0].click());
    await waitFor(() => calls.some((call) => call.method === 'PUT'));
    const removedCall = calls.find((call) => call.method === 'PUT')!;
    expect(removedCall.body).toEqual({ rev: 4, actions: [] });
    await waitFor(() => !container.querySelector('[aria-label="移除成员 王五"]'));
    await waitFor(() => document.body.textContent?.includes('已移除成员「王五」') ?? false);
    const toast = document.querySelector<HTMLElement>('.MuiSnackbar-anchorOriginTopCenter');
    expect(toast).not.toBeNull();
    const undo = Array.from(toast!.querySelectorAll<HTMLButtonElement>('button')).find(
      (button) => button.textContent?.trim() === '撤销',
    )!;
    await act(async () => undo.click());
    await waitFor(() => calls.some((call) => call.path.endsWith('/undo')));
    await waitFor(() => finishUndo !== null);
    const undoCall = calls.find((call) => call.path.endsWith('/undo'))!;
    expect(undoCall.path).toBe(`/api/v1/knowledge/kb-1/members/${candidate().user_id}/undo`);
    expect(undoCall.body).toEqual({ rev: 5 });
    expect(document.body.textContent).not.toContain('已移除成员「王五」');
    await act(async () => finishUndo!());
    await waitFor(() => Boolean(container.querySelector('[aria-label="移除成员 王五"]')));
    await waitFor(() => document.body.textContent?.includes('已恢复成员「王五」') ?? false);
  });

  it('shows a top error Toast and keeps the member removed when Undo is rejected', async () => {
    let current = library();
    let members: KnowledgeMember[] = [li];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const method = init?.method ?? 'GET';
      if (url.pathname === '/api/v1/knowledge/kb-1' && method === 'GET') return json(current);
      if (url.pathname === '/api/v1/knowledge/kb-1/documents') return json({ items: [], total: 0 });
      if (url.pathname === '/api/v1/knowledge/kb-1/members' && method === 'GET') return json(members);
      if (url.pathname.endsWith(`/${li.grantee_id}`) && method === 'PUT') {
        current = { ...current, rev: current.rev + 1 };
        members = [];
        return json(current);
      }
      if (url.pathname.endsWith('/undo') && method === 'POST') {
        return json({ detail: 'FORBIDDEN' }, 403);
      }
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    await renderWorkspace(admin);
    await waitFor(() => container.textContent?.includes('研发知识库') ?? false);
    const membersTab = Array.from(container.querySelectorAll<HTMLElement>('[role="tab"]')).find(
      (tab) => tab.textContent?.trim() === '成员',
    )!;
    await act(async () => membersTab.click());
    await waitFor(() => container.textContent?.includes('李四') ?? false);
    await act(async () => (
      container.querySelector('[aria-label="移除成员 李四"]') as HTMLElement
    ).click());
    await waitFor(() => document.body.textContent?.includes('确认删除「李四」？') ?? false);
    await act(async () => buttons('确认删除')[0].click());
    await waitFor(() => document.body.textContent?.includes('已移除成员「李四」') ?? false);
    const undo = Array.from(document.body.querySelectorAll<HTMLButtonElement>('button')).find(
      (button) => button.textContent?.trim() === '撤销',
    )!;
    await act(async () => undo.click());
    await waitFor(() => document.body.textContent?.includes('没有权限执行此操作') ?? false);
    expect(document.querySelector('.MuiSnackbar-anchorOriginTopCenter')).not.toBeNull();
    expect(container.querySelector('[aria-label="移除成员 李四"]')).toBeNull();
  });
});
