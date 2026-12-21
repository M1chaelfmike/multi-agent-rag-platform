import { act, type ComponentType, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { createMemoryRouter, MemoryRouter, Route, RouterProvider, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AuthSession } from '../../src/api/users';
import { documentManagementApi } from '../../src/api/documentManagement';
import { taskCenterApi } from '../../src/api/taskCenter';
import { chunking } from '../../src/api/chunking';
import { processingRunsApi } from '../../src/api/processingRuns';
import { StudioLayout } from '../../src/layouts/StudioLayout';
import { workspaceRoutes } from '../../src/routes';
import { AuthProvider } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const superAdmin: AuthSession = {
  principal_id: 'sa-1',
  employee_id: 'SA000001',
  name: '超级管理员',
  role: 'SUPER_ADMIN',
  can_view_confidential: true,
};
const admin: AuthSession = {
  principal_id: 'admin-1',
  employee_id: 'A1001',
  name: '管理员',
  role: 'ADMIN',
  can_view_confidential: false,
};
const user: AuthSession = {
  principal_id: 'user-1',
  employee_id: 'U1001',
  name: '普通用户',
  role: 'USER',
  can_view_confidential: false,
};

const roots: Root[] = [];
const hosts: HTMLDivElement[] = [];

beforeEach(() => {
  const values = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
    removeItem: (key: string) => values.delete(key),
    clear: () => values.clear(),
  });
});

afterEach(() => {
  for (const root of roots.splice(0)) act(() => root.unmount());
  for (const host of hosts.splice(0)) host.remove();
  document.body.replaceChildren();
  localStorage.clear();
  vi.unstubAllGlobals();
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

function mount(node: ReactNode, currentUser: AuthSession) {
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
        <QueryClientProvider client={client}>{node}</QueryClientProvider>
      </AuthProvider>,
    );
  });
  return host;
}

function renderLayout(currentUser: AuthSession) {
  const router = createMemoryRouter([
    {
      path: '/',
      element: <StudioLayout />,
      children: [
        { index: true, element: <div>工作台首页</div> },
        { path: '*', element: <div>工作区页面</div> },
      ],
    },
  ], { initialEntries: ['/'] });
  return mount(
    <RouterProvider router={router} />,
    currentUser,
  );
}

function renderRoute(
  Component: ComponentType<Record<string, never>>,
  path: string,
  currentUser: AuthSession,
) {
  return mount(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path={path} element={<Component />} />
        <Route path="/" element={<div>返回首页</div>} />
        <Route path="/knowledge-bases" element={<div>知识库入口</div>} />
      </Routes>
    </MemoryRouter>,
    currentUser,
  );
}

async function lazyComponents() {
  interface LoadableRoute {
    path?: string;
    index?: boolean;
    children?: LoadableRoute[];
    lazy?: () => Promise<{ Component: ComponentType<Record<string, never>> }>;
  }
  const routes = workspaceRoutes.children as unknown as LoadableRoute[];
  const documents = routes.find((route) => route.path === 'documents')!;
  const documentsIndex = documents.children!.find((route) => route.index)!;
  const upload = documents.children!.find((route) => route.path === 'upload')!;
  const tasks = routes.find((route) => route.path === 'tasks')!;
  return {
    DocumentLibraryRoute: (await documentsIndex.lazy!()).Component,
    UploadRoute: (await upload.lazy!()).Component,
    TasksRoute: (await tasks.lazy!()).Component,
  };
}

describe('Phase 3 role-based navigation and route access', () => {
  it('shows the correct document, upload, and task-center links per role', async () => {
    localStorage.setItem('studio.open-groups', JSON.stringify(['documents', 'models', 'settings']));

    const adminHost = renderLayout(admin);
    await waitFor(() => adminHost.textContent?.includes('工作台首页') ?? false);
    const adminLinks = Array.from(adminHost.querySelectorAll<HTMLAnchorElement>('a'));
    expect(adminLinks.some((link) => link.getAttribute('href') === '/documents/upload')).toBe(true);
    expect(adminLinks.some((link) => link.getAttribute('href') === '/tasks')).toBe(true);
    expect(adminLinks.some((link) => link.getAttribute('href') === '/documents')).toBe(false);
    expect(adminHost.querySelector('[aria-label="模型"]')).toBeNull();
    expect(adminHost.querySelector('[aria-label="系统设置"]')).toBeNull();
    expect(adminHost.querySelector('[aria-label="用户管理"]')).not.toBeNull();

    const superHost = renderLayout(superAdmin);
    await waitFor(() => superHost.textContent?.includes('工作台首页') ?? false);
    const superLinks = Array.from(superHost.querySelectorAll<HTMLAnchorElement>('a'));
    expect(superLinks.some((link) => link.getAttribute('href') === '/documents')).toBe(true);
    expect(superLinks.some((link) => link.getAttribute('href') === '/documents/upload')).toBe(true);
    expect(superLinks.some((link) => link.getAttribute('href') === '/tasks')).toBe(true);

    const userHost = renderLayout(user);
    await waitFor(() => userHost.textContent?.includes('工作台首页') ?? false);
    const userLinks = Array.from(userHost.querySelectorAll<HTMLAnchorElement>('a'));
    expect(userLinks.some((link) => link.getAttribute('href') === '/documents')).toBe(false);
    expect(userLinks.some((link) => link.getAttribute('href') === '/documents/upload')).toBe(false);
    expect(userLinks.some((link) => link.getAttribute('href') === '/tasks')).toBe(false);
    expect(userLinks.some((link) => link.getAttribute('href') === '/users')).toBe(false);
  });

  it('keeps global document management SUPER_ADMIN-only while allowing ADMIN upload without kb query', async () => {
    const { DocumentLibraryRoute, UploadRoute } = await lazyComponents();
    const list = vi.spyOn(documentManagementApi, 'list');
    const blockedAdmin = renderRoute(DocumentLibraryRoute, '/documents', admin);
    await waitFor(() => blockedAdmin.textContent?.includes('返回首页') ?? false);
    expect(list).not.toHaveBeenCalled();

    const blockedUser = renderRoute(DocumentLibraryRoute, '/documents', user);
    await waitFor(() => blockedUser.textContent?.includes('返回首页') ?? false);
    expect(list).not.toHaveBeenCalled();

    list.mockResolvedValue({ items: [], total: 0 });
    const globalSuperAdmin = renderRoute(DocumentLibraryRoute, '/documents', superAdmin);
    await waitFor(() => globalSuperAdmin.textContent?.includes('全局文件管理') ?? false);
    expect(list).toHaveBeenCalledTimes(1);

    vi.spyOn(documentManagementApi, 'uploadOptions').mockResolvedValue({
      knowledge_bases: [
        { kb_id: 'kb-1', name: '管理库', visibility: 'private', confidential: false },
      ],
      can_confidential: false,
      maximum_open_stage: 'UPLOAD',
      stages: ['UPLOAD', 'MARKDOWN', 'CHUNK', 'EMBEDDING', 'MILVUS', 'PUBLISHED'],
    });
    const adminUpload = renderRoute(UploadRoute, '/documents/upload', admin);
    await waitFor(() => adminUpload.textContent?.includes('选择原始文件') ?? false);
    expect(documentManagementApi.uploadOptions).toHaveBeenCalledTimes(1);
    await waitFor(() => Boolean(adminUpload.querySelector('[data-testid="kb-card-管理库"]')));
    expect(adminUpload.textContent).not.toContain('kb-1');

    const userUpload = renderRoute(UploadRoute, '/documents/upload', user);
    await waitFor(() => userUpload.textContent?.includes('返回首页') ?? false);
    expect(userUpload.textContent).not.toContain('选择原始文件');
  });

  it('uses scoped V5 chains and denies USER without legacy requests', async () => {
    const { TasksRoute } = await lazyComponents();
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('unexpected legacy task fetch'));
    const chains = vi.spyOn(taskCenterApi, 'listChains').mockRejectedValue(new Error('任务范围无权访问'));
    const candidates = vi.spyOn(chunking, 'candidates').mockResolvedValue([]);
    const adminHost = renderRoute(TasksRoute, '/tasks', admin);
    await waitFor(() => adminHost.textContent?.includes('任务范围无权访问') ?? false);
    expect(chains).toHaveBeenCalledTimes(1);
    candidates.mockClear();
    expect(fetchSpy).not.toHaveBeenCalled();

    const userHost = renderRoute(TasksRoute, '/tasks', user);
    await waitFor(() => userHost.textContent?.includes('返回首页') ?? false);
    expect(userHost.textContent).not.toContain('任务中心');
    expect(chains).toHaveBeenCalledTimes(1);
    expect(candidates).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('preserves the existing global Task Center view for SUPER_ADMIN', async () => {
    const { TasksRoute } = await lazyComponents();
    const legacy = vi.spyOn(processingRunsApi, 'list');
    vi.spyOn(chunking, 'candidates').mockResolvedValue([]);
    const chains = vi.spyOn(taskCenterApi, 'listChains').mockResolvedValue({
      items: [], total: 0, maximum_open_stage: 'PUBLISHED',
      stats: { pending_start: 0, queued: 0, running: 0, failed: 0, succeeded: 0 },
    });
    const host = renderRoute(TasksRoute, '/tasks', superAdmin);
    await waitFor(() => host.textContent?.includes('暂无匹配的任务') ?? false);
    expect(host.textContent).toContain('任务中心');
    expect(host.querySelectorAll('[data-testid^="stat-card-"]')).toHaveLength(5);
    expect(chains).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ limit: 20, offset: 0 }), expect.anything());
    expect(legacy).not.toHaveBeenCalled();
  });
});
