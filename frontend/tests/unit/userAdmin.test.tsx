import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { createMemoryRouter, MemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AuthSession } from '../../src/api/users';
import { LoginPage } from '../../src/features/setup/LoginPage';
import { ProfileSettings } from '../../src/features/settings/ProfileSettings';
import { UserManagement } from '../../src/features/settings/UserManagement';
import { AdminRoute, AuthGate, AuthProvider, SuperAdminRoute, authQueryKey } from '../../src/hooks/useAuth';
import { ModelSelector } from '../../src/components/ModelSelector';
import { StudioLayout } from '../../src/layouts/StudioLayout';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });

async function waitFor(check: () => boolean, rounds = 80) {
  for (let index = 0; index < rounds; index += 1) {
    if (check()) return;
    await flush();
  }
  throw new Error('condition was not reached');
}

function setInput(input: HTMLInputElement, value: string) {
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

function buttonByText(text: string) {
  return Array.from(document.body.querySelectorAll('button')).find(
    (button) => button.textContent?.trim() === text,
  ) as HTMLButtonElement | undefined;
}

describe('User & Administrator frontend', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    const values = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      clear: () => values.clear(),
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => { values.set(key, String(value)); },
      removeItem: (key: string) => { values.delete(key); },
    });
    localStorage.clear();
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
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  });

  it.each(['USER', 'ADMIN'] as const)('clears SA data before showing the %s model selector', async (role) => {
    const sa: AuthSession = { principal_id: 'sa', employee_id: 'E1', name: 'SA', role: 'SUPER_ADMIN' };
    const calls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith('/auth/session')) return json(sa);
      if (url.endsWith('/models/choices')) return json({ models: [{
        id: 'open', provider: 'local', model: 'caption', display_name: '可用图注',
        purpose: 'vlm_caption', enabled: true, status: 'verified',
      }] });
      return json({}, 403);
    }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const router = createMemoryRouter([{ element: <AuthGate />, children: [
      { path: '/models/registry', element: <SuperAdminRoute><div>管理内容</div></SuperAdminRoute> },
      { path: '/', element: <ModelSelector purpose="vlm_caption" value="local:caption" onChange={vi.fn()} /> },
    ] }], { initialEntries: ['/models/registry'] });
    await act(async () => root.render(<QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>));
    await waitFor(() => container.textContent?.includes('管理内容') ?? false);
    client.setQueryData(['settings', 'database-status'], { revision: 'private' });
    client.setQueryData(['models', 'admin-session'], { authenticated: true });
    client.setQueryData(['providers'], { providers: ['private'] });
    await act(async () => {
      client.setQueryData(authQueryKey, { ...sa, principal_id: role === 'USER' ? 'new' : 'sa', role });
    });
    await waitFor(() => container.textContent?.includes('可用图注') ?? false);
    expect(router.state.location.pathname).toBe('/');
    expect(container.textContent).not.toContain('管理内容');
    expect(container.querySelector('a[href*="models"]')).toBeNull();
    expect(client.getQueryData(['settings', 'database-status'])).toBeUndefined();
    expect(client.getQueryData(['models', 'admin-session'])).toBeUndefined();
    expect(client.getQueryData(['providers'])).toBeUndefined();
    expect(calls).toEqual(['/api/v1/auth/session', '/api/v1/models/choices']);
  });

  it('logs in with employee_id and password and sends the CSRF header', async () => {
    const calls: { url: string; method: string; body?: string; headers?: Record<string, string> }[] = [];
    const session: AuthSession = {
      principal_id: 'user-1', employee_id: 'E1001', name: '李四', role: 'USER',
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({
        url,
        method,
        body: typeof init?.body === 'string' ? init.body : undefined,
        headers: init?.headers as Record<string, string> | undefined,
      });
      if (url.endsWith('/api/v1/auth/login')) return new Response(null, { status: 204 });
      if (url.endsWith('/api/v1/auth/session')) return json(session);
      return json({ detail: 'NOT_FOUND' }, 404);
    }));
    const router = createMemoryRouter([
      { path: '/login', element: <LoginPage /> },
      { path: '/', element: <div>工作区首页</div> },
    ], { initialEntries: ['/login'] });
    await act(async () => {
      root.render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RouterProvider router={router} />
      </QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('CDP V5 内部工作台') ?? false);
    expect(container.textContent).not.toContain('注册');
    expect(container.textContent).not.toContain('邮箱');
    expect(container.textContent).not.toContain('手机号');

    const inputs = container.querySelectorAll('input');
    await act(async () => {
      setInput(inputs[0], 'E1001');
      setInput(inputs[1], 'Correct-password-123');
    });
    await act(async () => buttonByText('登录')!.click());
    await waitFor(() => router.state.location.pathname === '/');
    const login = calls.find((call) => call.url.endsWith('/api/v1/auth/login'));
    expect(login?.method).toBe('POST');
    expect(JSON.parse(login!.body!)).toEqual({
      employee_id: 'E1001',
      password: 'Correct-password-123',
    });
    expect(login?.headers?.['X-CDP-CSRF']).toBe('1');
    expect(container.textContent).toContain('工作区首页');
  });

  it('hides user management for USER and blocks the protected route', async () => {
    const session: AuthSession = {
      principal_id: 'user-1', employee_id: 'E1001', name: '普通员工', role: 'USER',
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) =>
      String(input).endsWith('/api/v1/auth/session') ? json(session) : json({}, 404)));
    const router = createMemoryRouter([{
      element: <AuthGate />,
      children: [
        { path: '/login', element: <div>登录页</div> },
        { path: '/', element: <StudioLayout />, children: [
          { index: true, element: <div>普通工作台</div> },
          { path: 'users', element: <AdminRoute><div>用户管理内容</div></AdminRoute> },
          { path: 'settings/infrastructure', element: <SuperAdminRoute><div>系统设置内容</div></SuperAdminRoute> },
          { path: 'models/registry', element: <SuperAdminRoute><div>模型设置内容</div></SuperAdminRoute> },
          { path: 'settings/profile', element: <div>个人设置内容</div> },
        ] },
      ],
    }], { initialEntries: ['/'] });
    await act(async () => {
      root.render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RouterProvider router={router} />
      </QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('普通工作台') ?? false);
    expect(container.querySelector('[aria-label="用户管理"]')).toBeNull();
    expect(container.querySelector('[aria-label="系统设置"]')).toBeNull();
    expect(container.querySelector('[aria-label="模型"]')).toBeNull();
    expect(container.querySelector('[aria-label="Agent"]')).toBeNull();
    await act(async () => { await router.navigate('/users'); });
    await waitFor(() => router.state.location.pathname === '/');
    expect(container.textContent).not.toContain('用户管理内容');
    await act(async () => { await router.navigate('/settings/infrastructure'); });
    await waitFor(() => router.state.location.pathname === '/');
    expect(container.textContent).not.toContain('系统设置内容');
    await act(async () => { await router.navigate('/models/registry'); });
    await waitFor(() => router.state.location.pathname === '/');
    expect(container.textContent).not.toContain('模型设置内容');
    await act(async () => { await router.navigate('/settings/profile'); });
    await waitFor(() => container.textContent?.includes('个人设置内容') ?? false);
    expect(router.state.location.pathname).toBe('/settings/profile');
  });

  it('keeps user management for ADMIN while blocking system management routes', async () => {
    const session: AuthSession = {
      principal_id: 'admin-1', employee_id: 'E9001', name: '管理员', role: 'ADMIN',
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) =>
      String(input).endsWith('/api/v1/auth/session') ? json(session) : json({}, 404)));
    const router = createMemoryRouter([{
      element: <AuthGate />,
      children: [
        { path: '/login', element: <div>登录页</div> },
        { path: '/', element: <StudioLayout />, children: [
          { index: true, element: <div>管理员工作台</div> },
          { path: 'users', element: <AdminRoute><div>用户管理内容</div></AdminRoute> },
          { path: 'settings/infrastructure', element: <SuperAdminRoute><div>系统设置内容</div></SuperAdminRoute> },
          { path: 'models/registry', element: <SuperAdminRoute><div>模型设置内容</div></SuperAdminRoute> },
          { path: 'settings/profile', element: <div>个人设置内容</div> },
        ] },
      ],
    }], { initialEntries: ['/'] });
    await act(async () => {
      root.render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RouterProvider router={router} />
      </QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('管理员工作台') ?? false);
    expect(container.querySelector('[aria-label="用户管理"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="系统设置"]')).toBeNull();
    expect(container.querySelector('[aria-label="模型"]')).toBeNull();
    expect(container.querySelector('[aria-label="个人设置"]')).not.toBeNull();
    await act(async () => { await router.navigate('/users'); });
    await waitFor(() => container.textContent?.includes('用户管理内容') ?? false);
    expect(router.state.location.pathname).toBe('/users');
    await act(async () => { await router.navigate('/settings/infrastructure'); });
    await waitFor(() => router.state.location.pathname === '/');
    expect(container.textContent).not.toContain('系统设置内容');
    await act(async () => { await router.navigate('/models/registry'); });
    await waitFor(() => router.state.location.pathname === '/');
    expect(container.textContent).not.toContain('模型设置内容');
    await act(async () => { await router.navigate('/settings/profile'); });
    await waitFor(() => container.textContent?.includes('个人设置内容') ?? false);
    expect(router.state.location.pathname).toBe('/settings/profile');
  });

  it('keeps full user and system navigation for SUPER_ADMIN', async () => {
    const session: AuthSession = {
      principal_id: 'super-1', employee_id: 'SA000001', name: '超级管理员',
      role: 'SUPER_ADMIN', can_view_confidential: true,
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) =>
      String(input).endsWith('/api/v1/auth/session') ? json(session) : json({}, 404)));
    const router = createMemoryRouter([{
      element: <AuthGate />,
      children: [
        { path: '/login', element: <div>登录页</div> },
        { path: '/', element: <StudioLayout />, children: [
          { index: true, element: <div>超管工作台</div> },
          { path: 'users', element: <AdminRoute><div>用户管理内容</div></AdminRoute> },
          { path: 'models/registry', element: <SuperAdminRoute><div>模型管理内容</div></SuperAdminRoute> },
          { path: 'settings/infrastructure', element: <SuperAdminRoute><div>系统设置内容</div></SuperAdminRoute> },
        ] },
      ],
    }], { initialEntries: ['/'] });
    await act(async () => {
      root.render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RouterProvider router={router} />
      </QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('超管工作台') ?? false);
    expect(container.querySelector('[aria-label="用户管理"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="模型"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="系统设置"]')).not.toBeNull();
    expect(container.textContent).toContain('个人设置');
    await act(async () => { await router.navigate('/models/registry'); });
    await waitFor(() => container.textContent?.includes('模型管理内容') ?? false);
    expect(container.textContent).toContain('服务商管理');
    await act(async () => { await router.navigate('/settings/infrastructure'); });
    await waitFor(() => container.textContent?.includes('系统设置内容') ?? false);
  });

  it('filters the user list and opens edit, status, reset and delete dialogs', async () => {
    const record = {
      principal_id: 'user-1',
      user_id: 'user-1',
      employee_id: 'E2001',
      name: '张三',
      role: 'USER',
      status: 'ACTIVE',
      can_view_confidential: false,
      created_at: '2026-12-15T08:00:00Z',
      updated_at: '2026-12-15T08:00:00Z',
      last_login_at: null,
    };
    const calls: { url: string; method: string }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({ url, method });
      if (url.includes('/api/v1/users') && method === 'GET') {
        return json({ items: [record], total: 1, offset: 0, limit: 12 });
      }
      if (method === 'DELETE') return new Response(null, { status: 204 });
      return json({}, 404);
    }));
    const admin: AuthSession = {
      principal_id: 'admin-1', employee_id: 'E9001', name: '管理员', role: 'ADMIN',
    };
    await act(async () => {
      root.render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter><AuthProvider user={admin}><UserManagement /></AuthProvider></MemoryRouter>
      </QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('E2001') ?? false);

    const search = container.querySelectorAll('input')[0] as HTMLInputElement;
    await act(async () => setInput(search, 'E2001'));
    await waitFor(() => calls.some((call) => call.url.includes('employee_id=E2001')));
    await waitFor(() => Boolean(container.querySelector('[aria-label="编辑用户 E2001"]')));
    expect(container.querySelector('[aria-label="授予保密资格 E2001"]')).toBeNull();

    await act(async () => (container.querySelector('[aria-label="编辑用户 E2001"]') as HTMLElement).click());
    await waitFor(() => document.body.textContent?.includes('编辑用户') ?? false);
    expect(document.querySelector('[role="dialog"]')?.textContent).not.toContain('用户身份');
    await act(async () => buttonByText('取消')!.click());

    await act(async () => (container.querySelector('[aria-label="停用用户 E2001"]') as HTMLElement).click());
    await waitFor(() => document.body.textContent?.includes('停用账号') ?? false);
    await act(async () => buttonByText('取消')!.click());

    await act(async () => (container.querySelector('[aria-label="重置密码 E2001"]') as HTMLElement).click());
    await waitFor(() => document.body.textContent?.includes('重置密码 · 张三') ?? false);
    await act(async () => buttonByText('取消')!.click());

    await act(async () => (container.querySelector('[aria-label="删除用户 E2001"]') as HTMLElement).click());
    await waitFor(() => document.body.textContent?.includes('账号已删除') ?? false);
    await act(async () => buttonByText('确认删除')!.click());
    await waitFor(() => calls.some((call) => call.method === 'DELETE' && call.url.includes('/api/v1/users/user-1')));
  });

  it('uses the dedicated confidential grant endpoint with optimistic concurrency', async () => {
    const record = {
      principal_id: 'user-1',
      user_id: 'user-1',
      employee_id: 'E2001',
      name: '张三',
      role: 'USER',
      status: 'ACTIVE',
      can_view_confidential: false,
      created_at: '2026-12-15T08:00:00Z',
      updated_at: '2026-12-15T08:00:00Z',
      last_login_at: null,
    };
    const grants: Record<string, unknown>[] = [];
    let rejectFirst = true;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url.includes('/api/v1/users') && method === 'GET') {
        return json({ items: [record], total: 1, offset: 0, limit: 12 });
      }
      if (method === 'POST' && url.endsWith('/users/user-1/confidential-permission/grant')) {
        grants.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        if (rejectFirst) {
          rejectFirst = false;
          return json({ detail: 'REQUEST_CONFLICT' }, 409);
        }
        return json({ user_id: 'user-1', can_view_confidential: true });
      }
      return json({}, 404);
    }));
    const admin: AuthSession = {
      principal_id: 'admin-1', employee_id: 'E9001', name: '管理员', role: 'ADMIN',
      can_view_confidential: true,
    };
    await act(async () => {
      root.render(
        <QueryClientProvider client={new QueryClient({
          defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
        })}>
          <MemoryRouter><AuthProvider user={admin}><UserManagement /></AuthProvider></MemoryRouter>
        </QueryClientProvider>,
      );
    });
    await waitFor(() => container.textContent?.includes('E2001') ?? false);
    await act(async () => {
      (container.querySelector('[aria-label="授予保密资格 E2001"]') as HTMLElement).click();
    });
    await waitFor(() => document.body.textContent?.includes('授予保密资格') ?? false);
    await act(async () => buttonByText('确认授予')!.click());
    await waitFor(() => grants.length === 1);
    expect(grants[0]).toEqual({ expected_can_view_confidential: false });
    await waitFor(() => document.body.textContent?.includes('数据已更新或当前状态不允许该操作') ?? false);
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
    await act(async () => buttonByText('确认授予')!.click());
    await waitFor(() => grants.length === 2);
    await waitFor(() => !document.querySelector('[role="dialog"]'));
    expect(grants[1]).toEqual({ expected_can_view_confidential: false });
  });

  it('changes only the current password and redirects to login after session revocation', async () => {
    const calls: { url: string; method: string; body?: string; headers?: Record<string, string> }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({
        url,
        method,
        body: typeof init?.body === 'string' ? init.body : undefined,
        headers: init?.headers as Record<string, string> | undefined,
      });
      return url.endsWith('/api/v1/users/me/password')
        ? new Response(null, { status: 204 })
        : json({}, 404);
    }));
    const session: AuthSession = {
      principal_id: 'user-1', employee_id: 'E1002', name: '王五', role: 'USER',
    };
    const router = createMemoryRouter([
      { path: '/settings/profile', element: <AuthProvider user={session}><ProfileSettings /></AuthProvider> },
      { path: '/login', element: <div>重新登录</div> },
    ], { initialEntries: ['/settings/profile'] });
    await act(async () => {
      root.render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RouterProvider router={router} />
      </QueryClientProvider>);
    });
    await waitFor(() => container.textContent?.includes('修改自己的密码') ?? false);
    const inputs = container.querySelectorAll('input');
    await act(async () => {
      setInput(inputs[0] as HTMLInputElement, 'Old-password-123');
      setInput(inputs[1] as HTMLInputElement, 'New-password-456');
      setInput(inputs[2] as HTMLInputElement, 'New-password-456');
    });
    await act(async () => buttonByText('修改密码')!.click());
    await waitFor(() => router.state.location.pathname === '/login');
    const change = calls.find((call) => call.url.endsWith('/api/v1/users/me/password'));
    expect(change?.method).toBe('POST');
    expect(JSON.parse(change!.body!)).toEqual({
      current_password: 'Old-password-123',
      new_password: 'New-password-456',
      new_password_confirm: 'New-password-456',
    });
    expect(change?.headers?.['X-CDP-CSRF']).toBe('1');
    expect(container.textContent).toContain('重新登录');
  });
});
