import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { BootstrapGate } from '../../src/features/setup/Bootstrap';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
const node = document.createElement('div');
let root: ReturnType<typeof createRoot> | undefined;

afterEach(async () => {
  await act(async () => root?.unmount());
  node.remove();
  vi.unstubAllGlobals();
});

async function mount(state: string, configured: boolean) {
  document.body.append(node);
  root = createRoot(node);
  vi.stubGlobal('fetch', vi.fn(async (path: string) => Response.json(path.endsWith('/setup/status')
    ? { state, source: 'bootstrap', configured, database_ready: state === 'DATABASE_READY', business_ready: false }
    : { configured: true, authenticated: false })));
  const router = createMemoryRouter([{ element: <BootstrapGate />,
    children: [{ path: 'setup', element: null }, { path: '/', element: <div>业务入口</div> }] }]);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  await act(async () => root?.render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>));
  await act(async () => new Promise((resolve) => setTimeout(resolve, 25)));
  return router;
}

it('redirects a fresh install to the protected setup form', async () => {
  const router = await mount('SETUP_REQUIRED', false);
  expect(router.state.location.pathname).toBe('/setup');
  expect(node.textContent).toContain('PostgreSQL 首次设置');
  expect(node.querySelector('input')).toBeNull();
  expect(node.textContent).not.toContain('业务入口');
});

it('shows recovery for a committed offline database without allowing another installation', async () => {
  await mount('DATABASE_UNREACHABLE', true);
  expect(node.textContent).toContain('已保存的连接配置保留');
  expect(node.querySelector('input')).toBeNull();
});

it('permits application routes only after schema readiness', async () => {
  const router = await mount('DATABASE_READY', true);
  expect(router.state.location.pathname).toBe('/');
  expect(node.textContent).toBe('业务入口');
});
