import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { expect, it, vi } from 'vitest';
import { BootstrapDatabaseCard, useBootstrapStatus } from '../../src/features/setup/Bootstrap';

function Card() {
  return <BootstrapDatabaseCard detail={useBootstrapStatus(true)} />;
}

it.each([true, false])('renders read-only PostgreSQL status when ready=%s', async (ready) => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const request = vi.fn<(url: string) => Promise<Response>>(async () => Response.json({
    source: 'bootstrap', configured: true, database_ready: ready,
    state: ready ? 'DATABASE_READY' : 'DATABASE_UNREACHABLE',
    server_version: ready ? 170011 : null, connection: { host: 'private-host' },
  }));
  vi.stubGlobal('fetch', request);
  const client = new QueryClient();
  const element = document.createElement('div');
  const root = createRoot(element);
  try {
    await act(async () => root.render(<QueryClientProvider client={client}><Card /></QueryClientProvider>));
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 40)); });
    const fields = Array.from(element.querySelectorAll('dd'));
    expect(fields.map(field => field.textContent)).toEqual([
      ready ? '已连接' : '连接失败', ready ? '已初始化' : '未就绪', '启动配置', ready ? '17.11' : '未知', '未知',
    ]);
    expect(element.querySelector('input')).toBeNull();
    expect(element.innerHTML).not.toContain('private-host');
    expect(request.mock.calls.map(([url]) => String(url))).toEqual([expect.stringMatching(/\/settings\/database-status$/)]);
  } finally {
    await act(async () => root.unmount());
    client.clear();
    vi.unstubAllGlobals();
  }
});
