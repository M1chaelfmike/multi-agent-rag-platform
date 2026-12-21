import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { expect, it, vi } from 'vitest';
import bailian from '../../src/assets/providers/bailian.svg';
import deepseek from '../../src/assets/providers/deepseek.svg';
import llamaSwap from '../../src/assets/providers/llama-swap.png';
import siliconCloud from '../../src/assets/providers/siliconcloud.svg';
import { DynamicProviders } from '../../src/features/settings/DynamicProviders';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

it('按服务商 ID 展示本地品牌图标，未知服务商保留通用图标', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });
  const logos = { local: llamaSwap, cloud: siliconCloud, deepseek, dashscope: bailian };
  const providers = [...Object.keys(logos), 'other'].map(id => ({
    id, display_name: id, schema_version: 2, revision: 0, credentials: {},
  }));
  client.setQueryData(['provider-runtime'], { providers });
  try {
    await act(async () => root.render(<MemoryRouter><QueryClientProvider client={client}>
      <DynamicProviders readOnly />
    </QueryClientProvider></MemoryRouter>));
    for (const [id, file] of Object.entries(logos)) {
      const title = id === 'dashscope' ? '阿里云百炼' : id;
      const image = container.querySelector(`[aria-label="展开${title}"] img`);
      expect(image?.getAttribute('src')).toBe(file);
      expect(image?.getAttribute('alt')).toBe('');
    }
    expect(container.querySelector('[aria-label="展开other"] svg')).toBeTruthy();
  } finally {
    await act(async () => root.unmount());
    client.clear();
  }
});

it('注册表读取失败时不显示虚假的零计数，取消草稿后回到当前版本', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });
  client.setQueryData(['provider-runtime'], { providers: [{
    id: 'local', display_name: 'Local LlamaSwap', schema_version: 2, revision: 5, credentials: { api_key: 'configured' },
    settings: { endpoint: 'https://local.example.test', enabled: true, timeout_seconds: 60 },
  }] });
  const fetch = vi.fn(async () => new Response('{}', { status: 403 }));
  vi.stubGlobal('fetch', fetch);
  try {
    await act(async () => root.render(<MemoryRouter><QueryClientProvider client={client}>
      <DynamicProviders />
    </QueryClientProvider></MemoryRouter>));
    expect(fetch).toHaveBeenCalledOnce();
    const summary = container.querySelector<HTMLButtonElement>('[aria-expanded]')!;
    expect(summary.getAttribute('aria-expanded')).toBe('false');
    expect(summary.textContent).toContain('本地 · 已注册模型 —');
    await act(async () => summary.click());
    const click = (name: string) => act(async () => Array.from(container.querySelectorAll('button'))
      .find(button => button.textContent === name)!.click());
    await click('编辑');
    expect(container.querySelector('input[type=number]')?.getAttribute('value')).toBe('60');
    await click('取消');
    expect(container.querySelector('input')).toBeNull();
    expect(container.textContent).toContain('r5');
    expect(fetch).toHaveBeenCalledOnce();
  } finally {
    await act(async () => root.unmount());
    client.clear();
    vi.unstubAllGlobals();
  }
});
