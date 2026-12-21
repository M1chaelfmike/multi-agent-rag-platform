import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, expect, it, vi } from 'vitest';
import { sameFields, LastCheck } from '../../src/features/settings/ConfigurationFeedback';
import { DynamicService, type Saved } from '../../src/features/settings/DynamicService';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
const node = document.createElement('div');
let root: Root;
afterEach(async () => {
  await act(async () => root?.unmount());
  node.remove();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('normalizes optional, numeric and origin fields without ignoring real changes', () => {
  const a = { endpoint: 'http://parser/', timeout_seconds: 90, vlm_server_url: null };
  expect(sameFields(a, { endpoint: 'http://parser', timeout_seconds: '90.0' })).toBe(true);
  expect(sameFields(a, { ...a, vlm_server_url: '' })).toBe(true);
  expect(sameFields(a, { ...a, backend: 'vlm-http-client' })).toBe(false);
  expect(sameFields(a, { ...a, enabled: true })).toBe(false);
});

it('expires a successful test after five minutes or immediately on revision change', async () => {
  vi.useFakeTimers();
  root = createRoot(node);
  const check = { at: Date.now(), revision: 3 };
  const show = (revision: number) => act(async () => root.render(<LastCheck check={check} running={false} revision={revision} />));
  await show(3);
  expect(node.textContent).toContain('连接正常');
  await show(4);
  expect(node.textContent).toContain('已失效');
  await show(3);
  await act(async () => vi.advanceTimersByTime(300001));
  expect(node.textContent).toContain('已失效');
  expect(node.textContent).not.toContain('连接正常');
});

async function mount(name: 'mineru' | 'provider', saved: Saved) {
  document.body.append(node);
  root = createRoot(node);
  const reload = vi.fn(async () => {});
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}>
    <DynamicService name={name} saved={saved} title="Service" id="service" path="/fixture" reload={reload} />
  </QueryClientProvider>));
  await act(async () => node.querySelector<HTMLButtonElement>('button[aria-expanded="false"]')!.click());
  await click('编辑');
  return reload;
}
const click = (label: string) => act(async () => {
  const button = [...node.querySelectorAll('button')].find(b => b.textContent === label);
  expect(button?.disabled).toBe(false);
  button!.click();
});
const toggle = () => act(async () => node.querySelector<HTMLInputElement>('input[type=checkbox]')!.click());
const saved = { schema_version: 2, revision: 1, credentials: {}, settings: { endpoint: 'http://parser/', enabled: true, timeout_seconds: 90 } };

it('loads older MinerU defaults cleanly and cancels a disabled draft without changing the header', async () => {
  await mount('mineru', saved);
  expect(node.textContent).toContain('pipeline');
  expect(node.textContent).not.toContain('未保存修改');
  await toggle();
  expect(node.textContent).toContain('未保存修改');
  expect(node.querySelector('button')?.textContent).toContain('已启用');
  await click('取消');
  expect(node.textContent).not.toContain('未保存修改');
  expect(node.querySelector('button')?.textContent).toContain('已启用');
  await click('编辑');
  expect(node.querySelector<HTMLInputElement>('input[type=checkbox]')!.checked).toBe(true);
});

it('preserves provider drafts on save failure and never reports a false success', async () => {
  const reload = await mount('provider', saved);
  vi.stubGlobal('fetch', vi.fn(async (url: string) => url.endsWith('/impact')
    ? Response.json({ required: false }) : Response.json({ detail: 'PROVIDER_CHANGE_BUSY' }, { status: 409 })));
  await toggle();
  await click('保存');
  expect(node.textContent).toContain('保存失败');
  expect(node.textContent).toContain('未保存修改');
  expect(node.textContent).not.toContain('保存成功');
  expect(reload).not.toHaveBeenCalled();
});

it('invalidates a stale revision and only discards edits on explicit reload', async () => {
  const reload = await mount('mineru', saved);
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ detail: 'CONFIGURATION_REVISION_CONFLICT' }, { status: 409 })));
  await toggle();
  await click('保存');
  expect(node.textContent).toContain('配置已更新');
  expect(node.textContent).toContain('未保存修改');
  await click('重新加载');
  expect(reload).toHaveBeenCalledTimes(1);
  expect(node.textContent).not.toContain('未保存修改');
});
