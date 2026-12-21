import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ActionIconButton } from '../../src/components/ui';
import {
  ConnectionStatusIcon,
  buildConnectionTooltipLines,
} from '../../src/features/settings/ServiceConfigCard';
import { SystemSettings } from '../../src/features/settings/SystemSettings';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });
const field = (path: string, effective: string | number | boolean | string[], source = 'yaml', yaml_source = 'yaml') =>
  ({ path, effective, yaml: effective, source, yaml_source });

describe('V4.1 F1: global secondary icon buttons & connection status iconification', () => {
  let container: HTMLElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    vi.unstubAllGlobals();
  });

  it('builds factual Tooltip lines for all 4 connection states without fabricating missing data or claiming live online', () => {
    const okLines = buildConnectionTooltipLines('ok', {
      status: 'ok', latency_ms: 4.2, checked_at: '2026-12-10T08:00:00Z',
    }, 'PostgreSQL');
    expect(okLines.join('\n')).toContain('上次测试成功（适用于当前生效配置）');
    expect(okLines.join('\n')).not.toContain('实时在线');
    expect(okLines.join('\n')).toContain('测试耗时：4.2 ms');
    expect(okLines.join('\n')).toContain('需要重新测试：否');
    expect(okLines.join('\n')).not.toContain('失败原因');

    const failLines = buildConnectionTooltipLines('failed', {
      status: 'failed', error: 'SETTINGS_PROBE_HTTP_503', error_message: '上游不可用',
      latency_ms: 12.5, checked_at: '2026-12-10T08:01:00Z',
    }, 'MinIO');
    expect(failLines.join('\n')).toContain('上次测试失败');
    expect(failLines.join('\n')).toContain('失败原因：上游不可用（SETTINGS_PROBE_HTTP_503）');
    expect(failLines.join('\n')).toContain('测试耗时：12.5 ms');
    expect(failLines.join('\n')).toContain('需要重新测试：是');

    const unknownLines = buildConnectionTooltipLines('unknown', null, 'MinerU');
    expect(unknownLines.join('\n')).toContain('未测试');
    expect(unknownLines.join('\n')).toContain('最近测试：尚无记录');
    expect(unknownLines.join('\n')).not.toContain('测试耗时');
    expect(unknownLines.join('\n')).not.toContain('失败原因');

    const retestLines = buildConnectionTooltipLines('retest_required', {
      status: 'ok', valid_for_current: false, checked_at: '2026-12-10T07:50:00Z',
    }, 'Milvus');
    expect(retestLines.join('\n')).toContain('配置已变化，需要重新测试');
    expect(retestLines.join('\n')).toContain('上次测试结果已失效');
    expect(retestLines.join('\n')).not.toContain('测试耗时');
  });

  it('uses distinct icons and keyboard-focusable accessible triggers for unknown vs retest_required', async () => {
    await act(async () => {
      root.render(
        <div>
          <ConnectionStatusIcon state="ok" probe={{ status: 'ok', checked_at: '2026-12-10T08:00:00Z' }} targetLabel="PostgreSQL" />
          <ConnectionStatusIcon state="failed" probe={{ status: 'failed', error: 'ERR' }} targetLabel="MinIO" />
          <ConnectionStatusIcon state="unknown" targetLabel="MinerU" />
          <ConnectionStatusIcon state="retest_required" probe={{ status: 'ok', valid_for_current: false }} targetLabel="Milvus" />
        </div>,
      );
    });

    const okEl = container.querySelector('[data-connection-state="ok"]') as HTMLElement;
    const failedEl = container.querySelector('[data-connection-state="failed"]') as HTMLElement;
    const unknownEl = container.querySelector('[data-connection-state="unknown"]') as HTMLElement;
    const retestEl = container.querySelector('[data-connection-state="retest_required"]') as HTMLElement;

    expect(okEl.getAttribute('data-connection-icon')).toBe('checkCircle');
    expect(failedEl.getAttribute('data-connection-icon')).toBe('errorCircle');
    expect(unknownEl.getAttribute('data-connection-icon')).toBe('helpCircle');
    expect(retestEl.getAttribute('data-connection-icon')).toBe('retest');
    expect(unknownEl.getAttribute('data-connection-icon')).not.toBe(retestEl.getAttribute('data-connection-icon'));

    for (const el of [okEl, failedEl, unknownEl, retestEl]) {
      expect(el.getAttribute('tabindex')).toBe('0');
      expect(el.getAttribute('role')).toBe('img');
      expect(el.getAttribute('aria-label')).toBeTruthy();
    }
  });

  it('renders ActionIconButton with aria-label, disabled/loading guards, and active toggle state', async () => {
    const onClick = vi.fn();
    await act(async () => {
      root.render(
        <MemoryRouter>
          <div>
            <ActionIconButton icon="refresh" label="刷新配置" onClick={onClick} />
            <ActionIconButton icon="refresh" label="加载中刷新" loading onClick={onClick} />
            <ActionIconButton icon="source" label="显示配置来源" active onClick={onClick} />
            <ActionIconButton icon="info" label="诊断详情" to="/settings/diagnostics" />
          </div>
        </MemoryRouter>,
      );
    });

    const refreshBtn = container.querySelector('[aria-label="刷新配置"]') as HTMLButtonElement;
    const loadingBtn = container.querySelector('[aria-label="加载中刷新"]') as HTMLButtonElement;
    const sourceBtn = container.querySelector('[aria-label="显示配置来源"]') as HTMLButtonElement;
    const diagLink = container.querySelector('[aria-label="诊断详情"]') as HTMLAnchorElement;

    expect(refreshBtn.disabled).toBe(false);
    expect(loadingBtn.disabled).toBe(true);
    expect(loadingBtn.querySelector('.MuiCircularProgress-root')).not.toBeNull();
    expect(sourceBtn.getAttribute('aria-pressed')).toBe('true');
    expect(diagLink.getAttribute('href')).toBe('/settings/diagnostics');

    await act(async () => { refreshBtn.click(); loadingBtn.click(); });
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it('iconifies toolbar secondary controls and SiliconFlow + Retrieval statuses while keeping primary test buttons as text', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'op', auth_mode: 'session' });
      }
      if (url.endsWith('/settings/providers')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          configuration_state: 'applied', worker_config: { state: 'matched' },
          provider_kinds: { local: 'local', cloud: 'cloud', deepseek: 'cloud' },
          connection_probes: {
            'provider.local': { status: 'ok', probe_state: 'last_ok', valid_for_current: true, latency_ms: 8.1, checked_at: '2026-12-10T08:00:00Z' },
            'provider.cloud': { status: 'failed', probe_state: 'last_failed', valid_for_current: true, error: 'AUTH_ERROR', checked_at: '2026-12-10T08:01:00Z' },
            'provider.cloud.retrieval': { status: 'ok', probe_state: 'retest_required', valid_for_current: false, checked_at: '2026-12-10T07:55:00Z' },
          },
          fields: [
            field('providers.providers.local.enabled', true),
            field('providers.providers.local.base_url', 'http://llama-swap:8080/v1'),
            field('providers.providers.cloud.enabled', true),
            field('providers.providers.cloud.base_url', 'https://api.siliconflow.cn/v1'),
            field('providers.providers.cloud.retrieval_override.base_url', 'https://retrieval.example.com/v1'),
            field('providers.providers.deepseek.enabled', false),
            field('providers.providers.deepseek.base_url', 'https://api.deepseek.com/v1'),
          ],
        });
      }
      return jsonResponse({}, 404);
    }));

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await act(async () => {
      root.render(
        <QueryClientProvider client={client}>
          <MemoryRouter><SettingsTestSession><SystemSettings section="providers" /></SettingsTestSession></MemoryRouter>
        </QueryClientProvider>,
      );
    });
    for (let i = 0; i < 40 && !container.textContent?.includes('SiliconFlow'); i += 1) await flush();

    // Secondary toolbar actions are icon buttons with aria-labels
    expect(container.querySelector('[aria-label="刷新配置"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="诊断详情"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="显示配置来源"]')).not.toBeNull();

    // SiliconFlow primary (failed) + SiliconFlow Retrieval (retest_required) + Local (ok) + DeepSeek (unknown)
    expect(container.querySelector('[aria-label="Local LlamaSwap 连接状态：上次测试成功"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="SiliconFlow 连接状态：上次测试失败"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="SiliconFlow Retrieval 连接状态：需要重新测试"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="DeepSeek 连接状态：未测试"]')).not.toBeNull();

    // No permanent text status chips anywhere on Providers page
    expect(container.textContent).not.toContain('上次测试成功');
    expect(container.textContent).not.toContain('上次测试失败');
    expect(container.textContent).not.toContain('需要重新测试');
    expect(container.textContent).not.toContain('未测试');

    // Primary connection test buttons remain text buttons (F2 unified entry + separate Retrieval target)
    const buttonTexts = Array.from(container.querySelectorAll('button')).map((b) => b.textContent);
    expect(buttonTexts).toContain('测试连接');
    expect(buttonTexts).toContain('测试 Retrieval 连接');
    expect(buttonTexts).not.toContain('测试当前连接');
    expect(buttonTexts).not.toContain('测试新连接');
  });
});
import { SettingsTestSession } from './settingsTestSession';
