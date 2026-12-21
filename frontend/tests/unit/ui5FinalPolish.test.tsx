import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Diagnostics, SystemSettings } from '../../src/features/settings/SystemSettings';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });
const field = (path: string, effective: string | number | boolean | string[], source = 'yaml', yaml_source = 'yaml') =>
  ({ path, effective, yaml: effective, source, yaml_source });

describe('V4.1 UI-5 final polish: config status, persisted probes, and Chunking contract', () => {
  let container: HTMLElement;
  let root: Root;
  let calls: { url: string; method: string }[];
  let infraPayload: Record<string, unknown>;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    calls = [];
    infraPayload = {
      mode: 'yaml',
      profile: 'preview',
      editable: true,
      revision: 'a'.repeat(64),
      configuration_state: 'applied',
      worker_config: { state: 'matched', shared_digest: 'd'.repeat(64) },
      connection_probes: {
        database: {
          target: 'database', status: 'ok', probe_state: 'last_ok', valid_for_current: true,
          latency_ms: 4.5, checked_at: '2026-12-10T08:00:00Z',
        },
        minio: {
          target: 'minio', status: 'failed', probe_state: 'last_failed', valid_for_current: true,
          error: 'SETTINGS_PROBE_FAILED', checked_at: '2026-12-10T08:01:00Z',
        },
        milvus: {
          target: 'milvus', status: 'ok', probe_state: 'retest_required', valid_for_current: false,
          stale_reason: 'config_changed', checked_at: '2026-12-10T07:50:00Z',
        },
      },
      fields: [
        field('infrastructure.database.host', 'db'),
        field('infrastructure.database.port', 5432),
        field('infrastructure.minio.endpoint', 'minio:9000'),
        field('infrastructure.minio.secure', false),
        field('infrastructure.milvus.uri', 'http://milvus:19530'),
        field('infrastructure.mineru.api_base_url', 'http://mineru:18080'),
      ],
    };

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({ url, method });
      if (url.endsWith('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'op', auth_mode: 'session' });
      }
      if (url.endsWith('/settings/infrastructure')) return jsonResponse(infraPayload);
      if (url.endsWith('/settings/chunking')) {
        return jsonResponse({
          revision: 2,
          registry: [{ strategy_id: 'cdp_native', strategy_revision: '1+s7.9f1.2', identity: {}, display_name: 'Native',
            available: true, config_fields: {
              min_tokens: { default: 120, minimum: 1, maximum: 1536 },
              target_tokens: { default: 768, minimum: 1, maximum: 1536 },
              max_tokens: { default: 1536, minimum: 1, maximum: 1536 },
              overlap_tokens: { default: 32, minimum: 0, maximum: 1535 },
            } }],
          settings: { default_strategy: 'cdp_native', strategies: {
            cdp_native: { enabled: true, params: { min_tokens: 120, target_tokens: 768, max_tokens: 1536, overlap_tokens: 32 } },
          } },
        });
      }
      if (url.endsWith('/settings/connections/database')) {
        return jsonResponse({
          target: 'database', mode: 'current', status: 'ok', probe_state: 'last_ok',
          valid_for_current: true, latency_ms: 3.2, checked_at: '2026-12-10T09:00:00Z',
        });
      }
      if (url.endsWith('/settings/diagnostics')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', schema_version: 'v4.s1',
          configuration_state: 'applied', restart_required: false, config_drift: false,
          sources: ['config/infrastructure.yaml'], shared_config_digest: 'd'.repeat(64),
          database: { status: 'ok', name: 'document_rag', role: 'cdp_app', revision: '20261210_0014' },
          worker_config: { state: 'matched', shared_digest: 'd'.repeat(64), last_seen: '2026-12-10T08:00:00Z' },
          connections: {
            database: { target: 'database', status: 'ok', probe_state: 'last_ok', valid_for_current: true, latency_ms: 4.5, checked_at: '2026-12-10T08:00:00Z' },
            milvus: { target: 'milvus', status: 'ok', probe_state: 'retest_required', valid_for_current: false, checked_at: '2026-12-10T07:50:00Z' },
          },
          secret_statuses: [
            { logical_name: 'infrastructure.database.password', service: 'database', label: 'Password', secret_ref: 'DATABASE_PASSWORD', configured: true, source_kind: 'secrets_dir', required: true },
          ],
          environment_overrides: [], warnings: [],
        });
      }
      if (url.includes('/settings/audit')) return jsonResponse({ items: [] });
      return jsonResponse({}, 404);
    }));
  });

  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    vi.unstubAllGlobals();
  });

  async function mount(node: React.ReactElement, waitForText: string) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    await act(async () => { root.render(<QueryClientProvider client={client}><MemoryRouter><SettingsTestSession>{node}</SettingsTestSession></MemoryRouter></QueryClientProvider>); });
    for (let i = 0; i < 40 && !container.textContent?.includes(waitForText); i += 1) await flush();
  }

  it('hides permanent env/synced chips and verbose summary status text, renders iconified persisted probe states with zero auto-probes, and keeps state when closing feedback', async () => {
    await mount(<SystemSettings section="infrastructure" />, 'PostgreSQL');
    const text = container.textContent ?? '';
    // Task A1: no permanent env or synced chips!
    expect(text).not.toContain('环境 preview');
    expect(text).not.toContain('配置已同步');
    // F1 §3: no permanent status text chips or verbose timestamps in collapsed service summaries!
    expect(text).not.toContain('上次测试成功');
    expect(text).not.toContain('上次测试失败');
    expect(text).not.toContain('需要重新测试');
    expect(text).not.toContain('未测试');
    expect(text).not.toContain('最近测试');
    // Task B5 + F1: persisted probe states rendered as status icons with ZERO automatic POST probes!
    expect(container.querySelector('[data-connection-state="ok"]')?.getAttribute('data-connection-icon')).toBe('checkCircle');
    expect(container.querySelector('[data-connection-state="failed"]')?.getAttribute('data-connection-icon')).toBe('errorCircle');
    expect(container.querySelector('[data-connection-state="retest_required"]')?.getAttribute('data-connection-icon')).toBe('retest');
    expect(container.querySelector('[data-connection-state="unknown"]')?.getAttribute('data-connection-icon')).toBe('helpCircle');
    expect(calls.filter((c) => c.method === 'POST')).toEqual([]);

    // Run current test -> close feedback via X -> persisted summary status icon stays ok!
    const pgBtn = Array.from(container.querySelectorAll('button')).find((b) => b.textContent?.includes('PostgreSQL')) as HTMLButtonElement;
    await act(async () => { pgBtn.click(); });
    const pgCard = pgBtn.closest('.MuiAccordion-root') as HTMLElement;
    const testBtn = Array.from(pgCard.querySelectorAll('button')).find((b) => b.textContent === '测试连接') as HTMLButtonElement;
    await act(async () => { testBtn.click(); });
    await flush();
    const closeBtn = pgCard.querySelector('[aria-label="关闭测试反馈"]') as HTMLElement;
    expect(closeBtn).not.toBeNull();
    await act(async () => { closeBtn.click(); });
    expect(pgCard.querySelector('[aria-label="关闭测试反馈"]')).toBeNull();
    expect(pgCard.querySelector('.MuiAccordionSummary-root [data-connection-state="ok"]')).not.toBeNull();
  });

  it('shows actionable alerts when restart_required or worker mismatch is reported', async () => {
    infraPayload.configuration_state = 'restart_required';
    infraPayload.worker_config = { state: 'mismatch' };
    await mount(<SystemSettings section="infrastructure" />, 'PostgreSQL');
    expect(container.textContent).toContain('需要重启 API / Worker 后生效');
    expect(container.textContent).toContain('API 与 Worker 运行配置不一致');
  });

  it('keeps full env/profile/drift/secret/probe technical details in Diagnostics', async () => {
    await mount(<Diagnostics />, '运行配置与环境状态');
    const text = container.textContent ?? '';
    expect(text).toContain('yaml / preview');
    expect(text).toContain('已同步（运行配置与部署配置一致）');
    expect(text).toContain('凭据配置状态（非敏感）');
    expect(text).toContain('DATABASE_PASSWORD');
    expect(text).toContain('上次测试成功');
    expect(text).toContain('需要重新测试');
    expect(text).toContain('否（配置已变更）');
  });

  it('shows the four registered Native V2 token parameters without legacy choices', async () => {
    await mount(<SystemSettings section="chunking" />, '1+s7.9f1.2');
    expect(container.textContent).toContain('配置版本 R2');
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="Native 参数设置"]')!.click());
    const fields = document.body.querySelectorAll<HTMLInputElement>('input[type="number"]');
    expect(Array.from(fields, f => f.value)).toEqual(['120', '768', '1536', '32']);
    expect(document.body.textContent).toContain('最大长度（Token）');
    expect(document.body.textContent).toContain('强制窗口重叠（Token）');
    expect(document.body.querySelector('input[type="radio"]')).toBeNull();
    expect(document.body.textContent).not.toContain('min_chars');
    expect(document.body.textContent).not.toContain('重叠长度');
  });
});
import { SettingsTestSession } from './settingsTestSession';
