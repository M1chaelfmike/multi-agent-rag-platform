import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SystemSettings } from '../../src/features/settings/SystemSettings';
import { AuthProvider } from '../../src/hooks/useAuth';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
const field = (path: string, effective: string | number | boolean | string[], source = 'yaml', yaml_source = 'yaml') =>
  ({ path, effective, yaml: effective, source, yaml_source });

const INFRA = {
  mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64), configuration_state: 'applied',
  secrets: { 'infrastructure.database.password_secret_ref': true },
  fields: [
    field('infrastructure.database.host', 'db', 'env:DB_HOST', 'yaml'), field('infrastructure.database.port', 5432),
    field('infrastructure.database.name', 'document_rag'), field('infrastructure.database.user', 'cdp_app'),
    field('infrastructure.database.ssl_mode', ''), field('infrastructure.database.pool.size', 3),
    field('infrastructure.minio.endpoint', 'minio:9000'), field('infrastructure.minio.secure', false),
    field('infrastructure.minio.bucket', 'assets'),
    field('infrastructure.milvus.uri', 'http://milvus:19530'),
    field('infrastructure.milvus.trusted_http_hosts', ['milvus']),
    field('infrastructure.mineru.api_base_url', 'http://mineru:18080'),
  ],
};
const PROVIDERS = {
  ...INFRA, secrets: {},
  provider_kinds: { cloud: 'cloud', local: 'local', custom_local: 'local', custom_cloud: 'cloud' },
  fields: [
    field('providers.providers.cloud.enabled', true),
    field('providers.providers.cloud.base_url', 'https://api.siliconflow.cn/v1'),
    field('providers.providers.cloud.retrieval_override.base_url', 'https://retrieval.example.com/v1'),
    field('providers.providers.local.enabled', true),
    field('providers.providers.local.base_url', 'http://llama-swap:8080/v1'),
    field('providers.providers.custom_local.enabled', true),
    field('providers.providers.custom_local.base_url', 'http://gateway:8080/v1'),
    field('providers.providers.custom_cloud.enabled', true),
    field('providers.providers.custom_cloud.base_url', 'https://vendor.example.com/v1'),
  ],
};

describe('SystemSettings endpoint form and draft connection testing', () => {
  let container: HTMLElement;
  let root: Root;
  let calls: { url: string; method: string; body?: { revision?: string; changes: Record<string, unknown> } }[];
  let currentProbeStatus: string;
  let draftProbeStatus: string;
  let pendingProbe: Promise<void> | undefined;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    calls = [];
    scope = null;
    currentProbeStatus = 'ok';
    draftProbeStatus = 'ok';
    pendingProbe = undefined;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.endsWith('/models/admin/session')) return jsonResponse({ configured: true, authenticated: true, actor: 'op', auth_mode: 'session' });
      if (url.endsWith('/settings/infrastructure')) return jsonResponse(INFRA);
      if (url.endsWith('/settings/providers')) return jsonResponse(PROVIDERS);
      if (url.includes('/settings/connections/') && url.endsWith('/draft')) {
        if (pendingProbe) await pendingProbe;
        return jsonResponse(draftProbeStatus === 'ok'
          ? { status: 'ok', mode: 'draft', draft: true, latency_ms: 14.2, details: { host: 'db2', schema_ready: false, schema_status: 'schema_not_ready' }, checked_at: 'now' }
          : { status: 'failed', mode: 'draft', draft: true, error: 'SETTINGS_PROBE_SECRET_NOT_AUTHORIZED', error_message: '目标地址已变更，已拒绝发送已有凭据。', latency_ms: 2.1, checked_at: 'now' });
      }
      if (url.includes('/settings/connections/')) {
        return jsonResponse(currentProbeStatus === 'ok'
          ? { status: 'ok', mode: 'current', draft: false, latency_ms: 9.5, details: { revision: '0014' }, checked_at: 'now' }
          : { status: 'failed', mode: 'current', draft: false, error: 'SETTINGS_PROBE_HTTP_503', error_message: '服务不可用', latency_ms: 8.0, checked_at: 'now' });
      }
      if (url.endsWith('/preview')) return jsonResponse({ restart: ['api'], scope: 'x', requires_endpoint_confirmation: true,
        requires_data_compatibility_review: false, candidate: {}, diff: [] });
      return jsonResponse({}, 404);
    }));
  });
  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    vi.unstubAllGlobals();
  });

  async function mount(
    section: 'infrastructure' | 'providers' | 'retrieval',
    role: 'USER' | 'ADMIN' | 'SUPER_ADMIN' = 'SUPER_ADMIN',
  ) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const user = {
      principal_id: role === 'SUPER_ADMIN' ? 'super-1' : 'admin-1',
      employee_id: role === 'SUPER_ADMIN' ? 'E0001' : 'E9001',
      name: role === 'SUPER_ADMIN' ? '超级管理员' : '管理员',
      role, can_view_confidential: role === 'SUPER_ADMIN',
    };
    await act(async () => { root.render(<QueryClientProvider client={client}><MemoryRouter>
      <AuthProvider user={user}><SystemSettings section={section} /></AuthProvider>
    </MemoryRouter></QueryClientProvider>); });
    if (section === 'retrieval') return;
    for (let i = 0; i < 40 && !container.textContent?.includes('PostgreSQL') && !container.textContent?.includes('SiliconFlow'); i += 1) await flush();
  }
  const button = (text: string, rootEl: HTMLElement = scope ?? container) =>
    Array.from(rootEl.querySelectorAll('button')).find((item) => item.textContent?.includes(text)) as HTMLButtonElement;
  let scope: HTMLElement | null = null;
  const input = (label: string) => (scope ?? container).querySelector(`input[aria-label="${label}"]`) as HTMLInputElement;
  const open = async (name: string) => {
    const btn = button(name, container);
    await click(btn);
    scope = btn.closest('.MuiAccordion-root') as HTMLElement;
  };
  async function type(el: HTMLInputElement, value: string) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
  const click = (el: HTMLElement) => act(async () => { el.click(); });

  it('shows a single Endpoint for PostgreSQL, splits it on draft preview and rejects invalid input', async () => {
    await mount('infrastructure');
    expect(container.querySelector('[aria-expanded="true"]')).toBeNull();
    await open('PostgreSQL');
    expect(input('Endpoint').value).toBe('db:5432');
    expect(Array.from(container.querySelectorAll('label')).some((item) => item.textContent === 'Host' || item.textContent === 'Port')).toBe(false);
    await type(input('Endpoint'), '[::1]:6432');
    await click(button('校验并预览差异', container));
    await flush();
    const preview = calls.find((call) => call.url.endsWith('/preview'))!;
    expect(preview.body!.changes).toEqual({ 'infrastructure.database.host': '::1', 'infrastructure.database.port': 6432 });
    await type(input('Endpoint'), 'db:99999');
    expect(container.textContent).toContain('端口必须在 1–65535 之间');
    expect(button('校验并预览差异', container).disabled).toBe(true);
    expect(button('测试连接').disabled).toBe(true);
    await type(input('Endpoint'), 'user:pw@db:5432');
    expect(container.textContent).toContain('不能包含用户名或密码');
    expect(button('测试连接').disabled).toBe(true);
  });

  it('keeps per-field sources of a merged Endpoint and exposes them on demand', async () => {
    await mount('infrastructure');
    await open('PostgreSQL');
    expect(container.textContent).not.toContain('来源 env:DB_HOST');
    await click(container.querySelector('[aria-label="显示配置来源"]') as HTMLElement);
    expect(container.textContent).toContain('Host: 生效 db · 来源 env:DB_HOST / YAML yaml');
    expect(container.textContent).toContain('Port: 生效 5432 · 来源 yaml / YAML yaml');
    expect(container.textContent).toContain('各字段来自不同配置层');
  });

  it('derives MinIO TLS from the scheme', async () => {
    await mount('infrastructure');
    await open('MinIO');
    expect(input('Endpoint').value).toBe('http://minio:9000');
    await type(input('Endpoint'), 'https://storage.example.com');
    await click(button('校验并预览差异', container));
    await flush();
    expect(calls.find((call) => call.url.endsWith('/preview'))!.body!.changes)
      .toEqual({ 'infrastructure.minio.endpoint': 'storage.example.com', 'infrastructure.minio.secure': true });
  });

  it('uses backend provider_kinds instead of provider ID heuristic for HTTPS rules', async () => {
    await mount('providers');
    await open('SiliconFlow');
    const endpoints = Array.from((scope as HTMLElement).querySelectorAll('input[aria-label="Endpoint"], input[aria-label="Retrieval Endpoint"]')) as HTMLInputElement[];
    expect(endpoints.map((item) => item.value)).toContain('https://api.siliconflow.cn/v1');
    expect(endpoints.map((item) => item.value)).toContain('https://retrieval.example.com/v1');
    await type(input('Endpoint'), 'http://api.siliconflow.cn/v1');
    expect(scope!.textContent).toContain('必须使用 https://');
    await type(input('Endpoint'), 'https://sk-secret@api.siliconflow.cn/v1');
    expect(scope!.textContent).toContain('不能包含用户名、密码或 API Key');

    // Non-"local" provider with kind="local" allows http://
    await open('custom_local');
    await type(input('Endpoint'), 'http://other-local:8080/v1');
    expect(scope!.textContent).not.toContain('必须使用 https://');
    expect(button('测试连接').disabled).toBe(false);

    // Custom provider with kind="cloud" requires https://
    await open('custom_cloud');
    await type(input('Endpoint'), 'http://vendor.example.com/v1');
    expect(scope!.textContent).toContain('必须使用 https://');
    expect(button('测试连接').disabled).toBe(true);
  });

  it('separates current and draft connection tests, invalidates stale draft results, and keeps running state unchanged', async () => {
    currentProbeStatus = 'failed';
    draftProbeStatus = 'ok';
    await mount('infrastructure');
    await open('PostgreSQL');
    // 1. No draft yet -> single "测试连接" routes to current endpoint -> fails -> card status shows failed icon
    expect(button('测试连接').disabled).toBe(false);
    await click(button('测试连接'));
    await flush();
    expect(scope!.textContent).toContain('当前生效连接');
    expect(scope!.textContent).toContain('连接失败');
    expect(calls.filter((c) => c.url.endsWith('/connections/database')).length).toBe(1);

    // 2. Edit Endpoint -> same "测试连接" button automatically routes to /connections/database/draft
    await type(input('Endpoint'), 'db2:6432');
    expect(button('测试连接').disabled).toBe(false);
    await click(button('测试连接'));
    await flush();
    const draftCall = calls.find((c) => c.url.endsWith('/connections/database/draft'))!;
    expect(draftCall).toBeDefined();
    expect(draftCall.body).toEqual({
      revision: 'a'.repeat(64),
      changes: { 'infrastructure.database.host': 'db2', 'infrastructure.database.port': 6432 },
    });
    // Draft succeeded, shows draft badge & schema_not_ready, while card header STILL shows current failed status icon!
    expect(scope!.textContent).toContain('候选连接（尚未应用）');
    expect(scope!.textContent).toContain('schema_not_ready');
    const summaryStatus = scope!.querySelector('.MuiAccordionSummary-root [data-connection-state]')!;
    expect(summaryStatus.getAttribute('data-connection-state')).toBe('failed');
    expect(summaryStatus.getAttribute('aria-label')).toContain('上次测试失败');

    // 3. Edit draft again -> previous draft test result is marked stale (结果已失效)
    await type(input('Endpoint'), 'db3:6432');
    expect(scope!.textContent).toContain('结果已失效');

    // 4. Close feedback via X -> dismisses display without changing summary health icon
    const closeButtons = Array.from(scope!.querySelectorAll('[aria-label="关闭测试反馈"]')) as HTMLElement[];
    expect(closeButtons.length).toBe(2);
    await click(closeButtons[1]!);
    expect(scope!.textContent).not.toContain('结果已失效');
    expect(scope!.querySelector('.MuiAccordionSummary-root [data-connection-state]')?.getAttribute('data-connection-state')).toBe('failed');
  });

  it('prevents duplicate clicks and shows loading during draft connection test', async () => {
    let finish!: () => void;
    pendingProbe = new Promise<void>(resolve => { finish = resolve; });
    await mount('infrastructure');
    await open('PostgreSQL');
    await type(input('Endpoint'), 'db2:5432');
    await click(button('测试连接'));
    expect(scope!.textContent).toContain('测试中…');
    expect(button('测试中…').disabled).toBe(true);
    // Second click while loading does nothing
    await click(button('测试中…'));
    await act(async () => { finish(); await pendingProbe; });
    expect(button('测试连接').disabled).toBe(false);
    expect(calls.filter((c) => c.url.endsWith('/connections/database/draft')).length).toBe(1);
  });

  it('warns on untrusted plaintext Milvus host and allows explicit trusted_http_hosts editing without wildcards', async () => {
    await mount('infrastructure');
    await open('Milvus');
    await type(input('Endpoint'), 'http://milvus-new:19530');
    expect(scope!.textContent).toContain('milvus-new');
    expect(scope!.textContent).toContain('trusted_http_hosts');

    // Expand advanced settings to edit Trusted HTTP Hosts
    await click(button('高级配置'));
    const trustInput = input('Trusted HTTP Hosts');
    expect(trustInput.value).toBe('milvus');

    // Wildcard rejected
    await type(trustInput, '*');
    expect(scope!.textContent).toContain('不支持通配符 *');
    expect(button('测试连接').disabled).toBe(true);

    // Explicit host clears warning and passes both fields in draft probe
    await type(trustInput, 'milvus, milvus-new');
    expect(scope!.textContent).not.toContain('尚未加入受信任列表');
    expect(button('测试连接').disabled).toBe(false);
    await click(button('测试连接'));
    await flush();
    const draftCall = calls.find((c) => c.url.endsWith('/connections/milvus/draft'))!;
    expect(draftCall.body!.changes).toEqual({
      'infrastructure.milvus.uri': 'http://milvus-new:19530',
      'infrastructure.milvus.trusted_http_hosts': ['milvus', 'milvus-new'],
    });
  });

  it.each(['USER', 'ADMIN'] as const)('does not read retrieval settings or history for %s', async role => {
    await mount('retrieval', role);
    await flush();
    expect(container.textContent).toContain('系统级配置仅限 SUPER_ADMIN');
    expect(calls.filter(c => c.url.includes('/settings'))).toEqual([]);
  });

  it('checks retrieval limits and revision conflicts, then confirms an explicit history restore', async () => {
    const settings = { modes: ['dense', 'lexical', 'hybrid'], default_mode: 'dense', rerank: null,
      dense_top_k: 20, lexical_top_k: 18, fusion_top_k: 15, top_n: 8, rrf_k: 60, min_rerank_score: null };
    const writes: unknown[] = [];
    let revision = 3;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (init?.method === 'PUT') {
        writes.push(JSON.parse(String(init.body)));
        revision++;
        return jsonResponse({ detail: 'CONFIGURATION_REVISION_CONFLICT' }, 409);
      }
      if (url.endsWith('/retrieval-defaults/history')) return jsonResponse([{
        revision: 1, actor: 'test', changed_at: '2026-12-18T08:00:00Z', changes: { rrf_k: { before: 20, after: 60 } },
      }]);
      if (url.endsWith('/retrieval-defaults/restore') && init?.method === 'POST') {
        writes.push(JSON.parse(String(init.body)));
        return jsonResponse({ settings, revision: ++revision });
      }
      if (url.endsWith('/retrieval-defaults')) return jsonResponse({ settings, revision });
      return jsonResponse({}, 404);
    }));
    await mount('retrieval');
    await vi.waitFor(async () => { await flush(); expect(container.textContent).toContain('默认检索参数 · R3'); });
    await click(button('编辑'));
    const numbers = container.querySelectorAll<HTMLInputElement>('input[type=number]');
    await type(numbers[4], '16');
    expect(button('保存').disabled).toBe(true);
    await type(numbers[4], '9');
    await click(button('保存'));
    await vi.waitFor(async () => { await flush(); expect(container.textContent).toContain('配置版本已变化'); });
    expect(writes).toEqual([{ expected_revision: 3, settings: { ...settings, top_n: 9 } }]);
    expect(numbers[4].value).toBe('9');
    await click(button('取消'));
    await click(button('配置历史'));
    await vi.waitFor(async () => { await flush(); expect(button('恢复')).toBeTruthy(); });
    await click(button('恢复'));
    expect(writes).toHaveLength(1);
    await click(button('确认', document.body));
    await vi.waitFor(async () => { await flush(); expect(container.textContent).toContain('默认检索参数 · R5'); });
    expect(writes[1]).toEqual({ expected_revision: 4, source_revision: 1 });
  });

  it('does not expose system configuration to ADMIN', async () => {
    await mount('infrastructure', 'ADMIN');
    expect(container.textContent).toContain('系统级配置仅限 SUPER_ADMIN');
    expect(container.textContent).not.toContain('PostgreSQL');
    expect(Array.from(container.querySelectorAll('button')).some(
      (item) => item.textContent?.includes('测试连接') || item.textContent?.trim() === '保存',
    )).toBe(false);
  });
});
